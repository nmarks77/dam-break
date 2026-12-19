#pragma once
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include "dxr.h"
#include "renderer.h"
#include "fluid.h"

// GL owns source textures and the final resolve. Share D3D12 buffers through
// the current CUDA device. No image or mesh is staged through system memory.
struct RtBridge {
    Dxr* ctx=nullptr;
    cudaGraphicsResource* inputs[4]{};
    cudaGraphicsResource* outputs[4]{};
    unsigned jitterIndex=0;
    float shiftX=0.f,shiftY=0.f;
    bool valid=false;
    static void checked(cudaError_t result,const char* operation) {
        if(result!=cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error(std::string(operation)+" - "+cudaGetErrorString(result));
        }
    }
    static void unregister(cudaGraphicsResource*& r) noexcept {
        if(r){cudaGraphicsUnregisterResource(r);r=nullptr;}
    }
    void clearTargets() noexcept {
        for(auto& r:outputs)unregister(r);
    }
    void close() noexcept {
        clearTargets();
        for(auto& r:inputs)unregister(r);
        if(ctx){dxrDestroy(ctx);ctx=nullptr;}
        valid=false;
        jitterIndex=0;
        shiftX=shiftY=0.f;
    }
    void configure(int R,int light,const View& v,int& w,int& h) {
        if(!ctx)ctx=dxrCreate(R,light);
        dxrConfigure(ctx,v.lighting.dlss,v.lighting.rr,v.width,v.height,w,h);
    }
    static float halton(unsigned k,unsigned base){
        float f=1.f,r=0.f;
        for(;k;k/=base){f/=base;r+=float(k%base)*f;}
        return r;
    }
    ~RtBridge(){close();}
    struct Mapping {
        int count;
        cudaGraphicsResource** resources;
        Mapping(int n,cudaGraphicsResource** list):count(n),resources(list) {
            checked(cudaGraphicsMapResources(count,list),"Map GL / CUDA textures");
        }
        ~Mapping(){if(count)cudaGraphicsUnmapResources(count,resources);}
        void end() {
            int n=count;count=0;
            checked(cudaGraphicsUnmapResources(n,resources),"Unmap GL / CUDA textures");
        }
    };
    static cudaArray_t array(cudaGraphicsResource* resource,int mip=0) {
        cudaArray_t a{};
        checked(cudaGraphicsSubResourceGetMappedArray(&a,resource,0,mip),"Map GL mip");
        return a;
    }
    static void field3D(cudaGraphicsResource* src,void* dst,size_t pitch,int x,int y,int z) {
        cudaMemcpy3DParms copy{};
        copy.srcArray=array(src);
        copy.dstPtr=make_cudaPitchedPtr(dst,pitch,x*2,y);
        copy.extent=make_cudaExtent(x,y,z);
        copy.kind=cudaMemcpyDeviceToDevice;
        checked(cudaMemcpy3DAsync(&copy),"Copy GL volume to DXR");
    }
    static void image(cudaGraphicsResource*& link,unsigned tex,unsigned target,bool writing=false) {
        if(!link)checked(cudaGraphicsGLRegisterImage(&link,tex,target,writing?
            cudaGraphicsRegisterFlagsWriteDiscard:cudaGraphicsRegisterFlagsReadOnly),
            writing?"Register RTX output":"Register RTX input");
    }
    void upload(const DxrIO& io,int R,int light,bool updateMesh,bool updateLight) {
        if(!updateMesh&&!updateLight)return;
        Mapping batch((updateMesh?2:0)+(updateLight?2:0),inputs+(updateMesh?0:2));
        if(updateMesh) {
            field3D(inputs[0],io.volume,io.volumePitch,100*R,52*R,46*R);
            checked(cudaMemcpy2DFromArrayAsync(io.sheet,io.sheetPitch,array(inputs[1]),0,0,
                    100*R*16,46*R,cudaMemcpyDeviceToDevice),"Copy RTX surface");
        }
        if(updateLight) {
            field3D(inputs[2],io.shafts,io.shaftsPitch,200,104,92);
            size_t off=0;
            for(int level=0;level<6;level++){
                int w=(100*light)>>level,h=(46*light)>>level;
                checked(cudaMemcpy2DFromArrayAsync(static_cast<char*>(io.sunlight)+off,io.sunlightPitch,
                        array(inputs[3],level),0,0,w*2,h,cudaMemcpyDeviceToDevice),"Copy RTX caustics");
                off=(off+io.sunlightPitch*h+511)&~size_t(511);
            }
        }
        batch.end();
        // dxrRun waits for the CUDA stream before consuming these inputs.
    }
    void draw(const View& v,const View& prev,bool reuse,unsigned& seed,int R,int light,
              int w,int h,bool meshChanged,bool relit,GLuint volume,GLuint sheet,GLuint shafts,
              GLuint sun,GLuint info,GLuint rgb,GLuint sum,GLuint neural) {
        if(!ctx)ctx=dxrCreate(R,light);
        const auto& l=v.lighting;
        dxrSize(ctx,w,h,l.spp);
        image(inputs[0],volume,0x806F);
        image(inputs[1],sheet,GL_TEXTURE_2D);
        image(inputs[2],shafts,0x806F);
        image(inputs[3],sun,GL_TEXTURE_2D);
        image(outputs[0],info,GL_TEXTURE_2D,true);
        image(outputs[1],rgb,GL_TEXTURE_2D,true);
        if(sum)image(outputs[2],sum,GL_TEXTURE_2D,true);
        if(neural)image(outputs[3],neural,GL_TEXTURE_2D,true);
        meshChanged|=!valid;
        relit|=meshChanged;
        upload(dxrIO(ctx),R,light,meshChanged,relit);
        DxrParams c{};
        auto camera=[](const View& cam,float* eye,float* right,float* up,float* forward,float* proj){
            std::copy_n(cam.eye,3,eye);std::copy_n(cam.right,3,right);
            std::copy_n(cam.up,3,up);std::copy_n(cam.forward,3,forward);
            int k=(12+7*std::max(0,cam.sample))%StillSamples;
            proj[0]=cam.center[0]+(k%5-2)*.2f;
            proj[1]=cam.center[1]+(k/5-2)*.2f;
            proj[2]=cam.focus;
        };
        camera(v,c.eye,c.right,c.up,c.forward,c.projection);
        camera(prev,c.prevEye,c.prevRight,c.prevUp,c.prevForward,c.prevProjection);
        c.eye[3]=v.focus;c.right[3]=v.foam;c.up[3]=float(R);c.forward[3]=l.power*.01f;
        c.projection[2]=float(v.width);c.projection[3]=float(v.height);
        std::copy_n(v.flow,4,c.flow);
        const float az=.01745329252f*(l.azimuth+l.fraction),el=.01745329252f*l.elevation;
        c.sunDir[0]=sinf(az)*cosf(el);c.sunDir[1]=sinf(el);c.sunDir[2]=cosf(az)*cosf(el);c.sunDir[3]=l.scatter*.01f;
        c.width=w;c.height=h;c.spp=l.spp;c.maxDepth=l.bounces;c.lightMode=l.preset;
        c.sequence=seed+1;seed+=l.spp;c.historyOK=reuse&&valid;
        if(neural){
            auto io=dxrIO(ctx);
            if(!v.fluid||!io.velocity)throw std::runtime_error("Missing DLSS motion grid");
            if(v.simulatedDelta>0)fluidExportVelocity(*v.fluid,io.velocity,io.velocityPitch);
            else if(!c.historyOK)
                checked(cudaMemsetAsync(io.velocity,0,io.velocityPitch*104*92),"Clear DLSS velocity");
            if(!c.historyOK)jitterIndex=0;
            const unsigned period=std::max(8u,unsigned(std::lround(8.*v.width*v.height/(double(w)*h))));
            unsigned i=1+(jitterIndex++%period);
            // Offsets of the projected image in GL output pixels. Keep the
            // last reservoir offset separate from unjittered motion vectors.
            c.neural=1;
            c.previousJitter[0]=c.historyOK?shiftX:0.f;
            c.previousJitter[1]=c.historyOK?shiftY:0.f;
            c.prevRight[3]=-(halton(i,2)-.5f)*v.width/w;
            c.prevUp[3]=(halton(i,3)-.5f)*v.height/h;
            c.projection[0]=v.center[0]+c.prevRight[3];
            c.projection[1]=v.center[1]+c.prevUp[3];
            c.prevProjection[0]=prev.center[0];c.prevProjection[1]=prev.center[1];
            c.prevEye[3]=v.simulatedDelta;c.prevForward[3]=l.rr?1.f:0.f;
        }
        dxrRun(ctx,c,meshChanged,relit);
        shiftX=c.prevRight[3];shiftY=c.prevUp[3];
        DxrIO io=dxrIO(ctx);
        void* src[]={io.info,io.rgb,io.sum};
        cudaGraphicsResource* targets[]={outputs[0],outputs[1],sum?outputs[2]:outputs[3],outputs[3]};
        Mapping batch(2+int(sum!=0)+int(neural!=0),targets);
        for(int i=0;i<(sum?3:2);i++){
            checked(cudaMemcpy2DToArrayAsync(array(outputs[i]),0,0,src[i],io.outputPitch,
                size_t(w)*16,h,cudaMemcpyDeviceToDevice),"Copy RTX reservoirs to GL");
        }
        if(neural)checked(cudaMemcpy2DToArrayAsync(array(outputs[3]),0,0,io.neural,io.neuralPitch,
            size_t(v.width)*8,v.height,cudaMemcpyDeviceToDevice),"Copy DLSS output");
        batch.end();
        valid=true;
    }
    size_t bytes()const{return ctx?dxrIO(ctx).bytes:0;}
};
