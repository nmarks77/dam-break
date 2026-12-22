#pragma once
#include <windows.h>
#include <GL/gl.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <sstream>
#include <cstdint>
#include "fluid.h"
#include "inspect.h"
#include "renderer.h"
#include "ui.h"

using Steady=std::chrono::steady_clock;
static double nowSec(){return std::chrono::duration<double>(Steady::now().time_since_epoch()).count();}
static double ms(double t0){return (nowSec()-t0)*1000;}
static void cuCheck(cudaError_t e,const char* what){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+" - "+cudaGetErrorString(e));
}
static double stepSize(int r){return 1./(r<=1?64:r<=3?96:32*r);}
// Relative length of a physics step. 0 asks for one step per 60 Hz frame.
static double stepStride(int r,float stride){return stride>0?stride:std::max(1.,1./(60*stepSize(r)));}
static double stepSize(int r,float stride){return stepSize(r)*stepStride(r,stride);}
static int sweeps(const Settings& s){return s.fast() ? -1 : s.balanced ? (s.tier<3?12:s.tier<5?16:24) : 0;}

struct Camera {
    float yaw=.46f,pitch=.32f,zoom=1.f;
    View make(int w,int h)const{
        View v;v.width=w;v.height=h;
        const float sx=sinf(yaw),cx=cosf(yaw),sy=sinf(pitch),cy=cosf(pitch);
        v.right[0]=cx; v.right[2]=-sx;
        v.up[0]=-sx*sy;v.up[1]=cy;v.up[2]=-cx*sy;
        v.forward[0]=-sx*cy;v.forward[1]=-sy;v.forward[2]=-cx*cy;
        const float f=std::min(h*2.02f,w*1.60f);
        const float maxX=w*(w<790?.45f:.411f);
        const float maxY=h*std::min(.368f,std::max(.18f,.535f-std::min(120.f,h*.19f)/h));
        auto corner=[](int n,const float* b,float pad){
            return ((n&1)?1.f:-1.f)*(50.f+pad)*b[0]+((n&2)?1.f:-1.f)*(26.f+pad)*b[1]+((n&4)?1.f:-1.f)*(23.f+pad)*b[2];
        };
        float dist=0;
        for(int i=0;i<8;i++){
            float u=std::abs(corner(i,v.right,.6f))/maxX, y=std::abs(corner(i,v.up,.6f))/maxY;
            dist=std::max(dist,std::max(u,y)*f-corner(i,v.forward,.6f));
        }
        v.eye[0]=50-v.forward[0]*dist;v.eye[1]=26-v.forward[1]*dist;v.eye[2]=23-v.forward[2]*dist;
        float l=float(w),r=-l,b=float(h),t=-b;
        for(int i=0;i<8;i++){
            float k=f/(dist+corner(i,v.forward,0));
            float x=corner(i,v.right,0)*k,y=corner(i,v.up,0)*k;
            l=std::min(l,x);r=std::max(r,x);b=std::min(b,y);t=std::max(t,y);
        }
        v.focus=f*zoom;v.center[0]=w*.5f-(l+r)*.5f*zoom;v.center[1]=h*.523f-(b+t)*.5f*zoom;
        return v;
    }
};
struct Measurements {double physics=0,surface=0,render=0,whole=0;};

class Engine {
    Fluid water;
    Surface volume;
    Renderer scene;
    WaterStats* pinned=nullptr;
    cudaGraphicsResource* links[5]{};
    cudaEvent_t t[3]{};
    double clock=0;
    bool mapped=false;
    int direction=1,swirl=1;
    bool spin=false;
    int resolution=1;
    Forces force;
    void unmap(){
        if(mapped){mapped=false;cuCheck(cudaGraphicsUnmapResources(5,links),"CUDA releasing GL buffers");}
    }
    template<typename T> T* mappedPtr(int i,size_t n){
        void* p=nullptr;size_t bytes=0;
        cuCheck(cudaGraphicsResourceGetMappedPointer(&p,&bytes,links[i]),"CUDA mapped pointer");
        if(!p||bytes<n*sizeof(T))throw std::runtime_error("A shared rendering buffer is too small");
        return static_cast<T*>(p);
    }
    void transfer(bool dots,bool deposited){
        cuCheck(cudaGraphicsMapResources(5,links),"Mapping OpenGL buffers");mapped=true;
        size_t k=resolution;
        try {
            FrameBuffers out{mappedPtr<unsigned char>(0,2*100*52*46*k*k*k),
                mappedPtr<float4>(1,100*46*k*k),mappedPtr<unsigned>(2,(water.R>=10?2ull:3ull)*water.maxCount),
                mappedPtr<unsigned>(3,3ull*water.cap),mappedPtr<unsigned>(4,8)};
            surfaceBuild(volume,water,out,dots,pinned,deposited);
            unmap();
        }catch(...){unmap();throw;}
    }
public:
    WaterStats stats;
    int count()const{return water.count;}
    int tier()const{return water.R;}
    PathStats traceStats(){return renderTraceStats(scene);}
    double traceGiB()const{return scene.traceGiB;}
    std::string traceProblem()const{return scene.traceProblem;}
    double simTime=0;
    bool fresh=true;
    double vram=0;
    Engine()=default;
    Engine(const Engine&)=delete;
    void create(const Settings& o){
        destroy();
        size_t freeStart=0,total=0;
        cuCheck(cudaMemGetInfo(&freeStart,&total),"Querying VRAM");
        // Leave space for the desktop and graphics targets. The estimate only
        // rejects obviously undersized devices, allocation errors are caught too.
        const size_t requiredMiB=o.tier==12?19200:o.tier==10?11520:
                                  o.tier==8?(o.fast()?7680:8960):0;
        if(freeStart<(requiredMiB<<20)){
            std::ostringstream reason;
            reason<<"Tier needs about "<<requiredMiB<<" MiB free including headroom. "
                  <<(freeStart>>20)<<" MiB available. Try a smaller tier.";
            throw std::runtime_error(reason.str());
        }
        try{
            resolution=o.fast()?o.tier/2:o.tier;
            fluidCreate(water,o.tier);surfaceCreate(volume,resolution);
            cuCheck(cudaMallocHost(&pinned,sizeof(WaterStats)),"Allocating statistics");
            for(auto& e:t)cuCheck(cudaEventCreate(&e),"Creating timers");
            renderCreate(scene,resolution,water.maxCount,water.cap);
            auto& gl=scene.buffers;
            unsigned ids[]={gl.volume,gl.sheet,gl.points,gl.spray,gl.draws};
            for(int i=0;i<5;i++){
                cuCheck(cudaGraphicsGLRegisterBuffer(&links[i],ids[i],cudaGraphicsRegisterFlagsNone),"Registering OpenGL buffers");
            }
            reset(o);
            size_t left=0;
            cuCheck(cudaMemGetInfo(&left,&total),"Measuring VRAM");
            vram=double(freeStart>left?freeStart-left:0)/1073741824.;
        }catch(...){destroy();throw;}
    }
    ~Engine(){destroy();}
    void destroy()noexcept{
        if(mapped){cudaGraphicsUnmapResources(5,links);mapped=false;}
        if(water.impl||pinned){cudaDeviceSynchronize();glFinish();}
        for(auto& r:links)if(r){cudaGraphicsUnregisterResource(r);r=nullptr;}
        if(scene.impl)renderDestroy(scene);
        surfaceDestroy(volume);fluidDestroy(water);
        if(pinned){cudaFreeHost(pinned);pinned=nullptr;}
        for(auto& e:t)if(e){cudaEventDestroy(e);e=nullptr;}
        water={};volume={};scene={};
    }
    void reset(const Settings& s){
        fluidReset(water,s.fill,s.collision);force={};simTime=clock=0;fresh=true;direction=swirl=1;spin=false;
        stats={};stats.centerX=s.collision?50.f:s.fill*.5f;stats.centerZ=23;
    }
    void wave(){
        float x=stats.centerX;
        if(std::abs(x-50)>7)direction=x<50?1:-1;
        force.wave=direction;direction=-direction;
    }
    void vortex(){spin=true;}
    void splash(float x,float z){force.splash=true;force.x=x;force.z=z;}
    bool pick(const View& v,int mx,int my){
        if(fresh)return false;
        float x=(mx-v.center[0])/v.focus,y=(v.height-my-v.center[1])/v.focus;
        float rd[3],nearT=0,farT=1e6f;
        const float extent[]={100,52,46};
        for(int i=0;i<3;i++){
            rd[i]=v.forward[i]+x*v.right[i]+y*v.up[i];
            if(std::abs(rd[i])<1e-8f){if(v.eye[i]<0||v.eye[i]>extent[i])return false;continue;}
            float a=-v.eye[i]/rd[i],b=(extent[i]-v.eye[i])/rd[i];
            nearT=std::max(nearT,std::min(a,b));farT=std::min(farT,std::max(a,b));
        }
        if(nearT>=farT)return false;
        cuCheck(cudaGraphicsMapResources(1,links),"Picking the water surface");
        float a=0,b=0; bool hit=false;
        try{
            hit=pickSurface(mappedPtr<unsigned char>(0,1),resolution,
                make_float3(v.eye[0],v.eye[1],v.eye[2]),make_float3(rd[0],rd[1],rd[2]),nearT+.002f,farT,a,b);
        }catch(...){cudaGraphicsUnmapResources(1,links);throw;}
        cuCheck(cudaGraphicsUnmapResources(1,links),"Releasing the picked surface");
        if(hit)splash(a,b);return hit;
    }
    Measurements draw(const Settings& o,View view,int steps,bool waitForGL){
        const double start=nowSec();
        const double dt=stepSize(o.tier,o.stride);
        Measurements m;
        bool build=fresh||steps>0;
        if(build){
            cuCheck(cudaEventRecord(t[0]),"Starting physics");
            force.gravity=375.f*o.gravity*.01f;force.iterations=sweeps(o);force.dt=float(dt);
            force.stride=float(stepStride(o.tier,o.stride));force.offsets=force.follow=o.spacetime;
            SurfaceDeposit deposit{};
            for(int i=0;i<steps;i++){
                if(spin){
                    spinWater(water,std::clamp(stats.centerX,13.f,87.f),
                              std::clamp(stats.centerZ,12.f,34.f),swirl);
                    swirl=-swirl;spin=false;
                }
                if(i+1==steps&&water.R>=10&&!o.dots)deposit=prepareDeposit(volume,water);
                fluidStep(water,force,deposit);
                simTime+=dt;clock+=dt*sqrt(o.gravity*.01);
                force.splash=false;force.wave=0;
            }
            cuCheck(cudaEventRecord(t[1]),"Finishing physics");
            transfer(o.dots,deposit.mass!=nullptr);
            cuCheck(cudaEventRecord(t[2]),"Timing reconstruction");
            cuCheck(cudaEventSynchronize(t[2]),"Finishing reconstruction");
            float a=0,b=0;cudaEventElapsedTime(&a,t[0],t[1]);cudaEventElapsedTime(&b,t[1],t[2]);
            m.physics=a;m.surface=b;stats=*pinned;
            if(stats.points>unsigned(water.count)||stats.spray>unsigned(water.cap)||
                !std::isfinite(stats.centerX)||!std::isfinite(stats.centerZ)||!std::isfinite(stats.energy))
                throw std::runtime_error("Invalid fluid statistics");
        }
        view.flow[0]=stats.centerX;view.flow[1]=stats.centerZ;view.flow[2]=float(clock);view.flow[3]=stats.energy;
        view.fluid=&water;view.simulatedDelta=float(steps*dt);
        view.foam=o.foam*.01f;view.dots=o.dots;view.lighting=o.lighting;view.traceReset=fresh;
        const double renderStart=nowSec();
        renderFrame(scene,view,build);fresh=false;
        if(waitForGL)glFinish();
        m.render=ms(renderStart);m.whole=ms(start);
        return m;
    }
    Health inspect(){return validateWater(water);}
};
