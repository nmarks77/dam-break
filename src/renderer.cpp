#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <GL/gl.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "renderer.h"
#include "bridge.h"
#include "shaders.h"
#include "rays.h"
#include "transport.h"
#include "reservoir.h"
#include <cstring>

namespace {
// The Windows SDK provides GL 1.1. Resolve newer functions only after the
// application has made its NVIDIA context current.
template<class T> T loadProc(const char* name) {
    PROC fn = wglGetProcAddress(name);
    const auto addr = reinterpret_cast<std::uintptr_t>(fn);
    if (addr <= 3 || addr == ~std::uintptr_t(0))
        throw std::runtime_error(std::string("OpenGL 4.5 function missing: ") + name);
    return reinterpret_cast<T>(fn);
}
struct GL {
#define ENTRY(result, name, ...) result (APIENTRY *name)(__VA_ARGS__) = loadProc<decltype(name)>("gl" #name)
    ENTRY(void, GenBuffers, GLsizei, GLuint*);
    ENTRY(void, BindBuffer, GLenum, GLuint);
    ENTRY(void, BufferData, GLenum, std::ptrdiff_t, const void*, GLenum);
    ENTRY(void, DeleteBuffers, GLsizei, const GLuint*);
    ENTRY(void, GenVertexArrays, GLsizei, GLuint*);
    ENTRY(void, BindVertexArray, GLuint);
    ENTRY(void, DeleteVertexArrays, GLsizei, const GLuint*);
    ENTRY(void, EnableVertexAttribArray, GLuint);
    ENTRY(void, VertexAttribPointer, GLuint, GLint, GLenum, GLboolean, GLsizei, const void*);
    ENTRY(GLuint, CreateShader, GLenum);
    ENTRY(void, ShaderSource, GLuint, GLsizei, const char* const*, const GLint*);
    ENTRY(void, CompileShader, GLuint);
    ENTRY(void, GetShaderiv, GLuint, GLenum, GLint*);
    ENTRY(void, GetShaderInfoLog, GLuint, GLsizei, GLsizei*, char*);
    ENTRY(void, DeleteShader, GLuint);
    ENTRY(GLuint, CreateProgram, void);
    ENTRY(void, AttachShader, GLuint, GLuint);
    ENTRY(void, LinkProgram, GLuint);
    ENTRY(void, GetProgramiv, GLuint, GLenum, GLint*);
    ENTRY(void, GetProgramInfoLog, GLuint, GLsizei, GLsizei*, char*);
    ENTRY(void, UseProgram, GLuint);
    ENTRY(void, DeleteProgram, GLuint);
    ENTRY(GLint, GetUniformLocation, GLuint, const char*);
    ENTRY(void, Uniform1i, GLint, GLint);
    ENTRY(void, Uniform1f, GLint, GLfloat);
    ENTRY(void, Uniform2f, GLint, GLfloat, GLfloat);
    ENTRY(void, Uniform3f, GLint, GLfloat, GLfloat, GLfloat);
    ENTRY(void, Uniform3fv, GLint, GLsizei, const GLfloat*);
    ENTRY(void, Uniform4fv, GLint, GLsizei, const GLfloat*);
    ENTRY(void, ActiveTexture, GLenum);
    ENTRY(void, TexStorage2D, GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    ENTRY(void, TexStorage3D, GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
    ENTRY(void, TexSubImage3D, GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void*);
    ENTRY(void, GenerateMipmap, GLenum);
    ENTRY(void, ClearTexImage, GLuint, GLint, GLenum, GLenum, const void*);
    ENTRY(void, GenFramebuffers, GLsizei, GLuint*);
    ENTRY(void, BindFramebuffer, GLenum, GLuint);
    ENTRY(void, FramebufferTexture2D, GLenum, GLenum, GLenum, GLuint, GLint);
    ENTRY(GLenum, CheckFramebufferStatus, GLenum);
    ENTRY(void, DeleteFramebuffers, GLsizei, const GLuint*);
    ENTRY(void, BlitFramebuffer, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
    ENTRY(void, BlendFuncSeparate, GLenum, GLenum, GLenum, GLenum);
    ENTRY(void, BlendColor, GLfloat, GLfloat, GLfloat, GLfloat);
    ENTRY(void, DrawArraysIndirect, GLenum, const void*);
    ENTRY(void, BindImageTexture, GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
    ENTRY(void, DispatchCompute, GLuint, GLuint, GLuint);
    ENTRY(void, MemoryBarrier, GLbitfield);
#undef ENTRY
};

constexpr GLenum ARRAY_BUF=0x8892, INDEX_BUF=0x8893, UNPACK_BUF=0x88ec, INDIRECT_BUF=0x8f3f;
constexpr GLenum DYNAMIC_COPY=0x88ea, STATIC_DRAW=0x88e4;
constexpr GLenum VS=0x8b31, FS=0x8b30, CS=0x91b9, COMPILED=0x8b81, LINKED=0x8b82;
constexpr GLenum FB=0x8d40, DRAW_FB=0x8ca9, FB_OK=0x8cd5, COLOR0=0x8ce0, DEPTH_ATT=0x8d00;
constexpr GLenum TEX0=0x84c0, TEX3D=0x806f, WRAP_R=0x8072, CLAMP_EDGE=0x812f;
constexpr GLenum RG=0x8227, RG8=0x822b, R8UI=0x8232, RGBA32F=0x8814, RGBA16F=0x881a, R16F=0x822d, DEPTH24=0x81a6;
constexpr GLenum PROGRAM_POINT_SIZE=0x8642, POINT_SPRITE=0x8861, PROFILE_MASK=0x9126;
constexpr GLenum WRITE_ONLY_IMAGE=0x88b9, TEXTURE_FETCH_BARRIER=0x0008, SHADER_IMAGE_BARRIER=0x0020;
constexpr GLenum READ_WRITE_IMAGE=0x88ba,READ_ONLY_IMAGE=0x88b8, R32UI=0x8236, RED_INTEGER=0x8d94,TEXTURE_UPDATE_BARRIER=0x100;
constexpr GLenum RGBA32UI=0x8d70,RGBA_INTEGER=0x8d99;
constexpr GLenum CONST_ALPHA=0x8003, ONE_MINUS_CONST_ALPHA=0x8004;
constexpr int X=100, Y=52, Z=46;
constexpr int bricks(int n) { return (n+7)/8; }

void checkGL(const char* where) {
    GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        char note[160];
        std::snprintf(note, sizeof note, "OpenGL error 0x%04x during %s", unsigned(error), where);
        throw std::runtime_error(note);
    }
}

struct Pass {
    GLuint id{};
    GLint eye{},right{},up{},forward{},center{},focus{},res{},flow{},dots{},foam{};
    GLint sunDir{},mode{},power{},scatter{};
};

struct Scene {
    GL gl;
    int R=0, mesh=0, light=0, width=0, height=0;
    bool compat=false;
    GLsizei indexCount=0;
    GLuint volume=0, sheet=0, mask=0, sunlight=0, photo=0, depth=0, still=0;
    GLuint sunFbo=0, tankFbo=0, overlayFbo=0, stillFbo=0;
    GLuint meshVao=0, pointsVao=0, sprayVao=0, screenVao=0, indices=0;
    Pass sun{},tank{},points{},spray{},finish{},occupancy{},photons{},irradiance{};
    Pass path{},resolve{};
    GLuint reservoirs[2]{},radiance[2]{},pathSum=0,neural=0;
    int tw=0,th=0;
    unsigned sequence=0;
    View previousView;
    RtBridge rtx;
    bool haveHistory=false;
    std::string traceProblem;
    GLuint energy=0,shafts=0;
    float lastAngle=-1;
    int lastElevation=-1,lastMode=-1;

    void program(Pass& pass, const char* label, const char* a, const char* b=nullptr,bool shared=false) {
        const char* version="#version 450 core\n";
        pass.id=gl.CreateProgram();
        for(int i=0;i<(b?2:1);i++){
            GLuint shader=gl.CreateShader(b?(i?FS:VS):CS);
            const char* sources[]={version,(b||shared)?dam_shaders::common:"",i?b:a};
            gl.ShaderSource(shader,3,sources,nullptr);
            gl.CompileShader(shader);
            GLint ok=0;
            gl.GetShaderiv(shader,COMPILED,&ok);
            if(!ok){
                char log[4096]{};
                gl.GetShaderInfoLog(shader,sizeof log,nullptr,log);
                gl.DeleteShader(shader);
                throw std::runtime_error(std::string("GLSL ")+label+(i?" fragment: ":b?" vertex: ":" compute: ")+log);
            }
            gl.AttachShader(pass.id,shader);
            gl.DeleteShader(shader);
        }
        gl.LinkProgram(pass.id);
        GLint ok=0;
        gl.GetProgramiv(pass.id,LINKED,&ok);
        if(!ok){
            char log[4096]{};
            gl.GetProgramInfoLog(pass.id,sizeof log,nullptr,log);
            throw std::runtime_error(std::string("Link ")+label+": "+log);
        }
        if(!b&&!shared)return;
        gl.UseProgram(pass.id);
        auto loc=[&](const char* name){return gl.GetUniformLocation(pass.id,name);};
        gl.Uniform1i(loc("volume"),0);
        gl.Uniform1i(loc("pool"),1);
        gl.Uniform1i(loc("picture"),2);
        gl.Uniform1i(loc("distanceTex"),3);
        gl.Uniform1i(loc("concentrated"),4);
        gl.Uniform1i(loc("bricks"),5);
        gl.Uniform1i(loc("shafts"),6);
        pass.sunDir=loc("sunDir");pass.mode=loc("lightMode");
        pass.power=loc("keyPower");pass.scatter=loc("haze");
        gl.Uniform3f(loc("box"),float(X),float(Y),float(Z));
        gl.Uniform1f(loc("detail"),float(R));
        gl.Uniform1f(loc("meshRate"),float(mesh));
        gl.Uniform1f(loc("lightRate"),float(light));
        pass.eye=loc("eye");pass.right=loc("right");pass.up=loc("up");
        pass.forward=loc("forward");pass.center=loc("center");pass.focus=loc("focus");
        pass.flow=loc("flow");pass.foam=loc("foamLevel");pass.dots=loc("dots");pass.res=loc("res");
    }
    void use(const Pass& pass,const View& v){
        // Visit all 25 subpixels, starting at the center.
        int cell=(12+7*std::max(v.sample,0))%StillSamples;
        gl.UseProgram(pass.id);
        gl.Uniform3fv(pass.eye,1,v.eye);gl.Uniform3fv(pass.right,1,v.right);
        gl.Uniform3fv(pass.up,1,v.up);gl.Uniform3fv(pass.forward,1,v.forward);
        gl.Uniform2f(pass.center,v.center[0]+(cell%5-2)*.2f,v.center[1]+(cell/5-2)*.2f);
        gl.Uniform1f(pass.focus,v.focus);
        gl.Uniform2f(pass.res,float(width),float(height));
        gl.Uniform1i(pass.dots,v.dots?1:0);gl.Uniform1f(pass.foam,v.foam);
        gl.Uniform4fv(pass.flow,1,v.flow);
        auto& l=v.lighting;
        constexpr float rad=.01745329252f;
        const float az=rad*(l.azimuth+l.fraction),el=rad*l.elevation;
        gl.Uniform3f(pass.sunDir,sinf(az)*cosf(el),sinf(el),cosf(az)*cosf(el));
        gl.Uniform1i(pass.mode,l.preset);
        gl.Uniform1f(pass.power,.01f*l.power);
        gl.Uniform1f(pass.scatter,.01f*l.scatter);
    }
    void texture(GLuint& name,GLenum format,int w,int h,int d=0,int levels=1,bool nearest=false){
        GLenum target=d?TEX3D:GL_TEXTURE_2D;
        glGenTextures(1,&name);
        glBindTexture(target,name);
        glTexParameteri(target,GL_TEXTURE_WRAP_S,CLAMP_EDGE);
        glTexParameteri(target,GL_TEXTURE_WRAP_T,CLAMP_EDGE);
        if(d)glTexParameteri(target,WRAP_R,CLAMP_EDGE);
        glTexParameteri(target,GL_TEXTURE_MIN_FILTER,nearest?GL_NEAREST:levels>1?GL_LINEAR_MIPMAP_LINEAR:GL_LINEAR);
        glTexParameteri(target,GL_TEXTURE_MAG_FILTER,nearest?GL_NEAREST:GL_LINEAR);
        if(d)gl.TexStorage3D(target,levels,format,w,h,d);
        else gl.TexStorage2D(target,levels,format,w,h);
        glBindTexture(target,0);
        checkGL("texture allocation");
    }
    void framebuffer(GLuint& fbo,GLuint color,GLuint z=0) {
        gl.GenFramebuffers(1,&fbo);
        gl.BindFramebuffer(FB,fbo);
        gl.FramebufferTexture2D(FB,COLOR0,GL_TEXTURE_2D,color,0);
        if(z)gl.FramebufferTexture2D(FB,DEPTH_ATT,GL_TEXTURE_2D,z,0);
        if(gl.CheckFramebufferStatus(FB)!=FB_OK)throw std::runtime_error("Incomplete OpenGL framebuffer");
        gl.BindFramebuffer(FB,0);
    }
    void freeScreen() noexcept {
        for(GLuint* id:{&tankFbo,&overlayFbo,&stillFbo}){gl.DeleteFramebuffers(1,id);*id=0;}
        for(GLuint* id:{&photo,&depth,&still}){glDeleteTextures(1,id);*id=0;}
        width=height=0;
    }
    void resize(int w,int h,bool paused){
        if(w!=width||h!=height){
            freeScreen();
            texture(photo,RGBA16F,w,h);
            texture(depth,DEPTH24,w,h,0,1,true);
            framebuffer(tankFbo,photo,depth);
            framebuffer(overlayFbo,photo);
            width=w;height=h;
        }
        if(paused&&!still){
            texture(still,RGBA16F,w,h);
            framebuffer(stillFbo,still);
        }
    }
    void makeBuffer(GLuint& id,size_t bytes) {
        gl.GenBuffers(1,&id);
        gl.BindBuffer(ARRAY_BUF,id);
        gl.BufferData(ARRAY_BUF,static_cast<std::ptrdiff_t>(bytes),nullptr,DYNAMIC_COPY);
        gl.BindBuffer(ARRAY_BUF,0);
        checkGL("CUDA interop buffer allocation");
    }
    void packedVAO(GLuint& vao,GLuint buffer,bool foam,bool compact=false){
        gl.GenVertexArrays(1,&vao);gl.BindVertexArray(vao);
        gl.BindBuffer(ARRAY_BUF,buffer);
        auto attr=[&](GLuint location,int n,GLenum type,std::uintptr_t offset){
            gl.EnableVertexAttribArray(location);
            gl.VertexAttribPointer(location,n,type,GL_TRUE,compact?8:12,reinterpret_cast<const void*>(offset));
        };
        if(foam) {
            attr(2,4,GL_UNSIGNED_SHORT,0);attr(4,4,GL_BYTE,8);
        }else{
            attr(0,3,GL_UNSIGNED_SHORT,0);attr(1,1,GL_UNSIGNED_SHORT,6);
            if(!compact)attr(3,4,GL_BYTE,8);
        }
        gl.BindVertexArray(0);gl.BindBuffer(ARRAY_BUF,0);
    }
    void makeCausticsMesh() {
        // Indexed triangles share the expensive ray bending at their vertices.
        const unsigned w=X*mesh, h=Z*mesh;
        indexCount=GLsizei(w*h*6);
        std::vector<unsigned> data(indexCount);
        unsigned* q=data.data();
        for(unsigned z=0;z<h;z++)for(unsigned x=0;x<w;x++){
            unsigned j=z*(w+1)+x;
            *q++=j;*q++=j+1;*q++=j+w+1;
            *q++=j+w+1;*q++=j+1;*q++=j+w+2;
        }
        gl.GenVertexArrays(1,&meshVao);gl.BindVertexArray(meshVao);
        gl.GenBuffers(1,&indices);gl.BindBuffer(INDEX_BUF,indices);
        gl.BufferData(INDEX_BUF,static_cast<std::ptrdiff_t>(data.size()*sizeof(unsigned)),data.data(),STATIC_DRAW);
        gl.BindVertexArray(0);
    }
    void create(GLBuffers& b,int scale,int maxCount,int cap){
        R=scale;
        mesh=R==1?5:std::min(4*R,24);
        light=std::min(8*R,48);
        GLint maskBits=0;
        glGetIntegerv(PROFILE_MASK,&maskBits);compat=(maskBits&2)!=0;
        gl.ActiveTexture(TEX0);
        program(sun,"caustics",dam_shaders::causticVert,dam_shaders::causticFrag);
        program(tank,"tank",dam_shaders::quad,dam_shaders::frag);
        program(points,"drops",dam_shaders::pointvert,dam_shaders::pointfrag);
        program(spray,"spray",dam_shaders::foamvert,dam_shaders::foamfrag);
        // Turbo uses a coarser volume while keeping every water and spray marker.
        const bool halfGrid=maxCount==56*48*46*(2*R)*(2*R)*(2*R);
        const bool compact=halfGrid&&R>=5;
        if(halfGrid){
            for(GLuint programId:{points.id,spray.id}){
                gl.UseProgram(programId);
                gl.Uniform1f(gl.GetUniformLocation(programId,"detail"),float(2*R));
            }
        }
        gl.UseProgram(points.id);
        gl.Uniform1i(gl.GetUniformLocation(points.id,"compactPoints"),compact?1:0);
        program(finish,"resolve",dam_shaders::quad,dam_shaders::finish);
        program(occupancy,"occupancy",dam_shaders::occupancy);
        program(photons,"refracted photons",dam_shaders::photons,nullptr,true);
        program(irradiance,"light volume",dam_shaders::irradiance);
        gl.UseProgram(0);
        checkGL("program creation");

        makeBuffer(b.volume,size_t(X*R)*(Y*R)*(Z*R)*2);
        makeBuffer(b.sheet,size_t(X*R)*(Z*R)*16);
        makeBuffer(b.points,size_t(maxCount)*(compact?8:12));
        makeBuffer(b.spray,size_t(cap)*12);
        makeBuffer(b.draws,8*sizeof(unsigned));
        texture(volume,RG8,X*R,Y*R,Z*R);
        texture(sheet,RGBA32F,X*R,Z*R);
        texture(mask,R8UI,bricks(X*R),bricks(Y*R),bricks(Z*R),1,true);
        texture(energy,R32UI,200,104,92,1,true);
        texture(shafts,R16F,200,104,92);
        texture(sunlight,R16F,X*light,Z*light,0,6);
        framebuffer(sunFbo,sunlight);
        gl.GenVertexArrays(1,&screenVao);
        packedVAO(pointsVao,b.points,false,compact);
        packedVAO(sprayVao,b.spray,true);
        makeCausticsMesh();
        checkGL("mesh initialization");
    }

    void releasePaths()noexcept{
        rtx.clearTargets();
        haveHistory=false;
        if(pathSum){glDeleteTextures(1,&pathSum);pathSum=0;}
        if(neural){glDeleteTextures(1,&neural);neural=0;}
        if(reservoirs[0]||radiance[0]){
            glDeleteTextures(2,reservoirs);glDeleteTextures(2,radiance);
            for(int i=0;i<2;i++)reservoirs[i]=radiance[i]=0;
        }
        tw=th=0;
    }
    void traceSetup(const View& v){
        if(!path.id){
            std::string shader=std::string(dam_shaders::replayHeader)+dam_shaders::frag+
                dam_shaders::transport+dam_shaders::guides+dam_shaders::resample;
            program(path,"ReSTIR PT",shader.c_str(),nullptr,true);
            std::string filter=std::string(dam_shaders::guides)+dam_shaders::pathResolve;
            program(resolve,"ReSTIR PT resolve",dam_shaders::quad,filter.c_str());
        }
        const auto& l=v.lighting;
        int w=(v.width*l.traceScale+99)/100,h=(v.height*l.traceScale+99)/100;
        if(l.hardware)rtx.configure(R,light,v,w,h);
        const bool wantNeural=l.hardware&&l.dlss>0;
        // NGX can return the same internal dimensions after an output resize.
        if(tw!=w||th!=h||wantNeural!=(neural!=0)||
           (neural&&(v.width!=previousView.width||v.height!=previousView.height))){
            releasePaths();
            gl.ActiveTexture(TEX0+7);
            for(int i=0;i<2;i++){
                texture(reservoirs[i],RGBA32UI,w,h,0,1,true);
                texture(radiance[i],RGBA32F,w,h,0,1,true);
            }
            if(wantNeural){
                gl.ActiveTexture(TEX0+10);
                texture(neural,RGBA16F,v.width,v.height,0,1,true);
            }
            tw=w;th=h;
        }
        if(v.lighting.spp>1 && !pathSum){
            gl.ActiveTexture(TEX0+9);
            texture(pathSum,RGBA32F,w,h);
        }else if(v.lighting.spp==1&&pathSum){
            rtx.clearTargets();
            glDeleteTextures(1,&pathSum);pathSum=0;
        }
    }
    void pathInputs(int which){
        gl.ActiveTexture(TEX0+7);glBindTexture(GL_TEXTURE_2D,reservoirs[which]);
        gl.ActiveTexture(TEX0+8);glBindTexture(GL_TEXTURE_2D,radiance[which]);
    }
    void traceFrame(const View& v,bool fresh,bool relit){
        traceSetup(v);
        auto& l=v.lighting;auto& a=previousView.lighting;
        float directionChange=std::abs(std::remainder((l.azimuth+l.fraction)-(a.azimuth+a.fraction),360.f));
        float facing=0;
        for(int i=0;i<3;++i)facing+=v.forward[i]*previousView.forward[i];
        bool reuse=haveHistory&&!v.traceReset&&a.hardware==l.hardware&&facing>.94f&&l.preset==a.preset&&
            (!l.hardware||(l.dlss==a.dlss&&l.rr==a.rr))&&
            v.width==previousView.width&&v.height==previousView.height&&
            v.focus>previousView.focus*.8f&&v.focus<previousView.focus*1.25f&&
            a.spp==l.spp&&a.bounces==l.bounces&&a.power==l.power&&a.scatter==l.scatter&&v.foam==previousView.foam&&
            a.elevation==l.elevation&&directionChange<(l.orbit?4.f:.001f);
        if(l.hardware){
            rtx.draw(v,previousView,reuse,sequence,R,light,tw,th,fresh,relit,
                volume,sheet,shafts,sunlight,reservoirs[1],radiance[1],pathSum,neural);
        }else{
        use(path,v);
        auto loc=[&](const char* name){return gl.GetUniformLocation(path.id,name);};
        gl.Uniform1i(loc("pathsPerPixel"),l.spp);
        gl.Uniform1i(loc("maxDepth"),l.bounces);
        gl.Uniform3fv(loc("prevEye"),1,previousView.eye);
        gl.Uniform3fv(loc("prevRight"),1,previousView.right);
        gl.Uniform3fv(loc("prevUp"),1,previousView.up);
        gl.Uniform3fv(loc("prevForward"),1,previousView.forward);
        int cell=(12+7*std::max(previousView.sample,0))%StillSamples;
        gl.Uniform3f(loc("prevProjection"),previousView.center[0]+(cell%5-2)*.2f,
                     previousView.center[1]+(cell/5-2)*.2f,previousView.focus);
        const GLint seedLoc=loc("sequence"),sampleLoc=loc("sampleNumber");
        const GLint reuseLoc=loc("historyOK"),phaseLoc=loc("phase");
        gl.BindImageTexture(2,pathSum,0,GL_FALSE,0,READ_WRITE_IMAGE,RGBA32F);
        for(int sample=0;sample<l.spp;++sample){
            gl.Uniform1i(seedLoc,int((++sequence)&0x7fffffffu));
            gl.Uniform1i(sampleLoc,sample);
            // One temporal stream per pixel, independent spatial estimates
            // for the remaining subpixel samples. All see the same scene.
            gl.Uniform1i(reuseLoc,reuse&&sample+1==l.spp?1:0);
            for(int step=0;step<2;++step){
                gl.Uniform1i(phaseLoc,step);
                pathInputs(1-step);
                gl.BindImageTexture(0,reservoirs[step],0,GL_FALSE,0,WRITE_ONLY_IMAGE,RGBA32UI);
                gl.BindImageTexture(1,radiance[step],0,GL_FALSE,0,WRITE_ONLY_IMAGE,RGBA32F);
                gl.DispatchCompute((tw+7)/8,(th+7)/8,1);
                gl.MemoryBarrier(TEXTURE_FETCH_BARRIER|SHADER_IMAGE_BARRIER);
            }
        }
        gl.BindImageTexture(0,0,0,GL_FALSE,0,WRITE_ONLY_IMAGE,RGBA32UI);
        gl.BindImageTexture(1,0,0,GL_FALSE,0,WRITE_ONLY_IMAGE,RGBA32F);
        gl.BindImageTexture(2,0,0,GL_FALSE,0,READ_WRITE_IMAGE,RGBA32F);
        }
        gl.ActiveTexture(TEX0+9);glBindTexture(GL_TEXTURE_2D,pathSum);
        gl.ActiveTexture(TEX0+10);glBindTexture(GL_TEXTURE_2D,neural);
        pathInputs(1);
        use(resolve,v);
        gl.Uniform1i(gl.GetUniformLocation(resolve.id,"useNeural"),neural?1:0);
        gl.Uniform2f(gl.GetUniformLocation(resolve.id,"reservoirOffset"),
                     neural?rtx.shiftX:0.f,neural?rtx.shiftY:0.f);
        gl.Uniform1i(gl.GetUniformLocation(resolve.id,"pathsPerPixel"),l.spp);
        gl.Uniform1i(gl.GetUniformLocation(resolve.id,"pausedTrace"),v.sample>=0?1:0);
        glDrawArrays(GL_TRIANGLES,0,3);
        checkGL("ReSTIR PT passes");
        haveHistory=true;previousView=v;previousView.fluid=nullptr;
    }
    PathStats readStats(){
        PathStats stats;
        if(!haveHistory)return stats;
        if(rtx.ctx){
            auto io=dxrIO(rtx.ctx);
            stats.triangles=io.triangles;stats.builds=io.builds;
            stats.hardwareMiB=io.bytes/1048576.;
            stats.dlssFrames=io.dlssFrames;stats.dlssResets=io.dlssResets;
            stats.rayReconstruction=io.rayReconstruction;
        }
        stats.width=tw;stats.height=th;
        std::vector<unsigned> info(size_t(tw)*th*4);
        std::vector<float> values(info.size());
        gl.MemoryBarrier(TEXTURE_UPDATE_BARRIER);
        gl.ActiveTexture(TEX0+7);
        glBindTexture(GL_TEXTURE_2D,reservoirs[1]);glGetTexImage(GL_TEXTURE_2D,0,RGBA_INTEGER,GL_UNSIGNED_INT,info.data());
        glBindTexture(GL_TEXTURE_2D,radiance[1]);glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_FLOAT,values.data());
        stats.minSamples=stats.maxSamples=1;
        if(pathSum){
            std::vector<float> totals(info.size());
            glBindTexture(GL_TEXTURE_2D,pathSum);glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_FLOAT,totals.data());
            stats.minSamples=previousView.lighting.spp;stats.maxSamples=0;
            for(size_t i=0;i<info.size();i+=4){
                if(totals[i+3]!=float(previousView.lighting.spp)){++stats.bad;continue;}
                int n=int(totals[i+3]);
                stats.minSamples=std::min(stats.minSamples,n);stats.maxSamples=std::max(stats.maxSamples,n);
                for(int c=0;c<3;++c)if(!std::isfinite(totals[i+c])||totals[i+c]<0)++stats.bad;
            }
        }
        if(neural){
            std::vector<float> pixels(size_t(width)*height*4);
            glBindTexture(GL_TEXTURE_2D,neural);
            glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_FLOAT,pixels.data());
            // Linear HDR before tone mapping. Alpha is unspecified by NGX.
            size_t valid=0;
            for(size_t i=0;i<pixels.size();i+=4)for(int c=0;c<3;++c){
                double value=pixels[i+c];
                if(!std::isfinite(value)){++stats.neuralBad;continue;}
                if(!valid||value>stats.neuralMax)stats.neuralMax=value;
                stats.neuralMean+=value;++valid;
            }
            if(valid)stats.neuralMean/=double(valid);
        }
        gl.ActiveTexture(TEX0);
        checkGL("reservoir readback");
        for(size_t i=0;i<info.size();i+=4){
            unsigned tag=info[i+2];
            float W;std::memcpy(&W,&info[i+1],sizeof(W));
            bool invalid=!std::isfinite(W)||W<=0.f||!(tag&255u);
            for(int c=0;c<4;++c)invalid|=!std::isfinite(values[i+c])||values[i+c]<0;
            if(invalid)++stats.bad;
            if(!(tag&0xf00u))continue;
            ++stats.water;
            if(rtx.ctx && (tag&16384u))++stats.waterHits;
            if(tag&4096u)++stats.temporal;
            if(tag&8192u)++stats.spatial;
            if((tag>>16)==1)++stats.selectedOld;
            if((tag>>16)==2)++stats.selectedNeighbor;
        }
        return stats;
    }
    void frame(const GLBuffers& b,View v,bool fresh) {
        traceProblem.clear();
        if(v.width<=0||v.height<=0)return;
        // Keep submitting paused frames, but let NGX handle both subpixel
        // jitter and temporal reconstruction. GL overlays stay unjittered.
        if(!v.dots&&v.lighting.pathTrace&&v.lighting.hardware&&v.lighting.dlss>0)v.sample=-1;
        const bool paused=v.sample>=0;
        gl.ActiveTexture(TEX0);
        resize(v.width,v.height,paused);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        // CUDA unmapped these buffers before handing execution to GL. Upload
        // directly from buffer objects without transferring the field to CPU.
        glBindTexture(TEX3D,volume);
        if(fresh){
            glPixelStorei(GL_UNPACK_ALIGNMENT,1);
            gl.BindBuffer(UNPACK_BUF,b.volume);
            gl.TexSubImage3D(TEX3D,0,0,0,0,X*R,Y*R,Z*R,RG,GL_UNSIGNED_BYTE,nullptr);
        }
        gl.ActiveTexture(TEX0+1);
        glBindTexture(GL_TEXTURE_2D,sheet);
        if(fresh){
            gl.BindBuffer(UNPACK_BUF,b.sheet);
            glTexSubImage2D(GL_TEXTURE_2D,0,0,0,X*R,Z*R,GL_RGBA,GL_FLOAT,nullptr);
            gl.BindBuffer(UNPACK_BUF,0);
            glPixelStorei(GL_UNPACK_ALIGNMENT,4);
        }
        gl.ActiveTexture(TEX0+4);
        glBindTexture(GL_TEXTURE_2D,sunlight);
        auto& lamp=v.lighting;
        const float angle=lamp.azimuth+lamp.fraction;
        const bool relight=fresh||lamp.preset!=lastMode||angle!=lastAngle||lamp.elevation!=lastElevation;
        if(relight){
            if(fresh&&R>=3){
                gl.UseProgram(occupancy.id);
                gl.BindImageTexture(0,mask,0,GL_TRUE,0,WRITE_ONLY_IMAGE,R8UI);
                gl.DispatchCompute(bricks(X*R),bricks(Y*R),bricks(Z*R));
                gl.MemoryBarrier(TEXTURE_FETCH_BARRIER|SHADER_IMAGE_BARRIER);
                gl.BindImageTexture(0,0,0,GL_TRUE,0,WRITE_ONLY_IMAGE,R8UI);
            }
            // Clear and splat ray energy, then resolve to a filterable light
            // field. Camera motion, exposure and haze reuse the existing field.
            if(lamp.preset!=0){
                const GLuint zero=0;
                gl.MemoryBarrier(TEXTURE_UPDATE_BARRIER);
                gl.ClearTexImage(energy,0,RED_INTEGER,GL_UNSIGNED_INT,&zero);
                gl.BindImageTexture(0,energy,0,GL_TRUE,0,READ_WRITE_IMAGE,R32UI);
                use(photons,v);
                gl.DispatchCompute(75,35,1);
                gl.MemoryBarrier(SHADER_IMAGE_BARRIER);
                gl.BindImageTexture(0,energy,0,GL_TRUE,0,READ_ONLY_IMAGE,R32UI);
                gl.BindImageTexture(1,shafts,0,GL_TRUE,0,WRITE_ONLY_IMAGE,R16F);
                gl.UseProgram(irradiance.id);
                gl.DispatchCompute(25,26,23);
                gl.MemoryBarrier(TEXTURE_FETCH_BARRIER|SHADER_IMAGE_BARRIER);
                gl.BindImageTexture(0,0,0,GL_TRUE,0,READ_ONLY_IMAGE,R32UI);
                gl.BindImageTexture(1,0,0,GL_TRUE,0,WRITE_ONLY_IMAGE,R16F);
            }
            lastMode=lamp.preset;lastAngle=angle;lastElevation=lamp.elevation;
            // Project the caustics once per changed surface, also reused for
            // camera motion and anti-aliasing samples while the fluid is still.
            gl.BindFramebuffer(FB,sunFbo);
            glViewport(0,0,X*light,Z*light);
            glClearColor(0,0,0,0);
            glClear(GL_COLOR_BUFFER_BIT);
            gl.BindVertexArray(meshVao);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE,GL_ONE);
            use(sun,v);
            glDrawElements(GL_TRIANGLES,indexCount,GL_UNSIGNED_INT,nullptr);
            gl.BindFramebuffer(FB,0);
            gl.GenerateMipmap(GL_TEXTURE_2D);
            glDisable(GL_BLEND);
        }
        gl.ActiveTexture(TEX0+6);
        glBindTexture(TEX3D,shafts);
        gl.ActiveTexture(TEX0+5);
        glBindTexture(TEX3D,mask);
        gl.ActiveTexture(TEX0+2);
        glBindTexture(GL_TEXTURE_2D,0);
        gl.ActiveTexture(TEX0+3);
        glBindTexture(GL_TEXTURE_2D,0);
        glViewport(0,0,width,height);
        gl.BindFramebuffer(FB,tankFbo);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glClearDepth(1.);
        glClear(GL_DEPTH_BUFFER_BIT);
        gl.BindVertexArray(screenVao);
        bool trace=v.lighting.pathTrace&&!v.dots;
        if(!trace||!v.lighting.hardware)rtx.close();
        if(trace){
            try{traceFrame(v,fresh,relight);}
            catch(const std::exception& err){
                rtx.close();
                traceProblem=err.what();trace=false;
                for(auto p:{path.id,resolve.id})if(p)gl.DeleteProgram(p);
                path={};resolve={};
                glClear(GL_DEPTH_BUFFER_BIT);
            }
        }
        if(!trace){
            if(tw||reservoirs[0])releasePaths();
            use(tank,v);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        gl.ActiveTexture(TEX0+3);

        // Surface sprites read existing depth for soft intersections. Switch
        // to a color-only FBO so the sampled depth is detached from the target.
        if(!v.dots){
            gl.BindFramebuffer(FB,overlayFbo);
            glDisable(GL_DEPTH_TEST);
            glBindTexture(GL_TEXTURE_2D,depth);
            glEnable(GL_BLEND);
            gl.BlendFuncSeparate(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA,GL_ZERO,GL_ONE);
        }else{
            glBindTexture(GL_TEXTURE_2D,sheet);
        }
        glEnable(PROGRAM_POINT_SIZE);
        if(compat)glEnable(POINT_SPRITE);
        gl.BindBuffer(INDIRECT_BUF,b.draws);
        gl.BindVertexArray(pointsVao);
        use(points,v);
        gl.DrawArraysIndirect(GL_POINTS,nullptr);
        if(!v.dots&&v.foam>0.f){
            gl.BindVertexArray(sprayVao);
            use(spray,v);
            gl.DrawArraysIndirect(GL_POINTS,reinterpret_cast<const void*>(16));
        }
        gl.BindBuffer(INDIRECT_BUF,0);
        glDisable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDisable(PROGRAM_POINT_SIZE);
        if(compat)glDisable(POINT_SPRITE);

        // Blend a running average of jittered renders in FP16. Keep the UI
        // out of this texture so text remains sharp during refinement.
        gl.BindVertexArray(screenVao);
        gl.ActiveTexture(TEX0+2);
        glBindTexture(GL_TEXTURE_2D,photo);
        gl.BindFramebuffer(FB,paused?stillFbo:0);
        if(v.sample>0){
            glEnable(GL_BLEND);
            gl.BlendColor(0,0,0,1.f/(v.sample+1));
            glBlendFunc(CONST_ALPHA,ONE_MINUS_CONST_ALPHA);
        }
        use(finish,v);
        gl.Uniform1i(gl.GetUniformLocation(finish.id,"reconstructed"),trace&&neural?1:0);
        glDrawArrays(GL_TRIANGLES,0,3);
        if(paused){
            glDisable(GL_BLEND);
            gl.BindFramebuffer(DRAW_FB,0);
            gl.BlitFramebuffer(0,0,width,height,0,0,width,height,GL_COLOR_BUFFER_BIT,GL_NEAREST);
            gl.BindFramebuffer(FB,0);
        }
        gl.BindVertexArray(0);
        gl.UseProgram(0);
        gl.ActiveTexture(TEX0);
        glBindTexture(TEX3D,0);
        glBindTexture(GL_TEXTURE_2D,0);
        glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        checkGL("drawing scene");
    }
    void destroy(const GLBuffers& b) noexcept {
        rtx.close();
        releasePaths();
        gl.UseProgram(0);
        gl.BindVertexArray(0);
        gl.BindFramebuffer(FB,0);
        gl.BindBuffer(UNPACK_BUF,0);
        gl.ActiveTexture(TEX0);
        for(GLuint p:{sun.id,tank.id,points.id,spray.id,finish.id,occupancy.id,photons.id,irradiance.id,path.id,resolve.id})
            if(p)gl.DeleteProgram(p);
        freeScreen();
        gl.DeleteFramebuffers(1,&sunFbo);
        const GLuint textures[]={volume,sheet,mask,sunlight,energy,shafts};
        glDeleteTextures(6,textures);
        const GLuint arrays[]={screenVao,meshVao,pointsVao,sprayVao};
        gl.DeleteVertexArrays(4,arrays);
        const GLuint buffers[]={indices,b.sheet,b.volume,b.spray,b.draws,b.points};
        gl.DeleteBuffers(6,buffers);
    }
};
} // namespace

void renderCreate(Renderer& r,int R,int maxCount,int cap) {
    if(r.impl)throw std::runtime_error("Renderer already initialized");
    if(!wglGetCurrentContext())throw std::runtime_error("No current OpenGL context");
    if(R<1||maxCount<1||cap<1)throw std::runtime_error("Invalid rendering capacity");
    Scene* scene=new Scene;
    r.impl=scene;
    try {
        scene->create(r.buffers,R,maxCount,cap);
    } catch(...) {
        renderDestroy(r);
        throw;
    }
}
void renderFrame(Renderer& r,const View& v,bool fresh) {
    if(!r.impl)throw std::runtime_error("Renderer not initialized");
    auto& scene=*static_cast<Scene*>(r.impl);
    scene.frame(r.buffers,v,fresh);
    r.traceProblem=scene.traceProblem;
    const double neuralBytes=scene.neural?8.*scene.width*scene.height:0.;
    r.traceGiB=((scene.pathSum?80.:64.)*scene.tw*scene.th+neuralBytes+scene.rtx.bytes())/1073741824.;
}
PathStats renderTraceStats(Renderer& r){return static_cast<Scene*>(r.impl)->readStats();}
void renderDestroy(Renderer& r) noexcept {
    if(auto* scene=static_cast<Scene*>(r.impl)){
        scene->destroy(r.buffers);
        delete scene;
        r=Renderer{};
    }
}
