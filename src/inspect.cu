#include "inspect.h"
#include <stdexcept>

namespace {
void checked(cudaError_t err){if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));}
// A finite-core vortex plus an overturning ring. The edge correction
// removes normal flow where the initial impulse meets a tank wall.
__global__ void spinKernel(const float4* pos,float4* vel,int n,float cx,float cz,int direction){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 p=pos[i],v=vel[i];
    float x=p.x-cx,z=p.z-cz,r2=x*x+z*z;
    float omega=direction*21.f/(1.f+r2/100.f)*__expf(-r2/1800.f);
    float q=r2/144.f;
    float pulse=__expf(-q);
    float a=p.y*(3.14159265f/52.f);
    float sn,cs;__sincosf(a,&sn,&cs);
    float radial=-2.8f*cs*pulse;
    float vertical=92.7f*sn*(1.f-q)*pulse;
    float wx=__saturatef(.25f*fminf(p.x,100.f-p.x));
    float wz=__saturatef(.25f*fminf(p.z,46.f-p.z));
    v.x=fminf(205.f,fmaxf(-205.f,.65f*v.x+wx*(radial*x-omega*z)));
    v.z=fminf(205.f,fmaxf(-205.f,.65f*v.z+wz*(radial*z+omega*x)));
    v.y=fminf(205.f,fmaxf(-205.f,.73f*v.y+vertical));
    vel[i]=v;
}
__global__ void validateKernel(const float4* p,const float4* v,unsigned count,Health* dst) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float maxv=0;
    for(;i<count;i+=gridDim.x*blockDim.x){
        float4 a=p[i],b=v[i];
        if(!isfinite(a.x)||!isfinite(a.y)||!isfinite(a.z)||!isfinite(a.w)||
            !isfinite(b.x)||!isfinite(b.y)||!isfinite(b.z)||!isfinite(b.w)){
            atomicAdd(&dst->invalid,1u);
            continue;
        }
        if(a.x<0||a.x>=100||a.y<0||a.y>=52||a.z<0||a.z>=46)atomicAdd(&dst->outside,1u);
        maxv=fmaxf(maxv,b.x*b.x+b.y*b.y+b.z*b.z);
    }
    for(int n=16;n;n>>=1)maxv=fmaxf(maxv,__shfl_down_sync(0xffffffffu,maxv,n));
    if((threadIdx.x&31)==0)atomicMax((int*)&dst->maxSpeed,__float_as_int(sqrtf(maxv)));
}
__global__ void pickKernel(const unsigned char* d,int R,float3 eye,float3 dir,float t0,float t1,float2* hit){
    hit->x=-1;hit->y=-1;
    for(float t=t0;t<t1;t+=0.42f/R){
        float x=eye.x+t*dir.x,y=eye.y+t*dir.y,z=eye.z+t*dir.z;
        if(x<0||x>=100||y<0||y>=52||z<0||z>=46)continue;
        int k=int(x*R)+100*R*(int(y*R)+52*R*int(z*R));
        if(d[2*k]>62){ *hit=make_float2(x,z);return; }
    }
}
}
void spinWater(const Fluid& f,float centerX,float centerZ,int direction){
    spinKernel<<<(f.count+255)/256,256>>>(f.pos,f.vel,f.count,centerX,centerZ,direction);
    checked(cudaGetLastError());
}
Health validateWater(const Fluid& f){
    Health v,*gpu=nullptr;
    checked(cudaMalloc(&gpu,sizeof(v)));
    try{
        checked(cudaMemset(gpu,0,sizeof(v)));
        validateKernel<<<4096,256>>>(f.pos,f.vel,f.count,gpu);
        checked(cudaGetLastError());
        checked(cudaMemcpy(&v,gpu,sizeof(v),cudaMemcpyDeviceToHost));
    }catch(...){cudaFree(gpu);throw;}
    cudaFree(gpu);return v;
}
bool pickSurface(const unsigned char* volume,int R,float3 eye,float3 ray,float entry,float exit,float& x,float& z){
    float2 v,*gpu=nullptr;
    checked(cudaMalloc(&gpu,sizeof(v)));
    try {
        pickKernel<<<1,1>>>(volume,R,eye,ray,entry,exit,gpu);
        checked(cudaGetLastError());
        checked(cudaMemcpy(&v,gpu,sizeof(v),cudaMemcpyDeviceToHost));
    }catch(...){cudaFree(gpu);throw;}
    cudaFree(gpu); x=v.x;z=v.y;return x>=0;
}
