// Dam Break: staggered-grid FLIP/PIC solver. Coordinates are in tank units.
// Particle and grid operations are ordered on stream 0. No marker data is
// staged through the CPU. A periodic spatial reorder preserves cache locality.
#include "fluid.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using u32 = unsigned;
constexpr int NT = 256;
inline int blocks(int n) { return (n + NT-1) / NT; }
inline void check(cudaError_t e, const char* label) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA fluid: ") + label + " (" + cudaGetErrorString(e) + ")");
}

struct Accum {
    float4 weight;   // x/y/z staggered weights; w = centered mass
    float4 momentum;
};
struct Grid {
    int R, n, cap, fx, fy, fz, nx, ny, nz;
    int row, plane, cells, halfRow, halfPlane, colorSize;
    int tileX, tileY, tiles;
    float scale, unit, low, gridScale, mass;
};
void pressureShape(Grid& g, int resolution) {
    g.gridScale=float(resolution);
    g.mass=resolution==g.R?1.f:.125f;  // a Turbo cell holds eight times as many markers
    g.nx=50*resolution;g.ny=26*resolution;g.nz=23*resolution;
    g.row=g.nx+2;g.plane=g.row*(g.ny+2);g.cells=g.plane*(g.nz+2);
    g.halfRow=g.nx/2+2;g.halfPlane=g.halfRow*(g.ny+2);g.colorSize=g.halfPlane*(g.nz+2);
}
struct State {
    Grid g{};
    bool turbo=false;
    float fall=0.f;  // speed gained from gravity in the last step
    bool follow=false; // the last step moved markers through the projected flow
    float4 *p=nullptr, *v=nullptr, *nextP=nullptr, *nextV=nullptr;
    float4 *foamP=nullptr, *foamV=nullptr;
    int2 *ranges=nullptr;
    // Only the switchable and smaller tiers own a separate bin allocation.
    u32 *bins=nullptr, *tileOffset=nullptr, *births=nullptr;
    // Accum is dead after normalize. Reuse its storage for three float2
    // (PIC velocity, FLIP delta) arrays during the grid-to-particle transfer.
    Accum *sum=nullptr;
    float4 *base=nullptr;
    float2 *coeff=nullptr;
    float *pressure=nullptr;
    ~State() noexcept {
        cudaFree(p); cudaFree(v); cudaFree(nextP); cudaFree(nextV);
        cudaFree(foamP); cudaFree(foamV); cudaFree(bins);
        cudaFree(ranges); cudaFree(tileOffset); cudaFree(births); cudaFree(sum);
        cudaFree(base); cudaFree(coeff); cudaFree(pressure);
    }
};
template<class T> void alloc(T*& ptr, size_t n, const char* label) {
    check(cudaMalloc(reinterpret_cast<void**>(&ptr),sizeof(T)*n),label);
}
void publish(Fluid& f, const State& s) {
    f.pos=s.p; f.vel=s.v; f.foamPos=s.foamP; f.foamVel=s.foamV;
    f.count=s.g.n; f.cap=s.g.cap;
}
// Per-step constants, rescaled so that they act at the same rate per second.
struct Motion : Forces {
    float floorDrag,wallDrag,blend,push,pull,maxExcess;
    unsigned step;
};
#define DEV __device__ __forceinline__
DEV float rand01(u32 x) {
    u32 v=x*747796405u+2891336453u;
    v=((v>>((v>>28u)+4u))^v)*277803737u;
    return float((v>>22)^v)*2.3283064365386963e-10f;
}
DEV float clip(float a, float lo, float hi) { return fminf(hi,fmaxf(lo,a)); }
DEV float4 bounded(float4 p, float a) {
    return make_float4(clip(p.x,a,100.f-a),clip(p.y,a,52.f-a),clip(p.z,a,46.f-a),p.w);
}
DEV int cell(const Grid& g, float4 p) {
    float r=g.gridScale*.5f;
    return 1+int(p.x*r)+(1+int(p.y*r))*g.row+(1+int(p.z*r))*g.plane;
}

// Seed each warp with a nearby 3-D group of markers instead of a long line.
// Use smaller groups when dimensions are not divisible by four.
__global__ void initialize(Grid g, float4* p0, float4* v0, int width, bool collision) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n) return;
    int side=((width | g.fz)&3)==0 ? 4 : ((width | g.fz)&1)==0 ? 2 : 1;
    int tile=i/(side*side*side);
    int x=tile%(width/side)*side+i%side;
    int z=tile/(width/side)%(g.fz/side)*side+(i/side)%side;
    int y=tile/((width/side)*(g.fz/side))*side+(i/(side*side))%side;
    if(((width|g.fz)&7)==0){
        int t=i/256;
        int a=(t%(width/8))*8, b=(t/(width/8)%(g.fz/8))*8;
        x=a+(i&3)+((i>>6)&1)*4;
        z=b+((i>>2)&3)+((i>>7)&1)*4;
        y=(t/((width/8)*(g.fz/8)))*4+((i>>4)&3);
    }else if(g.R==10 && (width&3)==0){
        // Depth 460 is divisible by four but not by eight. Pack one block
        // into 8x8x4 or 4x16x4 so narrow fills have no partial rows or gaps.
        int span=(width&7)==0?8:4;
        int t=i/256;
        x=(t%(width/span))*span+i%span;
        z=(t/(width/span)%(g.fz/4))*4+(i/span)%4;
        y=(t/((width/span)*(g.fz/4)))*(64/span)+(i%256)/(span*4);
    }
    int raw=x;
    bool right=x>=width/2;
    if(collision && right) x+=g.fx-width;
    // The lattice ID drives randomization, independent of tile order.
    u32 id=raw+width*(z+g.fz*y);
    float4 p=make_float4((x+.5f+(rand01(3u*id)-.5f)*.13f)*g.unit,
                         (y+.5f+(rand01(3u*id+1)-.5f)*.13f)*g.unit,
                         (z+.5f+(rand01(3u*id+2)-.5f)*.13f)*g.unit,0.f);
    float phase=p.x*.27f+p.y*.12f+p.z*.31f;
    float vx=1.5f*sinf(p.z*.38f+p.y*.14f)+1.36f*cosf(phase)+.66f*sinf(p.y*.42f+p.z*.86f);
    if(collision) vx+=right?-28.f:28.f;
    p0[i]=bounded(p,g.low);
    v0[i]=make_float4(vx,0.f,(rand01(id+72)-.5f)*.7f-1.185f*cosf(phase),rand01(id*31u+5u));
}

DEV int tileId(const Grid& g, float4 p) {
    const float s=g.scale*.125f;
    return int(p.x*s)+g.tileX*(int(p.y*s)+g.tileY*int(p.z*s));
}
__global__ void histogram(Grid g,const float4* p,u32* counters) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<g.n) atomicAdd(counters+tileId(g,p[i]),1u);
}
__global__ void reserveTiles(int n,u32* counts,int2* ranges) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||!counts[i])return;
    int count=counts[i];
    int start=atomicAdd(counts+n,count);
    counts[i]=start;
    // Keep every transfer block inside a single spatial tile. The number
    // of blocks is bounded above by ceil(markers/NT) + number of tiles.
    int batches=(count+NT-1)/NT;
    int base=atomicAdd(counts+n+1,batches);
    for(int k=0;k<batches;k++)
        ranges[base+k]=make_int2(start+k*NT,start+min(count,(k+1)*NT));
}

// Spatiotemporal FLIP (Braun et al. 2026, doi 10.1145/3811289). A marker is
// sampled at its own time around the end of the step, so that fast sheets
// cover the space they sweep instead of landing in stripes. The offset is a
// fraction of dt and shares v.w with the shading seed: 1024 seeds, each with
// the offset + 0.5 as its fraction.
DEV float timeOffset(float w){float a=w*1024.f;return a-floorf(a)-.5f;}
DEV float withOffset(float w,float offset){return (floorf(w*1024.f)+clip(offset+.5f,.001f,.999f))*(1.f/1024.f);}
// One-sided poly6 in time with unit mean. Calm markers have no offset and
// weigh exactly one.
DEV float timeWeight(float offset,float amount){
    float t=offset-.5f,k=1.f-t*t;
    return 1.f+amount*(2.1875f*k*k*k-1.f);
}
DEV float offsetAmount(const Grid& g,const Forces& f,float4 v){
    float s=__saturatef(sqrtf(v.x*v.x+v.y*v.y+v.z*v.z)*f.dt*g.gridScale*.5f);
    return s*s*(3.f-2.f*s);
}
// Time to move this marker for. Draws its next offset.
DEV float markerStep(const Grid& g,const Motion& f,float4& v,u32 id){
    if(!f.offsets)return f.dt;
    // The marker sits at the end of the last step minus its old offset.
    float next=offsetAmount(g,f,v)*(rand01(id*2654435761u+f.step*40503u)-.5f);
    float dt=f.dt*clip(1.f+(f.step>1u?timeOffset(v.w):0.f)-next,0.f,2.f);
    v.w=withOffset(v.w,next);
    return dt;
}
DEV void moveMarker(const Grid& g,const Motion& f,float4& p,float4& v,u32 id) {
    if(f.wave) {
        float x=p.x*.01f, y=p.y/52.f, z=p.z/46.f;
        float amp=.5f+.35f*(f.wave>0?1.f-x:x)+.2f*y+.06f*sinf(9.f*z+4.f*x);
        v.x=v.x*.6f+f.wave*132.f*amp;
        v.y+=fmaxf(0.f,1.f-4.f*fabsf(x-(f.wave>0?.14f:.86f)))*36.f*(.8f+.25f*sinf(z*5.f));
    }
    if(f.splash) {
        float x=p.x-f.x,z=p.z-f.z;
        float s=(x*x+z*z)*(1.f/135.f), a=expf(-s);
        v.x+=6.f*x*a; v.z+=6.f*z*a;
        v.y+=(154.f-115.f*s)*fminf(1.f,p.y*.18f)*a;
    }
    if(p.y<1.2f*g.unit) {v.x*=f.floorDrag;v.z*=f.floorDrag;}
    if(fminf(p.z,46.f-p.z)<g.unit) {v.x*=f.wallDrag;v.y*=f.wallDrag;}
    // In follow mode updateWater has already moved the marker.
    float dt=f.follow?0.f:markerStep(g,f,v,id);
    // Move with the projected velocity. Gravity joins afterwards, so that the
    // pressure solve cancels it before it can push resting water downwards.
    p=bounded(make_float4(p.x+dt*v.x,p.y+dt*v.y,p.z+dt*v.z,p.w),g.low);
    v.y-=f.gravity*f.dt;
}

DEV void insertBin(const Grid& g,u32* bins,float4 p,float3 jitter,int out){
    int x=max(0,min(g.fx-1,int(p.x*g.scale+jitter.x)));
    int y=max(0,min(g.fy-1,int(p.y*g.scale+jitter.y)));
    int z=max(0,min(g.fz-1,int(p.z*g.scale+jitter.z)));
    atomicMax(bins+x+g.fx*(y+g.fy*z),u32(out+1));
}
__global__ void indexSorted(Grid g,const float4* p,u32* bins,float3 jitter){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<g.n)insertBin(g,bins,p[i],jitter,i);
}

template<bool sort>
__global__ void advance(Grid g,float4* p0,float4* v0,float4* dstP,float4* dstV,
                        u32* bins,u32* offsets,Motion f,float3 jitter) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n) return;
    float4 p=p0[i], v=v0[i];
    int out=sort?int(atomicAdd(offsets+tileId(g,p),1u)):i;
    moveMarker(g,f,p,v,i);
    dstP[out]=p; dstV[out]=v;
    if(!sort||bins)insertBin(g,bins,p,jitter,out);
}

// Staggered P2G. Float atomics on the GPU avoid fixed-point overflow at
// impact. The four channels have different interpolation stencils.
template<int axis> DEV void scatter(const Grid& g, float* sum, float x,float y,float z,float v,float mass,int shift=0) {
    int ix=int(x), iy=int(y), iz=int(z);
    int i=ix+iy*g.row+iz*g.plane-shift;
    float fx=x-ix,fy=y-iy,fz=z-iz;
    #pragma unroll
    for(int k=0;k<8;k++) {
        float w=mass*((k&1)?fx:1-fx)*((k&2)?fy:1-fy)*((k&4)?fz:1-fz);
        int j=i+(k&1)+((k&2)?g.row:0)+((k&4)?g.plane:0);
        float* a=sum+j;
        if(axis==0) { atomicAdd(a+0*g.cells,w); atomicAdd(a+4*g.cells,w*v); }
        if(axis==1) { atomicAdd(a+1*g.cells,w); atomicAdd(a+5*g.cells,w*v); }
        if(axis==2) { atomicAdd(a+2*g.cells,w); atomicAdd(a+6*g.cells,w*v); }
        if(axis==3) atomicAdd(a+3*g.cells,w);
    }
}

template<bool fused>
__global__ void transfer(Grid g,const float4* __restrict__ p0,const float4* __restrict__ v0,
                         float4* __restrict__ nextP,const u32* __restrict__ bins,
                         Accum* sum,float3 jitter,const int2* ranges,const u32* batchCount,float4* nextV,Motion force) {
    if(ranges&&blockIdx.x>=*batchCount)return;
    int start=blockIdx.x*NT;
    int2 r=ranges?ranges[blockIdx.x]:make_int2(start,min(g.n,start+NT));
    int i=r.x+threadIdx.x;
    // Reduce all seven staggered channels in shared memory. Markers far from
    // the block centroid route directly to global memory with identical weights.
    // Dense Turbo cells see more simultaneous adds to each face. Distribute
    // the lanes across four copies, then reduce those before flushing.
    constexpr int T=fused?5:7, V=T*T*T, replicas=fused?4:1;
    __shared__ float tile[V*7*replicas];
    for(int u=threadIdx.x;u<V*7*replicas;u+=NT)tile[u]=0;
    __syncthreads();
    float3 mid=make_float3(0,0,0);
    #pragma unroll
    for(int k=0;k<8;k++){
        float4 p=p0[r.x+((r.y-r.x)*(k*2+1)>>4)];
        mid.x+=p.x; mid.y+=p.y; mid.z+=p.z;
    }
    int ox=__float2int_rn(mid.x*(.0625f*g.gridScale)-(fused?1.f:2.f));
    int oy=__float2int_rn(mid.y*(.0625f*g.gridScale)-(fused?1.f:2.f));
    int oz=__float2int_rn(mid.z*(.0625f*g.gridScale)-(fused?1.f:2.f));
    if(i<r.y){
        float4 p=p0[i];
        float4 v=v0[i];
        if(fused){
            moveMarker(g,force,p,v,i);
            nextV[i]=v;
        }else{
            int x=__float2int_rd(p.x*g.scale+jitter.x-.5f);
            int y=__float2int_rd(p.y*g.scale+jitter.y-.5f);
            int z=__float2int_rd(p.z*g.scale+jitter.z-.5f);
            float cx=0.f,cy=0.f,cz=0.f;
            #pragma unroll
            for(int k=0;k<8;k++) {
                int u=x+(k&1), v=y+((k>>1)&1), w=z+(k>>2);
                if(unsigned(u)>=unsigned(g.fx)||unsigned(v)>=unsigned(g.fy)||unsigned(w)>=unsigned(g.fz)) continue;
                int j=int(bins[u+g.fx*(v+g.fy*w)])-1;
                if(j<0||j==i) continue;
                float4 b=p0[j];
                float dx=p.x-b.x,dy=p.y-b.y,dz=p.z-b.z,r=dx*dx+dy*dy+dz*dz;
                if(r<.81f*g.unit*g.unit && r>1e-9f) {
                    float m=.9f*g.unit*rsqrtf(r)-1.f;
                    cx+=dx*m;cy+=dy*m;cz+=dz*m;
                }
            }
            p=bounded(make_float4(p.x+.35f*cx,p.y+.35f*cy,p.z+.35f*cz,p.w),g.low);
        }
        nextP[i]=p;
        float mass=force.offsets?timeWeight(-timeOffset(v.w),offsetAmount(g,force,v)):1.f;
        float tx=p.x*(g.gridScale*.5f)+.5f, ty=p.y*(g.gridScale*.5f)+.5f, tz=p.z*(g.gridScale*.5f)+.5f;
        if(tx>=ox&&ty>=oy&&tz>=oz&&tx<ox+T-1.5f&&ty<oy+T-1.5f&&tz<oz+T-1.5f){
            Grid gg=g;gg.cells=V;gg.row=T;gg.plane=T*T;
            auto* local=tile+(threadIdx.x%replicas)*7*V;
            int shift=ox+oy*T+oz*T*T;
            scatter<0>(gg,local,tx+.5f,ty,tz,v.x,mass,shift);
            scatter<1>(gg,local,tx,ty+.5f,tz,v.y,mass,shift);
            scatter<2>(gg,local,tx,ty,tz+.5f,v.z,mass,shift);
            scatter<3>(gg,local,tx,ty,tz,0.f,mass,shift);
        }else{
            scatter<0>(g,(float*)sum,tx+.5f,ty,tz,v.x,mass);
            scatter<1>(g,(float*)sum,tx,ty+.5f,tz,v.y,mass);
            scatter<2>(g,(float*)sum,tx,ty,tz+.5f,v.z,mass);
            scatter<3>(g,(float*)sum,tx,ty,tz,0.f,mass);
        }
    }
    __syncthreads();
    for(int u=threadIdx.x;u<V;u+=NT){
        int j=ox+u%T+(oy+u/T%T)*g.row+(oz+u/(T*T))*g.plane;
        #pragma unroll
        for(int k=0;k<7;++k){
            float val=tile[u+k*V];
            #pragma unroll
            for(int w=1;w<replicas;w++)val+=tile[u+(k+w*7)*V];
            if(val!=0.f)atomicAdd((float*)sum+j+g.cells*k,val);
        }
    }
}

__global__ void normalizeGrid(Grid g, const Accum* sum, float4* base) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cells)return;
    const float* d=(const float*)sum+i;
    Accum a{make_float4(d[0],d[g.cells],d[2*g.cells],d[3*g.cells]),make_float4(d[4*g.cells],d[5*g.cells],d[6*g.cells],0.f)};
    int z=i/g.plane,y=(i-z*g.plane)/g.row,x=i-z*g.plane-y*g.row;
    int walls=(x==1||x==g.nx)+(y==1||y==g.ny)+(z==1||z==g.nz);
    bool valid=x>0&&x<=g.nx&&y>0&&y<=g.ny&&z>0&&z<=g.nz;
    float4 w=a.weight;
    base[i]=make_float4(a.momentum.x/fmaxf(w.x,1e-6f),
                        a.momentum.y/fmaxf(w.y,1e-6f),
                        a.momentum.z/fmaxf(w.z,1e-6f),
                        valid?w.w*g.mass*(1.f+walls/7.f):0.f);
}

DEV float face(float a,float b) {
    return a*b<0.f?fminf(3.f,1.f-fminf(a,b)/fmaxf(.0001f,fmaxf(a,b))):1.f;
}
DEV float phi(float4 a) {return a.w-3.15f;}

// Pressure is stored as two dense, interleaved-in-space color planes.
// This makes every warp's same-color accesses contiguous during SOR.
__global__ void divergence(Grid g,const float4* b,float* pressure,float2* coeff,float pushRate,float pullRate,float maxExcess) {
    int x=blockIdx.x*blockDim.x+threadIdx.x+1;
    int y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny) return;
    int i=x+g.row*y+g.plane*z;
    int j=((x+1)>>1)+g.halfRow*y+g.halfPlane*z+((x+y+z)&1)*g.colorSize;
    float4 a=b[i];
    float h=phi(a);
    if(h<=0.f){coeff[j]=make_float2(0.f,0.f);pressure[j]=0.f;return;}
    float4 xp=b[i+1],yp=b[i+g.row],zp=b[i+g.plane];
    float lx=face(h,phi(b[i-1])),ly=face(h,phi(b[i-g.row])),lz=face(h,phi(b[i-g.plane]));
    float hx=face(h,phi(xp)),hy=face(h,phi(yp)),hz=face(h,phi(zp));
    bool wet=lx==1&&ly==1&&lz==1&&hx==1&&hy==1&&hz==1;
    float pull=wet?clip(a.w-7.85f,-1.3f,0.f)*pullRate:0.f;
    float rhs=clip(a.w-8.15f,0.f,maxExcess)*pushRate+pull,diag=0.f;
    if(x>1){rhs+=a.x;diag+=lx;} if(x<g.nx){rhs-=xp.x;diag+=hx;}
    if(y>1){rhs+=a.y;diag+=ly;} if(y<g.ny){rhs-=yp.y;diag+=hy;}
    if(z>1){rhs+=a.z;diag+=lz;} if(z<g.nz){rhs-=zp.z;diag+=hz;}
    coeff[j]=make_float2(rhs,1.f/diag);
    pressure[j]*=.85f;
}

template<int parity>
__global__ void relax(Grid g,const float2* __restrict__ coeff,float* pressure) {
    int x=blockIdx.x*blockDim.x+threadIdx.x+1;
    int y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx/2||y>g.ny)return;
    int j=x+g.halfRow*y+g.halfPlane*z;
    int i=j+parity*g.colorSize;
    float2 c=coeff[i];
    if(c.y==0.f)return;
    const float* opp=pressure+j+(1-parity)*g.colorSize;
    int offset=((y+z+parity)&1)?-1:1;
    float sum=opp[0]+opp[offset]+opp[-g.halfRow]+opp[g.halfRow]+opp[-g.halfPlane]+opp[g.halfPlane];
    float p=pressure[i];
    pressure[i]=p+1.83f*((sum+c.x)*c.y-p);
}

__global__ void project(Grid g, const float4* base, const float* pressure, float2* pair) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,z=blockIdx.z;
    if(x>=g.row||y>=g.ny+2)return;
    int i=x+g.row*y+g.plane*z;
    int c=(x+y+z)&1;
    int j=((x+1)>>1)+g.halfRow*y+g.halfPlane*z;
    float p=pressure[j+c*g.colorSize];
    const float* opp=pressure+j+(1-c)*g.colorSize;
    float4 a=base[i];
    float h=phi(a);
    float dx=(x>1&&x<=g.nx)?(opp[-(x&1)]-p)*face(h,phi(base[i-1])):-a.x;
    float dy=(y>1&&y<=g.ny)?(opp[-g.halfRow]-p)*face(h,phi(base[i-g.row])):-a.y;
    float dz=(z>1&&z<=g.nz)?(opp[-g.halfPlane]-p)*face(h,phi(base[i-g.plane])):-a.z;
    pair[i]=make_float2(a.x,dx);
    pair[i+g.cells]=make_float2(a.y,dy);
    pair[i+2*g.cells]=make_float2(a.z,dz);
}

DEV float2 gather(const Grid& g,const float2* pair,float x,float y,float z) {
    int ix=int(x),iy=int(y),iz=int(z);
    float fx=x-ix,fy=y-iy,fz=z-iz;
    int i=ix+g.row*iy+g.plane*iz;
    float2 v=make_float2(0.f,0.f);
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=((k&1)?fx:1-fx)*((k&2)?fy:1-fy)*((k&4)?fz:1-fz);
        float2 a=pair[i+(k&1)+((k&2)?g.row:0)+((k&4)?g.plane:0)];
        v.x+=a.x*w; v.y+=a.y*w;
    }
    return v;
}
// Projected velocity from faces that hold water. The rest of the weight
// falls back to the marker's own velocity, so spray stays ballistic.
DEV float flowAxis(const Grid& g,const float2* pair,float x,float y,float z,float own){
    int ix=int(x),iy=int(y),iz=int(z);
    float fx=x-ix,fy=y-iy,fz=z-iz,v=0.f,total=0.f;
    int i=ix+g.row*iy+g.plane*iz;
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=((k&1)?fx:1-fx)*((k&2)?fy:1-fy)*((k&4)?fz:1-fz);
        float2 a=pair[i+(k&1)+((k&2)?g.row:0)+((k&4)?g.plane:0)];
        if(a.x!=0.f){v+=(a.x+a.y)*w;total+=w;}
    }
    float trust=fminf(1.f,2.f*total);
    return clip(own+(v/fmaxf(total,1e-6f)-own)*trust,-216.f,216.f);
}
DEV float3 flowAt(const Grid& g,const float2* pair,float4 p,float4 v){
    float r=g.gridScale*.5f,x=p.x*r+.5f,y=p.y*r+.5f,z=p.z*r+.5f;
    return make_float3(flowAxis(g,pair,x+.5f,y,z,v.x),
                       flowAxis(g,pair+g.cells,x,y+.5f,z,v.y),
                       flowAxis(g,pair+2*g.cells,x,y,z+.5f,v.z));
}
// Midpoint hops of at most one pressure cell.
DEV float4 followFlow(const Grid& g,const float2* pair,float4 p,float4 v,float dt){
    float speed=sqrtf(v.x*v.x+v.y*v.y+v.z*v.z);
    int hops=min(16,1+int(speed*dt*g.gridScale*.5f));
    float h=dt/hops;
    for(int k=0;k<hops;k++){
        float3 a=flowAt(g,pair,p,v);
        float4 m=bounded(make_float4(p.x+.5f*h*a.x,p.y+.5f*h*a.y,p.z+.5f*h*a.z,p.w),g.low);
        a=flowAt(g,pair,m,v);
        p=bounded(make_float4(p.x+h*a.x,p.y+h*a.y,p.z+h*a.z,p.w),g.low);
    }
    return p;
}
DEV float avgVelocity(float2 a,float2 b) {return .5f*(a.x+a.y+b.x+b.y);}

// Reproject the visible surface with the same staggered velocity field
// used for particle transfer. The first component in each face pair is
// the local average of the velocities that *moved* the markers this step,
// plus one step of gravity on the vertical faces. Take that back out here.
// The pressure delta in the second component affects the next step, except
// in follow mode, where markers already moved with the sum of both.
constexpr int motionX=200,motionY=104,motionZ=92;
DEV unsigned short velocityHalf(float value) {
    return __half_as_ushort(__float2half_rn(isfinite(value)?clip(value,-216.f,216.f):0.f));
}
DEV float gatherFall(const Grid& g,const float2* pair,float x,float y,float z,float fall) {
    int ix=int(x),iy=int(y),iz=int(z);
    float fx=x-ix,fy=y-iy,fz=z-iz,v=0.f;
    int i=ix+g.row*iy+g.plane*iz;
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=((k&1)?fx:1-fx)*((k&2)?fy:1-fy)*((k&4)?fz:1-fz);
        float a=pair[i+(k&1)+((k&2)?g.row:0)+((k&4)?g.plane:0)].x;
        if(a!=0.f)v+=(a+fall)*w; // faces without markers hold exactly zero
    }
    return v;
}
__global__ void exportVelocity(Grid g, const float2* __restrict__ pair,
                               const float4* __restrict__ base, float fall, bool follow,
                               unsigned char* __restrict__ out, size_t pitch) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z;
    if(i>=motionX||j>=motionY)return;
    // Motion texels are half a tank unit wide. Solver pressure cells are
    // 2/gridScale tank units wide with one halo cell on each side.
    float r=g.gridScale*.25f;
    float x=(i+.5f)*r+.5f,y=(j+.5f)*r+.5f,z=(k+.5f)*r+.5f;
    float vx,vy,vz;
    if(follow){
        float2 a=gather(g,pair,x+.5f,y,z),b=gather(g,pair+g.cells,x,y+.5f,z),c=gather(g,pair+2*g.cells,x,y,z+.5f);
        vx=a.x+a.y;vy=b.x+b.y;vz=c.x+c.y;
    }else{
        vx=gather(g,pair,x+.5f,y,z).x;
        vy=gatherFall(g,pair+g.cells,x,y+.5f,z,fall);
        vz=gather(g,pair+2*g.cells,x,y,z+.5f).x;
    }
    int center=int(x+.5f)+int(y+.5f)*g.row+int(z+.5f)*g.plane;
    float a=__saturatef(base[center].w*.125f);
    auto* row=reinterpret_cast<ushort4*>(out+size_t(k*motionY+j)*pitch);
    row[i]=make_ushort4(velocityHalf(vx),velocityHalf(vy),velocityHalf(vz),
                         __half_as_ushort(__float2half_rn(a)));
}

__global__ void floatBubbles(Grid g,float4* foamP,float4* foamV,const float2* pair,
                             const float4* base,float dt,float gravity) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cap)return;
    float4 v=foamV[i];
    if(v.w<=0.f)return;
    float4 p=foamP[i];
    v.w-=dt;
    int j=cell(g,p);
    float rho=base[j].w;
    if(rho>1.32f){
        float lift=rho>6.2f?11.f:clip((rho-3.9f)*2.4f,-3.f,6.f);
        float k=fminf(.85f,rho*.22f);
        float x=avgVelocity(pair[j],pair[j+1]);
        float y=avgVelocity(pair[j+g.cells],pair[j+g.cells+g.row])+lift;
        float z=avgVelocity(pair[j+2*g.cells],pair[j+2*g.cells+g.plane]);
        v.x+=(x-v.x)*k; v.y+=(y-v.y)*k; v.z+=(z-v.z)*k;
        if(base[j-g.row].w-base[j+g.row].w>2.f&&rho<7.6f)p.y+=clip((rho-4.15f)*.103f,-.37f,.38f)*g.unit;
        if(rho>6.8f)v.w-=dt*.7f;
    }else{
        v.y-=dt*gravity;v.x*=.992f;v.z*=.992f;v.w-=dt*.73f;
    }
    p.x+=v.x*dt;p.y+=v.y*dt;p.z+=v.z*dt;
    if(p.x<g.low||p.x>100-g.low)v.x*=-.24f;
    if(p.y<g.low||p.y>52-g.low)v.y*=-.24f;
    if(p.z<g.low||p.z>46-g.low)v.z*=-.24f;
    foamP[i]=bounded(p,g.low);foamV[i]=v;
}

DEV float wallSpeed(float v,float p,float maxP,float lo) {
    v=clip(v,-216.f,216.f);
    return ((p<=lo&&v<0.f)||(p>=maxP-lo&&v>0.f))?-.12f*v:v;
}

// Keep reservations within one revolution of the circular spray bank. This
// bounds the counter even if dam-break looping is turned off for hours.
__global__ void beginSpray(u32* births,u32 cap){
    births[1]=(births[1]+min(cap,births[0]))%cap;
    births[0]=0;
}
template<bool deposit>
__global__ void updateWater(Grid g,float4* pos,float4* vel,const float2* __restrict__ pair,
                           const float4* __restrict__ base,float4* foamP,float4* foamV,
                           u32* births,Motion motion,float sprayRate,float fade,SurfaceDeposit field){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    float4 p=pos[i],v=vel[i];
    float x=p.x*(g.gridScale*.5f)+.5f,y=p.y*(g.gridScale*.5f)+.5f,z=p.z*(g.gridScale*.5f)+.5f;
    float2 vx=gather(g,pair,x+.5f,y,z);
    float2 vy=gather(g,pair+g.cells,x,y+.5f,z);
    float2 vz=gather(g,pair+2*g.cells,x,y,z+.5f);
    v.x=wallSpeed(v.x+(vx.x-v.x)*motion.blend+vx.y,p.x,100.f,g.low);
    v.y=wallSpeed(v.y+(vy.x-v.y)*motion.blend+vy.y,p.y,52.f,g.low);
    v.z=wallSpeed(v.z+(vz.x-v.z)*motion.blend+vz.y,p.z,46.f,g.low);
    float rho=base[cell(g,p)].w;
    float speed=v.x*v.x+v.y*v.y+v.z*v.z;
    float air=p.w*fade;
    if(rho>1.3f&&rho<6.75f&&speed>620.f) {
        float shock=fabsf(vx.y)+fabsf(vy.y)+fabsf(vz.y);
        float edge=__saturatef((6.8f-rho)*.3f)*__saturatef((rho-1.3f)*.84f);
        float fold=__saturatef((shock-4.5f)*.052f);
        float crest=v.y>12.f?.68f:(v.y<0.f?.045f:.11f);
        float gain=(fold+.14f*__saturatef((fabsf(v.x)+fabsf(v.z))*.015f)+crest)
                  *__saturatef((speed-550.f)/5300.f)*edge;
        air=fminf(1.f,air+gain*.29f);
        u32 seed=i*37u+motion.step*203807u;
        if(rand01(seed)<gain*sprayRate) {
            u32 burst=2u+u32(rand01(seed+1u)*3.f);
            u32 first=atomicAdd(births,burst);
            for(u32 k=0;k<burst&&first+k<u32(g.cap);k++) {
                u32 j=seed+2u+k*8u;
                float w=g.unit*1.32f;
                float kick=(rho<4.1f&&rand01(j+6u)<.24f)?16.f:3.8f;
                float age=.38f+rand01(j+7u)*1.31f+gain*.28f;
                u32 idx=(births[1]+first+k)%u32(g.cap);
                foamP[idx]=bounded(make_float4(p.x+w*(rand01(j)-.5f),p.y+w*(rand01(j+1u)-.5f),
                     p.z+w*(rand01(j+2u)-.5f),rand01(j+1u)),g.low);
                foamV[idx]=make_float4(.92f*v.x+kick*(rand01(j+3u)-.5f),.92f*v.y+kick*(rand01(j+4u)-.5f),
                     .92f*v.z+kick*(rand01(j+5u)-.5f),age);
            }
        }
    }
    if(motion.follow){
        p=followFlow(g,pair,p,v,markerStep(g,motion,v,i));
        p.w=air;pos[i]=p;
    }else if(air!=p.w)pos[i].w=air;
    vel[i]=v;
    if constexpr(deposit){
        // Use the same single-cell mass and statistics as the stand-alone
        // reconstruction. This saves 6.84 GB of input traffic at R12 max.
        int nx=g.fx/2,ny=g.fy/2,nz=g.fz/2;
        int ix=min(nx-1,max(0,int(p.x*g.gridScale)));
        int iy=min(ny-1,max(0,int(p.y*g.gridScale)));
        int iz=min(nz-1,max(0,int(p.z*g.gridScale)));
        atomicAdd(field.mass+ix+nx*(iy+ny*iz),128u);
        float sx=p.x,sz=p.z,sv=speed;
        #pragma unroll
        for(int n=16;n;n>>=1){
            sx+=__shfl_down_sync(0xffffffffu,sx,n);
            sz+=__shfl_down_sync(0xffffffffu,sz,n);
            sv+=__shfl_down_sync(0xffffffffu,sv,n);
        }
        if(!(threadIdx.x&31)){
            auto *a=field.partial+i/field.groupSize;
            atomicAdd(&a->x,sx);atomicAdd(&a->y,sz);atomicAdd(&a->z,sv);
        }
    }
}

inline float phase(double t){return float(t-std::floor(t)-.5);}
#undef DEV
}

void fluidCreate(Fluid& f,int R) {
    if(R<1||(R>8&&R!=10&&R!=12))throw std::runtime_error("Unsupported fluid resolution.");
    fluidDestroy(f);
    State* s=new State;
    f.impl=s;
    Grid& g=s->g;
    f.R=g.R=R;
    g.scale=float(R);g.unit=1.f/g.scale;g.low=.46f*g.unit;
    g.fx=100*R;g.fy=52*R;g.fz=46*R;
    // R10 and R12 are Turbo-only. Never allocate the larger unused pressure grid.
    s->turbo=R>=10;
    pressureShape(g,s->turbo?R/2:R);
    g.tileX=(g.fx+7)/8;g.tileY=(g.fy+7)/8;g.tiles=g.tileX*g.tileY*((g.fz+7)/8);
    f.maxCount=56*48*46*R*R*R;f.cap=g.cap=92000*R*R;
    try {
        alloc(s->p,f.maxCount,"water positions");alloc(s->v,f.maxCount,"water velocities");
        alloc(s->nextP,f.maxCount,"position scratch");alloc(s->nextV,f.maxCount,"velocity scratch");
        alloc(s->foamP,g.cap,"spray positions");alloc(s->foamV,g.cap,"spray velocities");
        static_assert(100*52*46*sizeof(u32)<=56*48*46*sizeof(float4),
                      "Velocity scratch must fit all fine separation bins.");
        if(R<10)alloc(s->bins,g.fx*g.fy*g.fz,"particle bins");
        alloc(s->ranges,blocks(f.maxCount)+g.tiles,"tile batches");
        alloc(s->tileOffset,g.tiles+2,"spatial tiles");
        alloc(s->births,2,"spray cursor");
        alloc(s->sum,g.cells,"face accumulation");alloc(s->base,g.cells,"velocity grid");
        alloc(s->coeff,2*g.colorSize,"pressure coefficients");alloc(s->pressure,2*g.colorSize,"pressure");
        fluidReset(f,34,false);
    }catch(...){fluidDestroy(f);throw;}
}
void fluidReset(Fluid& f,int width,bool collision) {
    auto* s=static_cast<State*>(f.impl);
    if(!s||width<1||width>56)throw std::runtime_error("Invalid fluid reset.");
    Grid& g=s->g;
    f.frame=0;
    g.n=width*48*46*g.R*g.R*g.R;
    check(cudaMemsetAsync(s->pressure,0,sizeof(float)*2*g.colorSize),"clear pressure");
    check(cudaMemsetAsync(s->foamV,0,sizeof(float4)*g.cap),"clear spray");
    check(cudaMemsetAsync(s->births,0,2*sizeof(u32)),"clear spray cursor");
    initialize<<<blocks(g.n),NT>>>(g,s->p,s->v,width*g.R,collision);
    check(cudaGetLastError(),"initialize");
    publish(f,*s);
}
void fluidStep(Fluid& f,const Forces& input,SurfaceDeposit field) {
    auto* s=static_cast<State*>(f.impl);
    if(!s)throw std::runtime_error("Fluid not initialized.");
    if(!(input.stride>0.f&&input.stride<=8.f))throw std::runtime_error("Unsupported time step.");
    Grid g=s->g;
    // Turbo keeps fine markers and bins, but projects momentum on a grid
    // at half linear resolution. A coarse cell contains eight times the mass.
    const bool turbo=g.R>=10||(input.iterations==-1&&g.R==8);
    if(turbo!=s->turbo){
        check(cudaMemsetAsync(s->pressure,0,sizeof(float)*2*g.colorSize),"switch pressure grid");
        s->turbo=turbo;
    }
    if(turbo&&g.R==8)pressureShape(g,g.R/2);
    int step=++f.frame;
    // At stride 1 every constant below is the original one.
    const float stride=input.stride;
    Motion motion;
    static_cast<Forces&>(motion)=input;
    motion.floorDrag=stride==1.f?.988f:std::pow(.988f,stride);
    motion.wallDrag=stride==1.f?.991f:std::pow(.991f,stride);
    motion.blend=stride==1.f?.027f:1.f-std::pow(.973f,stride);
    // The correction is a velocity, so a longer step moves further with it.
    motion.push=2.75f/stride;motion.pull=.43f/stride;
    // Markers that follow the flow feel the correction at once. Limit it, or a
    // crowded cell throws its markers into the next one and the pile grows.
    motion.maxExcess=input.follow?16.f:1e9f;
    motion.step=unsigned(step);
    // Fast markers leave their tile sooner on long steps.
    const int sortEvery=stride>=2.f?std::max(4,int(12.f/stride)):12;
    const int separateEvery=stride>=2.f?std::max(2,int(6.f/stride)):6;
    s->fall=input.gravity*input.dt;s->follow=input.follow;
    float3 jitter=make_float3(phase(step*.754877666),phase(step*.569840296),phase(step*.43858));
    // On the steps in between, integrate directly in P2G. All markers still
    // run through FLIP each step, only the close-range repulsion is decimated.
    const bool fuse=turbo&&((step-1)%separateEvery)!=0;
    const bool sort=step>1&&step%sortEvery==1;
    // On separation steps transfer writes nextP only, so the inactive
    // velocity bank is free to hold the bins. Keep this alias local: sorting
    // and fused integration both exchange the velocity banks.
    const size_t binBytes=sizeof(u32)*g.fx*g.fy*g.fz;
    u32* bins=s->bins;
    if(!fuse&&!sort&&!bins)bins=reinterpret_cast<u32*>(s->nextV);
    if(!fuse&&bins)check(cudaMemsetAsync(bins,0,binBytes),"clear bins");
    check(cudaMemsetAsync(s->sum,0,sizeof(Accum)*g.cells),"clear face accumulators");
    if(sort) {
        check(cudaMemsetAsync(s->tileOffset,0,sizeof(u32)*(g.tiles+2)),"clear tile offsets");
        histogram<<<blocks(g.n),NT>>>(g,s->p,s->tileOffset);
        reserveTiles<<<blocks(g.tiles),NT>>>(g.tiles,s->tileOffset,s->ranges);
        advance<true><<<blocks(g.n),NT>>>(g,s->p,s->v,s->nextP,s->nextV,bins,s->tileOffset,motion,jitter);
        std::swap(s->p,s->nextP);std::swap(s->v,s->nextV);
        if(!bins){
            // The reorder reads and writes both banks. Build its bins only
            // after it has completed, using the former input bank on stream 0.
            bins=reinterpret_cast<u32*>(s->nextV);
            check(cudaMemsetAsync(bins,0,binBytes),"clear sorted bins");
            indexSorted<<<blocks(g.n),NT>>>(g,s->p,bins,jitter);
        }
    }else if(!fuse) {
        advance<false><<<blocks(g.n),NT>>>(g,s->p,s->v,s->p,s->v,bins,s->tileOffset,motion,jitter);
    }
    const int batches=blocks(g.n)+(step>sortEvery?g.tiles:0);
    auto* ranges=step>sortEvery?s->ranges:nullptr;
    auto* batchCount=s->tileOffset+g.tiles+1;
    if(fuse) {
        transfer<true><<<batches,NT>>>(g,s->p,s->v,s->nextP,s->bins,s->sum,jitter,ranges,batchCount,s->nextV,motion);
        std::swap(s->v,s->nextV);
    }else{
        transfer<false><<<batches,NT>>>(g,s->p,s->v,s->nextP,bins,s->sum,jitter,ranges,batchCount,nullptr,motion);
    }
    std::swap(s->p,s->nextP);
    normalizeGrid<<<blocks(g.cells),NT>>>(g,s->sum,s->base);
    const dim3 block(32,4,1);
    const dim3 full((g.nx+31)/32,(g.ny+3)/4,g.nz);
    const dim3 halfGrid((g.nx/2+31)/32,(g.ny+3)/4,g.nz);
    divergence<<<full,block>>>(g,s->base,s->pressure,s->coeff,motion.push,motion.pull,motion.maxExcess);
    const int rounds=turbo?24:input.iterations>0?input.iterations:
        (g.R==1?30:g.R==2?40:g.R==3?50:g.R==4?60:g.R==5?72:12*g.R);
    for(int k=0;k<rounds;k++){
        relax<0><<<halfGrid,block>>>(g,s->coeff,s->pressure);
        relax<1><<<halfGrid,block>>>(g,s->coeff,s->pressure);
    }
    auto* pair=reinterpret_cast<float2*>(s->sum);
    const dim3 halo((g.nx+2+31)/32,(g.ny+2+3)/4,g.nz+2);
    project<<<halo,block>>>(g,s->base,s->pressure,pair);
    floatBubbles<<<blocks(g.cap),NT>>>(g,s->foamP,s->foamV,pair,s->base,input.dt,input.gravity);
    float fade=g.R>=4?std::pow(.968f,96.f*input.dt):stride==1.f?.968f:std::pow(.968f,stride);
    beginSpray<<<1,1>>>(s->births,g.cap);
    const float rate=.101f*stride*std::fmin(1.f,96.f*input.dt/stride);
    if(field.mass)
        updateWater<true><<<blocks(g.n),NT>>>(g,s->p,s->v,pair,s->base,s->foamP,s->foamV,s->births,motion,rate,fade,field);
    else
        updateWater<false><<<blocks(g.n),NT>>>(g,s->p,s->v,pair,s->base,s->foamP,s->foamV,s->births,motion,rate,fade,field);
    check(cudaGetLastError(),"step");
    publish(f,*s);
}
void fluidExportVelocity(const Fluid& f,void* cudaDevicePtr,size_t rowPitchBytes) {
    constexpr size_t width=motionX*sizeof(ushort4);
    if(!cudaDevicePtr||rowPitchBytes<width||rowPitchBytes%alignof(ushort4)||
       reinterpret_cast<std::uintptr_t>(cudaDevicePtr)%alignof(ushort4))
        throw std::runtime_error("Invalid velocity output buffer or pitch.");
    auto* s=static_cast<const State*>(f.impl);
    if(!s||f.frame==0){
        check(cudaMemset2DAsync(cudaDevicePtr,rowPitchBytes,0,width,motionY*motionZ),
              "clear velocity guide");
        return;
    }
    Grid g=s->g;
    // The switchable R8 solver retains its full allocation in Turbo.
    // Match fluidStep's active dimensions and the offsets of all planes.
    if(s->turbo&&g.R==8)pressureShape(g,g.R/2);
    const dim3 block(32,4,1),grid((motionX+31)/32,(motionY+3)/4,motionZ);
    exportVelocity<<<grid,block>>>(g,reinterpret_cast<const float2*>(s->sum),s->base,s->fall,s->follow,
                                   static_cast<unsigned char*>(cudaDevicePtr),rowPitchBytes);
    check(cudaGetLastError(),"export velocity guide");
}

void fluidDestroy(Fluid& f) noexcept {
    delete static_cast<State*>(f.impl);
    f=Fluid{};
}
