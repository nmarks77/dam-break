// CUDA surface reconstruction. All large arrays remain on the device.
// The RG8 volume, height map, point banks and indirect draw commands are
// written into mapped GL buffers. Only WaterStats crosses back to the CPU.
#include "fluid.h"
#include <stdexcept>
#include <string>

namespace {
constexpr int kThreads = 256;
constexpr int kDepth = 8;
inline int batchSize(int R) { return R >= 5 ? 8 : R >= 3 ? 4 : 1; }
inline int batches(int n, int batch) {
    return (n + kThreads * batch - 1) / (kThreads * batch);
}
constexpr int maxWater(int r) { return 56*48*46*r*r*r; }
static_assert(maxWater(12)==213663744);

struct Grid {
    int nx, ny, nz, plane;
    float scale;
};

struct Storage {
    Grid g{};
    int partialCapacity=0;
    unsigned* mass = nullptr;
    float* xy = nullptr;
    float3* partial = nullptr;
    WaterStats* stats = nullptr;
};

void check(cudaError_t err, const char* context) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA surface ") + context + " - " + cudaGetErrorString(err));
}

inline int blocks(int count) { return (count + kThreads - 1) / kThreads; }

__device__ __forceinline__ float3 warpSum(float3 a) {
    #pragma unroll
    for (int step = 16; step; step >>= 1) {
        a.x += __shfl_down_sync(0xffffffffu, a.x, step);
        a.y += __shfl_down_sync(0xffffffffu, a.y, step);
        a.z += __shfl_down_sync(0xffffffffu, a.z, step);
    }
    return a;
}

// All threads participate, only lane zero of warp zero uses the result.
__device__ __forceinline__ float3 blockSum(float3 a) {
    __shared__ float3 partial[kThreads / 32];
    a = warpSum(a);
    if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < kThreads / 32 ? partial[threadIdx.x] : make_float3(0.f,0.f,0.f);
        a = warpSum(a);
    }
    return a;
}

__device__ __forceinline__ float toGrid(float x, float scale, int n) {
    return fminf(fmaxf(x * scale - .5f, 0.f), float(n) - 1.001f);
}

// Each half of a cell holds a separate fixed-point field. The two deposits
// run in different kernels. Weights are normalized at the marker scale.
template<int Shift>
__device__ __forceinline__ void deposit(Grid g, unsigned* mass, float4 p, float amount) {
    const float fx = toGrid(p.x, g.scale, g.nx);
    const float fy = toGrid(p.y, g.scale, g.ny);
    const float fz = toGrid(p.z, g.scale, g.nz);
    const int ix = int(fx), iy = int(fy), iz = int(fz);
    const int index = ix + iy * g.nx + iz * g.plane;
    const float x = fx - ix, y = fy - iy, z = fz - iz;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float wz = amount * (k ? z : 1.f-z);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int offset = index + k * g.plane + j * g.nx;
            const float a = wz * (j ? y : 1.f-y);
            atomicAdd(mass + offset,     __float2uint_rn(a * (1.f-x)) << Shift);
            atomicAdd(mass + offset + 1, __float2uint_rn(a * x) << Shift);
        }
    }
}

__device__ __forceinline__ unsigned unorm16(float x) {
    return __float2uint_rn(__saturatef(x) * 65535.f);
}

// R10 and R12 use four normalized uint16s per water marker. Omit only
// the velocity attribute in the draw buffer, keeping FP32 solver data.
__device__ __forceinline__ void compactWater(unsigned* out, unsigned i, float4 p) {
    const unsigned xy = unorm16(p.x/100.f) | (unorm16(p.y/52.f) << 16);
    const unsigned zw = unorm16(p.z/46.f) | (unorm16(p.w) << 16);
    reinterpret_cast<uint2*>(out)[i] = make_uint2(xy, zw);
}

template<bool turbo, bool writeDots=false>
__global__ void depositWater(Grid g, const float4* __restrict__ pos, const float4* __restrict__ vel,
                             int count, int batch, unsigned* mass, float3* partial, unsigned* dots) {
    float3 sum = make_float3(0.f,0.f,0.f);
    // The solver sorts by tile. Keep consecutive stripes of each block together
    // so neighboring deposits revisit the same cache lines.
    const int begin = blockIdx.x * batch * kThreads + threadIdx.x;
    const int end = min(count, begin + batch * kThreads);
    #pragma unroll 2
    for (int i = begin; i < end; i += kThreads) {
        const float4 p = pos[i], v = vel[i];
        // All markers are visible in particle mode. Pack while their
        // positions are resident, saving a 3.4 GB reread at maximum R12.
        if constexpr(writeDots) compactWater(dots, i, p);
        if(turbo) {
            // Half the linear surface resolution. Each sample represents
            // one eighth of a voxel and is smoothed by the XYZ filters.
            int x=min(g.nx-1,max(0,int(p.x*g.scale)));
            int y=min(g.ny-1,max(0,int(p.y*g.scale)));
            int z=min(g.nz-1,max(0,int(p.z*g.scale)));
            atomicAdd(mass+x+g.nx*y+g.plane*z,128u);
        } else deposit<0>(g, mass, p, 1024.f);
        sum.x += p.x;
        sum.y += p.z;
        sum.z += v.x*v.x + v.y*v.y + v.z*v.z;
    }
    sum = blockSum(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

// One atomic per nonempty warp. Reservations preserve order within the warp.
__device__ __forceinline__ unsigned reservePoint(bool keep, unsigned* counter) {
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (!mask) return 0;
    const unsigned lane = threadIdx.x & 31;
    const unsigned first = __ffs(mask) - 1;
    unsigned base = 0;
    if (lane == first) base = atomicAdd(counter, unsigned(__popc(mask)));
    return __shfl_sync(0xffffffffu, base, first) + __popc(mask & ((1u << lane) - 1u));
}

__device__ __forceinline__ unsigned snorm8(float x) {
    return unsigned(__float2int_rn(fminf(1.f, fmaxf(-1.f, x)) * 127.f)) & 255u;
}

// GL attribute layout: four normalized uint16s, then four normalized int8s.
__device__ __forceinline__ void packVertex(unsigned* out, unsigned index, float4 p, float4 v,
                                          unsigned extra, float variation) {
    const unsigned xy = unorm16(p.x / 100.f) | (unorm16(p.y / 52.f) << 16);
    const unsigned zw = unorm16(p.z / 46.f) | (extra << 16);
    const unsigned uv = snorm8(v.x / 216.f) | (snorm8(v.y / 216.f) << 8) |
                        (snorm8(v.z / 216.f) << 16) | (snorm8(variation) << 24);
    out[3 * index] = xy;
    out[3 * index + 1] = zw;
    out[3 * index + 2] = uv;
}

__global__ void exportSpray(Grid g, const float4* __restrict__ pos, const float4* __restrict__ vel,
                            int count, unsigned* mass, unsigned* out, unsigned* counter) {
    const int id = blockIdx.x * kThreads + threadIdx.x;
    const float4 v = id < count ? vel[id] : make_float4(0.f,0.f,0.f,0.f);
    const bool live = v.w > 0.f;
    const unsigned index = reservePoint(live, counter);
    if (!live) return;
    const float4 p = pos[id];
    const float fade = __saturatef(v.w * 3.f);
    deposit<16>(g, mass, p, 96.f * fade);
    const unsigned seed = min(255u, __float2uint_rz(__saturatef(p.w)*256.f));
    packVertex(out, index, p, v, (seed << 8) | __float2uint_rn(fade * 255.f), 0.f);
}

__device__ __forceinline__ int reflectCell(int i, int n) {
    return i < 0 ? -1-i : i >= n ? 2*n-1-i : i;
}

__device__ __forceinline__ float smooth5(float a, float b, float c, float d, float e) {
    return .32f*c + .25f*(b+d) + .09f*(a+e);
}

// A warp spans a row. Each block computes 32 x 16 output pixels with a
// 2-cell reflected halo. The X pass therefore needs no global scratch.
__global__ void filterXY(Grid g, const unsigned* __restrict__ mass, float* __restrict__ xy) {
    __shared__ float raw[20][36];
    __shared__ float horizontal[20][32];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = 32 * blockIdx.x + tx, y0 = 16 * blockIdx.y;
    const int plane = blockIdx.z * g.plane;
    const int centerX = reflectCell(x, g.nx);
    for (int row = ty; row < 20; row += 8) {
        const int base = plane + reflectCell(y0 + row - 2, g.ny) * g.nx;
        raw[row][tx+2] = float(mass[base+centerX] & 65535u) * (1.f/1024.f);
        if (tx < 4) {
            const int col = tx < 2 ? tx : tx + 32;
            const int edge = reflectCell(32 * int(blockIdx.x) + col - 2, g.nx);
            raw[row][col] = float(mass[base+edge] & 65535u) * (1.f/1024.f);
        }
    }
    __syncthreads();
    for (int row = ty; row < 20; row += 8) {
        const float* line = raw[row] + tx;
        horizontal[row][tx] = smooth5(line[0],line[1],line[2],line[3],line[4]);
    }
    __syncthreads();
    if (x >= g.nx) return;
    #pragma unroll
    for (int row = ty; row < 16; row += 8) {
        if (y0 + row < g.ny) {
            xy[plane + (y0 + row) * g.nx + x] =
                smooth5(horizontal[row][tx], horizontal[row+1][tx], horizontal[row+2][tx],
                        horizontal[row+3][tx], horizontal[row+4][tx]);
        }
    }
}

// Reuse four out of five samples on each additional Z plane.
__global__ void filterZ(Grid g, const unsigned* __restrict__ mass, const float* __restrict__ xy,
                        uchar2* __restrict__ volume) {
    const int lane = blockIdx.x * kThreads + threadIdx.x;
    if (lane >= g.plane) return;
    const int z = kDepth * blockIdx.y;
    float a = xy[lane+g.plane*reflectCell(z-2,g.nz)];
    float b = xy[lane+g.plane*reflectCell(z-1,g.nz)];
    float c = xy[lane+g.plane*z];
    float d = xy[lane+g.plane*reflectCell(z+1,g.nz)];
    #pragma unroll 4
    for (int j = 0; j < kDepth; ++j) {
        if (z+j >= g.nz) break;
        const float e = xy[lane+g.plane*reflectCell(z+j+2,g.nz)];
        const int id = lane + (z+j)*g.plane;
        float f = smooth5(a,b,c,d,e);
        if (lane >= 2*g.nx && lane < g.plane-2*g.nx && f > .14f && f < .62f) {
            const float peak = fmaxf(fmaxf(c,fmaxf(b,d)),fmaxf(xy[id-g.nx],xy[id+g.nx]));
            const float t = __saturatef((peak-.30f) / .34f);
            f *= .38f + .62f*t*t*(3.f-2.f*t);
        }
        const float air = float(mass[id] >> 16) * .76f;
        volume[id] = make_uchar2(min(255u,__float2uint_rn(f*202.f)), min(255u,__float2uint_rn(air)));
        a=b; b=c; c=d; d=e;
    }
}

__global__ void findTop(Grid g, const uchar2* __restrict__ volume, float* height) {
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= g.nx * g.nz) return;
    const int start = i % g.nx + (i / g.nx)*g.plane;
    float h = 0.f, above = 0.f;
    unsigned total = 0;
    for (int y = g.ny-1; y >= 0; --y) {
        const unsigned m = volume[start+y*g.nx].x;
        total += m;
        if (m > 92 && h == 0.f) h = y + .5f + (m-92.f)/fmaxf(1.f,m-above);
        above = float(m);
    }
    height[i] = fminf(h, total/202.f+6.f)/g.scale;
}

__global__ void blurTop(Grid g, const float* __restrict__ h, float* __restrict__ smooth) {
    const int i = blockIdx.x*kThreads + threadIdx.x;
    if (i >= g.nx*g.nz) return;
    const int x = i%g.nx, l = x>0 ? i-1 : i, r = x+1<g.nx ? i+1 : i;
    const int back = i>=g.nx ? g.nx : 0;
    const int front = i+g.nx<g.nx*g.nz ? g.nx : 0;
    smooth[i] = .25f*h[i] + .125f*(h[l]+h[r]+h[i-back]+h[i+front]) +
        .0625f*(h[l-back]+h[r-back]+h[l+front]+h[r+front]);
}

__global__ void topSlope(Grid g, const float* __restrict__ h, float4* __restrict__ sheet) {
    const int i = blockIdx.x*kThreads + threadIdx.x;
    if (i >= g.nx*g.nz) return;
    const int x = i%g.nx, l = x>0 ? i-1 : i, r = x+1<g.nx ? i+1 : i;
    const int back = i>=g.nx ? g.nx : 0;
    const int front = i+g.nx<g.nx*g.nz ? g.nx : 0;
    const float a = h[l-back], b = h[r-back], c = h[l+front], d = h[r+front];
    const float sx = .52f*(h[r]-h[l]) + .24f*(b+d-a-c);
    const float sz = .52f*(h[i+front]-h[i-back]) + .24f*(c+d-a-b);
    sheet[i] = make_float4(h[i]/52.f, .5f*g.scale*sx, .5f*g.scale*sz, 0.f);
}

template<bool Dots, bool Compact=false>
__global__ void exportWater(Grid g, const float4* __restrict__ pos, const float4* __restrict__ vel,
                            int count, const uchar2* __restrict__ volume,
                            unsigned* out, unsigned* counter) {
    const int i = blockIdx.x*kThreads + threadIdx.x;
    const bool valid = i < count;
    const float4 p = valid ? pos[i] : make_float4(0.f,0.f,0.f,0.f);
    unsigned index = i;
    if (!Dots) {
        const int x = min(g.nx-1, max(0,int(p.x*g.scale)));
        const int y = min(g.ny-1, max(0,int(p.y*g.scale)));
        const int z = min(g.nz-1, max(0,int(p.z*g.scale)));
        const bool show = valid && (p.w >= .48f || volume[x+y*g.nx+z*g.plane].x <= 137);
        index = reservePoint(show, counter);
        if (!show) return;
    } else if (!valid) return;
    if constexpr(Compact) compactWater(out, index, p);
    else {
        const float4 v = vel[i];
        packVertex(out, index, p, v, unorm16(p.w), 2.f*v.w-1.f);
    }
}

__global__ void finalize(const float3* partial, int groups, int count, bool dots,
                         unsigned* draws, WaterStats* stats) {
    float3 sum = make_float3(0.f,0.f,0.f);
    for (int i = threadIdx.x; i < groups; i += kThreads) {
        const float3 v = partial[i];
        sum.x += v.x; sum.y += v.y; sum.z += v.z;
    }
    sum = blockSum(sum);
    if (threadIdx.x == 0) {
        if (dots) draws[0] = count;
        draws[1] = 1;
        draws[5] = 1;
        const float inv = 1.f / float(count);
        stats->centerX = sum.x*inv;
        stats->centerZ = sum.y*inv;
        stats->energy = fminf(1.f, sqrtf(sum.z*inv)/49.f);
        stats->points = draws[0];
        stats->spray = draws[4];
    }
}
} // namespace

void surfaceCreate(Surface& s, int R) {
    if (R < 1 || R > 8) throw std::runtime_error("Invalid surface scale");
    surfaceDestroy(s);
    Storage* mem = new Storage;
    s.impl = mem;
    mem->g = Grid{100*R,52*R,46*R,100*52*R*R,float(R)};
    const size_t n = size_t(mem->g.plane)*mem->g.nz;
    try {
        check(cudaMalloc(&mem->mass,n*sizeof(unsigned)), "mass allocation");
        check(cudaMalloc(&mem->xy,n*sizeof(float)), "filtered volume allocation");
        // Surface scales 4, 5 and 6 also serve Turbo particle tiers 8, 10, 12.
        const int particles = (R>=4 && R<=6) ? R*2 : R;
        mem->partialCapacity = batches(maxWater(particles), batchSize(particles));
        check(cudaMalloc(&mem->partial,size_t(mem->partialCapacity)*sizeof(float3)), "partial reduction allocation");
        check(cudaMalloc(&mem->stats,sizeof(WaterStats)), "statistics allocation");
    } catch (...) {
        surfaceDestroy(s);
        throw;
    }
}

SurfaceDeposit prepareDeposit(Surface& s,const Fluid& f){
    Storage* mem=static_cast<Storage*>(s.impl);
    int groups=batches(f.count,batchSize(f.R));
    if(!mem||f.R<10||f.R*50!=mem->g.nx||groups>mem->partialCapacity||f.count%32)
        throw std::runtime_error("Unexpected high density grid or warp size.");
    size_t n=size_t(mem->g.plane)*mem->g.nz;
    check(cudaMemsetAsync(mem->mass,0,n*sizeof(unsigned)), "reset high density volume");
    check(cudaMemsetAsync(mem->partial,0,size_t(groups)*sizeof(float3)), "reset high density statistics");
    return {mem->mass,mem->partial,kThreads*batchSize(f.R)};
}

void surfaceBuild(Surface& s, const Fluid& f, FrameBuffers out, bool dots, WaterStats* pinnedStats, bool deposited) {
    Storage* mem = static_cast<Storage*>(s.impl);
    const bool compact=f.R==10 || f.R==12;
    const bool turbo=mem && (f.R==8 || compact) && mem->g.nx==f.R*50;
    const bool full=mem && f.R>=1 && f.R<=8 && mem->g.nx==f.R*100;
    if ((!turbo && !full) || f.count < 1 || f.count > f.maxCount ||
        f.count > maxWater(f.R) || !f.pos || !f.vel || (f.cap>0 && (!f.foamPos || !f.foamVel)) ||
        !out.draws || !out.volume || !out.sheet || !out.points || !out.spray)
        throw std::runtime_error("Invalid surface inputs");
    const Grid g = mem->g;
    const size_t n = size_t(g.plane)*g.nz;
    const int cols = g.nx*g.nz;
    const int batch = batchSize(f.R);
    const int groups = batches(f.count, batch);
    if(groups>mem->partialCapacity) throw std::runtime_error("Surface reduction capacity exceeded");
    auto* volume = reinterpret_cast<uchar2*>(out.volume);
    check(cudaMemsetAsync(out.draws,0,8*sizeof(unsigned)), "reset drawing");
    if(!deposited){
        check(cudaMemsetAsync(mem->mass,0,n*sizeof(unsigned)), "reset volume");
        if(compact && dots) depositWater<true,true><<<groups,kThreads>>>(g,f.pos,f.vel,f.count,batch,mem->mass,mem->partial,out.points);
        else if(turbo) depositWater<true><<<groups,kThreads>>>(g,f.pos,f.vel,f.count,batch,mem->mass,mem->partial,nullptr);
        else depositWater<false><<<groups,kThreads>>>(g,f.pos,f.vel,f.count,batch,mem->mass,mem->partial,nullptr);
    }
    if (f.cap > 0)
        exportSpray<<<blocks(f.cap),kThreads>>>(g,f.foamPos,f.foamVel,f.cap,mem->mass,out.spray,out.draws+4);
    check(cudaGetLastError(), "particle deposition");
    filterXY<<<dim3((g.nx+31)/32,(g.ny+15)/16,g.nz),dim3(32,8)>>>(g,mem->mass,mem->xy);
    filterZ<<<dim3(blocks(g.plane),(g.nz+kDepth-1)/kDepth),kThreads>>>(g,mem->mass,mem->xy,volume);
    check(cudaGetLastError(), "surface filtering");

    // The Z pass has finished reading XY, so reuse it for two compact height maps.
    findTop<<<blocks(cols),kThreads>>>(g,volume,mem->xy);
    blurTop<<<blocks(cols),kThreads>>>(g,mem->xy,mem->xy+cols);
    topSlope<<<blocks(cols),kThreads>>>(g,mem->xy+cols,out.sheet);
    if (compact) {
        if (!dots) exportWater<false,true><<<blocks(f.count),kThreads>>>(g,f.pos,f.vel,f.count,volume,out.points,out.draws);
    } else if (dots) exportWater<true><<<blocks(f.count),kThreads>>>(g,f.pos,f.vel,f.count,volume,out.points,out.draws);
    else exportWater<false><<<blocks(f.count),kThreads>>>(g,f.pos,f.vel,f.count,volume,out.points,out.draws);
    finalize<<<1,kThreads>>>(mem->partial,groups,f.count,dots,out.draws,mem->stats);
    check(cudaGetLastError(), "point export");
    if (pinnedStats)
        check(cudaMemcpyAsync(pinnedStats,mem->stats,sizeof(WaterStats),cudaMemcpyDeviceToHost),
              "statistics readback");
}

void surfaceDestroy(Surface& s) noexcept {
    if (auto* mem = static_cast<Storage*>(s.impl)) {
        if (mem->mass) cudaFree(mem->mass);
        if (mem->xy) cudaFree(mem->xy);
        if (mem->partial) cudaFree(mem->partial);
        if (mem->stats) cudaFree(mem->stats);
        delete mem;
        s.impl = nullptr;
    }
}
