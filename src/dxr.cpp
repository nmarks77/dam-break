#include "dxr.h"
#include "ngx.h"
#include <chrono>
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

// The CUDA context is already associated with the WGL adapter. Select the
// exact same D3D device and share committed GPU buffers, never a host image.
// Only a single 32-bit primitive count crosses to the CPU for each rebuild.
namespace {
using Microsoft::WRL::ComPtr;
using Resource=ComPtr<ID3D12Resource>;
constexpr auto uav=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto shaderRead=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto asState=D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
constexpr auto writable=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
constexpr auto cpuWrite=D3D12_HEAP_TYPE_UPLOAD;
constexpr auto cpuRead=D3D12_HEAP_TYPE_READBACK;
constexpr auto gpu=D3D12_HEAP_TYPE_DEFAULT;
constexpr auto common=D3D12_RESOURCE_STATE_COMMON;

void check(HRESULT hr,const char* step){
    if(FAILED(hr)){
        char text[180];
        std::snprintf(text,sizeof text,"DXR %s (0x%08lx)",step,static_cast<unsigned long>(hr));
        throw std::runtime_error(text);
    }
}
void checkCuda(cudaError_t status,const char* step){
    if(status!=cudaSuccess){
        cudaGetLastError();
        throw std::runtime_error(std::string("DXR ")+step+" - "+cudaGetErrorString(status));
    }
}
struct Handle {
    HANDLE h=nullptr;
    Handle()=default;
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
    ~Handle(){if(h)CloseHandle(h);}
};
struct Buffer {
    Resource r;
    size_t bytes=0;
    ID3D12Resource* get()const{return r.Get();}
    D3D12_GPU_VIRTUAL_ADDRESS address()const{return r->GetGPUVirtualAddress();}
    void create(ID3D12Device* device,size_t size,D3D12_RESOURCE_STATES state,
                D3D12_RESOURCE_FLAGS flags=D3D12_RESOURCE_FLAG_NONE,
                D3D12_HEAP_TYPE heap=gpu,bool share=false){
        r.Reset();
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width=size;d.Height=1;d.DepthOrArraySize=1;d.MipLevels=1;
        d.SampleDesc.Count=1;d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;d.Flags=flags;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type=heap;hp.CreationNodeMask=hp.VisibleNodeMask=1;
        check(device->CreateCommittedResource(&hp,share?D3D12_HEAP_FLAG_SHARED:D3D12_HEAP_FLAG_NONE,
                    &d,state,nullptr,IID_PPV_ARGS(&r)),"buffer allocation");
        bytes=size_t(device->GetResourceAllocationInfo(0,1,&d).SizeInBytes);
    }
    void reserve(ID3D12Device* device,size_t size,D3D12_RESOURCE_STATES state){
        if(r&&r->GetDesc().Width>=size)return;
        // Modest headroom to avoid an allocation during each growing crest.
        create(device,((size+size/5+65535)/65536)*65536,state,writable);
    }
    void upload(const void* p,size_t size)const{
        void* data=nullptr;D3D12_RANGE empty{};
        check(r->Map(0,&empty,&data),"upload mapping");
        std::memcpy(data,p,size);
        D3D12_RANGE written{0,size};
        r->Unmap(0,&written);
    }
};
struct Shared : Buffer {
    cudaExternalMemory_t ext=nullptr;
    void* ptr=nullptr;
    Shared()=default;
    Shared(const Shared&)=delete;
    Shared& operator=(const Shared&)=delete;
    ~Shared(){clear();}
    void clear()noexcept{
        if(ptr)cudaFree(ptr);
        if(ext)cudaDestroyExternalMemory(ext);
        ptr=nullptr;ext=nullptr;r.Reset();bytes=0;
    }
    void allocate(ID3D12Device* device,size_t size,bool output){
        clear();
        create(device,size,common,output?writable:D3D12_RESOURCE_FLAG_NONE,gpu,true);
        Handle handle;
        check(device->CreateSharedHandle(get(),nullptr,GENERIC_ALL,nullptr,&handle.h),"GPU sharing");
        cudaExternalMemoryHandleDesc d{};
        d.type=cudaExternalMemoryHandleTypeD3D12Resource;
        d.handle.win32.handle=handle.h;
        d.flags=cudaExternalMemoryDedicated;
        d.size=bytes;
        checkCuda(cudaImportExternalMemory(&ext,&d),"CUDA import");
        cudaExternalMemoryBufferDesc b{};b.size=size;
        checkCuda(cudaExternalMemoryGetMappedBuffer(&ptr,ext,&b),"CUDA mapping");
    }
};
struct Texture {
    Resource tex;
    Shared shared;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout[6]{};
    unsigned levels=0;
    size_t allocation=0;
    size_t pitch()const{return layout[0].Footprint.RowPitch;}
    size_t bytes()const{return allocation+shared.bytes;}
    void create(ID3D12Device* device,D3D12_CPU_DESCRIPTOR_HANDLE dest,DXGI_FORMAT format,
                UINT width,UINT height,UINT depth=1,UINT mips=1){
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension=depth>1?D3D12_RESOURCE_DIMENSION_TEXTURE3D:D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width=width;desc.Height=height;desc.DepthOrArraySize=UINT16(depth);
        desc.MipLevels=UINT16(mips);desc.Format=format;desc.SampleDesc.Count=1;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type=gpu;hp.CreationNodeMask=hp.VisibleNodeMask=1;
        check(device->CreateCommittedResource(&hp,D3D12_HEAP_FLAG_NONE,&desc,shaderRead,nullptr,IID_PPV_ARGS(&tex)),
              "texture allocation");
        allocation=size_t(device->GetResourceAllocationInfo(0,1,&desc).SizeInBytes);
        device->CreateShaderResourceView(tex.Get(),nullptr,dest);
        levels=mips;
        device->GetCopyableFootprints(&desc,0,mips,0,layout,nullptr,nullptr,nullptr);
        size_t total=0;
        for(unsigned i=0;i<mips;++i){
            auto& fp=layout[i];
            fp.Footprint.RowPitch=UINT(pitch());
            fp.Offset=total;
            total+=pitch()*fp.Footprint.Height*fp.Footprint.Depth;
            total=(total+511)&~size_t(511);
        }
        shared.allocate(device,total,false);
    }
};
D3D12_SHADER_BYTECODE shader(int id){
    HMODULE module=GetModuleHandleW(nullptr);
    HRSRC res=FindResourceW(module,MAKEINTRESOURCEW(id),RT_RCDATA);
    HGLOBAL data=res?LoadResource(module,res):nullptr;
    const void* ptr=data?LockResource(data):nullptr;
    if(!ptr)throw std::runtime_error("DXR shader missing");
    return {ptr,SizeofResource(module,res)};
}
struct Pipeline {
    ComPtr<ID3D12RootSignature> signature;
    ComPtr<ID3D12PipelineState> pso;
    void create(ID3D12Device* device,int shaderID,bool mesh){
        // b0 root constants. The separate guide pass reads the ray-traced
        // reservoirs (u2..4), velocity (t5) and writes NGX inputs (u5..11).
        bool guides=shaderID==213;
        D3D12_DESCRIPTOR_RANGE ranges[]={
            {D3D12_DESCRIPTOR_RANGE_TYPE_SRV,mesh?1u:guides?6u:5u,0,0,0},
            {D3D12_DESCRIPTOR_RANGE_TYPE_UAV,mesh?2u:guides?12u:5u,0,0,0}
        };
        D3D12_ROOT_PARAMETER param[3]{};
        param[0].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        param[0].Constants={0,0,mesh?4u:60u};
        for(int i=0;i<2;++i){
            param[1+i].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            param[1+i].DescriptorTable={1,&ranges[i]};
        }
        D3D12_STATIC_SAMPLER_DESC sampler{};
        sampler.Filter=D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        sampler.AddressU=sampler.AddressV=sampler.AddressW=D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        sampler.MaxAnisotropy=1;sampler.ComparisonFunc=D3D12_COMPARISON_FUNC_ALWAYS;
        sampler.MaxLOD=D3D12_FLOAT32_MAX;
        D3D12_ROOT_SIGNATURE_DESC desc{3,param,1,&sampler,D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> code,diag;
        auto hr=D3D12SerializeRootSignature(&desc,D3D_ROOT_SIGNATURE_VERSION_1,&code,&diag);
        if(FAILED(hr)&&diag)throw std::runtime_error(static_cast<const char*>(diag->GetBufferPointer()));
        check(hr,"root signature encoding");
        check(device->CreateRootSignature(0,code->GetBufferPointer(),code->GetBufferSize(),
                  IID_PPV_ARGS(&signature)),"root signature creation");
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature=signature.Get();d.CS=shader(shaderID);
        check(device->CreateComputePipelineState(&d,IID_PPV_ARGS(&pso)),mesh?"mesher pipeline":"ray query pipeline");
    }
};
struct Surface2D {
    Resource tex;
    size_t bytes=0;
    void create(ID3D12Device* device,UINT w,UINT h,DXGI_FORMAT fmt,
                D3D12_CPU_DESCRIPTOR_HANDLE slot={}){
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;d.Width=w;d.Height=h;
        d.DepthOrArraySize=1;d.MipLevels=1;d.Format=fmt;
        d.SampleDesc.Count=1;d.Flags=writable;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type=gpu;hp.CreationNodeMask=hp.VisibleNodeMask=1;
        check(device->CreateCommittedResource(&hp,D3D12_HEAP_FLAG_NONE,&d,uav,nullptr,IID_PPV_ARGS(&tex)),
            "DLSS texture allocation");
        if(slot.ptr)device->CreateUnorderedAccessView(tex.Get(),nullptr,nullptr,slot);
        bytes=size_t(device->GetResourceAllocationInfo(0,1,&d).SizeInBytes);
    }
};
struct AiTargets {
    Texture velocity;
    Surface2D input[7],output;
    Shared transfer;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
    unsigned w=0,h=0,outW=0,outH=0,frames=0,resets=0;
    int quality=0;
    bool rr=false;
    std::chrono::steady_clock::time_point last{};
    size_t bytes()const{
        size_t n=velocity.bytes()+output.bytes+transfer.bytes;
        for(const auto& r:input)n+=r.bytes;
        return n;
    }
};
} // namespace

struct Dxr {
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> list;
    ComPtr<ID3D12DescriptorHeap> heap;
    Handle event;
    UINT64 serial=0;
    unsigned stride=0;
    Pipeline mesher,tracer,guides;
    std::unique_ptr<AiTargets> ai;
    std::unique_ptr<Ngx,decltype(&ngxDestroy)> ngx{nullptr,&ngxDestroy};
    Texture volume,sheet,shafts,sunlight;
    Buffer temporalInfo,temporalRgb;
    Shared info,rgb,sum;
    Buffer vertices,counter,zero,cpuCount,instances,bottom,top,scratch;
    UINT scale=0,width=0,height=0,capacity=0,triangles=0,builds=0;
    bool built=false;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu(unsigned slot)const{
        auto start=heap->GetCPUDescriptorHandleForHeapStart();start.ptr+=stride*slot;return start;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle(unsigned slot)const{
        auto start=heap->GetGPUDescriptorHandleForHeapStart();start.ptr+=stride*slot;return start;
    }
    void output(const Buffer& b,unsigned slot,UINT count,UINT element){
        D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
        desc.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;
        desc.Buffer.NumElements=count;
        desc.Buffer.StructureByteStride=element;
        if(!element){
            desc.Format=DXGI_FORMAT_R32_TYPELESS;
            desc.Buffer.Flags=D3D12_BUFFER_UAV_FLAG_RAW;
        }
        device->CreateUnorderedAccessView(b.get(),nullptr,&desc,cpu(slot));
    }
    void start(){
        check(allocator->Reset(),"allocator reset");
        check(list->Reset(allocator.Get(),nullptr),"command reset");
        ID3D12DescriptorHeap* heaps[]={heap.Get()};
        list->SetDescriptorHeaps(1,heaps);
    }
    void pipeline(const Pipeline& p,unsigned firstUav){
        list->SetComputeRootSignature(p.signature.Get());
        list->SetPipelineState(p.pso.Get());
        list->SetComputeRootDescriptorTable(1,gpuHandle(0));
        list->SetComputeRootDescriptorTable(2,gpuHandle(firstUav));
    }
    void finish(){
        check(list->Close(),"command list close");
        ID3D12CommandList* work[]={list.Get()};
        queue->ExecuteCommandLists(1,work);
        check(queue->Signal(fence.Get(),++serial),"fence signal");
        if(fence->GetCompletedValue()<serial){
            check(fence->SetEventOnCompletion(serial,event.h),"fence event");
            // A signalled removal fence may also mean the device was lost.
            if(WaitForSingleObject(event.h,INFINITE)!=WAIT_OBJECT_0)throw std::runtime_error("DXR fence failed");
        }
        if(fence->GetCompletedValue()==UINT64_MAX)check(device->GetDeviceRemovedReason(),"device removed");
    }
    void transition(ID3D12Resource* r,D3D12_RESOURCE_STATES before,D3D12_RESOURCE_STATES after){
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition={r,D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,before,after};
        list->ResourceBarrier(1,&barrier);
    }
    void barrier(){
        D3D12_RESOURCE_BARRIER b{};
        b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1,&b);
    }
    void copy(Texture& t){
        transition(t.tex.Get(),shaderRead,D3D12_RESOURCE_STATE_COPY_DEST);
        // Buffer resources promote to COPY_SOURCE, then decay to COMMON
        // when this submission completes. CUDA only touches COMMON buffers.
        for(unsigned i=0;i<t.levels;++i){
            D3D12_TEXTURE_COPY_LOCATION dst{},src{};
            dst.pResource=t.tex.Get();dst.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dst.SubresourceIndex=i;
            src.pResource=t.shared.get();src.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint=t.layout[i];
            list->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        }
        transition(t.tex.Get(),D3D12_RESOURCE_STATE_COPY_DEST,shaderRead);
    }
    void initialize(unsigned resolution,unsigned light){
        scale=resolution;
        int ordinal=0;cudaDeviceProp prop{};
        checkCuda(cudaGetDevice(&ordinal),"CUDA adapter");
        checkCuda(cudaGetDeviceProperties(&prop,ordinal),"CUDA adapter ID");
        ComPtr<IDXGIFactory4> factory;ComPtr<IDXGIAdapter1> adapter;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"DXGI factory");
        LUID luid{};
        static_assert(sizeof(luid)==sizeof(prop.luid));
        std::memcpy(&luid,prop.luid,sizeof luid);
        check(factory->EnumAdapterByLuid(luid,IID_PPV_ARGS(&adapter)),"CUDA adapter match");
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&device)),"D3D12 device");
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
        check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5,&options,sizeof options),"feature query");
        if(options.RaytracingTier<D3D12_RAYTRACING_TIER_1_1)
            throw std::runtime_error("This adapter lacks DXR 1.1 inline ray queries.");
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type=D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc,IID_PPV_ARGS(&queue)),"queue creation");
        check(device->CreateCommandAllocator(desc.Type,IID_PPV_ARGS(&allocator)),"allocator creation");
        check(device->CreateCommandList(0,desc.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&list)),"command list");
        check(list->Close(),"command list initialization");
        check(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)),"fence creation");
        event.h=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        if(!event.h)throw std::runtime_error("DXR fence event creation failed");
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type=D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;hd.NumDescriptors=20;
        hd.Flags=D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        check(device->CreateDescriptorHeap(&hd,IID_PPV_ARGS(&heap)),"descriptor allocation");
        stride=device->GetDescriptorHandleIncrementSize(hd.Type);
        auto d=device.Get();
        mesher.create(d,211,true);
        tracer.create(d,212,false);
        volume.create(d,cpu(0),DXGI_FORMAT_R8G8_UNORM,100*scale,52*scale,46*scale);
        sheet.create(d,cpu(1),DXGI_FORMAT_R32G32B32A32_FLOAT,100*scale,46*scale);
        shafts.create(d,cpu(2),DXGI_FORMAT_R16_FLOAT,200,104,92);
        sunlight.create(d,cpu(3),DXGI_FORMAT_R16_FLOAT,100*light,46*light,1,6);
        zero.create(d,4,D3D12_RESOURCE_STATE_GENERIC_READ,D3D12_RESOURCE_FLAG_NONE,cpuWrite);
        UINT empty=0;zero.upload(&empty,4);
        counter.create(d,4,common,writable);output(counter,19,1,0);
        cpuCount.create(d,4,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_FLAG_NONE,cpuRead);
        instances.create(d,sizeof(D3D12_RAYTRACING_INSTANCE_DESC),D3D12_RESOURCE_STATE_GENERIC_READ,
                         D3D12_RESOURCE_FLAG_NONE,cpuWrite);
        growMesh(scale*scale*40000);
    }
    void size(UINT w,UINT h){
        if(w==width&&h==height)return;
        if(!w||!h||size_t(w)*h>UINT_MAX/16)throw std::runtime_error("DXR dimensions out of range");
        width=height=0;
        temporalInfo.r.Reset();temporalRgb.r.Reset();
        info.clear();rgb.clear();sum.clear();
        auto d=device.Get();
        const UINT n=w*h;
        temporalInfo.create(d,n*16,common,writable);output(temporalInfo,6,n,16);
        temporalRgb.create(d,n*16,common,writable);output(temporalRgb,7,n,16);
        info.allocate(d,n*16,true);output(info,8,n,16);
        rgb.allocate(d,n*16,true);output(rgb,9,n,16);
        sum.allocate(d,n*16,true);output(sum,10,n,16);
        width=w;height=h;
    }
    void growMesh(UINT n){
        // Reject pathological sparse noise before allocating several GiB.
        // The caller can still use the volume renderer if the mesh is too big.
        if(n>16u*1024*1024)throw std::runtime_error("DXR water mesh exceeds 16M triangles");
        capacity=n;
        vertices.create(device.Get(),size_t(n)*36,common,writable);
        output(vertices,18,n*3,12);
    }
    void extract(){
        // Called with input texture copies recorded. On overflow, an atomic
        // count gives the precise capacity needed for a second dispatch.
        for(;;){
            list->CopyBufferRegion(counter.get(),0,zero.get(),0,4);
            transition(counter.get(),D3D12_RESOURCE_STATE_COPY_DEST,uav);
            pipeline(mesher,18);
            UINT limits[]{scale,capacity,0,0};
            list->SetComputeRoot32BitConstants(0,4,limits,0);
            list->Dispatch((100*scale+8)/8,(52*scale+8)/8,(46*scale+4)/4);
            transition(counter.get(),uav,D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition(vertices.get(),uav,shaderRead);
            list->CopyBufferRegion(cpuCount.get(),0,counter.get(),0,4);
            finish();
            D3D12_RANGE range{0,4},empty{};
            void* mapped=nullptr;
            check(cpuCount.get()->Map(0,&range,&mapped),"mesh count readback");
            std::memcpy(&triangles,mapped,4);
            cpuCount.get()->Unmap(0,&empty);
            if(!triangles)throw std::runtime_error("DXR surface was empty");
            if(triangles<=capacity)break;
            growMesh(triangles+triangles/4);
            start();
        }
    }
    void accelerate(bool fastTrace){
        // An updated wave may split, merge and change vertex count. Rebuild
        // both structures instead of refitting a no-longer-valid topology.
        D3D12_RAYTRACING_GEOMETRY_DESC geo{};
        geo.Type=D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        geo.Flags=D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
        geo.Triangles.VertexFormat=DXGI_FORMAT_R32G32B32_FLOAT;
        geo.Triangles.VertexBuffer={vertices.address(),12};
        geo.Triangles.VertexCount=3*triangles;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC blas{},tlas{};
        blas.Inputs.Type=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        blas.Inputs.Flags=fastTrace?D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE:
                                   D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
        blas.Inputs.NumDescs=1;
        blas.Inputs.DescsLayout=D3D12_ELEMENTS_LAYOUT_ARRAY;
        blas.Inputs.pGeometryDescs=&geo;
        tlas.Inputs.Type=D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        tlas.Inputs.NumDescs=1;tlas.Inputs.DescsLayout=D3D12_ELEMENTS_LAYOUT_ARRAY;
        tlas.Inputs.InstanceDescs=instances.address();
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO bi{},ti{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&blas.Inputs,&bi);
        device->GetRaytracingAccelerationStructurePrebuildInfo(&tlas.Inputs,&ti);
        if(!bi.ResultDataMaxSizeInBytes||!ti.ResultDataMaxSizeInBytes)
            throw std::runtime_error("DXR acceleration size unavailable");
        auto d=device.Get();
        bottom.reserve(d,bi.ResultDataMaxSizeInBytes,asState);
        top.reserve(d,ti.ResultDataMaxSizeInBytes,asState);
        scratch.reserve(d,std::max(bi.ScratchDataSizeInBytes,ti.ScratchDataSizeInBytes),uav);
        D3D12_RAYTRACING_INSTANCE_DESC instance{};
        instance.Transform[0][0]=instance.Transform[1][1]=instance.Transform[2][2]=1;
        instance.InstanceMask=0xff;
        instance.Flags=D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
        instance.AccelerationStructure=bottom.address();
        instances.upload(&instance,sizeof instance);
        blas.DestAccelerationStructureData=bottom.address();tlas.DestAccelerationStructureData=top.address();
        blas.ScratchAccelerationStructureData=tlas.ScratchAccelerationStructureData=scratch.address();
        list->BuildRaytracingAccelerationStructure(&blas,0,nullptr);
        barrier(); // BLAS readable and scratch safe for immediate reuse.
        list->BuildRaytracingAccelerationStructure(&tlas,0,nullptr);
        barrier();
        D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
        desc.ViewDimension=D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        desc.Shader4ComponentMapping=D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        desc.RaytracingAccelerationStructure.Location=top.address();
        device->CreateShaderResourceView(nullptr,&desc,cpu(4));
        ++builds;built=true;
    }
    void configure(int mode,bool rr,UINT outW,UINT outH,int& w,int& h){
        if(!mode){
            ngx.reset();ai.reset();return;
        }
        if(ai && ai->quality==mode&&ai->rr==rr&&ai->outW==outW&&ai->outH==outH){
            w=ai->w;h=ai->h;return;
        }
        auto d=device.Get();
        if(!ngx)ngx.reset(ngxCreate(d));
        if(!guides.pso)guides.create(d,213,false);
        unsigned iw=0,ih=0;
        ngxDimensions(ngx.get(),mode,rr,outW,outH,iw,ih);
        ai=std::make_unique<AiTargets>();
        auto& a=*ai;
        a.w=iw;a.h=ih;a.outW=outW;a.outH=outH;a.quality=mode;a.rr=rr;
        a.velocity.create(d,cpu(5),DXGI_FORMAT_R16G16B16A16_FLOAT,200,104,92);
        constexpr DXGI_FORMAT rgba=DXGI_FORMAT_R16G16B16A16_FLOAT;
        constexpr DXGI_FORMAT formats[]={rgba,DXGI_FORMAT_R32_FLOAT,DXGI_FORMAT_R16G16_FLOAT,
                                         rgba,rgba,rgba,DXGI_FORMAT_R32_FLOAT};
        for(int i=0;i<7;i++)a.input[i].create(d,iw,ih,formats[i],cpu(11+i));
        a.output.create(d,outW,outH,rgba);
        auto desc=a.output.tex->GetDesc();
        d->GetCopyableFootprints(&desc,0,1,0,&a.layout,nullptr,nullptr,nullptr);
        a.transfer.allocate(d,size_t(a.layout.Footprint.RowPitch)*outH,false);
        w=iw;h=ih;
    }
    void reconstruct(const DxrParams& p,const UINT* constants){
        auto& a=*ai;
        pipeline(guides,6);
        list->SetComputeRoot32BitConstants(0,60,constants,0);
        list->Dispatch((width+7)/8,(height+7)/8,1);
        for(auto& g:a.input)transition(g.tex.Get(),uav,shaderRead);
        NgxFrame f{};
        f.hdr=a.input[0].tex.Get();f.depth=a.input[1].tex.Get();f.motion=a.input[2].tex.Get();
        f.normal=a.input[3].tex.Get();f.diffuse=a.input[4].tex.Get();
        f.specular=a.input[5].tex.Get();f.hitDist=a.input[6].tex.Get();
        f.output=a.output.tex.Get();
        // Unjittered, row-vector, positive view Z. Projection includes the
        // off-center framing used by the native orbit camera.
        const float* axis[]={p.right,p.up,p.forward};
        for(int col=0;col<3;col++){
            for(int row=0;row<3;row++){
                f.worldToView[4*row+col]=axis[col][row];
                f.worldToView[12+col]-=p.eye[row]*axis[col][row];
            }
        }
        f.worldToView[15]=1.f;
        const float dx=p.prevRight[3],dy=p.prevUp[3];
        const float zScale=1.f/(1.f-.1f/65504.f);
        f.viewToClip[0]=2.f*p.eye[3]/a.outW;f.viewToClip[5]=2.f*p.eye[3]/a.outH;
        f.viewToClip[8]=2.f*(p.projection[0]-dx)/a.outW-1.f;
        f.viewToClip[9]=2.f*(p.projection[1]-dy)/a.outH-1.f;
        f.viewToClip[10]=zScale;f.viewToClip[11]=1.f;f.viewToClip[14]=-.1f*zScale;
        // NGX needs the movement of the projected image, expressed in
        // render pixels. Convert our bottom-up Y once for the D3D textures.
        f.jx= dx*float(width)/a.outW;
        f.jy=-dy*float(height)/a.outH;
        auto now=std::chrono::steady_clock::now();
        f.ms=a.frames?std::chrono::duration<float,std::milli>(now-a.last).count():16.67f;
        f.reset=!a.frames||!p.historyOK;
        ngxEvaluate(ngx.get(),list.Get(),f);
        for(auto& g:a.input)transition(g.tex.Get(),shaderRead,uav);
        transition(f.output,uav,D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION dst{},src{};
        src.pResource=f.output;src.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.pResource=a.transfer.get();dst.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint=a.layout;
        list->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        transition(f.output,D3D12_RESOURCE_STATE_COPY_SOURCE,uav);
        a.last=now;++a.frames;if(f.reset)++a.resets;
    }
    void run(DxrParams params,bool newMesh,bool newLight){
        if(!width||width!=params.width||height!=params.height||!params.spp||params.spp>32)
            throw std::runtime_error("Inconsistent DXR dispatch dimensions");
        checkCuda(cudaStreamSynchronize(nullptr),"input synchronization");
        newMesh|=!built;newLight|=!built;
        start();
        if(newLight){copy(shafts);copy(sunlight);}
        if(newMesh){
            copy(volume);copy(sheet);
            extract();
            start();
            accelerate(params.spp>=4);
        }
        if(ai&&(params.prevEye[3]>0||!ai->frames||!params.historyOK))copy(ai->velocity);
        pipeline(tracer,6);
        // All buffers are reset to COMMON by D3D12 at submission boundaries.
        // The history pair remains untouched until the last spatial pass.
        UINT constants[60]{};
        std::memcpy(constants,&params,sizeof params);
        list->SetComputeRoot32BitConstants(0,60,constants,0);
        for(UINT s=0;s<params.spp;++s){
            for(UINT phase=0;phase<2;++phase){
                UINT subpass[]={phase,s};
                list->SetComputeRoot32BitConstants(0,2,subpass,UINT(offsetof(DxrParams,phase)/4));
                list->Dispatch((width+7)/8,(height+7)/8,1);
                barrier();
            }
        }
        if(ai)reconstruct(params,constants);
        transition(info.get(),uav,common);
        transition(rgb.get(),uav,common);
        transition(sum.get(),uav,common);
        finish();
    }
};

Dxr* dxrCreate(int scale,int light){
    auto context=std::make_unique<Dxr>();
    context->initialize(scale,light);
    return context.release();
}
void dxrDestroy(Dxr* context)noexcept{delete context;}
void dxrConfigure(Dxr* context,int quality,bool rr,int outW,int outH,int& w,int& h){
    context->configure(quality,rr,outW,outH,w,h);
}
void dxrSize(Dxr* context,int width,int height,int){context->size(width,height);}
void dxrRun(Dxr* context,const DxrParams& params,bool newMesh,bool newLight){
    context->run(params,newMesh,newLight);
}
DxrIO dxrIO(Dxr* p){
    DxrIO io{};
    io.volume=p->volume.shared.ptr;io.sheet=p->sheet.shared.ptr;
    io.shafts=p->shafts.shared.ptr;io.sunlight=p->sunlight.shared.ptr;
    io.info=p->info.ptr;io.rgb=p->rgb.ptr;io.sum=p->sum.ptr;
    io.volumePitch=p->volume.pitch();io.sheetPitch=p->sheet.pitch();
    io.shaftsPitch=p->shafts.pitch();io.sunlightPitch=p->sunlight.pitch();
    io.outputPitch=p->width*16;
    io.triangles=p->triangles;io.builds=p->builds;
    io.bytes=p->volume.bytes()+p->sheet.bytes()+p->shafts.bytes()+p->sunlight.bytes()
        +p->temporalInfo.bytes+p->temporalRgb.bytes+p->info.bytes+p->rgb.bytes+p->sum.bytes
        +p->vertices.bytes+p->bottom.bytes+p->top.bytes+p->scratch.bytes
        +p->counter.bytes+p->cpuCount.bytes+p->instances.bytes+p->zero.bytes;
    if(p->ai){
        auto& a=*p->ai;
        io.velocity=a.velocity.shared.ptr;io.velocityPitch=a.velocity.pitch();
        io.neural=a.transfer.ptr;io.neuralPitch=a.layout.Footprint.RowPitch;
        io.dlssFrames=a.frames;io.dlssResets=a.resets;io.rayReconstruction=a.rr;
        io.bytes+=a.bytes();
    }
    return io;
}
