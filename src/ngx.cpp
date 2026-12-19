#include "ngx.h"
#include <stdexcept>

#ifndef DAM_ENABLE_DLSS
namespace {
[[noreturn]] void unavailable(){
    throw std::runtime_error("DLSS support is disabled. Set DLSS_SDK and run build.cmd dlss.");
}
}
Ngx* ngxCreate(ID3D12Device*){unavailable();}
void ngxDestroy(Ngx*) noexcept{}
void ngxDimensions(Ngx*,int,bool,unsigned,unsigned,unsigned&,unsigned&){unavailable();}
void ngxEvaluate(Ngx*,ID3D12GraphicsCommandList*,const NgxFrame&){unavailable();}
#else
#include <windows.h>
#include <shlobj.h>
#include <d3d12.h>
#include <nvsdk_ngx_helpers_dlssd_d3d.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>

namespace {
// Stable identifier generated for this custom renderer. NGX uses its own
// default feature lookup (the application directory). No updater is invoked.
constexpr char projectId[]="1ed41b0f-9875-42e5-9501-2be168e7fa4b";
namespace fs=std::filesystem;

fs::path dataPath(){
    wchar_t local[MAX_PATH]{};
    auto prepare=[](const fs::path& root)->fs::path{
        if(root.empty())return {};
        auto dir=root/L"DamBreak"/L"NGX";
        std::error_code ec;
        fs::create_directories(dir,ec);
        if(ec)return {};
        // A directory can exist but deny writes to the current process.
        wchar_t probe[MAX_PATH]{};
        if(!GetTempFileNameW(dir.c_str(),L"ngx",0,probe))return {};
        DeleteFileW(probe);
        return dir;
    };
    if(SUCCEEDED(SHGetFolderPathW(nullptr,CSIDL_LOCAL_APPDATA,nullptr,SHGFP_TYPE_CURRENT,local))){
        auto p=prepare(local);
        if(!p.empty())return p;
    }
    std::error_code ec;
    auto p=prepare(fs::temp_directory_path(ec));
    if(p.empty())throw std::runtime_error("NGX needs writable app data or temporary storage.");
    return p;
}
void check(NVSDK_NGX_Result code,const char* op){
    if(!NVSDK_NGX_FAILED(code))return;
    const char* why="";
    switch(code){
        case NVSDK_NGX_Result_FAIL_FeatureNotSupported:why=" unsupported";break;
        case NVSDK_NGX_Result_FAIL_FeatureNotFound:why=" missing runtime";break;
        case NVSDK_NGX_Result_FAIL_OutOfDate:why=" update driver";break;
        case NVSDK_NGX_Result_FAIL_OutOfGPUMemory:why=" out of VRAM";break;
        case NVSDK_NGX_Result_FAIL_InvalidParameter:why=" invalid parameter";break;
        case NVSDK_NGX_Result_FAIL_UnsupportedInputFormat:why=" unsupported input format";break;
        case NVSDK_NGX_Result_FAIL_MissingInput:why=" missing input";break;
        case NVSDK_NGX_Result_FAIL_UnableToWriteToAppDataPath:why=" app data is read-only";break;
        default:break;
    }
    char s[128];
    std::snprintf(s,sizeof s,"%s%s (NGX 0x%08X)",op,why,unsigned(code));
    throw std::runtime_error(s);
}
NVSDK_NGX_PerfQuality_Value qualityMode(int quality){
    switch(quality){
        case 1:return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        case 2:return NVSDK_NGX_PerfQuality_Value_Balanced;
        case 3:return NVSDK_NGX_PerfQuality_Value_MaxPerf;
        case 4:return NVSDK_NGX_PerfQuality_Value_DLAA;
        default:throw std::runtime_error("Choose DLSS Quality, Balanced, Performance or DLAA.");
    }
}
void supported(NVSDK_NGX_Parameter* caps,bool rr){
    int available=0;
    auto status=caps->Get(rr?NVSDK_NGX_Parameter_SuperSamplingDenoising_Available:
                              NVSDK_NGX_Parameter_SuperSampling_Available,&available);
    if(!NVSDK_NGX_FAILED(status)&&available)return;
    int needsDriver=0,initResult=0;
    caps->Get(rr?NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver:
                 NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver,&needsDriver);
    if(needsDriver)throw std::runtime_error("DLSS requires a newer NVIDIA display driver.");
    caps->Get(rr?NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult:
                 NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult,&initResult);
    check(static_cast<NVSDK_NGX_Result>(initResult),rr?"DLSS RR support":"DLSS SR support");
    throw std::runtime_error(rr?"Ray Reconstruction unavailable. Check nvngx_dlssd.dll and driver.":
                                "Super Resolution unavailable. Check nvngx_dlss.dll and driver.");
}
}

struct Ngx {
    ID3D12Device* device{};
    fs::path path;
    NVSDK_NGX_Parameter *caps{},*params{};
    NVSDK_NGX_Handle* handle{};
    unsigned w{},h{},outW{},outH{};
    bool rr{};
    NVSDK_NGX_PerfQuality_Value mode{};
    void discard()noexcept{
        if(handle){NVSDK_NGX_D3D12_ReleaseFeature(handle);handle=nullptr;}
        if(params){NVSDK_NGX_D3D12_DestroyParameters(params);params=nullptr;}
        w=h=outW=outH=0;
    }
    ~Ngx(){
        discard();
        if(caps)NVSDK_NGX_D3D12_DestroyParameters(caps);
        if(device)NVSDK_NGX_D3D12_Shutdown1(device);
    }
    void createFeature(ID3D12GraphicsCommandList* list){
        const int flags=NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
                        NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                        NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
        if(rr){
            NVSDK_NGX_DLSSD_Create_Params d{};
            d.InWidth=w; d.InHeight=h; d.InTargetWidth=outW; d.InTargetHeight=outH;
            d.InPerfQualityValue=mode;
            d.InDenoiseMode=NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
            d.InRoughnessMode=NVSDK_NGX_DLSS_Roughness_Mode_Packed;
            d.InUseHWDepth=NVSDK_NGX_DLSS_Depth_Type_Linear;
            d.InFeatureCreateFlags=flags;
            check(NGX_D3D12_CREATE_DLSSD_EXT(list,1,1,&handle,params,&d),"DLSS RR creation");
        }else{
            NVSDK_NGX_DLSS_Create_Params d{};
            d.Feature={w,h,outW,outH,mode};
            d.InFeatureCreateFlags=flags;
            check(NGX_D3D12_CREATE_DLSS_EXT(list,1,1,&handle,params,&d),"DLSS SR creation");
        }
        if(!handle)throw std::runtime_error("NGX returned an empty feature.");
    }
};

Ngx* ngxCreate(ID3D12Device* device){
    if(!device)throw std::runtime_error("Missing D3D12 device for NGX.");
    auto n=std::make_unique<Ngx>();
    n->path=dataPath();
    check(NVSDK_NGX_D3D12_Init_with_ProjectID(projectId,NVSDK_NGX_ENGINE_TYPE_CUSTOM,
          "2.6.0",n->path.c_str(),device),"NGX initialization");
    n->device=device;
    check(NVSDK_NGX_D3D12_GetCapabilityParameters(&n->caps),"NGX capability query");
    return n.release();
}
void ngxDestroy(Ngx* n)noexcept{delete n;}

void ngxDimensions(Ngx* n,int quality,bool rr,unsigned outW,unsigned outH,
                   unsigned& inW,unsigned& inH){
    if(!n||!outW||!outH)throw std::runtime_error("Invalid DLSS output dimensions.");
    const auto mode=qualityMode(quality);
    if(n->outW!=outW||n->outH!=outH||n->mode!=mode||n->rr!=rr){
        supported(n->caps,rr);
        auto settings=rr?NGX_DLSSD_GET_OPTIMAL_SETTINGS:NGX_DLSS_GET_OPTIMAL_SETTINGS;
        unsigned w=0,h=0,minW=0,minH=0,maxW=0,maxH=0;
        float sharpness=0;
        check(settings(n->caps,outW,outH,mode,&w,&h,&maxW,&maxH,&minW,&minH,&sharpness),
              rr?"DLSS RR dimensions":"DLSS SR dimensions");
        if(!w||!h||w>outW||h>outH)throw std::runtime_error("Unsupported DLSS resolution.");
        if(quality==4 && (w!=outW||h!=outH))
            throw std::runtime_error("NGX did not return native resolution for DLAA.");
        n->discard();
        check(NVSDK_NGX_D3D12_AllocateParameters(&n->params),"NGX parameters");
        n->mode=mode;n->rr=rr;n->outW=outW;n->outH=outH;n->w=w;n->h=h;
    }
    inW=n->w;inH=n->h;
}
void ngxEvaluate(Ngx* n,ID3D12GraphicsCommandList* list,const NgxFrame& frame){
    if(!n||!n->params||!list)throw std::runtime_error("Missing DLSS configuration.");
    auto validate=[&](ID3D12Resource* p,unsigned w,unsigned h){
        if(!p)throw std::runtime_error("Missing DLSS input or output.");
        auto desc=p->GetDesc();
        if(desc.Dimension!=D3D12_RESOURCE_DIMENSION_TEXTURE2D||desc.Width!=w||desc.Height!=h)
            throw std::runtime_error("Unexpected DLSS texture dimensions.");
    };
    validate(frame.output,n->outW,n->outH);
    for(auto p:{frame.hdr,frame.depth,frame.motion})validate(p,n->w,n->h);
    if(n->rr)for(auto p:{frame.normal,frame.diffuse,frame.specular,frame.hitDist})validate(p,n->w,n->h);
    const bool first=!n->handle;
    if(first)n->createFeature(list);
    auto inputs=[&](auto& eval){
        eval.pInDepth=frame.depth;
        eval.pInMotionVectors=frame.motion;
        eval.InRenderSubrectDimensions={n->w,n->h};
        eval.InReset=first||frame.reset;
        eval.InJitterOffsetX=frame.jx;
        eval.InJitterOffsetY=frame.jy;
        eval.InMVScaleX=eval.InMVScaleY=1.f;
        eval.InPreExposure=eval.InExposureScale=1.f;
        eval.InFrameTimeDeltaInMsec=std::clamp(frame.ms,1.f,1000.f);
    };
    if(n->rr){
        // RR already performs upscaling. A second SR call would process the
        // same image twice and replace RR's temporal history.
        NVSDK_NGX_D3D12_DLSSD_Eval_Params eval{};
        inputs(eval);
        eval.pInColor=frame.hdr;eval.pInOutput=frame.output;
        eval.pInNormals=frame.normal;
        eval.pInDiffuseAlbedo=frame.diffuse;
        eval.pInSpecularAlbedo=frame.specular;
        eval.pInSpecularHitDistance=frame.hitDist;
        eval.pInWorldToViewMatrix=const_cast<float*>(frame.worldToView);
        eval.pInViewToClipMatrix=const_cast<float*>(frame.viewToClip);
        check(NGX_D3D12_EVALUATE_DLSSD_EXT(list,n->handle,n->params,&eval),"DLSS RR evaluation");
    }else{
        NVSDK_NGX_D3D12_DLSS_Eval_Params eval{};
        inputs(eval);
        eval.Feature.pInColor=frame.hdr;eval.Feature.pInOutput=frame.output;
        check(NGX_D3D12_EVALUATE_DLSS_EXT(list,n->handle,n->params,&eval),"DLSS SR evaluation");
    }
}
#endif
