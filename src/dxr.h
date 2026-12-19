#pragma once
#include <cstddef>

struct Dxr;
struct DxrParams {
    float eye[4],right[4],up[4],forward[4],projection[4],flow[4],sunDir[4];
    float prevEye[4],prevRight[4],prevUp[4],prevForward[4],prevProjection[4];
    unsigned width,height,spp,maxDepth,sequence,historyOK,lightMode,phase,sampleNumber;
    unsigned neural;
    float previousJitter[2]; // previous reservoir image offset, GL output pixels
};
static_assert(sizeof(DxrParams)==60*4);
// CUDA device pointers owned by the DXR context. Pitches are in bytes,
// with no gaps between slices. Reacquire after changing trace resolution.
struct DxrIO {
    void *volume{}, *sheet{}, *shafts{}, *sunlight{}, *info{}, *rgb{}, *sum{};
    size_t volumePitch{}, sheetPitch{}, shaftsPitch{}, sunlightPitch{}, outputPitch{};
    unsigned triangles{}, builds{};
    unsigned dlssFrames{},dlssResets{};
    bool rayReconstruction{};
    void *velocity{},*neural{};
    size_t velocityPitch{}, neuralPitch{};
    size_t bytes{};
};
Dxr* dxrCreate(int R,int light);
void dxrConfigure(Dxr*,int quality,bool rr,int outW,int outH,int& w,int& h);
void dxrDestroy(Dxr*) noexcept;
void dxrSize(Dxr*,int width,int height,int spp);
DxrIO dxrIO(Dxr*);
// CUDA writes inputs on the default stream. When this returns ownership
// of the inputs and the latest complete output passes back to CUDA.
void dxrRun(Dxr*,const DxrParams&,bool newMesh,bool newLight);
