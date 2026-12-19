#pragma once
#include "lighting.h"
#include <string>
constexpr int StillSamples=25;
struct GLBuffers {
    unsigned volume=0, sheet=0, points=0, spray=0, draws=0;
};
struct Fluid;
struct View {
    Lighting lighting;
    bool traceReset=false;
    int width=0,height=0; // framebuffer dimensions in pixels
    float eye[3]{},right[3]{},up[3]{},forward[3]{};
    float focus=0,center[2]{}; // pixel units from bottom left
    float flow[4]{}; // mean X, mean Z, simulation time adjusted per gravity, energy
    float foam=1.f;
    bool dots=false;
    int sample=-1; // -1 regular, 0..24 paused refinement sample number
    const Fluid* fluid=nullptr; // borrowed only for the current frame
    float simulatedDelta=0;
};
struct Renderer { GLBuffers buffers; void* impl=nullptr; std::string traceProblem; double traceGiB=0; };
struct PathStats {
    unsigned triangles=0,builds=0,waterHits=0;
    double hardwareMiB=0;
    unsigned dlssFrames=0,dlssResets=0;
    bool rayReconstruction=false;
    double neuralMean=0,neuralMax=0;
    unsigned neuralBad=0;
    int width=0,height=0;
    int minSamples=0,maxSamples=0;
    unsigned water=0,temporal=0,spatial=0,selectedOld=0,selectedNeighbor=0,bad=0;
};
PathStats renderTraceStats(Renderer& r);
// Create GL buffers (RG8 volume, float4 sheet, two packed 12-byte point arrays,
// 8 uint32 GL_POINTS draw-indirect commands: water at offset 0, spray at 16).
// I'll register/map these with CUDA. Throw std::runtime_error with reasons.
void renderCreate(Renderer& r,int R,int maxCount,int cap);
void renderFrame(Renderer& r,const View& view,bool fresh); // fresh means new CUDA data in buffers
void renderDestroy(Renderer& r) noexcept;
