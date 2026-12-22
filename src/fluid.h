#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// All device pointers belong to the default CUDA stream on the current device.
// Functions throw std::runtime_error on CUDA errors. Cleanup must not throw.
struct Fluid {
    int R=0, count=0, maxCount=0, cap=0, frame=0;
    float4 *pos=nullptr,*vel=nullptr,*foamPos=nullptr,*foamVel=nullptr;
    void* impl=nullptr;
};
struct Forces {
    float dt=1.f/128, gravity=375.f;
    int wave=0;  // -1,0,+1
    bool splash=false;
    float x=0,z=0;
    int iterations=0;  // 0 = full, positive = explicit sweep count, -1 = Turbo
    float stride=1;    // dt relative to the tier's normal step, rescales per-step constants
    bool offsets=false;// sample every marker at its own time within the step
    bool follow=false; // move markers through the projected flow in short hops
};
void fluidCreate(Fluid& f, int R);
void fluidReset(Fluid& f, int width, bool collision);
// R10/R12 can deposit the visible water mass during the last FLIP pass.
struct SurfaceDeposit {
    unsigned* mass=nullptr;
    float3* partial=nullptr;
    int groupSize=0;
};
void fluidStep(Fluid& f, const Forces& forces, SurfaceDeposit deposit={});
// Device output, 200 x 104 x 92 RGBA16F texels, X fastest. Row pitch is
// in bytes. RGB = forward tank velocity per simulated second, A = local
// mass / rest mass (clamped). Sample at position / (100,52,46). Reset
// produces zero. Use zero elapsed simulation time for paused redraws.
void fluidExportVelocity(const Fluid& f, void* cudaDevicePtr, size_t rowPitchBytes);
void fluidDestroy(Fluid& f) noexcept;

// Rendering data supplied by mapped OpenGL buffers, allocated by the app.
struct FrameBuffers {
    unsigned char* volume;    // 100R * 52R * 46R * 2 bytes RG8, x fastest
    float4* sheet;            // 100R * 46R, height and derivatives
    unsigned* points;         // 2 uint32 per marker at R10/12, 3 otherwise
    unsigned* spray;          // 3 uint32 per droplet, cap
    unsigned* draws;          // 8 uint32, two GL DrawArraysIndirect commands, GL_POINTS
};
struct WaterStats {
    float centerX=0, centerZ=0, energy=0;  // average X,Z, min(1,rms speed/49)
    unsigned points=0, spray=0;
};
struct Surface { void* impl=nullptr; };
void surfaceCreate(Surface& s, int R);
SurfaceDeposit prepareDeposit(Surface& s, const Fluid& f);
void surfaceBuild(Surface& s, const Fluid& f, FrameBuffers out, bool dots, WaterStats* pinnedStats, bool deposited=false);
// Optionally enqueue tiny stats copy into pinnedStats on stream 0, valid after stream sync.
void surfaceDestroy(Surface& s) noexcept;
