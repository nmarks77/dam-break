#pragma once

// Shared by the controls, renderer and test harness. Azimuth is measured
// from +Z towards +X. Angles are in degrees and intensities are percentages.
struct Lighting {
    int preset=1, azimuth=222, elevation=56, power=105, scatter=100;
    bool orbit=false;
    float fraction=0.f; // smoothly animate between whole-degree UI values
    bool pathTrace=false;
    int bounces=6;
    int traceScale=66; // percent of each screen dimension
    int spp=1;         // fresh paths per internal pixel per frame
    bool hardware=false; // RT cores for ReSTIR PT in Surface view
#ifdef DAM_ENABLE_DLSS
    static constexpr bool hasDLSS=true;
#else
    static constexpr bool hasDLSS=false;
#endif
    static constexpr int DLAA=4; // native resolution, with or without RR
    int dlss=0;          // 0 Off, 1 Quality, 2 Balanced, 3 Performance, 4 DLAA
    bool rr=false;       // Ray Reconstruction handles upscaling when needed
    void selectDLSS(int mode) {
        dlss=mode;
        if(!mode)rr=false;
    }
    void toggleRR() {
        rr=!rr;
        if(rr&&!dlss)dlss=1;
    }
    void select(int p) {
        // Presets and Reset preset affect only the source and atmosphere.
        Lighting defaults;
        defaults.pathTrace=pathTrace;
        defaults.bounces=bounces;
        defaults.traceScale=traceScale;
        defaults.spp=spp;
        defaults.hardware=hardware;
        defaults.dlss=dlss;
        defaults.rr=rr;
        *this=defaults;
        preset=p;
        if(p==2){azimuth=218;elevation=27;power=120;scatter=115;}
        if(p==3){azimuth=154;elevation=40;power=125;scatter=130;}
    }
};
