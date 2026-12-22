#pragma once
#include <string>
#include "lighting.h"

struct Settings {
    int tier=5;                 // 1,2,3,4,5,8,10,12
    int fill=34;                // width in [18,56], steps of 2, 56=52% tank
    int gravity=100;            // percent [15,200]
    int foam=100;               // percent [0,200]
    float speed=1;              // speed multiplier 0.25,0.5,1,2 etc.
    bool collision=false,dots=false,playing=true,loop=true;
    bool balanced=false,fullscreen=false,turbo=false;
    float stride=1;             // physics step relative to the tier's normal one, 0 = 1/60 s
    bool spacetime=false;       // spatiotemporal FLIP, meant for long steps
    Lighting lighting;
    bool fast()const{return tier>=10 || (turbo && tier==8);}
};
inline const wchar_t* tierName(int r) {
    switch(r) {
        case 1:return L"Standard"; case 2:return L"Ultra"; case 3:return L"Extreme";
        case 4:return L"Overdrive"; case 5:return L"Unthinkable"; case 8:return L"Ludicrous";
        case 10:return L"Colossal"; case 12:return L"Singularity";
    } return L"";
}
struct Live {
    std::wstring gpu=L"CUDA device";
    std::wstring message;   // temporary status or error, empty normally
    unsigned count=0,spray=0;
    double fps=0,physicsMs=0,surfaceMs=0,renderMs=0,ratio=0,vramGiB=0;
};
enum class Action { Orbit, Consumed, Restart, Wave, Vortex, Home, Fullscreen };
// The application handles CUDA reset if tier, fill or collision changes, restarts,
// wave, home & toggling fullscreen. For fullscreen return Action::Fullscreen only.
// UI mutates all other Settings directly and manages its own popup/hover state.
// Returns Orbit for down outside UI (the app will then own drag/up).
class Overlay {
    struct Data;
    Data* d=nullptr;
public:
    Overlay();
    ~Overlay();
    void draw(int w,int h,float dpiScale,const Settings& opt,const Live& live,bool dirty);
    Action down(int x,int y,Settings& opt);   // raw window pixels, y down
    bool move(int x,int y,Settings& opt);     // true on any UI change, incl hover
    void up();                               // release slider/capture
    bool close();                            // true if dismissed a popup
    void settings();                         // toggle settings panel
    void lighting();                         // toggle lighting panel
};
