// Dam Break HUD. Rasterize only the small control islands that have changed,
// then composite their premultiplied textures over the GL backbuffer.
#include "ui.h"
#include <windows.h>
#include <objidl.h>
#include <algorithm>
namespace Gdiplus { using std::min; using std::max; }
#include <gdiplus.h>
#include <gl/GL.h>
#include <cmath>
#include <cwchar>
#include <initializer_list>
#include <vector>

#pragma comment(lib, "gdiplus.lib")

namespace {
namespace g = Gdiplus;
using Pt = g::PointF;
using Col = unsigned;
constexpr Col ink=0xff172a43, muted=0xff526982, blue=0xff1065ed, white=0xffffffff;
constexpr Col stroke=0xffd2dfec, hover=0xffe2edff, tint=0xffedf3fc, purple=0xff4b35b9;
constexpr float rates[]={.125f,.25f,.5f,1.f,1.5f,2.f};
constexpr int tiers[]={1,2,3,4,5,8,10,12};
constexpr int bounceChoices[]={4,6,10};
constexpr int scaleChoices[]={50,66,100};
constexpr int sampleChoices[]={1,2,4,8,16,32};
constexpr const wchar_t* dlssChoices[]={L"Off",L"Quality",L"Balanced",L"Performance",L"DLAA"};
constexpr float toolbarW=498.f;
Col accent(int tier){
    switch(tier){
        case 12:return 0xff922177;
        case 10:return 0xff006d78;
        case 8:return purple;
        default:return blue;
    }
}
Col badgeTint(int tier){
    return tier==12?0xfff8dff2:tier==10?0xffd1f2f0:0xffe2dfff;
}
const wchar_t* speedLabel(float x) {
    if(x==.125f)return L"⅛×";
    if(x==.25f)return L"¼×";
    if(x==.5f)return L"½×";
    if(x==1.5f)return L"1.5×";
    return x>=2?L"2×":L"1×";
}
std::wstring digits(unsigned n){
    std::wstring s=std::to_wstring(n);
    for(int i=int(s.size())-3;i>0;i-=3)s.insert(i,1,L',');
    return s;
}
std::wstring num(double n,int precision=1){
    wchar_t buf[64];swprintf_s(buf,L"%.*f",precision,n);return buf;
}
enum Id {
    NoHit,PanelHit,Close,OpenQuality,OpenSettings,SurfaceMode,PointsMode,Full,
    Restart,Play,Speed,MakeWave,MakeVortex,Single,Twin,FullSolver,QuickSolver,FastSolver,
    Volume,Gravity,Foam,MaxFill,Loop,Camera,
    OpenLighting,Azimuth,Elevation,LightPower,LightScatter,LightOrbit,LightReset,
    PresetStart, PresetEnd=PresetStart+3,
    RealTimeMode, TraceMode,
    BounceStart, BounceEnd=BounceStart+2, ScaleStart, ScaleEnd=ScaleStart+2,
    SampleStart, SampleEnd=SampleStart+5, HardwareRTX,
    DLSSStart, DLSSEnd=DLSSStart+Lighting::DLAA, RayReconstruction,
    QualityStart=60,SpeedStart=80
};
static_assert(RayReconstruction<QualityStart,"Tracing controls overlap quality buttons");
enum Menu { Closed,Options,Speeds,Lamps };
struct Hit {
    int id=NoHit;
    float x=0,y=0,w=0,h=0;
    bool inside(float a,float b)const{return a>=x&&a<x+w&&b>=y&&b<y+h;}
};
struct Tile {
    GLuint id=0;
    int x=0,y=0,w=0,h=0;
    std::vector<unsigned> pixels;
    Tile()=default;
    Tile(const Tile&)=delete;
    ~Tile(){ if(id)glDeleteTextures(1,&id); }
    void upload(bool changed){
        if(!id){
            glGenTextures(1,&id);
            glBindTexture(GL_TEXTURE_2D,id);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,0x812F);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
            changed=true;
        }else glBindTexture(GL_TEXTURE_2D,id);
        if(changed)glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w,h,0,0x80E1,GL_UNSIGNED_BYTE,pixels.data());
        else glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,0x80E1,GL_UNSIGNED_BYTE,pixels.data());
    }
    void draw()const{
        if(!id)return;
        glBindTexture(GL_TEXTURE_2D,id);
        glBegin(GL_QUADS);
        glTexCoord2f(0,0);glVertex2i(x,y);
        glTexCoord2f(1,0);glVertex2i(x+w,y);
        glTexCoord2f(1,1);glVertex2i(x+w,y+h);
        glTexCoord2f(0,1);glVertex2i(x,y+h);
        glEnd();
    }
};

void roundRect(g::GraphicsPath& path,float x,float y,float w,float h,float r){
    float a=std::min(2*r,std::min(w,h));
    if(a<=0){path.AddRectangle(g::RectF(x,y,w,h));return;}
    path.AddArc(x,y,a,a,180.f,90.f);
    path.AddArc(x+w-a,y,a,a,270.f,90.f);
    path.AddArc(x+w-a,y+h-a,a,a,0.f,90.f);
    path.AddArc(x,y+h-a,a,a,90.f,90.f);
    path.CloseFigure();
}

struct Paint {
    g::Graphics& ctx;
    std::vector<Hit>& hits;
    float ox,oy,z;
    int hot;
    void area(int id,float x,float y,float w,float h) {
        hits.push_back({id,ox+x*z,oy+y*z,w*z,h*z});
    }
    void fill(g::GraphicsPath& p,Col c){
        g::SolidBrush b{g::Color(c)};ctx.FillPath(&b,&p);
    }
    void rect(float x,float y,float w,float h,float r,Col c) {
        if(w<=0||h<=0)return;
        g::GraphicsPath p;roundRect(p,x,y,w,h,r);fill(p,c);
    }
    void gradient(float x,float y,float w,float h,float r,Col a,Col b){
        g::LinearGradientBrush brush(Pt(x-2,y),Pt(x+w+2,y+h),g::Color(a),g::Color(b));
        g::GraphicsPath p;roundRect(p,x,y,w,h,r);ctx.FillPath(&brush,&p);
    }
    void plate(float x,float y,float w,float h,float r,Col face=0xf8ffffff) {
        for(int i=10;i>=1;--i){
            float s=float(i);
            rect(x-s*.74f,y+3-s*.6f,w+1.48f*s,h+1.5f*s,r+.75f*s,0x03142f57);
        }
        rect(x-0.5f,y-0.5f,w+1,h+1,r+.5f,0xd8ffffff);
        rect(x,y,w,h,r,face);
    }
    void dot(float x,float y,float r,Col c){
        g::SolidBrush b{g::Color(c)};ctx.FillEllipse(&b,x-r,y-r,2*r,2*r);
    }
    void outline(g::GraphicsPath& path,Col c,float weight=1.65f){
        g::Pen p(g::Color(c),weight);p.SetLineJoin(g::LineJoinRound);
        p.SetStartCap(g::LineCapRound);p.SetEndCap(g::LineCapRound);
        ctx.DrawPath(&p,&path);
    }
    void line(std::initializer_list<Pt> ps,Col c,float weight=1.65f){
        g::GraphicsPath path;path.AddLines(ps.begin(),int(ps.size()));outline(path,c,weight);
    }
    // Alignment 0 left, 1 center, 2 right. Ink is clipped to the label box.
    void label(float x,float y,float w,float h,const std::wstring& value,float size=13,Col c=ink,int align=0,bool bold=false,bool wrap=false){
        g::Font font(bold?L"Segoe UI Semibold":L"Segoe UI",size,g::FontStyleRegular,g::UnitPixel);
        g::SolidBrush b{g::Color(c)};
        g::StringFormat format(g::StringFormat::GenericTypographic());
        format.SetAlignment(static_cast<g::StringAlignment>(align));
        format.SetLineAlignment(g::StringAlignmentCenter);
        format.SetFormatFlags(wrap?g::StringFormatFlagsLineLimit:g::StringFormatFlagsNoWrap);
        format.SetTrimming(g::StringTrimmingEllipsisCharacter);
        ctx.DrawString(value.c_str(),int(value.size()),&font,g::RectF(x,y,w,h),&format,&b);
    }
    void button(int id,float x,float y,float w,float h,const wchar_t* text,bool active=false,float fs=12.5f){
        area(id,x,y,w,h);
        Col color=accent(id-QualityStart);
        rect(x,y,w,h,8,active?color:hot==id?hover:tint);
        label(x+2,y,w-4,h,text,fs,active?white:hot==id?color:ink,1,true);
    }
    void iconButton(int id,float x,float y,float w,float h,bool active=false){
        area(id,x,y,w,h);
        if(active||hot==id)rect(x,y,w,h,10,active?hover:0xffeef4fd);
    }
    void logo(){
        g::GraphicsPath p;
        p.AddBezier(2,24,7,10,17,4,28,6);p.AddBezier(28,6,33,7,37,10,39,14);
        p.AddBezier(39,14,33,10,27,10,22,13);p.AddBezier(22,13,16,17,12,25,2,24);fill(p,blue);
        p.Reset();p.AddBezier(2,28,15,29,18,17,28,15);p.AddBezier(28,15,33,14,37,16,40,19);
        p.AddBezier(40,19,33,16,28,20,24,25);p.AddBezier(24,25,16,34,8,35,2,28);fill(p,0xff247df5);
        p.Reset();p.AddBezier(14,35,25,34,28,20,40,23);p.AddBezier(40,23,34,24,32,32,25,35);
        p.AddBezier(25,35,21,37,17,36,14,35);fill(p,0xff65a5fc);
    }
    void waves(float x,float y,Col c){
        for(int j=0;j<3;j++){
            float row=y+5*j;
            g::GraphicsPath path;
            for(int i=0;i<2;i++){
                float sx=x+i*8;
                path.AddBezier(sx,row,sx+2,row+3,sx+5,row-3,sx+8,row);
            }
            outline(path,c,1.45f);
        }
    }
    void vortex(float x,float y,Col c){
        g::GraphicsPath spiral;
        Pt pts[65];
        for(int i=0;i<=64;++i){
            float t=i/64.f,a=11.9f*t-1.2f,r=10.3f-9.7f*t;
            pts[i]=Pt(x+r*std::cos(a),y+r*std::sin(a));
        }
        spiral.AddLines(pts,65);
        outline(spiral,c,1.65f);
    }
    void gear(float x,float y,Col c){
        for(int i=0;i<2;i++){
            float row=y+i*9,s=x+6+i*6;
            line({{x,row},{s-2.5f,row}},c);
            line({{s+2.5f,row},{x+18,row}},c);
            g::GraphicsPath p;p.AddEllipse(s-2.4f,row-2.4f,4.8f,4.8f);outline(p,c,1.6f);
        }
    }
    void chevron(float x,float y,Col c){
        line({{x-4,y-2},{x,y+2},{x+4,y-2}},c,1.5f);
    }
};

template<class F>
void paint(Tile& tile,std::vector<Hit>& hits,int hot,float x,float y,float w,float h,float z,F draw){
    constexpr float pad=15;
    int tw=int(std::ceil((w+2*pad)*z)),th=int(std::ceil((h+2*pad)*z));
    const bool changed=tw!=tile.w||th!=tile.h;
    tile.x=int(std::round((x-pad)*z));tile.y=int(std::round((y-pad)*z));
    tile.w=tw;tile.h=th;
    tile.pixels.resize(size_t(tw)*th);
    {
        g::Bitmap img(tw,th,tw*4,PixelFormat32bppPARGB,reinterpret_cast<BYTE*>(tile.pixels.data()));
        g::Graphics ctx(&img);
        ctx.Clear(g::Color(0,0,0,0));
        ctx.SetPageUnit(g::UnitPixel);
        ctx.SetSmoothingMode(g::SmoothingModeAntiAlias);
        ctx.SetTextRenderingHint(g::TextRenderingHintAntiAliasGridFit);
        ctx.ScaleTransform(z,z);ctx.TranslateTransform(pad,pad);
        Paint p{ctx,hits,tile.x+pad*z,tile.y+pad*z,z,hot};
        draw(p);
    }
    tile.upload(changed);
}

void header(Paint& p,const Settings& opt,const Live& live,bool compact){
    if(opt.lighting.preset>=2)p.rect(-9,-5,compact?216.f:291.f,58,14,0xe8f5faff);
    p.logo();
    p.label(52,-2,129,30,L"Dam Break",24,ink,0,true);
    if(!compact){
        float size=opt.fast()?85.f:opt.balanced?74.f:51.f;
        p.rect(188,4,size,20,7,opt.fast()?badgeTint(opt.tier):0xffd9e9fb);
        p.label(188,4,size,20,opt.fast()?L"CUDA Turbo":opt.balanced?L"Balanced":L"CUDA",11,opt.fast()?accent(opt.tier):0xff195db6,1,true);
    }
    std::wstring fps=opt.playing?(live.fps>.01?num(live.fps,live.fps<10?1:0)+L" fps":L"Running"):L"Paused";
    p.label(53,28,compact?151.f:228.f,20,digits(live.count)+(compact?L"  ·  ":L" particles   ·   ")+fps,12.5f,muted);
}

void lightButton(Paint& p,float width,const Lighting& light,bool active,bool tracing){
    const int preset=light.preset,spp=light.spp;
    const bool hardware=light.hardware;
    const bool wide=width>44;
    const bool dlss=Lighting::hasDLSS&&hardware&&light.dlss>0;
    const wchar_t* mode=hardware?(wide?L"DXR PT":L"DXR"):(wide?L"ReSTIR PT":L"PT");
    if(dlss){
        if(light.dlss==Lighting::DLAA)mode=light.rr?(wide?L"DLAA + RR":L"AA+RR"):L"DLAA";
        else mode=light.rr?(wide?L"DLSS RR":L"RR"):(wide?L"DLSS SR":L"DLSS");
    }
    const bool hoverLight=active||p.hot==OpenLighting;
    p.area(OpenLighting,0,0,width,44);
    p.plate(0,wide?3.f:0.f,width,wide?38.f:44.f,12);
    if(tracing)p.gradient(0,wide?3.f:0.f,width,wide?38.f:44.f,12,0xff172f59,hardware?0xff00775f:0xff146984);
    if(hoverLight)p.rect(0,wide?3.f:0.f,width,wide?38.f:44.f,12,tracing?0x23ffffff:hover);
    if(tracing&&!wide){
        p.label(0,3,width,19,mode,12,white,1,true);
        p.label(0,21,width,18,std::to_wstring(spp)+L" SPP",10.5f,0xffd6f7ff,1,true);
        return;
    }
    const Col sun=tracing?(preset==2?0xffffc789:0xffb8f2ff):
        preset==0?muted:preset==3?0xff4e52bf:preset==2?0xffce541c:0xffc57605;
    if(preset==3){
        g::GraphicsPath arc;
        arc.AddBezier(25.f,13.5f,13.f,12.8f,11.f,30.f,23.f,30.6f);
        arc.AddBezier(23.f,30.6f,27.f,30.7f,30.f,28.2f,31.f,25.f);
        arc.AddBezier(31.f,25.f,22.f,26.f,19.9f,18.7f,25.f,13.5f);
        p.outline(arc,sun);
        p.dot(29,17,1.45f,sun);
    }else{
        g::GraphicsPath disk;
        disk.AddEllipse(17.3f,17.3f,9.4f,9.4f);
        p.outline(disk,sun);
        for(int i=0;i<8;++i){
            const float u=std::cos(i*.78539816f),v=std::sin(i*.78539816f);
            p.line({{22+7.3f*u,22+7.3f*v},{22+10.f*u,22+10.f*v}},sun,1.65f);
        }
    }
    if(wide)p.label(36,2,68,40,tracing?mode:L"Lighting",13,tracing?white:hoverLight?blue:ink,1,true);
    if(tracing&&wide){
        p.rect(109,11,49,22,7,0x2fffffff);
        p.label(109,11,49,22,std::to_wstring(spp)+L" SPP",11.5f,0xffd6f7ff,1,true);
    }
}

void topTools(Paint& p,const Settings& opt,bool settings){
    p.area(PanelHit,0,0,412,44);
    p.area(OpenQuality,0,2,138,40);
    p.plate(0,3,138,38,12);
    bool high=opt.tier>=5;
    if(high){
        Col start=0xff173367,end=0xff116ee8;
        switch(opt.tier){
            case 8:start=0xff25175b;end=0xff6151dd;break;
            case 10:start=0xff083956;end=0xff00818a;break;
            case 12:start=0xff381952;end=0xffaa2887;break;
        }
        p.gradient(0,3,138,38,12,start,end);
        if(p.hot==OpenQuality||settings)p.rect(0,3,138,38,12,0x23ffffff);
    }else if(p.hot==OpenQuality||settings)p.rect(0,3,138,38,12,hover);
    Col fg=high?white:0xff1654a7,icon=opt.tier==12?0xffffc5ef:high?0xffa6efff:fg;
    p.line({{11,18},{19,14},{27,18},{19,22},{11,18}},icon,1.4f);
    p.line({{11,22},{19,26},{27,22}},icon,1.4f);
    p.line({{11,26},{19,30},{27,26}},icon,1.4f);
    p.label(31,2,85,40,tierName(opt.tier),13,fg,1,true);p.chevron(124,22,fg);
    p.rect(150,0,206,44,14,0xffdbe4ee);
    for(int i=0;i<2;i++){
        int id=i?PointsMode:SurfaceMode;
        float x=154.f+i*100;
        bool active=opt.dots==bool(i);
        Col color=active?blue:p.hot==id?0xff234f8c:muted;
        p.area(id,x,4,98,36);
        if(active){p.rect(x,5,98,36,10,0x10132c54);p.rect(x,4,98,36,10,white);}
        else if(p.hot==id)p.rect(x,4,98,36,10,0x60ffffff);
        if(i){
            for(int a=0;a<3;a++)for(int b=0;b<3;b++)p.dot(x+14+a*5.5f,16.5f+5.5f*b,1.45f,color);
        }else p.waves(x+12,17,color);
        p.label(x+31,4,61,36,i?L"Particles":L"Surface",13,color,1,true);
    }
    p.plate(368,0,44,44,13);p.iconButton(Full,368,0,44,44);
    for(int a:{-1,1})for(int b:{-1,1}){
        float edge=opt.fullscreen?4.f:8.f,leg=opt.fullscreen?8.f:3.f;
        p.line({{390+leg*a,22+edge*b},{390+edge*a,22+edge*b},{390+edge*a,22+leg*b}},p.hot==Full?blue:ink);
    }
}

void toolbar(Paint& p,const Settings& opt,Menu menu,bool hint){
    p.plate(0,0,toolbarW,62,21);p.area(PanelHit,0,0,toolbarW,62);
    p.iconButton(Restart,11,11,39,40);
    g::GraphicsPath path;path.AddArc(23.f,23.5f,15.f,15.f,210.f,306.f);
    p.outline(path,p.hot==Restart?blue:ink);
    p.line({{23,22.8f},{23,28},{28.2f,28}},p.hot==Restart?blue:ink);
    p.area(Play,56,8,46,46);
    p.dot(79,33,22,0x18125abe);p.dot(79,31,21.5f,p.hot==Play?0xff0053d6:blue);
    if(opt.playing){
        p.rect(73,24,4.2f,14,1,white);p.rect(80.8f,24,4.2f,14,1,white);
    }else{
        Pt tri[]={{74,23},{86,31},{74,39}};path.Reset();path.AddPolygon(tri,3);p.fill(path,white);
    }
    p.iconButton(Speed,109,11,70,40,menu==Speeds);
    Col fg=p.hot==Speed||menu==Speeds?blue:ink;
    p.label(113,11,40,40,speedLabel(opt.speed),14,fg,1,true);p.chevron(160,31,fg);
    p.rect(189,19,1,24,0,stroke);p.rect(435,19,1,24,0,stroke);
    p.iconButton(MakeWave,198,11,120,40);fg=p.hot==MakeWave?blue:ink;
    path.Reset();path.AddBezier(209,37,216,36,213,25,221,24);
    path.AddBezier(221,24,225,23,227,25,228,28);
    path.AddBezier(228,28,226,27,223,27,222,29);
    path.AddBezier(222,29,221,32,224,34,227,34);p.outline(path,fg);
    path.Reset();path.AddBezier(209,37,215,42,221,32,228,37);p.outline(path,fg);
    p.label(235,11,78,40,L"Make wave",14,fg,1,true);
    p.iconButton(MakeVortex,322,11,104,40);fg=p.hot==MakeVortex?blue:ink;
    p.vortex(342,31,fg);
    p.label(359,11,61,40,L"Vortex",14,fg,1,true);
    p.iconButton(OpenSettings,445,11,41,40,menu==Options);
    p.gear(456,26.5f,p.hot==OpenSettings||menu==Options?blue:ink);
    if(hint){
        if(opt.lighting.preset>=2)p.rect(80,72,338,24,12,0xe8f5faff);
        p.label(82,74,346,20,L"Drag to orbit    ·    Scroll to zoom    ·    Click to splash",12,muted,1);
        path.Reset();roundRect(path,94,77,9,14,4.5f);p.outline(path,muted,1.1f);
        p.line({{98.5f,80},{98.5f,83}},muted,1.15f);
    }
}

constexpr float panelW=352.f,panelH=532.f;
void slider(Paint& p,int id,float y,const wchar_t* title,const std::wstring& s,float t){
    p.label(19,y,152,22,title,13,ink,0,true);
    p.label(249,y,83,22,s,12.5f,muted,2,true);
    const float Y=y+34, start=26, span=300;
    t=std::clamp(t,0.f,1.f);
    p.rect(start,Y-2,span,4,2,stroke);
    p.rect(start,Y-2,span*t,4,2,blue);
    float knob=start+span*t;
    p.dot(knob,Y+1,8.4f,0x2018355c);
    p.dot(knob,Y,p.hot==id?9:8,white);
    p.dot(knob,Y,p.hot==id?7.6f:6.6f,blue);
    p.area(id,start-8,Y-11,span+16,22);
}
// Miniature horizons make the four environments easy to recognize at a glance.
void lightPreset(Paint& p,int i,bool selected){
    static constexpr const wchar_t* names[]={L"Studio",L"Daylight",L"Sunset",L"Moonlight"};
    static constexpr Col sky[]={0xff8ea4c4,0xff368ce0,0xff8c528a,0xff14214b};
    static constexpr Col horizon[]={0xffe6f3ff,0xffc8f1ff,0xffffaa55,0xff5879ba};
    static constexpr Col water[]={0xff729fbb,0xff0c8aba,0xff79446a,0xff1c3571};
    const float x=18.f+i*80;
    const int id=PresetStart+i;
    p.area(id,x,49,76,66);
    p.rect(x,49,76,66,10,selected?blue:p.hot==id?hover:tint);
    auto saved=p.ctx.Save();
    g::GraphicsPath frame;
    roundRect(frame,x+3,52,70,37,7);
    p.ctx.SetClip(&frame);
    g::LinearGradientBrush gradient(Pt(x,51),Pt(x,78),g::Color(sky[i]),g::Color(horizon[i]));
    p.ctx.FillRectangle(&gradient,x+2,51.f,72.f,26.f);
    const float sunX=x+(i==2?46.f:35.f);
    if(i==0){
        p.rect(x+16,58,23,9,2,0xf0ffffff);
        p.rect(x+43,58,15,9,2,0xbfffffff);
    }else{
        p.dot(sunX,i==2?74.f:64.f,i==2?8.8f:6.2f,i==3?0xffd4edff:0xfffff4c0);
        if(i==3){
            p.dot(sunX+3,62,5.9f,0xff2c406e);
            p.dot(x+55,64,1,white);p.dot(x+15,60,.8f,white);p.dot(x+22,69,.6f,white);
        }
    }
    p.rect(x+2,76,72,15,0,water[i]);
    for(int n=0;n<4;++n){
        const float half=9.f-1.65f*n,center=sunX+(n%2?1.8f:-1.8f);
        p.rect(center-half,77.3f+n*3.1f,2*half,1.25f,.55f,i==2?0xffffbe68:0xbde9fcff);
    }
    p.ctx.Restore(saved);
    p.label(x+1,89,74,24,names[i],12,selected?white:p.hot==id?blue:ink,1,true);
}
// Keep the active renderer and quality controls in the lighting panel.
// In short windows tighten the spaces between sliders before scaling text.
struct LampLayout {
    float top, height, zoom, gap;
    LampLayout(const Settings& opt,float room){
        constexpr float traceHeight=190.f,dlssHeight=Lighting::hasDLSS?102.f:0.f;
        constexpr float maxHeight=traceHeight+dlssHeight;
        const float controls=traceHeight+(opt.lighting.hardware?dlssHeight:0.f);
        const bool compact=room<424.f+maxHeight;
        gap=compact?46.f:54.f;
        top=!opt.lighting.preset?184.f:compact?384.f:424.f;
        height=top+(opt.dots?72.f:opt.lighting.pathTrace?controls:46.f);
        // Keep the hardware switch under the pointer when toggling it.
        zoom=std::min(1.f,room/(top+maxHeight));
    }
};
void rendererControls(Paint& p,const Settings& opt,float y){
    const auto& light=opt.lighting;
    const bool tracing=light.pathTrace&&!opt.dots;
    p.rect(18,y-12,316,1,0,stroke);
    p.label(19,y,68,30,L"Renderer",13,ink,0,true);
    p.rect(89,y+5,20,20,5,tint);
    p.label(89,y+5,20,20,L"J",11.5f,muted,1,true);
    p.button(RealTimeMode,134,y,97,30,L"Real-time",!tracing);
    p.button(TraceMode,237,y,97,30,L"ReSTIR PT",tracing);
    if(opt.dots){
        p.label(18,y+35,316,23,L"ReSTIR PT opens Surface view.",12.5f,muted,1);
    }else if(tracing){
        p.label(19,y+36,109,30,L"Max bounces",13,ink,0,true);
        p.label(19,y+72,109,30,L"Trace resolution",13,ink,0,true);
        const bool automatic=Lighting::hasDLSS&&light.hardware&&light.dlss>0;
        for(int i=0;i<3;++i){
            float x=134.f+68*i;
            auto count=std::to_wstring(bounceChoices[i]);
            p.button(BounceStart+i,x,y+36,64,30,count.c_str(),light.bounces==bounceChoices[i]);
            if(!automatic){
                auto scale=std::to_wstring(scaleChoices[i])+L"%";
                p.button(ScaleStart+i,x,y+72,64,30,scale.c_str(),light.traceScale==scaleChoices[i]);
            }
        }
        if(automatic){
            const std::wstring resolution=light.dlss==Lighting::DLAA?L"Native  \u00b7  100%":
                std::wstring(L"Auto  \u00b7  DLSS ")+dlssChoices[light.dlss];
            p.label(134,y+72,199,30,resolution,12.5f,0xff00775f,2,true);
        }
        p.label(19,y+108,112,30,L"Samples per pixel",12.5f,ink,0,true);
        for(int i=0;i<6;++i){
            const int spp=sampleChoices[i];
            p.button(SampleStart+i,134.f+34*i,y+108,30,30,std::to_wstring(spp).c_str(),light.spp==spp);
        }
        const float row=y+144;
        p.area(HardwareRTX,18,row,316,30);
        p.label(19,row,96,30,L"Hardware DXR",13,p.hot==HardwareRTX?blue:ink,0,true);
        p.rect(116,row+5,20,20,5,tint);
        p.label(116,row+5,20,20,L"X",11.5f,muted,1,true);
        p.label(145,row,143,30,light.hardware?L"RT cores":L"Compute",12,light.hardware?0xff00775f:muted,2,true);
        p.rect(298,row+5,36,20,10,light.hardware?0xff00775f:0xffbfcede);
        p.dot(light.hardware?324:308,row+15,7.8f,white);
        if(Lighting::hasDLSS&&light.hardware){
            p.rect(18,y+178,316,1,0,stroke);
            p.label(19,y+180,90,30,L"DLSS / DLAA",13,ink,0,true);
            p.rect(107,y+185,20,20,5,tint);
            p.label(107,y+185,20,20,L"D",11.5f,muted,1,true);
            constexpr float width[]={36,60,69,88,47};
            float left=18;
            for(int i=0;i<=Lighting::DLAA;++i){
                p.button(DLSSStart+i,left,y+210,width[i],30,dlssChoices[i],light.dlss==i,12.f);
                left+=width[i]+4;
            }
            const float rrRow=y+246;
            p.area(RayReconstruction,18,rrRow,316,30);
            p.label(19,rrRow,174,30,L"DLSS Ray Reconstruction",13,p.hot==RayReconstruction?blue:ink,0,true);
            p.rect(182,rrRow+5,20,20,5,tint);
            p.label(182,rrRow+5,20,20,L"N",11.5f,muted,1,true);
            p.rect(298,rrRow+5,36,20,10,light.rr?0xff00775f:0xffbfcede);
            p.dot(light.rr?324:308,rrRow+15,7.8f,white);
        }
    }
}
void lightingBox(Paint& p,const Settings& opt,const LampLayout& layout){
    const Lighting& light=opt.lighting;
    const float h=layout.height;
    p.plate(0,0,panelW,h,19,0xfcffffff);p.area(PanelHit,0,0,panelW,h);
    p.label(18,12,118,26,L"Lighting",17,ink,0,true);
    p.label(140,13,124,24,L"Cycle presets",12,muted,2);
    p.rect(271,15,20,20,5,tint);
    p.label(271,15,20,20,L"G",11.5f,muted,1,true);
    p.iconButton(Close,305,10,30,30);
    p.line({{315,20},{325,30}},muted);p.line({{325,20},{315,30}},muted);
    for(int i=0;i<4;++i)lightPreset(p,i,i==light.preset);
    p.rect(18,131,316,1,0,stroke);
    rendererControls(p,opt,layout.top);
    if(!light.preset){
        p.label(18,136,316,28,L"Studio uses the original fixed lighting.",12.5f,muted,1);
        return;
    }
    const float y=layout.gap<54.f?134.f:142.f;
    slider(p,Azimuth,y,L"Azimuth",std::to_wstring(light.azimuth)+L"\u00b0",light.azimuth/360.f);
    slider(p,Elevation,y+layout.gap,L"Elevation",std::to_wstring(light.elevation)+L"\u00b0",(light.elevation-15)/75.f);
    slider(p,LightPower,y+2*layout.gap,L"Light intensity",std::to_wstring(light.power)+L"%",light.power/200.f);
    slider(p,LightScatter,y+3*layout.gap,L"Water scattering",std::to_wstring(light.scatter)+L"%",light.scatter/200.f);
    const float row=layout.top-54;
    p.rect(18,row-10,316,1,0,stroke);
    p.area(LightOrbit,18,row,160,32);
    p.label(19,row,103,32,L"Auto orbit",13,p.hot==LightOrbit?blue:ink,0,true);
    p.rect(136,row+6,36,20,10,light.orbit?blue:0xffbfcede);
    p.dot(light.orbit?162:146,row+16,7.8f,white);
    p.button(LightReset,216,row,118,32,L"Reset preset");
}
void settingsBox(Paint& p,const Settings& opt,const Live& live){
    p.plate(0,0,panelW,panelH,19,0xfcffffff);p.area(PanelHit,0,0,panelW,panelH);
    p.label(18,12,220,26,L"Simulation",17,ink,0,true);
    p.iconButton(Close,305,10,30,30);
    p.line({{315,20},{325,30}},muted);p.line({{325,20},{315,30}},muted);
    p.label(19,45,89,18,L"Quality",13,ink,0,true);
    const unsigned n=opt.fill*48u*46*opt.tier*opt.tier*opt.tier;
    p.label(100,45,233,18,digits(n)+L" particles",12,muted,2);
    int i=0;
    for(int r:tiers){
        p.button(QualityStart+r,18.f+(i%4)*80,71.f+(i/4)*35,76,30,tierName(r),opt.tier==r,11.5f);
        ++i;
    }
    p.label(19,149,108,29,L"Release",13,ink,0,true);
    p.button(Single,134,149,97,29,L"Single",!opt.collision);
    p.button(Twin,237,149,97,29,L"Collision",opt.collision);
    p.label(19,185,87,29,L"Solver",13,ink,0,true);
    if(opt.tier>=10){
        // Status text only. These tiers have no alternative solver.
        p.dot(259,199.5f,3.25f,accent(opt.tier));
        p.label(268,185,65,29,L"Turbo only",12.5f,accent(opt.tier),2,true);
    }else if(opt.tier==8){
        p.button(FullSolver,112,185,60,29,L"Full",!opt.balanced&&!opt.fast());
        p.button(QuickSolver,178,185,83,29,L"Balanced",opt.balanced&&!opt.fast());
        p.button(FastSolver,267,185,67,29,L"Turbo",opt.fast());
    }else{
        p.button(FullSolver,134,185,97,29,L"Full",!opt.balanced);
        p.button(QuickSolver,237,185,97,29,L"Balanced",opt.balanced);
    }
    slider(p,Volume,224,L"Water volume",num(opt.fill*48./52.,0)+L"%",(opt.fill-18)/38.f);
    p.button(MaxFill,224,225,49,21,L"Max",opt.fill==56,11.5f);
    slider(p,Gravity,271,L"Gravity",num(opt.gravity*.01,2)+L" g",(opt.gravity-15)/185.f);
    slider(p,Foam,318,L"Foam",std::to_wstring(opt.foam)+L"%",opt.foam/200.f);
    p.area(Loop,18,367,160,30);
    p.label(19,367,113,30,L"Loop dam break",13,p.hot==Loop?blue:ink,0,true);
    p.rect(136,372,36,20,10,opt.loop?blue:0xffbfcede);p.dot(opt.loop?162:146,382,7.8f,white);
    p.button(Camera,203,367,131,30,L"Reset camera");
    p.rect(14,409,324,109,12,0xffedf3fa);
    p.label(25,414,211,21,live.gpu,12.5f,ink,0,true);
    p.label(235,414,91,21,live.vramGiB>0?num(live.vramGiB,2)+L" GiB":L"CUDA",12.5f,muted,2,true);
    p.rect(25,439,301,1,0,stroke);
    auto timing=[&](float x,const wchar_t* n,double v){
        p.label(x,444,97,18,n,11.5f,muted);
        p.label(x,462,97,20,v>0?num(v,v<10?2:1)+L" ms":L"—",13.5f,ink,0,true);
    };
    timing(25,L"Physics",live.physicsMs);timing(130,L"Surface",live.surfaceMs);timing(235,L"Rendering",live.renderMs);
    p.label(25,489,159,21,digits(live.spray)+L" spray",12,muted);
    std::wstring speed=!opt.playing?L"Paused":live.ratio<=0?L"Measuring…":num(live.ratio,live.ratio<.1?3:2)+L"× real time";
    p.label(175,489,151,21,speed,12,0xff2462a2,2,true);
}
void speedBox(Paint& p,const Settings& opt){
    p.plate(0,0,104,206,15);p.area(PanelHit,0,0,104,206);
    for(int i=0;i<6;i++){
        int id=SpeedStart+i;
        float y=6+i*33.f;
        p.area(id,6,y,92,30);
        bool on=opt.speed==rates[i];
        if(p.hot==id||on)p.rect(6,y,92,30,8,on?hover:tint);
        p.label(6,y,92,30,speedLabel(rates[i]),13.5f,on?blue:ink,1,on);
    }
}
} // namespace

struct Overlay::Data {
    Menu menu=Closed;
    std::vector<Hit> hits;
    std::vector<Hit> toolsHits,barHits,lampHits;
    Settings previous;
    Menu previousMenu=Closed;
    int previousHot=NoHit;
    Hit sliderHit;
    int hot=NoHit;
    bool refresh=true;
    int w=0,h=0;
    float dpi=0;
    Tile brand,tools,bar,popup,toast,lamp;
    Hit hit(float x,float y)const {
        for(auto i=hits.rbegin();i!=hits.rend();++i)if(i->inside(x,y))return *i;
        return {};
    }
    bool drag(float x,Settings& opt){
        int id=sliderHit.id;
        if(id==NoHit)return false;
        float t=std::clamp(((x-sliderHit.x)*316.f/sliderHit.w-8.f)/300.f,0.f,1.f);
        auto set=[&](int& value,int low,int high,int step=1){
            int next=low+step*int(std::round(t*((high-low)/step)));
            if(value==next)return false;
            value=next;return refresh=true;
        };
        switch(id){
        case Volume:return set(opt.fill,18,56,2);
        case Gravity:return set(opt.gravity,15,200,5);
        case Foam:return set(opt.foam,0,200,5);
        case Azimuth:
            opt.lighting.orbit=false;
            return set(opt.lighting.azimuth,0,360);
        case Elevation:return set(opt.lighting.elevation,15,90);
        case LightPower:return set(opt.lighting.power,0,200);
        case LightScatter:return set(opt.lighting.scatter,0,200);
        default:return false;
        }
    }
};
Overlay::Overlay():d(new Data){}
Overlay::~Overlay(){delete d;}
void Overlay::draw(int w,int h,float dpiScale,const Settings& opt,const Live& live,bool dirty){
    if(w<=0||h<=0)return;
    glPushAttrib(GL_ENABLE_BIT|GL_TEXTURE_BIT|GL_CURRENT_BIT|GL_COLOR_BUFFER_BIT|GL_TRANSFORM_BIT|GL_VIEWPORT_BIT);
    glViewport(0,0,w,h);
    glDisable(GL_DEPTH_TEST);glDisable(GL_CULL_FACE);glDisable(GL_SCISSOR_TEST);
    glEnable(GL_TEXTURE_2D);glEnable(GL_BLEND);glBlendFunc(GL_ONE,GL_ONE_MINUS_SRC_ALPHA);
    glColor4f(1,1,1,1);glTexEnvi(GL_TEXTURE_ENV,GL_TEXTURE_ENV_MODE,GL_MODULATE);
    glMatrixMode(GL_PROJECTION);glPushMatrix();glLoadIdentity();glOrtho(0,w,h,0,-1,1);
    glMatrixMode(GL_MODELVIEW);glPushMatrix();glLoadIdentity();

    bool resized=w!=d->w||h!=d->h||dpiScale!=d->dpi;
    const auto& light=opt.lighting;
    const auto& prior=d->previous.lighting;
    const bool presetChanged=light.preset!=prior.preset;
    const bool traceChanged=light.pathTrace!=prior.pathTrace||opt.dots!=d->previous.dots||
        light.spp!=prior.spp||light.hardware!=prior.hardware||light.dlss!=prior.dlss||light.rr!=prior.rr;
    const bool lampsChanged=d->menu==Lamps&&(light.azimuth!=prior.azimuth||light.elevation!=prior.elevation||
        light.power!=prior.power||light.scatter!=prior.scatter||light.orbit!=prior.orbit||
        light.bounces!=prior.bounces||light.traceScale!=prior.traceScale);
    if(dirty||d->refresh||resized||presetChanged||traceChanged||lampsChanged){
        d->w=w;d->h=h;d->dpi=dpiScale;d->refresh=false;
        d->hits.clear();
        const float z=std::min({std::max(.8f,dpiScale),w/740.f,h/550.f});
        const float W=w/z,H=h/z,margin=std::round(W*.031f);
        const bool hint=H>585;
        const float headY=H>680?25.f:13.f,barY=H-(H>680?116.f:hint?102.f:74.f);
        const float bx=(W-toolbarW)*.5f;
        const bool tracing=light.pathTrace&&!opt.dots;
        const float lampW=W>=890?(tracing?168.f:112.f):44.f;
        const float lampX=W-margin-424-lampW;
        const bool compact=lampX-margin<294.f;
        if(dirty||resized||presetChanged||traceChanged)
            paint(d->brand,d->hits,d->hot,margin,headY,284,50,z,[&](Paint& p){ header(p,opt,live,compact); });
        // Keep static controls off the statistics update path.
        const Settings& old=d->previous;
        bool update=resized||d->hot!=d->previousHot||d->menu!=d->previousMenu;
        if(update||presetChanged||traceChanged){
            d->lampHits.clear();
            paint(d->lamp,d->lampHits,d->hot,lampX,headY+1,lampW,44,z,[&](Paint& p){
                lightButton(p,lampW,light,d->menu==Lamps,tracing);
            });
        }
        if(update||opt.tier!=old.tier||opt.dots!=old.dots||opt.fullscreen!=old.fullscreen){
            d->toolsHits.clear();
            paint(d->tools,d->toolsHits,d->hot,W-margin-412,headY+1,412,44,z,[&](Paint& p){ topTools(p,opt,d->menu==Options); });
        }
        if(update||presetChanged||opt.playing!=old.playing||opt.speed!=old.speed){
            d->barHits.clear();
            paint(d->bar,d->barHits,d->hot,bx,barY,toolbarW,hint?98.f:62.f,z,[&](Paint& p){ toolbar(p,opt,d->menu,hint); });
        }
        d->hits.insert(d->hits.end(),d->toolsHits.begin(),d->toolsHits.end());
        d->hits.insert(d->hits.end(),d->lampHits.begin(),d->lampHits.end());
        d->hits.insert(d->hits.end(),d->barHits.begin(),d->barHits.end());
        d->previous=opt;d->previousMenu=d->menu;d->previousHot=d->hot;
        const float zoom=std::min(1.f,(barY-headY-68)/panelH);
        const float lampY=headY+59;
        const LampLayout layout(opt,barY-10-lampY);
        const float lampZoom=layout.zoom;
        if(d->menu==Options){
            paint(d->popup,d->hits,d->hot,(W-margin)/zoom-panelW,(barY-10)/zoom-panelH,panelW,panelH,z*zoom,
                [&](Paint& p){settingsBox(p,opt,live);});
        }else if(d->menu==Speeds){
            paint(d->popup,d->hits,d->hot,bx+92,barY-217,104,206,z,[&](Paint& p){speedBox(p,opt);});
        }else if(d->menu==Lamps){
            paint(d->popup,d->hits,d->hot,(W-margin)/lampZoom-panelW,lampY/lampZoom,
                panelW,layout.height,z*lampZoom,[&](Paint& p){lightingBox(p,opt,layout);});
        }
        if(!live.message.empty()){
            const float room=W-2*margin-(d->menu==Options?panelW*zoom+18:d->menu==Lamps?panelW*lampZoom+18:0);
            const float mw=std::min(580.f,room),mx=std::min((W-mw)*.5f,margin+room-mw);
            const float mh=live.message.size()*7>mw-24?74.f:46.f;
            paint(d->toast,d->hits,d->hot,mx,headY+63,mw,mh,z,[&](Paint& p){
                p.plate(0,0,mw,mh,13);p.label(12,0,mw-24,mh,live.message,13.5f,ink,1,true,true);
            });
        }
    }
    d->brand.draw();d->lamp.draw();d->tools.draw();d->bar.draw();
    if(d->menu!=Closed)d->popup.draw();
    if(!live.message.empty())d->toast.draw();
    glPopMatrix();glMatrixMode(GL_PROJECTION);glPopMatrix();glPopAttrib();
}
Action Overlay::down(int x,int y,Settings& opt){
    Hit h=d->hit(float(x),float(y));d->refresh=true;d->hot=h.id;
    d->sliderHit={};
    if(h.id==NoHit)return close()?Action::Consumed:Action::Orbit;
    if(h.id>=SpeedStart){opt.speed=rates[h.id-SpeedStart];close();return Action::Consumed;}
    if(h.id>=QualityStart){opt.tier=h.id-QualityStart;return Action::Consumed;}
    if(h.id>=BounceStart&&h.id<=BounceEnd){
        opt.lighting.bounces=bounceChoices[h.id-BounceStart];
        return Action::Consumed;
    }
    if(h.id>=ScaleStart&&h.id<=ScaleEnd){
        opt.lighting.traceScale=scaleChoices[h.id-ScaleStart];
        return Action::Consumed;
    }
    if(h.id>=SampleStart&&h.id<=SampleEnd){
        opt.lighting.spp=sampleChoices[h.id-SampleStart];
        return Action::Consumed;
    }
    if(Lighting::hasDLSS&&h.id>=DLSSStart&&h.id<=DLSSEnd){
        opt.lighting.selectDLSS(h.id-DLSSStart);
        return Action::Consumed;
    }
    if(h.id>=PresetStart&&h.id<=PresetEnd){
        opt.lighting.select(h.id-PresetStart);
        if(!opt.lighting.preset)opt.lighting.orbit=false;
        return Action::Consumed;
    }
    switch(h.id){
    case Close:close();break;
    case OpenQuality:case OpenSettings:settings();break;
    case OpenLighting:lighting();break;
    case RealTimeMode:opt.lighting.pathTrace=false;break;
    case TraceMode:opt.lighting.pathTrace=true;opt.dots=false;break;
    case HardwareRTX:opt.lighting.hardware=!opt.lighting.hardware;break;
    case RayReconstruction:if(Lighting::hasDLSS)opt.lighting.toggleRR();break;
    case LightOrbit:opt.lighting.orbit=!opt.lighting.orbit;break;
    case LightReset:opt.lighting.select(opt.lighting.preset);break;
    case Speed:d->menu=d->menu==Speeds?Closed:Speeds;break;
    case SurfaceMode:case PointsMode:opt.dots=h.id==PointsMode;close();break;
    case Full:close();return Action::Fullscreen;
    case Restart:close();return Action::Restart;
    case Play:opt.playing=!opt.playing;close();break;
    case MakeWave:close();return Action::Wave;
    case MakeVortex:close();return Action::Vortex;
    case Single:case Twin:opt.collision=h.id==Twin;break;
    case FullSolver:case QuickSolver:case FastSolver:
        opt.balanced=h.id==QuickSolver;opt.turbo=h.id==FastSolver;break;
    case MaxFill:opt.fill=56;break;
    case Loop:opt.loop=!opt.loop;break;
    case Camera:close();return Action::Home;
    case Azimuth:case Elevation:case LightPower:case LightScatter:
    case Volume:case Gravity:case Foam:
        d->sliderHit=h;d->drag(float(x),opt);break;
    default:break;
    }
    return Action::Consumed;
}
bool Overlay::move(int x,int y,Settings& opt){
    if(d->sliderHit.id!=NoHit)return d->drag(float(x),opt);
    int id=d->hit(float(x),float(y)).id;
    if(id==d->hot)return false;
    d->hot=id;d->refresh=true;return true;
}
void Overlay::up(){d->sliderHit={};}
bool Overlay::close(){
    bool open=d->menu!=Closed;
    if(open){d->menu=Closed;d->refresh=true;d->hot=NoHit;d->sliderHit={};}
    return open;
}
void Overlay::settings(){
    d->menu=d->menu==Options?Closed:Options;
    d->hot=NoHit;d->refresh=true;d->sliderHit={};
}
void Overlay::lighting(){
    d->menu=d->menu==Lamps?Closed:Lamps;
    d->hot=NoHit;d->refresh=true;d->sliderHit={};
}
