#include "engine.h"
#include <windowsx.h>
#include <shellapi.h>
#include <shlobj.h>
#include <objidl.h>
#include <algorithm>
namespace Gdiplus {using std::min;using std::max;}
#include <gdiplus.h>
#include <vector>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <cmath>
#include <utility>
#include <cwchar>

using std::string;
using std::wstring;
namespace fs=std::filesystem;
extern "C" { __declspec(dllexport) DWORD NvOptimusEnablement=1; }
static wstring widen(const string& s){
    if(s.empty())return {};
    int n=MultiByteToWideChar(CP_UTF8,0,s.data(),int(s.size()),nullptr,0);
    wstring r(n,0);MultiByteToWideChar(CP_UTF8,0,s.data(),int(s.size()),r.data(),n);return r;
}
static string narrow(const wstring& s){
    if(s.empty())return {};
    int n=WideCharToMultiByte(CP_UTF8,0,s.data(),int(s.size()),nullptr,0,nullptr,nullptr);
    string r(n,0);WideCharToMultiByte(CP_UTF8,0,s.data(),int(s.size()),r.data(),n,nullptr,nullptr);return r;
}

struct Run {
    Settings opt;
    int w=1440,h=900,frames=16,warmup=4;
    bool bench=false,wave=false,menu=false,pick=false,clean=false,smoke=false,playback=false,vortex=false;
    bool lightMenu=false,lightTest=false,pathTest=false,dlssTest=false;
    wstring shot,report;
    void parse(){
        int argc=0;auto av=CommandLineToArgvW(GetCommandLineW(),&argc);
        // Default to a responsive tier so orbiting the light stays fluid.
        if(argc==1){opt.tier=8;opt.turbo=true;opt.fill=56;opt.collision=true;opt.lighting.select(3);}
        int preset=1,az=-1,el=-1,intensity=-1,mist=-1;bool moveLight=false;
        auto range=[](const wstring& value,int low,int high){
            int v=std::stoi(value);
            if(v<low||v>high)throw std::runtime_error("Lighting setting out of range.");
            return v;
        };
        for(int i=1;i<argc;++i){
            wstring a=av[i];
            auto val=[&](){if(++i>=argc)throw std::runtime_error("Missing option value");return wstring(av[i]);};
            if(a==L"--bench")bench=true;
            else if(a==L"--pt-test")pathTest=bench=true;
            else if(a==L"--dlss-test")dlssTest=bench=true;
            else if(a==L"--pt")opt.lighting.pathTrace=true;
            else if(a==L"--rtx")opt.lighting.hardware=opt.lighting.pathTrace=true;
            else if(a==L"--dlaa")opt.lighting.selectDLSS(4);
            else if(a==L"--dlss"){
                const auto mode=val();
                if(mode==L"quality")opt.lighting.selectDLSS(1);
                else if(mode==L"balanced")opt.lighting.selectDLSS(2);
                else if(mode==L"performance")opt.lighting.selectDLSS(3);
                else if(mode==L"dlaa")opt.lighting.selectDLSS(4);
                else throw std::runtime_error("Choose --dlss quality, balanced, performance or dlaa.");
            }
            else if(a==L"--rr"){if(!opt.lighting.rr)opt.lighting.toggleRR();}
            else if(a==L"--spp"){
                auto count=val();
                size_t pos=0;
                int n=std::stoi(count,&pos);
                if(pos!=count.size()||n<1||n>32||(n&(n-1)))
                    throw std::runtime_error("Choose 1, 2, 4, 8, 16 or 32 samples per pixel.");
                opt.lighting.spp=n;opt.lighting.pathTrace=true;
            }
            else if(a==L"--bounces"){
                int n=std::stoi(val());if(n!=4&&n!=6&&n!=10)throw std::runtime_error("Choose 4, 6 or 10 bounces.");
                opt.lighting.bounces=n;
            }
            else if(a==L"--trace-scale"){
                int n=std::stoi(val());if(n!=50&&n!=66&&n!=100)throw std::runtime_error("Choose scale 50, 66 or 100.");
                opt.lighting.traceScale=n;
            }
            else if(a==L"--light-test")lightTest=bench=true;
            else if(a==L"--light-menu")lightMenu=true;
            else if(a==L"--light")preset=range(val(),0,3);
            else if(a==L"--azimuth")az=range(val(),0,360);
            else if(a==L"--elevation")el=range(val(),15,90);
            else if(a==L"--power")intensity=range(val(),0,200);
            else if(a==L"--scatter")mist=range(val(),0,200);
            else if(a==L"--orbit-light")moveLight=true;
            else if(a==L"--playback")bench=playback=true;
            else if(a==L"--smoke")bench=smoke=true;
            else if(a==L"--tier")opt.tier=std::stoi(val());
            else if(a==L"--fill")opt.fill=std::stoi(val());
            else if(a==L"--frames")frames=std::stoi(val());
            else if(a==L"--warmup")warmup=std::stoi(val());
            else if(a==L"--width")w=std::stoi(val());
            else if(a==L"--height")h=std::stoi(val());
            else if(a==L"--balanced")opt.balanced=true;
            else if(a==L"--turbo"){opt.turbo=true;if(opt.tier<8)opt.tier=8;}
            else if(a==L"--stride"){
                auto value=val();
                opt.stride=value==L"frame"?0.f:std::stof(value);
                if(value!=L"frame"&&!(opt.stride>=1.f&&opt.stride<=8.f))
                    throw std::runtime_error("Choose --stride frame or a value from 1 to 8.");
            }
            else if(a==L"--spacetime")opt.spacetime=true;
            else if(a==L"--vortex")vortex=true;
            else if(a==L"--particles")opt.dots=true;
            else if(a==L"--collision")opt.collision=true;
            else if(a==L"--wave")wave=true;
            else if(a==L"--pick")pick=true;
            else if(a==L"--menu")menu=true;
            else if(a==L"--clean")clean=true;
            else if(a==L"--capture")shot=val();
            else if(a==L"--report")report=val();
            else throw std::runtime_error("Unknown option "+narrow(a));
        }
        LocalFree(av);
        // Parse the entire command first, so --bench and --report work in any order.
        if(!Lighting::hasDLSS&&(opt.lighting.dlss||dlssTest))
            throw std::runtime_error("This build omits DLSS, DLAA and Ray Reconstruction. "
                "Set DLSS_SDK and run build.cmd dlss, then use build\\dlss\\DamBreak.exe.");
        if(argc>1)opt.lighting.select(preset);
        if(dlssTest){
            if(playback||lightTest||pathTest||smoke)throw std::runtime_error("Run --dlss-test separately from other tests.");
            w=1920;h=1080;
        }
        if(opt.lighting.dlss||dlssTest){
            opt.lighting.hardware=opt.lighting.pathTrace=true;
            opt.dots=false;
        }
        if(az>=0)opt.lighting.azimuth=az;
        if(el>=0)opt.lighting.elevation=el;
        if(intensity>=0)opt.lighting.power=intensity;
        if(mist>=0)opt.lighting.scatter=mist;
        opt.lighting.orbit=(argc==1||moveLight)&&opt.lighting.preset!=0;
        if(!tierName(opt.tier)[0]||opt.fill<18||opt.fill>56||opt.fill%2||
           frames<1||frames>100000||warmup<0||warmup>100000||w<640||h<480||w>7680||h>4320)
            throw std::runtime_error("Choose tier 1, 2, 3, 4, 5, 8, 10 or 12 and an even fill from 18 to 56. Check dimensions and frame counts.");
        if(opt.tier>=10){opt.turbo=false;opt.balanced=false;}
    }
};
static void screenshot(const fs::path& file,int w,int h){
    std::vector<unsigned char> rgba(size_t(w)*h*4);
    glReadBuffer(GL_BACK);glPixelStorei(GL_PACK_ALIGNMENT,4);
    glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
    if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("Could not read the OpenGL frame.");
    for(size_t i=0;i<rgba.size();i+=4){std::swap(rgba[i],rgba[i+2]);rgba[i+3]=255;}
    Gdiplus::Bitmap bitmap(w,h,-4*w,PixelFormat32bppARGB,rgba.data()+size_t(4*w)*(h-1));
    CLSID png{0x557cf406,0x1a04,0x11d3,{0x9a,0x73,0x00,0x00,0xf8,0x1e,0xf3,0x2e}};
    if(bitmap.Save(file.c_str(),&png,nullptr)!=Gdiplus::Ok)throw std::runtime_error("Unable to save the frame as a PNG.");
}
static fs::path capturePath(){
    wchar_t folder[MAX_PATH]={};if(FAILED(SHGetFolderPathW(nullptr,CSIDL_MYPICTURES,nullptr,SHGFP_TYPE_CURRENT,folder)))throw std::runtime_error("Pictures folder unavailable");
    SYSTEMTIME tm;GetLocalTime(&tm);wchar_t name[128];
    swprintf_s(name,L"Dam Break %04u-%02u-%02u %02u-%02u-%02u-%03u.png",tm.wYear,tm.wMonth,tm.wDay,tm.wHour,tm.wMinute,tm.wSecond,tm.wMilliseconds);
    return fs::path(folder)/name;
}

class Window {
public:
    HWND hwnd=nullptr;HDC dc=nullptr;HGLRC rc=nullptr;
    Settings s;
    Live stats;
    Camera cam;
    int width=0,height=0;
    bool quit=false,dirty=true,restart=false,wave=false,vortex=false,save=false,oneStep=false,uiDirty=true;
    bool orbit=false,uiDrag=false,moved=false,click=false,minimized=false,hide=false;
    int anchorX=0,anchorY=0,mouseX=0,mouseY=0;
    double noteUntil=0;
    WINDOWPLACEMENT placement{sizeof(WINDOWPLACEMENT)};
    std::unique_ptr<Overlay> ui;
    std::string error;
    float scale()const{return float(GetDpiForWindow(hwnd))/96.f;}
    void say(const wstring& note){stats.message=note;noteUntil=nowSec()+3;dirty=uiDirty=true;}
    void full(){
        if(!s.fullscreen){
            GetWindowPlacement(hwnd,&placement);
            MONITORINFO m{sizeof(m)};GetMonitorInfoW(MonitorFromWindow(hwnd,MONITOR_DEFAULTTONEAREST),&m);
            auto r=m.rcMonitor;
            SetWindowLongW(hwnd,GWL_STYLE,WS_POPUP|WS_VISIBLE);
            SetWindowPos(hwnd,HWND_TOP,r.left,r.top,r.right-r.left,r.bottom-r.top,SWP_FRAMECHANGED|SWP_NOOWNERZORDER);
        }else{
            SetWindowLongW(hwnd,GWL_STYLE,WS_OVERLAPPEDWINDOW|WS_VISIBLE);
            SetWindowPlacement(hwnd,&placement);
            SetWindowPos(hwnd,nullptr,0,0,0,0,SWP_NOMOVE|SWP_NOSIZE|SWP_NOZORDER|SWP_FRAMECHANGED);
        }
        s.fullscreen=!s.fullscreen;dirty=uiDirty=true;
    }
    void act(Action a){
        if(a==Action::Restart){restart=true;s.playing=true;}
        if(a==Action::Wave){wave=true;s.playing=true;}
        if(a==Action::Vortex){vortex=true;s.playing=true;}
        if(a==Action::Home)cam={};
        if(a==Action::Fullscreen)full();
        dirty=uiDirty=true;
    }
    void key(WPARAM k){
        switch(k){
            case VK_ESCAPE:if(ui->close())break;if(s.fullscreen)full();else if(hide)hide=false;break;
            case VK_SPACE:s.playing=!s.playing;break;
            case VK_RIGHT:s.playing=false;oneStep=true;break;
            case VK_HOME:cam={};break;
            case 'R':act(Action::Restart);break;
            case 'W':act(Action::Wave);break;
            case 'V':act(Action::Vortex);break;
            case 'C':s.collision=!s.collision;s.playing=true;break;
            case 'P':s.dots=!s.dots;break;
            case 'S':hide=false;ui->settings();break;
            case 'I':hide=false;ui->lighting();break;
            case VK_OEM_PLUS:case VK_ADD:case VK_OEM_MINUS:case VK_SUBTRACT:{
                int& count=s.lighting.spp;
                count=(k==VK_ADD||k==VK_OEM_PLUS)?std::min(32,count*2):std::max(1,count/2);
                s.dots=false;s.lighting.pathTrace=true;
                break;
            }
            case 'J':
                s.lighting.pathTrace=!s.lighting.pathTrace||s.dots;
                s.dots=false;
                break;
            case 'X':
                s.lighting.hardware=s.dots||!s.lighting.pathTrace||!s.lighting.hardware;
                s.dots=false;s.lighting.pathTrace=true;
                break;
            case 'D':case 'N':
                if constexpr(!Lighting::hasDLSS){
                    hide=false;
                    say(L"DLSS, DLAA and RR require the optional build (build.cmd dlss).");
                    break;
                }
                s.dots=false;s.lighting.pathTrace=s.lighting.hardware=true;
                if(k=='D')s.lighting.selectDLSS((s.lighting.dlss+1)%5);
                else s.lighting.toggleRR();
                break;
            case 'G':s.lighting.select((s.lighting.preset+1)%4);break;
            case VK_OEM_4:case VK_OEM_6:
                if(!s.lighting.preset)s.lighting.select(1);
                s.lighting.orbit=false;s.lighting.fraction=0;
                s.lighting.azimuth=(s.lighting.azimuth+(k==VK_OEM_6?15:345))%360;break;
            case 'B':
                if(s.tier>=10){say(L"Colossal and Singularity use Turbo. Select Ludicrous for other solvers.");break;}
                s.balanced=s.fast()||!s.balanced;s.turbo=false;break;
            case 'T':s.turbo=s.tier!=8||!s.fast();s.tier=8;break;
            case 'F':case VK_F11:full();break;
            case 'H':hide=!hide;ui->close();break;
            case 'K':
                // Compare step lengths on the same wave.
                if(s.stride==1.f){s.stride=2.f;s.spacetime=false;}
                else if(s.stride!=0.f){s.stride=0.f;s.spacetime=true;}
                else{s.stride=1.f;s.spacetime=false;}
                say(s.stride==1.f?L"Normal steps":s.stride==2.f?L"2x steps":L"One step per 60 Hz frame, spatiotemporal FLIP");
                break;
            case 'M':s.fill=56;break;
            case 'U':s.tier=5;break;
            case 'L':s.tier=8;break;
            case '9':s.tier=10;break;
            case '0':s.tier=12;break;
            case '1':case '2':case '3':case '4':case '5':case '8':s.tier=int(k-'0');break;
            case VK_F1:
                MessageBoxW(hwnd,L"Dam Break 2.6  \u00b7  Light Lab\n\n"
                    L"CUDA water simulation with OpenGL and DirectX Raytracing\n\n"
#ifdef DAM_ENABLE_DLSS
                    L"This build uses the DLSS SDK and NGX for Super Resolution, DLAA and Ray Reconstruction.\n"
                    L"NVIDIA, DLSS, NGX and CUDA are trademarks or registered trademarks of NVIDIA Corporation.\n"
                    L"See NVIDIA_LICENSE.txt for DLSS SDK terms.\n\n"
                    L"D  DLSS / DLAA     N  Ray Reconstruction\n"
#endif
                    L"I  Lighting     J  Path tracing     X  Hardware DXR\n"
                    L"+ / -  Samples per pixel     Space  Pause     F12  Screenshot",
                    L"About Dam Break",MB_OK|MB_ICONINFORMATION);break;
            case VK_F12:save=true;break;
            default:return;
        }
        dirty=uiDirty=true;
    }
    LRESULT receive(UINT msg,WPARAM w,LPARAM l){
        int mx=GET_X_LPARAM(l),my=GET_Y_LPARAM(l);
        switch(msg){
            case WM_CLOSE:quit=true;return 0;
            case WM_ERASEBKGND:return 1;
            case WM_GETMINMAXINFO: {
                auto mm=reinterpret_cast<MINMAXINFO*>(l);mm->ptMinTrackSize={808,610};return 0;
            }
            case WM_PAINT:{PAINTSTRUCT ps;BeginPaint(hwnd,&ps);EndPaint(hwnd,&ps);dirty=true;return 0;}
            case WM_DPICHANGED:{
                auto r=reinterpret_cast<RECT*>(l);SetWindowPos(hwnd,nullptr,r->left,r->top,r->right-r->left,r->bottom-r->top,SWP_NOZORDER|SWP_NOACTIVATE);
                dirty=uiDirty=true;return 0;
            }
            case WM_SIZE:minimized=w==SIZE_MINIMIZED;
                if(!minimized){width=LOWORD(l);height=HIWORD(l);dirty=uiDirty=true;}return 0;
        }
        if(!ui)return DefWindowProcW(hwnd,msg,w,l);
        switch(msg){
            case WM_KEYDOWN:if(!(l&(1u<<30))||w==VK_RIGHT||w==VK_OEM_4||w==VK_OEM_6)key(w);return 0;
            case WM_MOUSEWHEEL:
                cam.zoom=std::clamp(cam.zoom*std::exp(GET_WHEEL_DELTA_WPARAM(w)*.00094f),.56f,3.f);
                dirty=true;return 0;
            case WM_LBUTTONDOWN:{
                SetFocus(hwnd);
                Action a=hide?Action::Orbit:ui->down(mx,my,s);
                if(a!=Action::Fullscreen)SetCapture(hwnd);
                orbit=a==Action::Orbit;uiDrag=!orbit&&a!=Action::Fullscreen;
                anchorX=mouseX=mx;anchorY=mouseY=my;moved=false;act(a);return 0;
            }
            case WM_MOUSEMOVE:
                if(orbit){
                    if(std::abs(mx-anchorX)+std::abs(my-anchorY)>4)moved=true;
                    if(moved){
                        cam.yaw-=(mx-mouseX)*.0075f/scale();
                        cam.pitch=std::clamp(cam.pitch+(my-mouseY)*.006f/scale(),.015f,1.54f);
                        mouseX=mx;mouseY=my;dirty=true;
                    }
                }else if(!hide&&ui->move(mx,my,s))dirty=uiDirty=true;
                return 0;
            case WM_LBUTTONUP:
                if(orbit&&!moved){mouseX=mx;mouseY=my;click=true;}
                if(uiDrag)ui->up();
                orbit=uiDrag=false;ReleaseCapture();dirty=uiDirty=true;return 0;
            case WM_CAPTURECHANGED:
                if(uiDrag)ui->up();uiDrag=orbit=false;dirty=uiDirty=true;return 0;
        }
        return DefWindowProcW(hwnd,msg,w,l);
    }
    static LRESULT CALLBACK proc(HWND wnd,UINT m,WPARAM w,LPARAM l){
        Window* obj=reinterpret_cast<Window*>(GetWindowLongPtrW(wnd,GWLP_USERDATA));
        if(m==WM_NCCREATE){
            obj=static_cast<Window*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
            obj->hwnd=wnd;SetWindowLongPtrW(wnd,GWLP_USERDATA,LONG_PTR(obj));
        }
        if(!obj)return DefWindowProcW(wnd,m,w,l);
        try{return obj->receive(m,w,l);}catch(const std::exception& e){obj->error=e.what();obj->quit=true;return 0;}
    }
    void init(const Run& run){
        s=run.opt;
        auto instance=GetModuleHandleW(nullptr);
        WNDCLASSW wc{};wc.style=CS_OWNDC|CS_HREDRAW|CS_VREDRAW;wc.lpfnWndProc=proc;
        wc.hInstance=instance;wc.lpszClassName=L"DamBreakCudaWindow";wc.hCursor=LoadCursorW(nullptr,IDC_ARROW);
        wc.hIcon=LoadIconW(instance,MAKEINTRESOURCEW(101));if(!wc.hIcon)wc.hIcon=LoadIconW(nullptr,IDI_APPLICATION);
        if(!RegisterClassW(&wc))throw std::runtime_error("Could not register the native window.");
        RECT area{};SystemParametersInfoW(SPI_GETWORKAREA,0,&area,0);
        int desktopW=area.right-area.left,desktopH=area.bottom-area.top;
        width=run.bench?run.w:std::min(run.w,desktopW-72);height=run.bench?run.h:std::min(run.h,desktopH-100);
        auto style=run.bench?WS_POPUP:WS_OVERLAPPEDWINDOW;
        RECT r{0,0,width,height};AdjustWindowRectEx(&r,style,FALSE,0);
        int ww=r.right-r.left,hh=r.bottom-r.top;
        hwnd=CreateWindowExW(0,wc.lpszClassName,L"Dam Break  \u00b7  Light Lab  \u00b7  CUDA",style,area.left+(desktopW-ww)/2,area.top+(desktopH-hh)/2,ww,hh,nullptr,nullptr,instance,this);
        if(!hwnd)throw std::runtime_error("Failed to create window.");
        dc=GetDC(hwnd);
        PIXELFORMATDESCRIPTOR pix{};pix.nSize=sizeof(pix);pix.nVersion=1;
        pix.dwFlags=PFD_DRAW_TO_WINDOW|PFD_SUPPORT_OPENGL|PFD_DOUBLEBUFFER;
        pix.iPixelType=PFD_TYPE_RGBA;pix.cColorBits=32;pix.cDepthBits=24;pix.cAlphaBits=8;
        int n=ChoosePixelFormat(dc,&pix);
        if(!n||!SetPixelFormat(dc,n,&pix))throw std::runtime_error("Unable to set a double-buffered pixel format.");
        rc=wglCreateContext(dc);if(!rc||!wglMakeCurrent(dc,rc))throw std::runtime_error("Unable to create the OpenGL context.");
        auto interval=reinterpret_cast<BOOL(WINAPI*)(int)>(wglGetProcAddress("wglSwapIntervalEXT"));if(interval)interval(0);
        int id[8]={};unsigned gpuCount=0;
        auto err=cudaGLGetDevices(&gpuCount,id,8,cudaGLDeviceListCurrentFrame);
        if(err!=cudaSuccess||!gpuCount){
            const char* gl=reinterpret_cast<const char*>(glGetString(GL_RENDERER));
            throw std::runtime_error(string("CUDA cannot share buffers with the selected OpenGL device (")+(gl?gl:"none")+"). Select the NVIDIA GPU in Windows Graphics settings. "+cudaGetErrorString(err));
        }
        cuCheck(cudaSetDevice(id[0]),"Selecting graphics GPU");
        cudaDeviceProp prop{};cuCheck(cudaGetDeviceProperties(&prop,id[0]),"Reading GPU properties");
        stats.gpu=widen(prop.name);
        if(stats.gpu.find(L"NVIDIA ")==0)stats.gpu.erase(0,7);
        ui=std::make_unique<Overlay>();
        if(run.lightMenu)ui->lighting();else if(run.menu)ui->settings();
    }
    void pump(){
        MSG message;
        while(PeekMessageW(&message,nullptr,0,0,PM_REMOVE)){
            if(message.message==WM_QUIT){quit=true;break;}
            TranslateMessage(&message);DispatchMessageW(&message);
        }
        if(!error.empty())throw std::runtime_error(error);
    }
    ~Window(){
        ui.reset();
        if(rc){wglMakeCurrent(nullptr,nullptr);wglDeleteContext(rc);}
        if(dc)ReleaseDC(hwnd,dc);
        if(hwnd)DestroyWindow(hwnd);
    }
};

#include "playback.h"

int WINAPI wWinMain(HINSTANCE,HINSTANCE,PWSTR,int){
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    ULONG_PTR token=0;Gdiplus::GdiplusStartupInput config;Gdiplus::GdiplusStartup(&token,&config,nullptr);
    Run run;int result=0;
    try{
        run.parse();
        Window wnd;wnd.init(run);
        if(run.bench&&!run.playback)benchmark(run,wnd);
        else interactive(run,wnd);
    }catch(const std::exception& e){
        if(run.bench){
            std::ofstream log(fs::path(run.report.empty()?L"DamBreak-benchmark.txt":run.report),std::ios::app);
            log<<"ERROR "<<e.what()<<"\n";
        }else MessageBoxW(nullptr,widen(e.what()).c_str(),L"Dam Break · CUDA",MB_OK|MB_ICONERROR);
        result=1;
    }
    Gdiplus::GdiplusShutdown(token);
    return result;
}
