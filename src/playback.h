#pragma once
// Playback and reproducible, windowless GPU tests. Included by main.cpp.
static void refresh(Window& w,Engine& e){
    w.stats.count=e.count();w.stats.spray=e.stats.spray;w.stats.vramGiB=e.vram+e.traceGiB();
}
static void panel(Window& w,Engine& e,bool force=false){
    refresh(w,e);
    if(!w.hide)w.ui->draw(w.width,w.height,w.scale(),w.s,w.stats,force||w.uiDirty);
    w.uiDirty=false;
}
static Health checkParticles(Engine& e,std::ostream& log){
    auto h=e.inspect();
    log<<"Invalid "<<h.invalid<<"    Outside "<<h.outside<<"    Peak speed "<<h.maxSpeed<<"\n";
    if(h.invalid||h.outside)throw std::runtime_error("Particle bounds or finiteness check failed.");
    return h;
}
static const char* dlssMode(int mode){
    const char* const modes[]={"Off","DLSS Quality","DLSS Balanced","DLSS Performance","DLAA"};
    return mode>=0&&mode<=4?modes[mode]:"Unknown";
}
static void describeLight(std::ostream& log,const Lighting& l){
    const char* names[]={"Studio","Daylight","Sunset","Moonlight"};
    log<<"Light "<<names[l.preset];
    if(l.pathTrace){
        log<<"    ReSTIR PT    SPP "<<l.spp<<"    Max bounces "<<l.bounces;
        if(l.hardware&&l.dlss){
            log<<"    "<<dlssMode(l.dlss);
            if(l.rr)log<<" + Ray Reconstruction";
            else if(l.dlss!=4)log<<" SR";
            log<<(l.dlss==4?"    Trace scale 100% (native)":"    Trace scale auto");
        }
        else log<<"    Trace scale "<<l.traceScale<<"%";
        log<<"    Backend "<<(l.hardware?"Hardware DXR 1.1":"OpenGL compute");
    }
    if(l.preset)log<<"    Azimuth "<<l.azimuth<<"    Elevation "<<l.elevation
        <<"    Power "<<l.power<<"%    Water scattering "<<l.scatter<<"%    Orbit "<<(l.orbit?"on":"off");
    log<<"\n";
}
static PathStats verifyPaths(Engine& e,std::ostream& log,const Lighting& l,const View& v){
    if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
    auto s=e.traceStats();
    log<<"Reservoirs "<<s.width<<" x "<<s.height<<"    Path buffers "<<e.traceGiB()*1024.<<" MiB    Surface pixels "<<s.water
       <<"    Samples min/max "<<s.minSamples<<"/"<<s.maxSamples
       <<"    Temporal candidates "<<s.temporal<<"    Spatial candidates "<<s.spatial
       <<"    Selected temporal "<<s.selectedOld<<"    Selected neighbor "<<s.selectedNeighbor<<"    Invalid paths "<<s.bad<<"\n";
    if(l.hardware){
        log<<"DXR 1.1    Water triangles "<<s.triangles<<"    Mesh builds "<<s.builds
           <<"    Primary triangle hits "<<s.waterHits<<"    DXR resources "<<s.hardwareMiB<<" MiB\n";
        if(!s.triangles||!s.builds||!s.waterHits||s.hardwareMiB<=0.)
            throw std::runtime_error("No valid DXR water intersections or acceleration structure");
        if(l.dlss){
            log<<dlssMode(l.dlss)<<"    Ray Reconstruction "<<(s.rayReconstruction?"on":"off")
               <<"    Input "<<s.width<<" x "<<s.height<<"    Output "<<v.width<<" x "<<v.height
               <<"    Frames "<<s.dlssFrames<<"    Resets "<<s.dlssResets
               <<"    HDR mean "<<s.neuralMean<<"    Peak "<<s.neuralMax<<"    Invalid "<<s.neuralBad<<"\n"<<std::flush;
            if(!s.dlssFrames||!s.dlssResets||s.rayReconstruction!=l.rr)
                throw std::runtime_error("DLSS or DLAA mode or history mismatch");
            if(l.dlss==4){
                if(s.width!=v.width||s.height!=v.height)
                    throw std::runtime_error("DLAA must trace at the full output resolution");
            }else if(s.width<=0||s.height<=0||s.width>=v.width||s.height>=v.height)
                throw std::runtime_error("DLSS upscaling requires a lower input resolution");
            if(s.neuralBad||!std::isfinite(s.neuralMean)||!std::isfinite(s.neuralMax)||
               s.neuralMean<=.0001||s.neuralMax<=s.neuralMean)
                throw std::runtime_error("DLSS output is invalid, black or flat");
        }
    }
    if(!s.width||s.bad||s.minSamples!=l.spp||s.maxSamples!=l.spp)
        throw std::runtime_error("Invalid ReSTIR path data");
    return s;
}
// Exercise real hit tests and validate the image without advancing the water.
// No readback, extra test frames or lit/unlit comparisons in normal playback.
static void pathTest(Window& w,Engine& e,std::ostream& log,const Run& run){
    auto check=[](bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);};
    check(w.width==1920&&w.height==1080,"Run --pt-test at 1920 x 1080.");
    w.ui->close();
    auto& s=w.s;auto& l=s.lighting;
    const bool testRTX=run.opt.lighting.hardware;
    s.dots=false;s.playing=false;l.select(3);l.selectDLSS(0);l.pathTrace=false;
    if constexpr(!Lighting::hasDLSS){
        s.dots=true;
        for(char k: {'D','N'}){
            w.key(k);
            check(s.dots&&!l.pathTrace&&l.hardware==testRTX&&!l.dlss&&!l.rr,
                  "Disabled DLSS shortcut changed the renderer");
            check(w.stats.message.find(L"build.cmd dlss")!=std::wstring::npos,"Missing DLSS build hint");
            w.stats.message.clear();
        }
        s.dots=false;
        log<<"Native build ignored DLSS shortcuts and displayed the build hint.\n";
    }
    auto click=[&](int x,int y){
        w.ui->draw(w.width,w.height,1.f,s,w.stats,true);
        w.act(w.ui->down(x,y,s));w.ui->up();
    };
    click(1380,48);click(1794,523);check(l.pathTrace&&!s.dots,"PT selection failed");
    click(1824,667);check(l.hardware!=testRTX,"Moonlight RTX switch failed");
    click(1824,667);check(l.hardware==testRTX,"Moonlight RTX switch failed to restore backend");
    const int depth[]={4,6,10},pct[]={50,66,100};
    for(int i=0;i<3;i++){
        click(1674+i*68,559);click(1674+i*68,595);
        check(l.bounces==depth[i]&&l.traceScale==pct[i],"Trace settings failed");
    }
    for(int i=0;i<6;++i){
        click(1657+i*34,631);check(l.spp==(1<<i),"SPP button failed");
    }
    click(1564,166);check(l.pathTrace&&l.preset==0&&l.bounces==10&&l.traceScale==100&&l.spp==32,"Preset lost PT settings");
    check(l.hardware==testRTX,"Preset lost RTX setting");
    click(1824,427);check(l.hardware!=testRTX,"Studio RTX switch failed");
    click(1824,427);check(l.hardware==testRTX,"Studio RTX switch failed to restore backend");
    click(1657,391);check(l.spp==1,"Studio SPP button failed");
    w.key(VK_SUBTRACT);check(l.spp==1,"SPP minimum failed");
    for(int i=0;i<7;i++)w.key(VK_OEM_PLUS);
    check(l.spp==32,"SPP maximum failed");
    for(int i=0;i<5;i++)w.key(VK_OEM_MINUS);
    check(l.spp==1,"SPP decrease failed");
    click(1690,283);check(!l.pathTrace,"Realtime button failed");
    w.key('P');click(1794,283);check(l.pathTrace&&!s.dots,"PT from particles failed");
    click(1804,166);click(1828,109);check(!w.ui->close(),"Panel close failed");
    w.key('J');check(!l.pathTrace,"Disable shortcut failed");
    w.key('P');w.key('X');check(!s.dots&&l.pathTrace&&l.hardware,"RTX shortcut from particle view failed");
    w.key('X');check(!s.dots&&l.pathTrace&&!l.hardware,"Compute shortcut failed");
    if(testRTX)w.key('X');
    w.key('J');check(!l.pathTrace&&l.hardware==testRTX,"Tracing toggle lost selected backend");
    log<<"Renderer switch, all bounce and resolution settings, presets and particle transition passed.\n";
    auto v=w.cam.make(w.width,w.height);
    e.create(s);e.draw(s,v,0,true);e.vortex();e.wave();
    for(int i=0;i<7;i++)e.draw(s,v,5,true);
    double frozen=e.simTime;
    auto frame=[&](bool reuse){
        e.draw(s,v,0,true);
        if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
        auto r=e.traceStats();
        check((r.hardwareMiB>0.)==l.hardware,"Wrong tracing backend");
        if(l.hardware)check(r.triangles&&r.builds&&r.waterHits,"No DXR triangle hits");
        check(r.water>300&&r.spatial>100&&r.selectedNeighbor>0&&!r.bad,"Invalid spatial reservoirs");
        check(r.minSamples==l.spp&&r.maxSamples==l.spp,"Mismatch in GPU sample counts");
        check(r.width==(v.width*l.traceScale+99)/100&&r.height==(v.height*l.traceScale+99)/100,"Incorrect reservoir dimensions");
        check(reuse?(r.temporal>100&&r.selectedOld>0):r.temporal==0,"Invalid temporal history");
    };
    w.key('J');frame(false);frame(true);verifyPaths(e,log,l,v);
    w.cam.yaw+=.012f;v=w.cam.make(w.width,w.height);frame(true);
    w.cam.yaw+=.75f;v=w.cam.make(w.width,w.height);frame(false);
    w.cam={};v=w.cam.make(w.width,w.height);frame(false);
    w.key('G');frame(false);frame(true);w.key('G');frame(false);frame(true);
    w.key(VK_OEM_6);frame(false);frame(true);
    for(int i=0;i<3;++i){l.bounces=depth[i];l.traceScale=pct[i];frame(false);frame(true);}
    v=w.cam.make(803,611);frame(false);frame(true);
    for(int n:{2,4,8,16,32,1}){
        l.spp=n;frame(false);frame(true);auto stats=verifyPaths(e,log,l,v);
        double expected=double(v.width)*v.height*(n==1?64.:80.)/1073741824.+stats.hardwareMiB/1024.;
        check(std::abs(e.traceGiB()-expected)<1.e-8,"Unexpected path storage");
    }
    log<<"All six SPP counts, buffer sizes, history changes and hotkeys passed.\n";
    v=w.cam.make(w.width,w.height);frame(false);
    if(testRTX){
        // Compare the very same frozen simulation, camera and light. The
        // volume integrator and the triangulation are not pixel-identical.
        auto crop=[](){
            std::vector<unsigned char> p(1056*480*4);
            glReadBuffer(GL_BACK);
            glReadPixels(432,300,1056,480,GL_RGBA,GL_UNSIGNED_BYTE,p.data());
            return p;
        };
        l.spp=8;frame(false);
        auto a=crop();
        w.key('X');check(!l.hardware&&l.pathTrace,"RTX to compute switch failed");
        frame(false);
        auto b=crop();
        double diff=0,brightness=0;
        for(size_t i=0;i<a.size();i++)if(i%4!=3){
            diff+=std::abs(int(a[i])-int(b[i]));brightness+=a[i];
        }
        diff/=a.size()*.75;brightness/=a.size()*.75;
        log<<"Frozen tank at 8 SPP    Mean absolute RGB difference (0-255) "<<diff
           <<"    Mean RTX brightness "<<brightness<<"\n";
        check(diff<18&&brightness>5&&brightness<248,"Frozen DXR/GL image comparison failed");
        frame(true);
    }
    w.key('J');e.draw(s,v,0,true);check(!e.traceStats().width,"Toggle left history allocated");
    w.key('J');frame(false);frame(true);
    if(testRTX){
        w.key('X');check(l.hardware&&l.pathTrace,"Compute to RTX switch failed");
        frame(false);frame(true);
        log<<"DXR and OpenGL transitions, resource release and history invalidation passed.\n";
    }
    l.select(2);l.spp=2;
    const unsigned beforePause=e.traceStats().builds;
    for(v.sample=0;v.sample<StillSamples;++v.sample){
        e.draw(s,v,0,true);
        if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
    }
    if(testRTX){
        auto paused=verifyPaths(e,log,l,v);
        check(paused.builds==beforePause,"Paused refinement rebuilt the DXR mesh");
        log<<"DXR reused the frozen water mesh for all "<<StillSamples<<" refinement frames.\n";
    }
    if(!run.shot.empty())screenshot(run.shot,w.width,w.height);
    check(e.simTime==frozen,"Paused tracing advanced physics");
    v.sample=-1;e.reset(s);frame(false);frame(true);
    s.dots=true;e.fresh=true;e.draw(s,v,0,true);
    check(!e.traceStats().width&&e.stats.points==unsigned(e.count()),"Particle mode must bypass PT");
    s.dots=false;e.fresh=true;frame(false);
    const unsigned beforeStep=e.traceStats().builds;
    e.draw(s,v,1,true);
    auto r=verifyPaths(e,log,l,v);
    if(testRTX)check(r.builds>beforeStep,"DXR failed to rebuild the moving water mesh");
    check(r.temporal&&r.selectedNeighbor&&r.selectedOld&&!r.bad,"Missing moving-water reuse");
    check(glGetError()==GL_NO_ERROR,"OpenGL path test error");
    log<<"Camera reprojection, camera cut, source changes, odd-size resize, history release, reset, 25-sample pause, particles and moving water passed.\n";
    checkParticles(e,log);
}
// Use real UI hit tests, GPU readbacks and the same renderer as playback.
#ifdef DAM_ENABLE_DLSS
// A failed NGX evaluation is fatal here, even if the tank is still visible.
static void dlssTest(Window& w,Engine& e,std::ostream& log,const Run& run){
    auto check=[](bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);};
    check(w.width==1920&&w.height==1080,"DLSS test needs a 1920 x 1080 backbuffer");
    auto& s=w.s;auto& l=s.lighting;
    w.ui->close();
    s.dots=true;s.playing=false;l.select(3);l.selectDLSS(0);
    l.hardware=l.pathTrace=false;l.traceScale=100;
    for(int mode:{1,2,3,4,0}){
        w.key('D');
        check(!s.dots&&l.pathTrace&&l.hardware&&l.dlss==mode&&!l.rr,"DLSS cycle or surface shortcut failed");
    }
    w.key('X');w.key('P');w.key('N');
    check(!s.dots&&l.pathTrace&&l.hardware&&l.dlss==1&&l.rr,"RR shortcut from particle mode failed");
    w.key('N');check(!l.rr&&l.dlss==1,"RR shortcut lost Super Resolution");
    auto click=[&](int x,int y){
        w.ui->draw(w.width,w.height,1.f,s,w.stats,true);
        w.act(w.ui->down(x,y,s));w.ui->up();
    };
    click(1380,48);
    const int modes[]={1544,1596,1664,1747,1818};
    for(int preset:{3,0}){
        click(1564+80*preset,166);
        check(l.preset==preset&&l.dlss==1&&l.hardware,"Preset lost DLSS");
        int y=preset?733:493;
        click(1824,y+36);check(l.rr,"RR switch failed");
        for(int mode:{2,3,4,0}){
            click(modes[mode],y);
            check(l.dlss==mode&&l.rr==(mode!=0),"DLSS button or Off reset failed");
            if(mode==4){
                click(1824,y+36);check(l.dlss==4&&!l.rr,"Disabling RR lost DLAA");
                click(1824,y+36);check(l.dlss==4&&l.rr,"Enabling RR lost DLAA");
            }
        }
        click(1824,y+36);check(l.rr&&l.dlss==1,"RR must enable Quality from Off");
        click(1824,y+36);check(!l.rr&&l.dlss==1,"RR switch lost DLSS mode");
        click(modes[3],y);click(modes[1],y);
        click(1674,y-138); // A disabled trace scale must leave the saved 100% intact.
        check(l.dlss==1&&l.traceScale==100,"DLSS interfered with manual trace scale");
    }
    click(1828,109);check(!w.ui->close(),"Lighting panel did not close");
    log<<"D, N, Studio and Moonlight DLSS and DLAA controls passed.\n"<<std::flush;

    l.select(1);l.selectDLSS(0);l.pathTrace=false;
    auto v=w.cam.make(w.width,w.height);
    auto draw=[&](int steps){
        e.draw(s,v,steps,true);
        if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
    };
    e.create(s);draw(0);e.wave();e.vortex();
    for(int i=0;i<6;i++)draw(5);
    const double frozen=e.simTime;
    l.pathTrace=true;
    auto frame=[&](const char* label,int steps=0){
        log<<label<<"    ";describeLight(log,l);log.flush();
        draw(steps);
        auto r=verifyPaths(e,log,l,v);
        check((r.hardwareMiB>0.)==l.hardware&&r.water>300&&r.spatial>100,"Wrong backend or invalid surface coverage");
        if(!l.hardware||!l.dlss)
            check(!r.dlssFrames&&!r.rayReconstruction&&r.width==v.width&&r.height==v.height,"Native mode retained DLSS state");
        return r;
    };
    auto crop=[](){
        std::vector<unsigned char> pixels(1056*480*4);
        glReadBuffer(GL_BACK);glReadPixels(432,300,1056,480,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        return pixels;
    };
    auto compare=[&](const auto& a,const auto& b){
        double diff=0,brightness=0;
        for(size_t i=0;i<a.size();++i)if(i%4!=3){
            diff+=std::abs(int(a[i])-int(b[i]));brightness+=b[i];
        }
        diff/=a.size()*.75;brightness/=a.size()*.75;
        log<<"Tank RGB (0-255)    Mean absolute change "<<diff<<"    Mean brightness "<<brightness<<"\n";
        check(brightness>5&&brightness<248,"Black or washed-out tank");
        return diff;
    };
    frame("Native reference");
    auto native=crop();
    // Include native DLAA at both ends, with a same-resolution SR/RR handoff.
    const int descending[]={4,1,2,3};
    for(bool rr:{false,true}){
        int previousWidth=0,previousHeight=0;
        if(rr)w.key('N');
        for(int i=0;i<4;++i){
            l.selectDLSS(descending[rr?3-i:i]);
            check(l.rr==rr,"Unexpected RR mode");
            auto first=frame("New mode");
            check(!first.temporal,"Old history survived a mode change");
            if(i)check(rr?(first.width>previousWidth&&first.height>previousHeight):
                          (first.width<previousWidth&&first.height<previousHeight),"Incorrect DLSS input scaling");
            previousWidth=first.width;previousHeight=first.height;
            auto next=frame("History");
            check(next.dlssFrames==first.dlssFrames+1&&next.dlssResets==first.dlssResets&&
                  next.temporal>100&&next.selectedOld,"History failed on a still frame");
            double d=compare(native,crop());
            check(d>.001&&d<45,"DLSS image identical to or inconsistent with native RTX");
        }
    }
    for(bool rr:{false,true}){
        w.key('N');
        check(l.dlss==4&&l.rr==rr,"Native DLAA lost when toggling RR");
        check(!frame("Native RR toggle").temporal,"Native RR toggle retained stale history");
    }
    auto before=frame("Before refinement");
    for(v.sample=0;v.sample<StillSamples;++v.sample)draw(0);
    auto paused=verifyPaths(e,log,l,v);
    check(paused.builds==before.builds&&paused.dlssFrames==before.dlssFrames+StillSamples&&
          paused.dlssResets==before.dlssResets,"Paused refinement lost history or rebuilt the mesh");
    auto still=crop();
    w.cam.yaw+=.012f;v=w.cam.make(w.width,w.height);
    auto pan=frame("Camera motion");
    check(pan.temporal>100&&pan.dlssResets==paused.dlssResets,"Small camera movement lost history");
    w.cam.yaw+=.75f;v=w.cam.make(w.width,w.height);
    auto cut=frame("Camera cut");
    check(!cut.temporal&&cut.dlssResets>pan.dlssResets,"Camera cut left stale DLSS history");
    check(compare(still,crop())>1.,"Camera cut did not change the rendered tank");
    v=w.cam.make(1280,720);
    auto resized=frame("Resize");
    check(!resized.temporal&&resized.width<cut.width&&resized.height<cut.height,"Resize retained old input dimensions or history");
    w.cam={};v=w.cam.make(w.width,w.height);
    check(!frame("Restore").temporal,"Restoring the window reused history");

    // Explicitly exercise the same no-step downgrade used by interactive playback.
    l.selectDLSS(0);
    check(!frame("RTX without DLSS").temporal,"Turning off DLSS retained stale history");
    w.key('X');frame("Compute");w.key('N');
    check(l.hardware&&l.rr&&l.dlss==1,"Could not return to RTX + DLSS RR");
    check(e.simTime==frozen,"Rendering or switching modes advanced the water");
    if(run.opt.lighting.dlss){
        l.selectDLSS(run.opt.lighting.dlss);
        if(l.rr!=run.opt.lighting.rr)w.key('N');
    }
    auto start=frame("Resumed DLSS");
    auto initial=crop();s.playing=true;
    for(int i=0;i<5;++i)draw(3);
    auto moving=frame("Moving water",1);
    check(moving.builds>start.builds&&e.simTime>frozen&&moving.temporal&&moving.selectedOld&&
          moving.dlssFrames==start.dlssFrames+6&&moving.dlssResets==start.dlssResets,"Moving-water history or mesh update failed");
    check(compare(initial,crop())>.1,"Moving water produced a frozen image");
    checkParticles(e,log);
    check(glGetError()==GL_NO_ERROR,"OpenGL error during DLSS validation");
    if(!run.shot.empty())screenshot(run.shot,w.width,w.height);
    log<<"PASS    Native DLAA and all three DLSS quality levels with RR off and on, paused refinement, camera, resize, renderer changes and moving water.\n";
}
#endif
static void lightTest(Window& w,Engine& e,std::ostream& log){
    if(w.width!=1920||w.height!=1080)throw std::runtime_error("Use --width 1920 --height 1080 for the light test.");
    w.ui->close();
    auto& s=w.s;
    auto& l=s.lighting;
    auto check=[](bool ok,const char* error){if(!ok)throw std::runtime_error(error);};
    auto press=[&](int x,int y,int to=-1){
        w.ui->draw(w.width,w.height,1.f,s,w.stats,true);
        w.act(w.ui->down(x,y,s));
        if(to>=0)w.ui->move(to,y,s);
        w.ui->up();
    };
    press(1380,48);
    for(int i=0;i<4;++i){
        press(1564+i*80,166);check(l.preset==i,"Wrong light preset");
    }
    press(1650,470);check(l.orbit,"Orbit toggle failed");
    press(1630,260,1684);check(!l.orbit&&l.azimuth==180,"Manual azimuth failed");
    press(1684,314);check(l.elevation==53,"Elevation failed");
    press(1534,368);check(l.power==0,"Intensity failed");
    press(1834,422);check(l.scatter==200,"Scattering failed");
    press(1788,470);check(l.power>0&&l.scatter<200,"Light reset failed");
    press(1828,109);check(!w.ui->close(),"Close button failed");
    w.key('I');check(w.ui->close(),"Lighting shortcut failed");
    w.key('G');check(l.preset==0,"Preset shortcut failed");
    w.key(VK_OEM_6);check(l.preset==1,"Azimuth shortcut failed");
    w.key(VK_OEM_4);check(l.azimuth==Lighting{}.azimuth,"Azimuth round trip failed");
    log<<"All presets, sliders, orbit toggle, reset, close and shortcut checks passed.\n"<<std::flush;
    auto v=w.cam.make(w.width,w.height);
    s.dots=false;s.playing=false;
    auto draw=[&](int steps){
        e.draw(s,v,steps,true);
        if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
    };
    e.create(s);draw(0);e.wave();
    for(int i=0;i<4;i++)draw(4);
    e.vortex();draw(6);
    auto frozen=e.simTime;
    auto read=[&](){
        draw(0);
        std::vector<unsigned char> pixels(800*440*4);
        glReadBuffer(GL_BACK);glReadPixels(560,310,800,440,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        return pixels;
    };
    auto diff=[](auto& a,auto& b){
        double d=0;
        for(size_t k=0;k<a.size();k++)if(k%4!=3)d+=std::abs(int(a[k])-int(b[k]));
        return d/(a.size()*.75);
    };
    auto ref=read();
    l.azimuth=60; auto moved=read();l.select(1);auto restored=read();
    l.scatter=0;auto dry=read();l.select(1);l.power=0;auto dark=read();
    log<<"Mean absolute RGB change in tank (0-255)    Moved "<<diff(ref,moved)
       <<"    Restored "<<diff(ref,restored)<<"    No scattering "<<diff(ref,dry)
       <<"    No key light "<<diff(ref,dark)<<"\n";
    // With stochastic camera paths, use the restored view's noise as the
    // reference floor. A deterministic render should return to the same RGB.
    double noise=l.pathTrace?diff(ref,restored):0.;
    check((l.pathTrace||diff(ref,restored)<.2)&&diff(ref,moved)>noise+1.&&
          diff(ref,dry)>noise+.25&&diff(ref,dark)>noise+1.,"Relighting image check failed");
    l.select(2);
    for(v.sample=0;v.sample<StillSamples;++v.sample)draw(0);
    if(l.pathTrace)verifyPaths(e,log,l,v);
    check(e.simTime==frozen,"Light moved the simulated water");
    s.dots=true;e.fresh=true;v.sample=-1;e.draw(s,v,0,true);
    check(e.stats.points==unsigned(e.count()),"Lost water points");
    check(glGetError()==GL_NO_ERROR,"OpenGL error in lighting test");
    log<<"Paused relight, 25-sample refinement and "<<e.stats.points<<" water points passed.\n";
    checkParticles(e,log);
}
static bool pickLeft(Window& w,Engine& e,const View& v){
    for(float x:{.32f,.37f,.26f,.42f,.45f,.20f,.15f})
        if(e.pick(v,int(w.width*x),w.height/2))return true;
    return false;
}
static void smokeTest(Window& w,Engine& e,std::ostream& log){
    auto v=w.cam.make(w.width,w.height);
    // Drive hit tests through the overlay using the normal 1080p layout.
    w.s=Settings{};
    w.ui->close();
    if(w.width==1920&&w.height==1080){
        auto press=[&](int x,int y){
            w.ui->draw(w.width,w.height,1.f,w.s,w.stats,true);
            w.act(w.ui->down(x,y,w.s));w.ui->up();
        };
        press(1526,49);press(1644,543);press(1810,624);press(1756,658);press(1790,584);
        if(!w.s.fast()||w.s.fill!=56||!w.s.collision)throw std::runtime_error("Turbo controls failed.");
        e.create(w.s);e.draw(w.s,v,0,true);
        if(!pickLeft(w,e,v))throw std::runtime_error("Turbo picking failed.");
        e.wave();e.draw(w.s,v,14,true);
        log<<"Clicked Ludicrous, Turbo, Max and Collision. Water "<<e.count()<<"    ";checkParticles(e,log);
        press(1650,620);press(1724,543);
        if(w.s.tier!=10||!w.s.fast())throw std::runtime_error("Colossal button failed.");
        press(1804,543);
        if(w.s.tier!=12||!w.s.fast())throw std::runtime_error("Singularity button failed.");
        press(1564,508);press(1827,447);
        if(w.s.tier!=1||w.s.turbo||w.s.balanced)throw std::runtime_error("Quality controls failed.");
        press(1725,48);if(!w.s.dots)throw std::runtime_error("Particle button failed.");
        press(1645,48);if(w.s.dots)throw std::runtime_error("Surface button failed.");
        press(1082,995);
        if(!w.vortex)throw std::runtime_error("Vortex button failed.");
        w.vortex=false;
        log<<"Clicked Full, Colossal, Singularity, Standard, Particles, Surface and Vortex.\n";
    }
    for(int r:{1,2,3,4,5,8,10,12,8,1}){
        w.key(r==12?'0':r==10?'9':'0'+r);w.key('M');w.key('C');
        if(w.s.tier!=r)throw std::runtime_error("Wrong tier selected.");
        e.create(w.s);e.draw(w.s,v,0,true);
        if(!pickLeft(w,e,v))throw std::runtime_error("Could not pick the water.");
        e.wave();e.draw(w.s,v,2,true);
        e.vortex();e.draw(w.s,v,r>8?25:1,true);
        if(e.count()!=56*48*46*r*r*r)throw std::runtime_error("Particle count mismatch.");
        w.key('P');e.fresh=true;e.draw(w.s,v,1,true);
        if(e.stats.points!=unsigned(e.count()))throw std::runtime_error("Missing water points.");
        // Check for visible particles too. An indirect draw count alone misses
        // compatibility drivers that discard point sprites during shading.
        std::vector<unsigned char> pixels(size_t(w.width)*w.height*4);
        glReadBuffer(GL_BACK);
        glReadPixels(0,0,w.width,w.height,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
        size_t bluePixels=0;
        for(size_t i=0;i<pixels.size();i+=4)if(pixels[i+2]>pixels[i]+78)++bluePixels;
        if(bluePixels<pixels.size()/400)throw std::runtime_error("Particle layer was not visible.");
        log<<"Blue pixels "<<bluePixels<<"    ";
        log<<"Tier "<<r<<"    Water "<<e.count()<<"    Points "<<e.stats.points<<"    ";
        checkParticles(e,log);
        w.key('P');if(r<=8)w.key('B');w.key('S');
        w.s.fill=18;e.reset(w.s);e.draw(w.s,v,1,true);
        panel(w,e,true);SwapBuffers(w.dc);
        w.key(VK_ESCAPE);w.pump();
        if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("OpenGL error in display test.");
        log.flush();
    }
    w.key(VK_SPACE);
    for(v.sample=0;v.sample<StillSamples;++v.sample)e.draw(w.s,v,0,true);
    panel(w,e,true);glFinish();
    if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("Error in paused refinement.");
    log<<"Tier switches, collision, wave, vortex, picking, points, settings, reset and 25-sample pause passed.\n";
}
static void benchmark(const Run& run,Window& w){
    std::ofstream log(fs::path(run.report.empty()?L"DamBreak-benchmark.txt":run.report));
    if(!log)throw std::runtime_error("Cannot write benchmark file.");
    log<<std::fixed<<std::setprecision(3)<<"Dam Break   |   CUDA + OpenGL   |   "<<narrow(w.stats.gpu)<<"\n"
       <<w.width<<" x "<<w.height<<"    "<<glGetString(GL_VERSION)<<"\n"<<std::flush;
    Engine e;
#ifdef DAM_ENABLE_DLSS
    if(run.dlssTest){dlssTest(w,e,log,run);return;}
#endif
    if(run.pathTest){pathTest(w,e,log,run);return;}
    if(run.lightTest){lightTest(w,e,log);return;}
    if(run.smoke){smokeTest(w,e,log);return;}
    describeLight(log,w.s.lighting);
    auto v=w.cam.make(w.width,w.height);
    e.create(w.s);
    e.draw(w.s,v,0,true);
    if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
    if(run.pick&&!pickLeft(w,e,v))throw std::runtime_error("Missed the water.");
    if(run.wave)e.wave();
    if(run.vortex)e.vortex();
    log<<narrow(tierName(w.s.tier))<<"    "<<e.count()<<" water particles    Fill "<<w.s.fill
       <<"    "<<(w.s.fast()?"Turbo":w.s.balanced?"Balanced":"Full")<<"    "<<(w.s.dots?"Particles":"Surface")
       <<"    "<<(w.s.collision?"Collision":"Single")<<(run.wave?" + wave":"")<<(run.pick?" + splash":"")<<(run.vortex?" + vortex":"")<<"\n"
       <<"One complete physics step per frame. GPU synchronized. Excludes initialization, UI, presentation and capture.\n"
       <<run.warmup<<" warmup frames    "<<run.frames<<" measured frames    "<<stepSize(w.s.tier,w.s.stride)*1000<<" ms simulated per step    "
       <<stepStride(w.s.tier,w.s.stride)<<"x step"<<(w.s.spacetime?" + spatiotemporal FLIP":"")<<"\n"<<std::flush;
    Measurements total;
    std::vector<double> times;
    for(int i=-run.warmup;i<run.frames;i++){
        w.pump();if(w.quit)throw std::runtime_error("Benchmark interrupted.");
        auto m=e.draw(w.s,v,1,true);
        if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
        if(i>=0){
            total.physics+=m.physics;total.surface+=m.surface;total.render+=m.render;total.whole+=m.whole;
            times.push_back(m.whole);
        }
    }
    double n=run.frames;
    w.stats.physicsMs=total.physics/n;w.stats.surfaceMs=total.surface/n;w.stats.renderMs=total.render/n;
    w.stats.fps=1000*n/total.whole;w.stats.ratio=w.stats.fps*stepSize(w.s.tier,w.s.stride);
    std::sort(times.begin(),times.end());
    log<<"Mean ms   physics "<<w.stats.physicsMs<<"   reconstruction "<<w.stats.surfaceMs
       <<"   rendering "<<w.stats.renderMs<<"   frame "<<total.whole/n<<"   frame p95 "<<times[size_t(ceil(.95*n))-1]<<"\n"
       <<"Throughput "<<w.stats.fps<<" fps    Simulated seconds per wall second "<<w.stats.ratio<<"\n"
       <<"Spray "<<e.stats.spray<<"    Approx. GPU memory delta at initialization "<<e.vram<<" GiB\n";
    checkParticles(e,log);
    if(w.s.lighting.pathTrace&&!w.s.dots)verifyPaths(e,log,w.s.lighting,v);
    if(!run.clean)panel(w,e,true);
    glFinish();
    if(glGetError()!=GL_NO_ERROR)throw std::runtime_error("OpenGL reported an error.");
    if(!run.shot.empty())screenshot(run.shot,w.width,w.height);
}

// The optional playback test uses the same event loop and backbuffer swaps as
// the desktop app but keeps the window hidden. Its clock includes UI overhead.
struct PlaybackTest {
    std::ofstream log;
    std::vector<double> frameTimes;
    int remaining=0,steps=0;
    double begin=0,last=0;
    void init(const Run& run,Window& w,Engine& e){
        log.open(fs::path(run.report.empty()?L"DamBreak-benchmark.txt":run.report));
        if(!log)throw std::runtime_error("Cannot create playback report.");
        log<<std::fixed<<std::setprecision(3)<<"Dam Break   |   CUDA + OpenGL   |   "<<narrow(w.stats.gpu)<<"\n"
           <<w.width<<" x "<<w.height<<"    "<<glGetString(GL_VERSION)<<"\n"
           <<narrow(tierName(w.s.tier))<<"    "<<e.count()<<" water particles    Fill "<<w.s.fill
           <<"    "<<(w.s.fast()?"Turbo":w.s.balanced?"Balanced":"Full")<<"    "<<(w.s.dots?"Particles":"Surface")
           <<"    "<<(w.s.collision?"Collision":"Single")<<(run.wave?" + wave":"")<<(run.pick?" + splash":"")<<(run.vortex?" + vortex":"")<<"\n"
           <<"Timed playback in a hidden window. Includes physics, reconstruction, rendering, "
           <<(run.clean?"":"controls, ")<<"and buffer swaps. Excludes startup and screenshots.\n"
           <<run.warmup<<" warmup frames    "<<run.frames<<" measured frames\n"<<std::flush;
        w.s.loop=false;
        describeLight(log,w.s.lighting);log.flush();
        remaining=run.warmup;
        frameTimes.reserve(run.frames);
        auto v=w.cam.make(w.width,w.height);
        e.draw(w.s,v,0,true);
        if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
        if(run.pick&&!pickLeft(w,e,v))throw std::runtime_error("Missed the water.");
        panel(w,e,true);
        SwapBuffers(w.dc);
    }
    bool add(int n,const Run& run,Window& w,Engine& e,double frameStart){
        if(!n)return false;
        if(remaining>0){--remaining;return false;}
        if(frameTimes.empty())begin=last=frameStart;
        double end=nowSec();steps+=n;frameTimes.push_back(1000*(end-last));last=end;
        if(int(frameTimes.size())<run.frames)return false;
        double elapsed=end-begin;
        std::sort(frameTimes.begin(),frameTimes.end());
        log<<"Steps "<<steps<<"    Mean frame "<<elapsed*1000/run.frames<<" ms    Frame p95 "
           <<frameTimes[size_t(ceil(.95*run.frames))-1]<<" ms\n"
           <<"Throughput "<<run.frames/elapsed<<" fps    Simulated seconds per wall second "<<steps*stepSize(e.tier(),w.s.stride)/elapsed<<"\n"
           <<"Spray "<<e.stats.spray<<"    Approx. GPU memory delta at initialization "<<e.vram<<" GiB\n";
        checkParticles(e,log);
        if(w.s.lighting.pathTrace&&!w.s.dots)verifyPaths(e,log,w.s.lighting,w.cam.make(w.width,w.height));
        if(!run.shot.empty()){
            e.draw(w.s,w.cam.make(w.width,w.height),0,true);
            if(!e.traceProblem().empty())throw std::runtime_error(e.traceProblem());
            panel(w,e,true);screenshot(run.shot,w.width,w.height);
        }
        return true;
    }
};
static void interactive(const Run& run,Window& w){
    Engine e;
    Settings& s=w.s;
    // A launcher for a large tier should still open if other apps occupy VRAM.
    // Benchmarks never fall back to a lower particle count.
    wstring reason;
    for(;;){
        try{e.create(s);break;}
        catch(const std::exception& ex){
            if(run.playback||s.tier<=5)throw;
            if(reason.empty())reason=widen(ex.what());
            s.tier=s.tier==12?10:s.tier==10?8:5;
            s.turbo=s.tier==8;s.balanced=false;
        }
    }
    if(!reason.empty())w.say(wstring(L"Opened ")+tierName(s.tier)+L". "+reason);
    Settings applied=s;
    w.wave=run.wave;w.vortex=run.vortex;w.hide=run.clean;
    PlaybackTest test;
    if(run.playback)test.init(run,w,e);
    else{ShowWindow(w.hwnd,SW_SHOW);UpdateWindow(w.hwnd);}
    int refine=0,frames=0;
    double start=nowSec(),previous=start,hold=run.playback?0:start+.42,acc=0,simulated=0;
    Measurements total;
    auto resetRates=[&]{
        total={};frames=0;simulated=0;start=previous=nowSec();acc=0;
        w.stats.fps=w.stats.ratio=w.stats.physicsMs=w.stats.surfaceMs=w.stats.renderMs=0;
        w.uiDirty=true;
    };
    while(!w.quit){
        w.pump();if(w.quit)break;
        if(w.minimized){WaitMessage();resetRates();continue;}
        double now=nowSec();
        if(!w.stats.message.empty()&&now>w.noteUntil){w.stats.message.clear();w.dirty=w.uiDirty=true;}
        // fast() ignores the Ludicrous switch on other tiers. Keep the
        // user's Turbo preference when visiting Colossal or Singularity.
        if(s.tier>=10)s.balanced=false;
        bool reallocating=s.tier!=applied.tier||s.fast()!=applied.fast();
        bool changing=w.uiDrag&&(s.fill!=applied.fill||reallocating);
        bool rebuild=!changing&&(reallocating||s.fill!=applied.fill||s.collision!=applied.collision||w.restart||
                                (s.loop&&s.playing&&e.simTime>=8.));
        if(rebuild){
            if(reallocating){
                try{e.create(s);}
                catch(const std::exception& ex){
                    w.say(L"Could not switch quality. "+widen(ex.what()));
                    s.tier=applied.tier;s.turbo=applied.turbo;s.balanced=applied.balanced;e.create(s);
                }
            }else e.reset(s);
            w.restart=false;w.dirty=true;resetRates();now=previous;hold=now+.35;
        }
        if(s.dots!=applied.dots)e.fresh=true;
        if(s.lighting.hardware!=applied.lighting.hardware||s.lighting.pathTrace!=applied.lighting.pathTrace||
           s.lighting.traceScale!=applied.lighting.traceScale||
           s.lighting.dlss!=applied.lighting.dlss||s.lighting.rr!=applied.lighting.rr||
           s.lighting.spp!=applied.lighting.spp||s.lighting.bounces!=applied.lighting.bounces)resetRates();
        if(s.playing!=applied.playing||s.balanced!=applied.balanced||s.speed!=applied.speed||
           s.stride!=applied.stride||s.spacetime!=applied.spacetime)resetRates();
        if(!changing)applied=s;
        View v=w.cam.make(w.width,w.height);
        bool impulse=w.wave||w.vortex;
        if(w.click){impulse=e.pick(v,w.mouseX,w.mouseY)||impulse;w.click=false;}
        if(w.wave){e.wave();w.wave=false;}
        if(w.vortex){e.vortex();w.vortex=false;}
        if(impulse){s.playing=applied.playing=true;hold=0;w.dirty=w.uiDirty=true;}
        double dt=stepSize(e.tier(),s.stride),delta=std::clamp(now-previous,0.,.15);previous=now;
        // Rotate in wall time. Pausing freezes both the water and light.
        // Manually repositioning a paused light does not advance the solver.
        if(s.playing&&s.lighting.orbit&&s.lighting.preset&&!changing){
            auto& l=s.lighting;
            float a=std::fmod(l.azimuth+l.fraction+float(10.*delta),360.f);
            l.azimuth=int(a);l.fraction=a-l.azimuth;
        }else if(!s.lighting.orbit)s.lighting.fraction=0;
        int steps=0;
        if(s.playing&&!changing&&now>=hold){
            // Pace at the requested time scale where possible. Limit catch-up on
            // heavy tiers so presentation and input stay responsive under load.
            int limit=e.tier()>=5?1:e.tier()==4?2:4;
            acc=std::min(acc+std::min(delta,limit*dt)*s.speed,dt*(limit*s.speed+1));
            steps=std::min(int(acc/dt),int(ceil(limit*s.speed)));acc-=steps*dt;
            if(impulse)steps=std::max(steps,1);
        }else acc=0;
        if(w.oneStep){steps=1;w.oneStep=false;}
        if(w.dirty||steps||e.fresh)refine=0;
        bool aa=!s.playing&&!s.dots&&!w.orbit&&!w.uiDrag;
        if(!steps&&!w.dirty&&!w.save&&!e.fresh&&(!aa||refine>=StillSamples)){
            DWORD timeout=s.playing&&!changing?1:(!w.stats.message.empty()?70:INFINITE);
            MsgWaitForMultipleObjectsEx(0,nullptr,timeout,QS_ALLINPUT,MWMO_INPUTAVAILABLE);continue;
        }
        if(aa)v.sample=std::min(refine++,StillSamples-1);
        Settings active=s;active.tier=e.tier();
        auto m=e.draw(active,v,steps,true);
        if(!e.traceProblem().empty()){
            if(run.bench)throw std::runtime_error(e.traceProblem());
            // Retry the same wave without advancing physics. Start a clean
            // refinement sequence if this happened while paused.
            if(s.lighting.hardware&&s.lighting.dlss){
                auto reason=widen(e.traceProblem().substr(0,110));
                active.lighting.selectDLSS(0);s.lighting.selectDLSS(0);
                if(aa){v.sample=0;refine=1;}
                m.render+=e.draw(active,v,0,true).render;
                if(e.traceProblem().empty())w.say(L"DLSS or DLAA unavailable. Using native DXR. "+reason);
            }
            if(!e.traceProblem().empty()&&s.lighting.hardware){
                auto reason=widen(e.traceProblem().substr(0,110));
                active.lighting.hardware=s.lighting.hardware=false;
                if(aa){v.sample=0;refine=1;}
                m.render+=e.draw(active,v,0,true).render;
                if(e.traceProblem().empty())w.say(L"DXR unavailable. Using compute PT. "+reason);
            }
            if(!e.traceProblem().empty()){
                s.lighting.pathTrace=false;
                w.say(L"Using real-time lighting. "+widen(e.traceProblem().substr(0,128)));
            }
        }
        if(steps&&s.playing){
            if(!frames&&w.stats.fps==0)start=now;
            ++frames;simulated+=steps*dt;
            total.physics+=m.physics;total.surface+=m.surface;total.render+=m.render;
            double elapsed=nowSec()-start;
            if(elapsed>=.44){
                w.stats.fps=frames/elapsed;w.stats.ratio=simulated/elapsed;
                w.stats.physicsMs=total.physics/frames;w.stats.surfaceMs=total.surface/frames;w.stats.renderMs=total.render/frames;
                w.uiDirty=true;frames=0;total={};simulated=0;start=nowSec();
            }
        }
        panel(w,e);w.dirty=false;
        // Never block the message pump for all 25 refinements at high SPP.
        if(w.save&&(!aa||refine>=StillSamples)){
            w.save=false;
            try{auto path=capturePath();screenshot(path,w.width,w.height);if(!w.hide)w.say(L"Saved to Pictures");}
            catch(const std::exception& ex){w.say(widen(ex.what()));}
        }
        if(!SwapBuffers(w.dc))throw std::runtime_error("Could not present the frame.");
        if(run.playback&&test.add(steps,run,w,e,now))break;
    }
}
