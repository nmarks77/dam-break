#pragma once

// Transport shared by fresh paths and primary-sample replay. Apart from the
// primary intersection all random decisions are a function of the path seed.
// The glass rim is an analytic foreground layer. Water is a closed dielectric
// bounded by its reconstructed density isosurface and the sides of the tank.
namespace dam_shaders {
inline constexpr char transport[] = R"GLSL(
struct Primary { vec3 p; vec3 n; vec3 rd; float depth; int kind; };
const int PT_FREE=1, PT_PANE=2, PT_BED=3;

vec3 ptSafe(vec3 d) {
    return mix(d,mix(vec3(-1.e-7),vec3(1.e-7),step(vec3(0.),d)),
               lessThan(abs(d),vec3(1.e-7)));
}
vec3 ptUnit(vec3 a,vec3 fallback) {
    float m=dot(a,a);
    return m>1.e-12 ? a*inversesqrt(m) : fallback;
}
float ptEnd(vec3 p,vec3 d) {
    vec3 t=(mix(vec3(0.),box,step(vec3(0.),d))-p)/ptSafe(d);
    return max(0.,min(t.x,min(t.y,t.z)));
}
// Locate a change of medium. Dry segments traverse empty occupancy bricks
// exactly. Water segments also integrate the local entrained-foam density.
bool ptCross(vec3 pos,vec3 dir,float stop,bool wet,bool first,
             out float hitT,out float bubbles) {
    float cell=1./detail;
    float stepMax=1.50*sqrt(cell);
    float t=0.,edge=-1.,f=wet?1.:0.;
    vec3 inv=1./ptSafe(dir), side=step(vec3(0.),dir);
    hitT=stop;
    bubbles=0.;
    int limit=first?1300:320;
    for(int i=0;i<limit && t<stop;++i) {
        if(!wet && detail>=3. && t>=edge) {
            vec3 x=pos+dir*t;
            float width=8.*cell;
            ivec3 b=clamp(ivec3(floor(x/width)),ivec3(0),textureSize(bricks,0)-1);
            vec3 endT=((vec3(b)+side)*width-x)*inv;
            edge=t+max(.0001,min(endT.x,min(endT.y,endT.z)))+.0001;
            if(texelFetch(bricks,b,0).r==0u) {
                t=edge;f=0.;continue;
            }
        }
        float ds=(f<.006||f>.94?1.55:.72)*cell;
        if(!first) {
            // Tight steps at ray launch avoid jumping through thin sheets.
            ds=t<2.5*cell?.62*cell:max(ds,min(stepMax,.39+.085*t));
            if(!wet && detail>=3.)ds=min(ds,max(.0001,edge-t));
        }
        float nextT=min(t+ds,stop);
        vec2 sampleRG=textureLod(volume,(pos+nextT*dir)/box,0.).rg;
        if((sampleRG.x>=ISO)!=wet) {
            float lo=t,hi=nextT,fl=f,fh=sampleRG.x;
            for(int k=0;k<2;++k) {
                float mid=mix(lo,hi,clamp((ISO-fl)/(fh-fl),.06,.94));
                float fm=field(pos+mid*dir);
                if((fm>=ISO)==wet){lo=mid;fl=fm;}else{hi=mid;fh=fm;}
            }
            hitT=mix(lo,hi,sat((ISO-fl)/(fh-fl)));
            return true;
        }
        if(wet)bubbles+=sampleRG.y*(nextT-t);
        f=sampleRG.x;t=nextT;
    }
    return false;
}

vec3 ptSurface(vec3 p,vec3 rd,bool first) {
    vec3 n=normalAt(p,1.04/detail);
    vec3 broad=normalAt(p,1.82/sqrt(detail));
    n=ptUnit(mix(n,broad,.48*smoothstep(.23,.93,dot(n,broad))),n);
    if(first) {
        vec3 top=waveSheet(p.xz);
        float align=smoothstep(.42,.84,n.y)*(1.-smoothstep(.4,2.1,abs(top.x-p.y)*detail));
        float px=length(p-eye)/(focus*max(.14,abs(dot(n,rd))));
        vec3 ripple=ripples(p.xz,mix(p.y,top.x,align),px);
        vec3 waveN=ptUnit(n-vec3(ripple.y,0.,ripple.z)*max(.53,n.y),n);
        n=ptUnit(mix(waveN,sheetNormal(top,ripple),align),n);
    }
    return dot(n,rd)>0.?-n:n;
}
Primary primaryRay(vec3 rd) {
    vec3 entry,leave;
    vec2 interval=bounds(vec3(0.),box,eye,ptSafe(rd),entry,leave);
    if(interval.x>0. && interval.y>interval.x) {
        vec3 x=eye+rd*interval.x;
        if(field(x)>=ISO) {
            return Primary(x,ptUnit(entry,-rd),rd,interval.x,entry.y>.5?PT_FREE:PT_PANE);
        }
        float t,bubbles;
        if(ptCross(x,rd,interval.y-interval.x,false,true,t,bubbles)) {
            float distanceToHit=interval.x+t;
            vec3 p=eye+rd*distanceToHit;
            return Primary(p,ptSurface(p,rd,true),rd,distanceToHit,PT_FREE);
        }
        // A dry part of the bed can still reflect the moving dam. Treat
        // that floor as a true diffuse camera vertex as well.
        if(leave.y<-.5)return Primary(eye+rd*interval.y,vec3(0.,1.,0.),rd,interval.y,PT_BED);
    }
    return Primary(eye+rd*1.e4,vec3(0.,1.,0.),rd,1.e4,0);
}

// Unpolarized Fresnel reflectance. eta is the incoming/outgoing IOR ratio.
float ptFresnel(float c,float eta) {
    float cos2=1.-eta*eta*max(0.,1.-c*c);
    if(cos2<=0.)return 1.;
    float ct=sqrt(cos2);
    float rs=(eta*c-ct)/max(1.e-6,eta*c+ct);
    float rp=(c-eta*ct)/max(1.e-6,c+eta*ct);
    return sat(.5*(rs*rs+rp*rp));
}
// Sum incoherent internal reflections in a thin parallel plate. Net
// transmission obeys Snell's law between the two exterior media.
float ptPaneF(float c,float ni,float nt) {
    float ratio=ni/1.51;
    float a=ptFresnel(c,ratio);
    float b=ptFresnel(sqrt(max(0.,1.-ratio*ratio*(1.-c*c))),1.51/nt);
    return sat(a+sq(1.-a)*b/max(.000001,1.-a*b));
}
vec3 ptCosine(vec3 n,float u,float v) {
    vec3 t=normalize(cross(abs(n.y)>.9?vec3(1.,0.,0.):vec3(0.,1.,0.),n));
    float a=v*6.28318530718;
    return sqrt(max(0.,1.-u))*n+sqrt(u)*(cos(a)*t+sin(a)*cross(n,t));
}
vec3 ptOutside(vec3 p,vec3 d) {
    if(d.y<-.012) {
        vec3 c=ground(p,d);
        return c*c;
    }
    return env(d);
}
vec3 ptFoamLight(vec3 p,vec3 n,bool wet) {
    if(lightMode==0)return vec3(.62,.73,.84)*(.8+.2*n.y);
    if(wet) {
        float flux=textureLod(shafts,clamp(p/box,vec3(0.),vec3(1.)),0.).r;
        return .59*roomRGB()+.68*keyLight()*flux;
    }
    float nl=sat(dot(n,sunDir));
    float vis=1.;
    if(nl>0.) {
        float extent=ptEnd(p,sunDir);
        float t=.46;
        for(int k=0;k<7 && t<extent;++k) {
            float occluder=field(p+t*sunDir);
            vis*=1.-.87*smoothstep(.12,.5,occluder);
            t=1.82*t+.54;
        }
    }
    return .65*roomRGB()+vis*nl*keyLight();
}

// Transmittance along the entire segment and a stratified estimate of
// single scattering from the refracted source. The incoming light field
// already includes extinction on the source-to-scatterer part of the path.
void ptMedium(vec3 p,vec3 dir,float dist,float bubbles,float jitter,
              inout vec3 beta,inout vec3 radiance) {
    vec3 T=opticalDepth(dist);
    vec3 ambient=lightMode==0?white:roomRGB();
    vec3 source=(1.-T)*vec3(.032,.095,.18)*ambient;
    if(lightMode!=0 && haze>0. && dist>.03) {
        int count=clamp(int(dist*.33)+1,1,14);
        float ds=dist/float(count);
        vec3 fade=opticalDepth(ds),atten=opticalDepth(ds*jitter);
        vec3 energy=vec3(0.);
        for(int i=0;i<count;++i) {
            vec3 q=p+dir*(ds*(float(i)+jitter));
            float flux=textureLod(shafts,q/box,0.).r;
            energy+=atten*flux;
            atten*=fade;
        }
        float phase=.69+.62*sq(sat(dot(dir,sunDir)));
        source+=energy*ds*haze*phase*keyLight()*vec3(.0075,.013,.0185);
    }
    float clear=exp(-.094*foamLevel*bubbles);
    vec3 aerosol=ambient*vec3(.16,.27,.4);
    if(lightMode!=0)aerosol+=keyLight()*vec3(.12,.20,.26);
    radiance+=beta*mix(aerosol,source,clear);
    beta*=T*clear;
}

vec3 tracePath(Primary hit,uint seed) {
    vec3 rd=hit.rd;
    vec3 nf,nb;
    vec2 outer=bounds(vec3(-rim,-base,-rim),box+vec3(rim,0.,rim),eye,ptSafe(rd),nf,nb);
    bool rimHit=outer.x<outer.y && outer.x>0.;
    float px=clamp(outer.x/focus,.06,.7);
    if(hit.kind==0) {
        vec3 col=ground(eye,rd);
        if(rimHit) {
            col=glass(col,eye+rd*outer.y,rd,nb,false,px);
            col=glass(col,eye+rd*outer.x,rd,nf,true,px);
        }
        return max(col,vec3(0.))*max(col,vec3(0.));
    }
    vec3 p=clamp(hit.p,vec3(0.),box),n=ptUnit(hit.n,-rd),d=rd;
    vec3 beta=vec3(1.),L=vec3(0.);
    int material=hit.kind;
    bool wet=false;
    for(int bounceIndex=0;bounceIndex<maxDepth;++bounceIndex) {
        // Fixed random dimensions per bounce even when material or path
        // length changes during a spatial/temporal primary-sample shift.
        uint rng=hash32(seed+0x9e3779b9u*(uint(bounceIndex)+1u));
        float choose=rand01(rng);
        float u=rand01(rng);
        float v=rand01(rng);
        float jitter=rand01(rng);
        float c=sat(-dot(n,d));
        if(material==PT_BED) {
            // The direct source on the tank floor is sampled by the
            // refracted caustic mesh. Trace the remaining diffuse bounce.
            float coat=.025+.28*pow5(1.-c);
            if(choose<coat)d=reflect(d,n);
            else {
                L+=beta*.73*bed(p.xz);
                beta*=vec3(.223,.242,.255);
                d=ptCosine(n,u,v);
            }
        } else {
            bool pane=material==PT_PANE;
            bool leaving=pane && bounceIndex!=0;
            float ni=wet?1.333:1.;
            float nt=(wet||leaving)?1.:1.333;
            float eta=ni/nt;
            float F=pane?ptPaneF(c,ni,nt):ptFresnel(c,eta);
            vec3 transmitted=refract(d,n,eta);
            if(dot(transmitted,transmitted)<.5)F=1.;
            float foam=0.;
            if(!pane && foamLevel>0.) {
                float air=textureLod(volume,p/box,0.).g;
                foam=(1.-exp(-air*foamLevel*1.28))*smoothstep(.09,.59,air);
                if(foam>.001) {
                    L+=beta*foam*.74*vec3(.92,.97,1.)*ptFoamLight(p,n,wet);
                    beta*=1.-foam*.74;
                    foam=.26*foam/max(.0001,1.-foam*.74);
                }
            }
            // Split off first-surface reflections that reach the room with
            // no intervening water. This keeps bright glints stable instead
            // of seeing the entire sun only on a rare specular coin flip.
            // Occluded reflections still run through the path sampler.
            if(bounceIndex==0 && !pane && F>0. && F<1.){
                vec3 reflected=reflect(d,n);
                if(reflected.y>.001){
                    vec3 start=p+n*(.18/detail)+reflected*(.2/detail);
                    float stop=ptEnd(start,reflected),s,foamSum;
                    bool outside=any(lessThan(start,vec3(0.)))||any(greaterThan(start,box));
                    if(outside||!ptCross(start,reflected,stop,false,false,s,foamSum)){
                        float part=(1.-foam)*F;
                        L+=beta*part*env(reflected);
                        beta*=1.-part;
                        foam/=max(1.e-6,1.-part);
                        F=0.;
                    }
                }
            }
            if(choose<foam) {
                beta*=vec3(.87,.92,.96);
                d=ptCosine(n,u,v);
            } else {
                // Sample specular lobes proportional to Fresnel, so their
                // factors cancel in f / pdf. Apply radiance-mode eta^2 on
                // transmission. It cancels for paired entry/exit events.
                bool specular=(choose-foam)<(1.-foam)*F || F>=1.;
                if(pane && bounceIndex==0) {
                    // The first exterior reflection necessarily escapes.
                    // Split it analytically to suppress sparkle on flat glass.
                    L+=beta*F*ptOutside(p,reflect(d,n));
                    beta*=1.-F;
                    specular=false;
                }
                if(specular)d=reflect(d,n);
                else {
                    d=transmitted;
                    beta*=eta*eta;
                    if(leaving) {
                        L+=beta*ptOutside(p,d);
                        break;
                    }
                    wet=!wet;
                }
            }
        }
        if(bounceIndex+1>=maxDepth || max(beta.x,max(beta.y,beta.z))<.001)break;
        d=ptUnit(d,n);
        // Offset on the selected side of the interface. The ray may cross
        // a second sheet, enter a trapped air pocket, or meet glass first.
        float eps=.14/detail;
        vec3 ro=p+n*(dot(n,d)>0.?eps:-eps)+d*(.19/detail);
        if(any(lessThan(ro,vec3(0.))) || any(greaterThan(ro,box))) {
            L+=beta*ptOutside(p,d);
            break;
        }
        float edge=ptEnd(ro,d);
        float t,bubbles;
        bool crosses=ptCross(ro,d,edge,wet,false,t,bubbles);
        if(wet)ptMedium(ro,d,t,bubbles,jitter,beta,L);
        p=clamp(ro+d*t,vec3(0.),box);
        if(crosses) {
            n=ptSurface(p,d,false);
            material=PT_FREE;
        } else {
            n=-exitNormal(p);
            if(n.y>.5)material=PT_BED;
            else if(n.y<-.5) {
                if(!wet){L+=beta*env(d);break;}
                material=PT_FREE;
            }else material=PT_PANE;
        }
    }
    if(any(isnan(L))||any(isinf(L)))L=vec3(.015,.04,.08);
    vec3 visible=max(L,vec3(0.));
    if(rimHit) {
        vec3 pane=glass(sqrt(visible),eye+rd*outer.x,rd,nf,true,px);
        visible=pane*pane;
    }
    return max(vec3(.00001),visible);
}
)GLSL";
} // namespace dam_shaders
