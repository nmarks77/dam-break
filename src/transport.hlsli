// Water transport for both fresh samples and replayed paths. The density
// field still provides smooth shading normals, foam and boundary conditions.
// The open water surface is a two-sided opaque triangle mesh. Refraction
// advances a path explicitly, so DXR only needs the closest crossing.
struct Primary { float3 p; float3 n; float3 rd; float depth; int kind; };
static const int PT_FREE=1, PT_PANE=2, PT_BED=3;

Primary ptPrimary(float3 p,float3 n,float3 rd,float depth,int kind) {
    Primary h={p,n,rd,depth,kind};
    return h;
}
float3 ptSafe(float3 d) {
    return max(abs(d),1.e-7)*(2.*step(0.,d)-1.);
}
float3 ptUnit(float3 a,float3 fallback) {
    float m=dot(a,a);
    return m>1.e-12 ? a*rsqrt(m) : fallback;
}
float ptEnd(float3 p,float3 d) {
    float3 t=(step(0.,d)*box-p)/ptSafe(d);
    return max(0.,min(t.x,min(t.y,t.z)));
}

// The caller offsets secondary rays to the correct side of the interface.
// Clip to the tank. No face culling, since the eye can see either side.
bool ptCross(float3 pos,float3 dir,float stop,out float hitT) {
    hitT=stop;
    if(stop<=.00012)return false;
    RayDesc ray;
    ray.Origin=pos;
    ray.Direction=dir;
    ray.TMin=.00012;
    ray.TMax=stop;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(waterAS,RAY_FLAG_NONE,0xff,ray);
    while(query.Proceed()) {}
    if(query.CommittedStatus()!=COMMITTED_TRIANGLE_HIT)return false;
    hitT=query.CommittedRayT();
    return true;
}
// For the analytic first-reflection split, any intervening sheet is enough.
bool ptOccluded(float3 pos,float3 dir,float stop) {
    if(stop<=.00012)return false;
    RayDesc ray;
    ray.Origin=pos;
    ray.Direction=dir;
    ray.TMin=.00012;
    ray.TMax=stop;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES |
             RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(waterAS,RAY_FLAG_NONE,0xff,ray);
    while(query.Proceed()) {}
    return query.CommittedStatus()==COMMITTED_TRIANGLE_HIT;
}

// Resolve foam near both interfaces with thin end intervals. Use stratified
// samples for their interior so the cost is bounded even for long paths.
// The extra jitter is derived from the same path seed on every replay.
float ptBubbles(float3 origin,float3 dir,float dist,float jitter) {
    if(foamLevel<=0. || dist<=0.)return 0.;
    float edge=min(dist*.5,1.2/detail);
    float3 uv=origin/box, stepUV=dir/box;
    float result=edge*(volume.SampleLevel(linearSampler,uv+stepUV*(edge*.5),0).g+
                       volume.SampleLevel(linearSampler,uv+stepUV*(dist-edge*.5),0).g);
    float rest=dist-2.*edge;
    if(rest>0.) {
        int count=clamp(int(rest*.30)+1,1,6);
        float ds=rest/count;
        [loop] for(int i=0;i<count;++i) {
            float t=edge+(i+jitter)*ds;
            result+=ds*volume.SampleLevel(linearSampler,uv+stepUV*t,0).g;
        }
    }
    return result;
}

float3 ptSurface(float3 p,float3 rd,bool first) {
    float3 n=normalAt(p,1.04/detail);
    float3 broad=normalAt(p,1.82/sqrt(detail));
    n=ptUnit(lerp(n,broad,.48*smoothstep(.23,.93,dot(n,broad))),n);
    if(first) {
        float3 top=waveSheet(p.xz);
        float align=smoothstep(.42,.84,n.y)*(1.-smoothstep(.4,2.1,abs(top.x-p.y)*detail));
        float px=length(p-eye)/(focus*max(.14,abs(dot(n,rd))));
        float3 ripple=ripples(p.xz,lerp(p.y,top.x,align),px);
        float3 waveN=ptUnit(n-float3(ripple.y,0.,ripple.z)*max(.53,n.y),n);
        n=ptUnit(lerp(waveN,sheetNormal(top,ripple),align),n);
    }
    return dot(n,rd)>0.?-n:n;
}
Primary primaryRay(float3 rd,out bool triangleHit) {
    triangleHit=false;
    float3 entry,leave;
    float2 interval=bounds((float3)0.,box,eye,ptSafe(rd),entry,leave);
    if(interval.x>0. && interval.y>interval.x) {
        float3 x=eye+rd*interval.x;
        if(field(x)>=ISO) {
            return ptPrimary(x,ptUnit(entry,-rd),rd,interval.x,entry.y>.5?PT_FREE:PT_PANE);
        }
        float t;
        if(ptCross(x,rd,interval.y-interval.x,t)) {
            triangleHit=true;
            float distanceToHit=interval.x+t;
            float3 p=eye+rd*distanceToHit;
            return ptPrimary(p,ptSurface(p,rd,true),rd,distanceToHit,PT_FREE);
        }
        // A dry part of the bed can still reflect the moving dam. Treat
        // that floor as a true diffuse camera vertex as well.
        if(leave.y<-.5)return ptPrimary(eye+rd*interval.y,float3(0.,1.,0.),rd,interval.y,PT_BED);
    }
    return ptPrimary(eye+rd*1.e4,float3(0.,1.,0.),rd,1.e4,0);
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
float3 ptCosine(float3 n,float u,float v) {
    float3 t=normalize(cross(abs(n.y)>.9?float3(1.,0.,0.):float3(0.,1.,0.),n));
    float a=v*6.28318530718;
    return sqrt(max(0.,1.-u))*n+sqrt(u)*(cos(a)*t+sin(a)*cross(n,t));
}
float3 ptOutside(float3 p,float3 d) {
    if(d.y<-.012) {
        float3 c=ground(p,d);
        return c*c;
    }
    return env(d);
}
float3 ptFoamLight(float3 p,float3 n,bool wet) {
    if(lightMode==0)return float3(.62,.73,.84)*(.8+.2*n.y);
    if(wet) {
        float flux=shafts.SampleLevel(linearSampler,saturate(p/box),0.);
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
void ptMedium(float3 p,float3 dir,float dist,float bubbles,float jitter,
              inout float3 beta,inout float3 radiance) {
    float3 T=opticalDepth(dist);
    float3 ambient=lightMode==0?white:roomRGB();
    float3 source=(1.-T)*float3(.032,.095,.18)*ambient;
    if(lightMode!=0 && haze>0. && dist>.03) {
        int count=clamp(int(dist*.33)+1,1,14);
        float ds=dist/float(count);
        float3 fade=opticalDepth(ds),atten=opticalDepth(ds*jitter);
        float3 energy=(float3)0.;
        for(int i=0;i<count;++i) {
            float3 q=p+dir*(ds*(float(i)+jitter));
            float flux=shafts.SampleLevel(linearSampler,q/box,0.);
            energy+=atten*flux;
            atten*=fade;
        }
        float phaseWeight=.69+.62*sq(sat(dot(dir,sunDir)));
        source+=energy*ds*haze*phaseWeight*keyLight()*float3(.0075,.013,.0185);
    }
    float clear=exp(-.094*foamLevel*bubbles);
    float3 aerosol=ambient*float3(.16,.27,.4);
    if(lightMode!=0)aerosol+=keyLight()*float3(.12,.20,.26);
    radiance+=beta*lerp(aerosol,source,clear);
    beta*=T*clear;
}

float3 tracePath(Primary hit,uint seed) {
    float3 rd=hit.rd;
    float3 nf,nb;
    float2 outer=bounds(float3(-rim,-base,-rim),box+float3(rim,0.,rim),eye,ptSafe(rd),nf,nb);
    bool rimHit=outer.x<outer.y && outer.x>0.;
    float px=clamp(outer.x/focus,.06,.7);
    if(hit.kind==0) {
        float3 col=ground(eye,rd);
        if(rimHit) {
            col=glass(col,eye+rd*outer.y,rd,nb,false,px);
            col=glass(col,eye+rd*outer.x,rd,nf,true,px);
        }
        return max(col,(float3)0.)*max(col,(float3)0.);
    }
    float3 p=clamp(hit.p,(float3)0.,box),n=ptUnit(hit.n,-rd),d=rd;
    float3 beta=(float3)1.,L=(float3)0.;
    int material=hit.kind;
    bool wet=false;
    [loop] for(uint bounceIndex=0;bounceIndex<maxDepth;++bounceIndex) {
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
                beta*=float3(.223,.242,.255);
                d=ptCosine(n,u,v);
            }
        } else {
            bool pane=material==PT_PANE;
            bool leaving=pane && bounceIndex!=0;
            float ni=wet?1.333:1.;
            float nt=(wet||leaving)?1.:1.333;
            float eta=ni/nt;
            float F=pane?ptPaneF(c,ni,nt):ptFresnel(c,eta);
            float3 transmitted=refract(d,n,eta);
            if(dot(transmitted,transmitted)<.5)F=1.;
            float foam=0.;
            if(!pane && foamLevel>0.) {
                float air=volume.SampleLevel(linearSampler,p/box,0.).g;
                foam=(1.-exp(-air*foamLevel*1.28))*smoothstep(.09,.59,air);
                if(foam>.001) {
                    L+=beta*foam*.74*float3(.92,.97,1.)*ptFoamLight(p,n,wet);
                    beta*=1.-foam*.74;
                    foam=.26*foam/max(.0001,1.-foam*.74);
                }
            }
            // Split off first-surface reflections that reach the room with
            // no intervening water. This keeps bright glints stable instead
            // of seeing the entire sun only on a rare specular coin flip.
            // Occluded reflections still run through the path sampler.
            if(bounceIndex==0 && !pane && F>0. && F<1.){
                float3 reflected=reflect(d,n);
                if(reflected.y>.001){
                    float3 start=p+n*(.035/detail)+reflected*(.04/detail);
                    float stop=ptEnd(start,reflected);
                    bool outside=any(start<0.)||any(start>box);
                    if(outside||!ptOccluded(start,reflected,stop)){
                        float part=(1.-foam)*F;
                        L+=beta*part*env(reflected);
                        beta*=1.-part;
                        foam/=max(1.e-6,1.-part);
                        F=0.;
                    }
                }
            }
            if(choose<foam) {
                beta*=float3(.87,.92,.96);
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
        float eps=.035/detail;
        float3 ro=p+n*(dot(n,d)>0.?eps:-eps)+d*(.04/detail);
        if(any(ro<0.) || any(ro>box)) {
            L+=beta*ptOutside(p,d);
            break;
        }
        float edge=ptEnd(ro,d);
        float t;
        bool crosses=ptCross(ro,d,edge,t);
        if(wet) {
            float bubbles=ptBubbles(ro,d,t,frac(jitter+.381966));
            ptMedium(ro,d,t,bubbles,jitter,beta,L);
        }
        p=clamp(ro+d*t,(float3)0.,box);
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
    if(any(isnan(L))||any(isinf(L)))L=float3(.015,.04,.08);
    float3 visible=max(L,(float3)0.);
    if(rimHit) {
        float3 pane=glass(sqrt(visible),eye+rd*outer.x,rd,nf,true,px);
        visible=pane*pane;
    }
    return max((float3).00001,visible);
}
