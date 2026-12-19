// The DXR tracer and CUDA textures use bottom-up coordinates. Only the
// destination textures and the final motion vectors use Direct3D's Y axis.
#include "globals.hlsli"
#include "materials.hlsli"
#include "transport.hlsli"

Texture3D<float4> velocity : register(t5);
RWStructuredBuffer<uint4> historyInfo : register(u2);
RWStructuredBuffer<float4> historyRGB : register(u3);
RWStructuredBuffer<float4> pathSum : register(u4);
RWTexture2D<float4> hdrOut : register(u5);
RWTexture2D<float> depthOut : register(u6);
RWTexture2D<float2> motionOut : register(u7);
RWTexture2D<float4> normalOut : register(u8);
RWTexture2D<float4> diffuseOut : register(u9);
RWTexture2D<float4> specularOut : register(u10);
RWTexture2D<float> hitOut : register(u11);

static const float farGuide=65504.;
float3 unpackGuide(uint bits) {
    float2 p=float2(int(bits<<16)>>16,int(bits)>>16)/32767.;
    float3 n=float3(p,1.-abs(p.x)-abs(p.y));
    if(n.z<0.)n.xy=(1.-abs(n.yx))*float2(n.x<0.?-1.:1.,n.y<0.?-1.:1.);
    return normalize(n);
}
// Always read the normalized radiance from this frame. RR consumes the
// unfiltered signal. The SR path uses the existing cross-bilateral filter.
float3 currentColor(uint id,uint4 meta,float3 rgb) {
    float3 c=rgb*asfloat(meta.y);
    if(pathsPerPixel>1)c=pathSum[id].xyz/float(pathsPerPixel);
    return all(isfinite(c))?clamp(c,0.,farGuide):0.;
}
float3 sourceColor(uint2 p,uint2 dims,bool rr) {
    uint id=p.y*traceWidth+p.x;
    uint4 meta=historyInfo[id];
    float4 value=historyRGB[id];
    if(rr)return currentColor(id,meta,value.rgb);
    uint kind=(meta.z>>8)&15u;
    float3 n=unpackGuide(meta.w);
    int r=(kind==0||pathsPerPixel>=4)?1:2;
    float sharp=kind==0?1.86:min(2.85,.43+.44*log2(float(pathsPerPixel)));
    float3 rgb=0.;
    float norm=0.;
    [loop] for(int dy=-r;dy<=r;dy++) [loop] for(int dx=-r;dx<=r;dx++){
        int2 q=clamp(int2(p)+int2(dx,dy),0,int2(dims)-1);
        uint ix=q.y*traceWidth+q.x;
        uint4 other=historyInfo[ix];
        if(((other.z>>8)&15u)!=kind)continue;
        float4 raw=historyRGB[ix];
        float2 d=float2(q)-float2(p);
        float exponent=-dot(d,d)*sharp;
        if(kind!=0)exponent-=1.5*abs(raw.w-value.w)+14.*max(0.,1.-dot(n,unpackGuide(other.w)));
        float weight=exp(exponent);
        rgb+=min(24.,currentColor(ix,other,raw.rgb))*weight;
        norm+=weight;
    }
    return rgb/max(norm,1.e-6);
}

// Smooth coverage at a liquid/air boundary can place the first sample
// outside the populated MAC cells. Prefer the sample just inside the wave.
float3 travel(float3 p,float3 n) {
    if(pad0<=0.)return 0.;
    float4 a=velocity.SampleLevel(linearSampler,saturate(p/box),0.);
    float4 b=velocity.SampleLevel(linearSampler,saturate((p-.38*n)/box),0.);
    float3 v=lerp(b.xyz,a.xyz,smoothstep(.08,.52,a.w));
    return all(isfinite(v))?pad0*v:0.;
}
float2 screenMotion(float3 p,float3 displacement,bool sky) {
    // pad1,2 store the signed offset *added to projection center* in
    // native output pixels. prevProjection is always unjittered.
    float2 now=pixelXY-float2(pad1,pad2);
    float3 rel=sky?p-eye:p-displacement-prevEye;
    float z=dot(rel,prevForward);
    if(z<=.001||prevProjection.z<=0.)return 0.;
    float2 prev=prevProjection.xy+prevProjection.z*float2(dot(rel,prevRight),dot(rel,prevUp))/z;
    float2 dims=float2(traceWidth,traceHeight);
    float2 mv=(prev-now)*(dims/res)*float2(1.,-1.);
    return all(isfinite(mv))?clamp(mv,-dims,dims):0.;
}
float outsideHit(float3 p,float3 d) {
    return d.y<-.012?clamp((-base-.03-p.y)/d.y,0.,farGuide):farGuide;
}
// Follow the ideal reflected lobe. Query water triangles up to the
// analytic tank exit, then distinguish a side or bottom from open sky.
float specDistance(Primary h) {
    float3 d=reflect(h.rd,h.n);
    float3 ro=h.p+(h.n*.035+d*.04)/detail;
    if(h.kind==PT_PANE || any(ro<0.) || any(ro>box))return outsideHit(h.p,d);
    float extent=ptEnd(ro,d),t;
    if(ptCross(ro,d,extent,t))return length(ro+t*d-h.p);
    float3 end=ro+d*extent;
    if(end.y>box.y-.0001)return farGuide;
    return length(end-h.p);
}
// A flat wet pane has no motion of its own. At low Fresnel, allow the
// refracted water sheet to contribute motion according to its visibility.
// Keep the glass depth and camera parallax anchored to the primary surface.
float3 behindPane(Primary h,float F) {
    if(pad0<=0.)return 0.;
    float3 d=refract(h.rd,h.n,1./1.333);
    float3 ro=h.p+(.04*d-.035*h.n)/detail;
    if(any(ro<0.)||any(ro>box))return 0.;
    float t;
    if(!ptCross(ro,d,ptEnd(ro,d),t))return 0.;
    float3 p=ro+t*d;
    float3 v=travel(p,normalAt(p,1.04/detail));
    float ratio=h.depth/max(.01,dot(p-eye,h.rd));
    return v*(ratio*1.333*(1.-F)*opticalDepth(t).g);
}

[numthreads(8,8,1)]
void main(uint3 tid:SV_DispatchThreadID) {
    uint2 p=tid.xy,dims=uint2(traceWidth,traceHeight);
    if(any(p>=dims))return;
    uint2 dst=uint2(p.x,traceHeight-1-p.y);
    bool rr=pad3>.5;
    hdrOut[dst]=float4(sourceColor(p,dims,rr),1.);

    // A deterministic center sample agrees with the primary camera at
    // 1 SPP. At higher SPP avoid a random final sample for motion and z.
    pixelXY=(float2(p)+.5)*res/float2(dims);
    float2 xy=(pixelXY-center)/focus;
    float3 rd=normalize(forward+right*xy.x+up*xy.y);
    bool triHit;
    Primary h=primaryRay(rd,triHit);
    float3 delta=0.,kd=0.,ks=0.;
    float rough=1.,hit=0.;
    bool sky=false;

    // The tracer composites an analytic bevel over the volume. Follow
    // opaque edges, leaving clear parts of a dry pane on the layer behind.
    float3 front,back;
    float2 interval=bounds(float3(-rim,-base,-rim),box+float3(rim,0.,rim),eye,ptSafe(rd),front,back);
    float3 outer=eye+interval.x*rd;
    float2 sides=.5*box.xz+rim-abs(outer.xz-box.xz*.5);
    bool border=interval.x>0. && interval.x<interval.y &&
        (abs(front.y)>.5?front.y<0.||min(sides.x,sides.y)<rim:
         max(sides.x,sides.y)<1.14 || outer.y<.16 || outer.y>box.y-.35);
    if(border){
        h.p=outer;h.n=ptUnit(front,-rd);
        kd=float3(.15,.27,.31);
        ks=ptFresnel(sat(-dot(h.n,rd)),1./1.51);
        rough=.12;hit=outsideHit(h.p,reflect(rd,h.n));
    }else if(h.kind==0){
        float d=outsideHit(eye,rd);
        sky=d>=farGuide;
        h.p=eye+rd*d;
        h.n=sky?-rd:float3(0.,1.,0.);
        kd=sky?0.:float3(.87,.91,.95);
    }else{
        float cosine=sat(-dot(h.n,rd));
        if(h.kind==PT_FREE){
            float air=volume.SampleLevel(linearSampler,saturate(h.p/box),0.).g;
            float foam=(1.-exp(-air*foamLevel*1.28))*smoothstep(.09,.59,air);
            kd=foam*float3(.92,.97,1.);
            ks=(1.-foam)*ptFresnel(cosine,1./1.333);
            rough=lerp(.028,.86,foam);
            delta=travel(h.p,h.n);
        }else if(h.kind==PT_PANE){
            float F=ptPaneF(cosine,1.,1.333);
            ks=F;rough=.018;
            delta=behindPane(h,F);
        }else{
            float coat=.025+.28*pow5(1.-cosine);
            float lines=grid(h.p.xz-box.xz*.5,clamp(480./focus,.18,.72));
            kd=(1.-coat)*(float3(.86,.91,.95)-.15*lines);
            ks=coat;rough=.35;
        }
        if(rr)hit=specDistance(h);
    }
    float z=sky?farGuide:dot(h.p-eye,forward);
    z=isfinite(z)?clamp(z,.1,farGuide):farGuide;
    // Positive view-space depth for RR, conventional D3D depth for SR.
    depthOut[dst]=rr?z:saturate((1.-.1/z)/(1.-.1/farGuide));
    motionOut[dst]=screenMotion(h.p,delta,sky);
    normalOut[dst]=float4(ptUnit(h.n,-rd),saturate(rough));
    diffuseOut[dst]=float4(saturate(kd),1.);
    specularOut[dst]=float4(saturate(ks),1.);
    hitOut[dst]=isfinite(hit)?clamp(hit,0.,farGuide):0.;
}
