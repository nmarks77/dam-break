// DirectX Raytracing 1.1 inline queries. Reservoir layouts are shared with
// the GLSL reconstruction pass. All candidate paths are replayed locally.
#include "globals.hlsli"
#include "materials.hlsli"
#include "transport.hlsli"

RWStructuredBuffer<uint4> temporalInfo : register(u0);
RWStructuredBuffer<float4> temporalRGB : register(u1);
RWStructuredBuffer<uint4> historyInfo : register(u2);
RWStructuredBuffer<float4> historyRGB : register(u3);
RWStructuredBuffer<float4> pathSum : register(u4);

float2 sign2(float2 p) {return float2(p.x<0?-1:1,p.y<0?-1:1);}
uint packGuide(float3 v) {
    v /= max(dot(abs(v),1.f.xxx),1.e-8f);
    float2 oct = v.z<0 ? (1-abs(v.yx))*sign2(v.xy) : v.xy;
    int2 bits = int2(round(clamp(oct,-1,1)*32767));
    return (uint(bits.x)&65535u)|(uint(bits.y)<<16);
}
float3 guide(uint g) {
    float2 p = float2(int(g<<16)>>16,int(g)>>16) / 32767.f;
    float3 v = float3(p,1-abs(p.x)-abs(p.y));
    if(v.z<0)v.xy=(1-abs(v.yx))*sign2(v.xy);
    return normalize(v);
}
uint kindOf(uint4 a) {return (a.z>>8)&15u;}
struct Reservoir {uint key; float sumW; float count; float3 value; uint source;};
float targetOf(float3 c) {return dot(c,float3(.2126,.7152,.0722))+.035;}
void feed(inout Reservoir r,uint seed,float3 f,float W,float count,uint src,inout uint selectSeed) {
    float weight=targetOf(f)*count*W;
    r.sumW+=weight;r.count+=count;
    if(rand01(selectSeed)*r.sumW<weight) {
        r.key=seed;r.value=f;r.source=src;
    }
}
bool compatible(int2 q,Primary h,float expected,bool temporal,out uint4 prev) {
    prev=0;
    if(any(q<0)||any(q>=int2(traceWidth,traceHeight)))return false;
    uint ix=q.x+q.y*traceWidth;
    prev=temporal?historyInfo[ix]:temporalInfo[ix];
    if(kindOf(prev)!=uint(h.kind)||(prev.z&255u)==0u)return false;
    if(dot(h.n,guide(prev.w))<(temporal?.9:.8))return false;
    float depth=temporal?historyRGB[ix].a:temporalRGB[ix].a;
    return abs(depth-expected)<max(temporal?.45:.68,expected*(temporal?.0065:.014));
}
void accumulatePath(uint id,float3 L) {
    if(pathsPerPixel>1){
        float4 value=float4(L,1);
        if(sampleNumber>0)value+=pathSum[id];
        pathSum[id]=value;
    }
}
[numthreads(8,8,1)]
void main(uint3 tid:SV_DispatchThreadID) {
    uint2 p=tid.xy,dims=uint2(traceWidth,traceHeight);
    if(any(p>=dims))return;
    uint id=p.x+p.y*traceWidth;
    bool last=(sampleNumber+1==pathsPerPixel);
    float2 jitter=.5;
    if(pathsPerPixel>1){
        uint scramble=hash32(id^hash32(sequence+0xaf7e5625u));
        float x=rand01(scramble);
        float y=rand01(scramble);
        jitter=frac(float2(x,y)+float2(float(sampleNumber)/pathsPerPixel,
                     float(reversebits(sampleNumber))*(1.f/4294967296.f)));
        // The temporal reconstructor takes full-pixel coverage over time.
        // Keep the primary samples close to its guide ray, while retaining
        // independent stochastic paths and the full native non-NGX pattern.
        if(neuralMode!=0)jitter=.5+.125*(jitter-.5);
    }
    pixelXY=(float2(p)+jitter)*res/float2(dims);
    float2 xy=(pixelXY-center)/focus;
    float3 rd=normalize(forward+right*xy.x+up*xy.y);
    uint root=hash32(id^hash32(sequence+sampleNumber+0x812d1a73u));
    uint choose=hash32(root^((phase+1u)*0x989432ddu));
    Reservoir r=(Reservoir)0;
    Primary h;
    uint flags=0;
    [branch] if(phase==0){
        // Distinguish an actual DXR triangle from a wave that reaches the
        // tank's top clipping plane. Both are shaded as a free surface.
        bool triangleHit;
        h=primaryRay(rd,triangleHit);
        if(triangleHit)flags|=16384u;
        uint key=hash32(root^0x1a75fb47u);
        float3 fresh=tracePath(h,key);
        feed(r,key,fresh,1,1,0,choose);
        [branch] if(historyOK && last && h.kind!=0) {
            float3 rel=h.p-prevEye;
            float z=dot(rel,prevForward);
            float2 uv=(prevProjection.xy+previousJitter+prevProjection.z*float2(dot(rel,prevRight),dot(rel,prevUp))/max(z,.001))/res;
            int2 q=int2(floor(uv*float2(dims)));
            uint4 old;
            [branch] if(z>.001 && compatible(q,h,length(rel),true,old)) {
                float m=min(5.f,float(old.z&255u));
                feed(r,old.x,tracePath(h,old.x),asfloat(old.y),m,1,choose);
                flags|=4096u;
            }
        }
    } else {
        uint4 here=temporalInfo[id];
        float4 raw=temporalRGB[id];
        if(kindOf(here)==0) {
            accumulatePath(id,raw.rgb);
            if(last){historyInfo[id]=here;historyRGB[id]=raw;}
            return;
        }
        h=ptPrimary(eye+rd*raw.a,guide(here.w),rd,raw.a,int(kindOf(here)));
        flags=here.z&(4096u|16384u);
        feed(r,here.x,raw.rgb,asfloat(here.y),float(here.z&255u),(here.z>>16)&3u,choose);
        uint offsets=hash32(root^0x2d7520a7u);
        float phi=rand01(offsets)*6.2831853;
        [loop] for(uint i=0;i<2;i++){
            float angle=phi+i*2.399963;
            int2 q=int2(p)+int2(round(float2(cos(angle),sin(angle))*(1.25+5.75*rand01(offsets))));
            uint4 neighbor;
            [branch] if(compatible(q,h,h.depth,false,neighbor)){
                feed(r,neighbor.x,tracePath(h,neighbor.x),asfloat(neighbor.y),float(neighbor.z&255u),2u,choose);
                flags|=8192u;
            }
        }
    }
    float W=r.sumW/(max(1.f,r.count)*targetOf(r.value));
    uint flagsOut=uint(r.count)|(uint(h.kind)<<8)|flags|(r.source<<16);
    uint4 packed=uint4(r.key,asuint(W),flagsOut,packGuide(h.n));
    float4 color=float4(r.value,h.depth);
    if(phase==0){
        temporalInfo[id]=packed;temporalRGB[id]=color;
    }else{
        accumulatePath(id,r.value*W);
        if(last){historyInfo[id]=packed;historyRGB[id]=color;}
    }
}
