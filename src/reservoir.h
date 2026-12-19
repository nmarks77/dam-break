#pragma once

// ReSTIR PT using primary-sample-space replay. See Lin et al. (2022),
// Generalized Resampled Importance Sampling, sections 6.3 and 8.
// The uniform random vector is represented by a counter-based path seed.
// Each previously selected path is traced again at the destination. Its
// random-vector shift is the identity, so no surface area Jacobian is used.
namespace dam_shaders {
inline constexpr char replayHeader[] = R"GLSL(
#define PATH_PASS
vec2 pixelXY;
uniform int maxDepth;
uint hash32(uint x){
  x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
  return x;
}
float rand01(inout uint s){
  s+=0x9e3779b9u;
  return (float(hash32(s)>>9)+.5)*(1./8388608.);
}
)GLSL";

inline constexpr char guides[] = R"GLSL(
layout(binding=7) uniform usampler2D pathInfo;
layout(binding=8) uniform sampler2D pathRGB;
vec2 octSign(vec2 p) { return vec2(p.x<0.?-1.:1.,p.y<0.?-1.:1.); }
uint packGuide(vec3 v){
  v/=max(dot(abs(v),vec3(1.)),1.e-8);
  return packSnorm2x16(v.z<0.?(1.-abs(v.yx))*octSign(v.xy):v.xy);
}
vec3 guide(uint data){
  vec2 p=unpackSnorm2x16(data);
  vec3 v=vec3(p,1.-abs(p.x)-abs(p.y));
  if(v.z<0.)v.xy=(1.-abs(v.yx))*octSign(v.xy);
  return normalize(v);
}
uint kindOf(uvec4 data){return (data.z>>8)&15u;}
)GLSL";

inline constexpr char resample[] = R"GLSL(
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(binding=0,rgba32ui) writeonly uniform uimage2D outInfo;
layout(binding=1,rgba32f) writeonly uniform image2D outRGB;
layout(binding=2,rgba32f) uniform image2D pathSum;
uniform int sampleNumber,pathsPerPixel;
uniform int phase,historyOK,sequence;
uniform vec3 prevEye,prevRight,prevUp,prevForward,prevProjection;

struct PoolState { uint key; float sumW; float count; vec3 value; uint source; };
// A small positive target keeps support even if an old path was black.
float targetOf(vec3 c){return dot(c,vec3(.2126,.7152,.0722))+.035;}
void feed(inout PoolState r,uint seed,vec3 f,float W,float m,uint src,inout uint selection){
  // f is the path throughput estimator (already divided by proposal PDF).
  // W is the source reservoir normalization, not its accumulated weight.
  float weight=targetOf(f)*m*W;
  r.sumW+=weight;
  r.count+=m;
  if(rand01(selection)*r.sumW<weight){
    r.key=seed;r.value=f;r.source=src;
  }
}
bool compatible(ivec2 q,ivec2 dims,Primary h,float expected,bool temporal,out uvec4 prev){
  if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,dims)))return false;
  prev=texelFetch(pathInfo,q,0);
  if(kindOf(prev)!=uint(h.kind)||(prev.z&255u)==0u)return false;
  float alignment=dot(h.n,guide(prev.w));
  if(alignment<(temporal?.90:.80))return false;
  float delta=abs(texelFetch(pathRGB,q,0).a-expected);
  return delta<max(temporal?.45:.68,expected*(temporal?.0065:.014));
}
// One invocation owns a pixel. The barrier between subpasses makes the
// prior sum visible. Alpha tracks the actual sample count for diagnostics.
void accumulatePath(ivec2 p,vec3 rgb) {
  if(pathsPerPixel==1)return;
  vec4 prior=vec4(0.);
  if(sampleNumber>0)prior=imageLoad(pathSum,p);
  imageStore(pathSum,p,prior+vec4(rgb,1.));
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),dims=imageSize(outInfo);
  if(any(greaterThanEqual(p,dims)))return;
  // Randomly rotate a Hammersley point set per pixel and frame. Recompute
  // the exact same camera ray in both phases of each sample.
  vec2 sub=vec2(.5);
  if(pathsPerPixel>1){
    uint scramble=hash32(uint(p.x+p.y*dims.x)^hash32(uint(sequence)-uint(sampleNumber)+0xaf7e5625u));
    float rx=rand01(scramble);
    float ry=rand01(scramble);
    sub=fract(vec2(rx,ry)+vec2(float(sampleNumber)/float(pathsPerPixel),
              float(bitfieldReverse(uint(sampleNumber)))*(1./4294967296.)));
  }
  pixelXY=(vec2(p)+sub)*res/vec2(dims);
  vec2 xy=(pixelXY-center)/focus;
  vec3 rd=normalize(forward+right*xy.x+up*xy.y);
  uint root=hash32(uint(p.x+p.y*dims.x)^hash32(uint(sequence)+0x812d1a73u));
  uint choose=hash32(root^uint(phase+1)*0x989432ddu);
  PoolState poolR=PoolState(0u,0.,0.,vec3(0.),0u);
  Primary h;
  uint flags=0u;
  if(phase==0){
    h=primaryRay(rd);
    uint key=hash32(root^0x1a75fb47u);
    vec3 fresh=tracePath(h,key);
    feed(poolR,key,fresh,1.,1.,0u,choose);
    if(historyOK!=0 && h.kind!=0){
      vec3 rel=h.p-prevEye;
      float z=dot(rel,prevForward);
      vec2 uv=(prevProjection.xy+prevProjection.z*vec2(dot(rel,prevRight),dot(rel,prevUp))/max(z,.001))/res;
      ivec2 q=ivec2(floor(uv*vec2(dims)));
      uvec4 old;
      if(z>.001&&compatible(q,dims,h,length(rel),true,old)){
        // Limit confidence, never carry old pixel RGB into a new wave.
        float m=min(5.,float(old.z&255u));
        feed(poolR,old.x,tracePath(h,old.x),uintBitsToFloat(old.y),m,1u,choose);
        flags|=4096u;
      }
    }
  }else{
    // Read the completed immutable temporal image. A separate dispatch and
    // memory barrier prevent spatial feedback from partially written neighbors.
    uvec4 here=texelFetch(pathInfo,p,0);
    vec4 raw=texelFetch(pathRGB,p,0);
    if(kindOf(here)==0u){
      accumulatePath(p,raw.rgb);
      if(sampleNumber+1==pathsPerPixel){imageStore(outInfo,p,here); imageStore(outRGB,p,raw);}
      return;
    }
    h=Primary(eye+rd*raw.a,guide(here.w),rd,raw.a,int(kindOf(here)));
    flags=here.z&4096u;
    feed(poolR,here.x,raw.rgb,uintBitsToFloat(here.y),float(here.z&255u),(here.z>>16)&3u,choose);
    uint offsets=hash32(root^0x2d7520a7u);
    float phi=rand01(offsets)*6.2831853;
    for(int i=0;i<2;++i){
      float angle=phi+float(i)*2.399963;
      ivec2 q=p+ivec2(round(vec2(cos(angle),sin(angle))*(1.25+5.75*rand01(offsets))));
      uvec4 neighbor;
      if(compatible(q,dims,h,h.depth,false,neighbor)){
        feed(poolR,neighbor.x,tracePath(h,neighbor.x),uintBitsToFloat(neighbor.y),
             float(neighbor.z&255u),2u,choose);
        flags|=8192u;
      }
    }
  }
  float W=poolR.sumW/(max(1.,poolR.count)*targetOf(poolR.value));
  if(phase!=0){
    accumulatePath(p,poolR.value*W);
    // Only the last subpass publishes history. Intermediate spatial passes
    // must never overwrite the previous frame's reservoir.
    if(sampleNumber+1<pathsPerPixel)return;
  }
  uint meta=uint(poolR.count)|(uint(h.kind)<<8)|flags|(poolR.source<<16);
  imageStore(outInfo,p,uvec4(poolR.key,floatBitsToUint(W),meta,packGuide(h.n)));
  imageStore(outRGB,p,vec4(poolR.value,h.depth));
}
)GLSL";

// Cross-bilateral reconstruction of the current paths only. The depth output
// is in the same coordinates as the rasterized CUDA droplets.
inline constexpr char pathResolve[] = R"GLSL(
out vec4 outColor;
uniform int pausedTrace,pathsPerPixel,useNeural;
uniform vec2 reservoirOffset;
layout(binding=9) uniform sampler2D tracedSum;
layout(binding=10) uniform sampler2D neuralImage;
vec3 resolveRGB(ivec2 size,vec2 pixel,ivec2 p,uvec4 here,vec4 baseValue,uint kind){
  if(useNeural!=0){
    // D3D's first row is the top of the finished, display-resolution image.
    ivec2 q=ivec2(gl_FragCoord.xy);
    q.y=textureSize(neuralImage,0).y-1-q.y;
    return texelFetch(neuralImage,q,0).rgb;
  }
  vec3 n=guide(here.w);
  float sum=0.;
  vec3 radiance=vec3(0.);
  int radius=kind==0u||pausedTrace!=0||pathsPerPixel>=4?1:2;
  for(int y=-radius;y<=radius;++y)for(int x=-radius;x<=radius;++x){
    ivec2 q=clamp(p+ivec2(x,y),ivec2(0),size-1);
    uvec4 sampleInfo=texelFetch(pathInfo,q,0);
    if(kindOf(sampleInfo)!=kind)continue;
    vec4 value=texelFetch(pathRGB,q,0);
    vec2 d=(vec2(q)+.5)-pixel;
    float sharpness=min(2.85,.43+.44*log2(float(pathsPerPixel)));
    float weight=exp(-dot(d,d)*(kind==0u?1.86:pausedTrace!=0?max(1.74,sharpness):sharpness));
    if(kind!=0u){
      float z=abs(value.a-baseValue.a);
      weight*=exp(-z*1.5-14.*max(0.,1.-dot(n,guide(sampleInfo.w))));
    }
    vec3 c=max(vec3(0.),value.rgb*uintBitsToFloat(sampleInfo.y));
    if(pathsPerPixel>1)c=texelFetch(tracedSum,q,0).rgb/float(pathsPerPixel);
    radiance+=weight*min(vec3(24.),c);
    sum+=weight;
  }
  return radiance/max(.00001,sum);
}
void main(){
  ivec2 size=textureSize(pathInfo,0);
  // Full-res neural color is stable. Only the depth used for spray
  // occlusion comes from the offset, input-resolution ray buffer.
  vec2 pixel=(gl_FragCoord.xy+reservoirOffset)/res*vec2(size);
  ivec2 p=clamp(ivec2(pixel),ivec2(0),size-1);
  uvec4 here=texelFetch(pathInfo,p,0);
  vec4 baseValue=texelFetch(pathRGB,p,0);
  uint kind=kindOf(here);
  vec3 c=resolveRGB(size,pixel,p,here,baseValue,kind);
  vec3 over=max(c-.74,vec3(0.));
  c=min(c,.74)+over/(1.+over*3.85);
  outColor=vec4(sqrt(max(vec3(0.),c)),kind==1u?1.:0.);
  vec2 xy=(gl_FragCoord.xy-center)/focus;
  gl_FragDepth=kind!=0u?linearZ(baseValue.a*inversesqrt(1.+dot(xy,xy))):1.;
}
)GLSL";
} // namespace dam_shaders
