#pragma once

// Native GLSL port of Dam Break's optics and packed-particle materials.
// The shader strings are compiled into the executable to keep it portable.
namespace dam_shaders {
inline constexpr char common[] =
R"GLSL(uniform sampler3D volume;
uniform sampler2D pool;
uniform vec3 box, eye, right, up, forward;
uniform vec2 res, center;
uniform float focus, foamLevel, detail, meshRate, lightRate;
uniform int dots;
uniform int lightMode;
uniform vec3 sunDir;
uniform float keyPower,haze;
uniform sampler3D shafts;
// Source spectrum and diffuse room illumination, in linear RGB.
vec3 sourceRGB(){
  return lightMode==2?vec3(1.,.455,.155):
         lightMode==3?vec3(.26,.665,1.):vec3(1.,.958,.842);
}
vec3 roomRGB(){
  return lightMode==2?vec3(.215,.264,.455):
         lightMode==3?vec3(.025,.067,.165):vec3(.63,.748,.85);
}
vec3 keyLight(){
  return sourceRGB()*(keyPower*sqrt(max(.0,sunDir.y)));
}
const float ISO=.361;
const vec3 white=vec3(1.);
float sat(float a){return clamp(a,0.,1.);}
float sq(float a){return a*a;}
float pow5(float a){return sq(sq(a))*a;}
float field(vec3 p){return textureLod(volume,p/box,0.).r;}
vec2 column(vec2 uv){return textureLod(pool,uv/box.xz,0.).rg;}
float linearZ(float z){return z/1200.;}
// Cubic B-spline interpolation with four hardware-filtered samples. The
// surface and the light rays share the same continuous, floating-point slopes.
vec3 waveSheet(vec2 q){
  q*=detail;
  vec2 f=fract(q-.5), base=q-f;
  vec2 a=1.-f, k0=a*a*a/6., k3=f*f*f/6.;
  vec2 k1=vec2(2./3.)-f*f+.5*f*f*f;
  vec2 low=k0+k1, high=1.-low;
  vec2 p=(base-k0/low)/(box.xz*detail), t=(base+1.+k3/high)/(box.xz*detail);
  vec3 h=mix(mix(textureLod(pool,p,0.).rgb,textureLod(pool,vec2(t.x,p.y),0.).rgb,high.x),
             mix(textureLod(pool,vec2(p.x,t.y),0.).rgb,textureLod(pool,t,0.).rgb,high.x),high.y);
  if(detail>1.){
    vec2 coord=q/(box.xz*detail);
    vec2 spread=vec2(.53,.53)/box.xz;
    vec2 other=spread*vec2(-1.,1.);
    vec2 smoothSlope=.25*(textureLod(pool,coord+spread,0.).gb+textureLod(pool,coord-spread,0.).gb+
                           textureLod(pool,coord+other,0.).gb+textureLod(pool,coord-other,0.).gb);
    h.gb=mix(h.gb,smoothSlope,.58*(1.-smoothstep(.25,1.7,length(smoothSlope-h.gb))));
  }
  return vec3(h.r*box.y,h.gb);
}
// Height and its two analytic derivatives. All passes use this spectrum.
// The last band fades before the crests become smaller than a pixel.
uniform vec4 flow;
vec3 ripples(vec2 q,float h,float pixel){
  vec2 x=q-flow.xy;
  float t=flow.z;
  vec2 theta=vec2(dot(x,vec2(.31,.14))-t*3.7,dot(x,vec2(.17,-.34))+t*2.4);
  x+=.47*sin(theta)+h*vec2(.139,-.187);
  const vec4 kx1=vec4(.88,-1.17,1.63,1.95);
  const vec4 kz1=vec4(-.49,-.70,.45,-.68);
  const vec4 kx2=vec4(-2.36,2.69,-2.12,3.72);
  const vec4 kz2=vec4(.33,1.32,-2.71,-.81);
  const vec4 kx3=vec4(3.53,-4.44,4.98,-5.21);
  const vec4 kz3=vec4(2.32,1.03,-1.68,-3.02);
  const vec4 kx4=vec4(-5.66,4.08,7.36,-7.05);
  const vec4 kz4=vec4(3.45,5.9,1.48,-4.38);
  vec4 a=x.x*kx1+x.y*kz1-vec4(19.4,22.6,25.2,27.9)*t+vec4(.41,5.,2.,.1);
  vec4 b=x.x*kx2+x.y*kz2-vec4(30.,33.7,36.3,38.3)*t+vec4(4.,6.,3.,1.);
  vec4 c=x.x*kx3+x.y*kz3-vec4(40.7,42.4,45.5,49.2)*t+vec4(1.,4.,2.,6.);
  vec4 d=x.x*kx4+x.y*kz4-vec4(51.,53.5,55.2,58.1)*t+vec4(1.,3.2,2.1,.35);
  float ua=.0137,ub=.0048,uc=.00192*(1.-smoothstep(.21,.61,pixel));
  float ud=.00087*(1.-smoothstep(.14,.38,pixel));
  vec4 u=ua*cos(a),v=ub*cos(b),w=uc*cos(c),r=ud*cos(d);
  float y=dot(ua*sin(a)+ub*sin(b)+uc*sin(c)+ud*sin(d),vec4(1.));
  vec2 g=vec2(dot(u,kx1)+dot(v,kx2)+dot(w,kx3)+dot(r,kx4),
              dot(u,kz1)+dot(v,kz2)+dot(w,kz3)+dot(r,kz4));
  vec2 warp=.47*cos(theta)*g;
  g+=vec2(.31,.14)*warp.x+vec2(.17,-.34)*warp.y;
  return -vec3(y,g)*(1.05*sqrt(flow.w));
}
vec3 sheetNormal(vec3 sheet, vec3 wave){
  return normalize(vec3(-sheet.y-wave.y,1.,-sheet.z-wave.z));
}
)GLSL";

inline constexpr char quad[] =
R"GLSL(void main(){
 vec2 corner=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(corner*2.-1.,0.,1.);
}
)GLSL";

inline constexpr char causticVert[] =
R"GLSL(out vec2 origin;
out float mask;
void main(){
  int width=int(box.x*meshRate)+1;
  vec2 uv=vec2(gl_VertexID%width,gl_VertexID/width)/meshRate;
  origin=uv;
  vec3 sheet=waveSheet(uv);
  vec3 wave=ripples(uv,sheet.x,0.);
  vec3 N=sheetNormal(sheet,wave);
  float h=sheet.x+wave.x;
  vec3 sun=refract(lightMode==0?normalize(vec3(.063,-1.,-.05)):-sunDir,N,.7502);
  vec2 ground=uv+h*sun.xz/max(.01,-sun.y);
  mask=smoothstep(.4,2.8,h);
  if(lightMode!=0){
    float cosine=sat(dot(N,sunDir));
    mask*=min(2.5,cosine/max(.1,N.y*sunDir.y))*(1.-pow5(1.-cosine));
    mask*=smoothstep(.025,.15,-sun.y)*exp(-.011*h/max(.1,-sun.y));
  }
  gl_Position=vec4(ground/box.xz*2.-1.,0.,1.);
}
)GLSL";

inline constexpr char causticFrag[] =
R"GLSL(in vec2 origin;
in float mask;
out vec4 outColor;
void main(){
  vec2 a=dFdx(origin),b=dFdy(origin);
  // The projected area of each patch sets the local irradiance.
  float focusGain=abs(a.x*b.y-a.y*b.x)*lightRate*lightRate;
  outColor=vec4(min(.84,.145*focusGain)*mask,0.,0.,1.);
}
)GLSL";

inline constexpr char frag[] =
R"GLSL(uniform usampler3D bricks;
#ifdef PATH_PASS
#define SCREEN_XY pixelXY
#else
#define SCREEN_XY gl_FragCoord.xy
out vec4 outColor;
#endif
const float rim=.67;
const float base=1.18;
const vec3 fog=vec3(.86,.896,.938);

vec3 normalAt(vec3 p,float s) {
  vec2 d=vec2(s,0.);
  return normalize(vec3(field(p-d.xyy)-field(p+d.xyy),
                        field(p-d.yxy)-field(p+d.yxy),
                        field(p-d.yyx)-field(p+d.yyx))+vec3(0.,.00001,0.));
}
float sdRect(vec2 p,vec2 b){
  vec2 d=abs(p)-b;
  return length(max(d,0.))+min(0.,max(d.x,d.y));
}
vec2 bounds(vec3 a,vec3 b,vec3 ro,vec3 rd,out vec3 n,out vec3 m){
  vec3 ia=(a-ro)/rd,ib=(b-ro)/rd;
  vec3 t0=min(ia,ib),t1=max(ia,ib);
  float near=max(t0.x,max(t0.y,t0.z)),far=min(t1.x,min(t1.y,t1.z));
  n=-sign(rd)*step(vec3(near),t0); m=sign(rd)*step(t1,vec3(far));
  return vec2(near,far);
}
float faceEnd(vec3 p,vec3 d) {
  vec3 t=(mix(vec3(0.),box,step(0.,d))-p)/(d+vec3(1.e-7));
  return min(t.x,min(t.y,t.z));
}
vec3 exitNormal(vec3 p){
  vec3 d=min(p,box-p);
  return d.x<d.y && d.x<d.z?vec3(sign(p.x-box.x*.5),0.,0.):
  d.y<d.z?vec3(0.,sign(p.y-box.y*.5),0.):vec3(0.,0.,sign(p.z-box.z*.5));
}
float grid(vec2 p,float width) {
  vec2 d=abs(fract(p/8.+.5)-.5)*8.;
  return 1.-smoothstep(.008,max(width,.12),min(d.x,d.y));
}
vec3 ground(vec3 ro,vec3 rd){
  float t=(-base-.03-ro.y)/min(-.001,rd.y);
  vec2 p=ro.xz+t*rd.xz-box.xz*.5;
  float radial=length(p*vec2(.85,1.));
  float d=sdRect(p,box.xz*.5+rim);
  float shade=sdRect(p-vec2(3.,-2.),box.xz*.5);
  float h=column(p+box.xz*.5-vec2(4.,-1.)).r;
  vec3 col=mix(vec3(.95,.966,.989),fog,smoothstep(30.,158.,radial));
  col-=vec3(.174,.129,.087)*exp(-max(0.,shade)*.082);
  col-=vec3(.24,.183,.135)*exp(-max(d,0.)*.49);
  col-=vec3(.17,.085,.025)*exp(-max(shade,0.)*.11)*smoothstep(0.,.32,h);
  float w=max(.13,.67*t/focus);
  if(lightMode!=0){
    // Project the fluid silhouette onto the table along the light, keeping
    // a soft contact shadow from the glass even when the tank is empty.
    vec3 start=vec3(p.x+box.x*.5,-base,p.y+box.z*.5);
    vec3 a,b;
    vec2 hit=bounds(vec3(0.),box,start,sunDir+vec3(1.e-6),a,b);
    float depth=0.;
    if(hit.y>hit.x){
      float stepDist=(hit.y-hit.x)/16.;
      for(int i=0;i<16;++i){
        vec3 pos=start+sunDir*(hit.x+(float(i)+.5)*stepDist);
        float level=column(pos.xz).r*box.y;
        depth+=smoothstep(-2.5,2.5,level-pos.y)*stepDist;
      }
    }
    float shadow=1.-exp(-depth*.073);
    float v=dot(p,normalize(sunDir.xz+vec2(.0001)));
    float lateral=length(p-sunDir.xz*dot(p,sunDir.xz)/max(.001,dot(sunDir.xz,sunDir.xz)));
    float falloff=exp(-.00024*sq(lateral)-.000063*sq(v-49.));
    float warm=lightMode==2?1.:0.;
    vec3 ambient=lightMode==3?vec3(.008,.018,.053):
                 lightMode==2?vec3(.049,.047,.118):vec3(.525,.634,.765);
    vec3 illumination=ambient*(1.-.37*exp(-max(d,0.)*.28));
    illumination+=keyLight()*(.036+(.64+.9*warm)*falloff)*(1.-.87*shadow);
    illumination*=1.-.24*exp(-max(d,0.)*.34);
    illumination*=1.-.15*grid(p,w)*(1.-smoothstep(38.,104.,radial))*min(1.,.23/w);
    vec3 backdrop=ambient*(.7+.6*sat(rd.y+.4));
    float halo=pow(sat(dot(rd,sunDir)),7.);
    backdrop+=sourceRGB()*keyPower*(.017+.94*halo);
    illumination=mix(illumination,backdrop,smoothstep(-.31,-.012,rd.y));
    illumination*=1.-.17*sq((SCREEN_XY.x/res.x-.5)*1.8);
    return sqrt(illumination/(1.+.34*illumination));
  }
  col-=vec3(.09,.074,.049)*grid(p,w)*(1.-smoothstep(43.,116.,radial))*min(1.,.2/w);
  vec2 screen=SCREEN_XY/res;
  col=mix(col,fog,smoothstep(-.105,-.012,rd.y));
  return col+vec3(.044,.038,.028)*smoothstep(.0,1.,screen.y)-vec3(.048,.045,.038)*sq((screen.x-.5)*1.83);
}
// Diffuse daylight and broad window reflections in linear light. Smooth
// transitions keep the small, rapidly turning wave facets from flashing.
float softbox(vec2 p,vec2 b,float s){
  vec2 a=smoothstep(-vec2(s),vec2(s),b-abs(p));
  return a.x*a.y;
}
vec3 env(vec3 r){
  float y=r.y;
  vec3 sky=mix(vec3(.014,.023,.039),vec3(.795,.871,.97),smoothstep(.12,.875,y));
  sky=mix(sky,vec3(.72,.775,.84),1.-smoothstep(-.34,.016,y));
  vec2 rear=r.xy/max(.001,-r.z), west=r.zy/max(.001,-r.x);
  vec2 roof=r.xz/max(.001,y);
  float window=softbox(rear-vec2(-.12,.484),vec2(.68,.097),.06);
  float left=softbox(west-vec2(-.04,.485),vec2(.785,.223),.12);
  float top=softbox(roof-vec2(-.54,.045),vec2(.315,1.22),.091);
  float fill=softbox(roof-vec2(.77,-.33),vec2(.145,1.42),.085);
  vec3 room=sky+vec3(.966,.984,1.)*(window*1.91+left*1.58+top*2.45+fill*1.62);
  if(lightMode==0)return room;
  float a=sat(dot(r,sunDir));
  return room*roomRGB()+sourceRGB()*keyPower*(.38*pow(a,9.)+2.6*pow(a,128.)+11.*pow(a,1550.));
}
uniform sampler2D concentrated;
vec3 floorLight(vec2 xz){
  vec2 p=xz-box.xz*.5;
  float d=max(0.,-sdRect(p,box.xz*.5));
  vec2 uv=xz/box.xz;
  // A finite light source softens tightly focused rays with depth.
  float level=column(xz).r;
  float lod=clamp(log2(1.+5.25*level)+log2(detail)*.55,.42,4.5);
  float caustic=textureLod(concentrated,uv,lod).r;
  float lens=(caustic-.145)*smoothstep(.014,.092,level);
  vec3 c=vec3(.854,.879,.902)+lens*vec3(.685,.717,.757);
  c-=vec3(.223,.194,.153)*exp(-d*.47);
  // Average fine lines across the pixel to avoid broken or dotted tiles.
  float footprint=clamp(480./focus,.18,.72);
  c-=vec3(.183,.18,.179)*grid(p,footprint)*(.214/footprint);
  if(lightMode!=0){
    float volumeLight=textureLod(shafts,vec3(uv.x,.005,uv.y),0.).r;
    float wet=smoothstep(.01,.07,level);
    float flux=mix(1.,min(4.,.22*volumeLight+caustic*5.8)*smoothstep(0.,.27,volumeLight),wet);
    vec3 tile=vec3(.86,.91,.95)-.15*grid(p,footprint)*(.214/footprint);
    vec3 energy=roomRGB()*.52+keyLight()*(.91*flux);
    return sqrt(max(vec3(0.),energy*tile*(1.-.46*exp(-d*.47))));
  }
  return c;
}
// Thin, clear glass with distinct inner and outer bevels.
float lineAt(float x,float v,float s){
  return 1.-smoothstep(.0,s,abs(x-v));
}
vec3 glass(vec3 col,vec3 p,vec3 d,vec3 n,bool front,float px){
  vec2 sides=.5*box.xz+rim-abs(p.xz-box.xz*.5);
  vec3 r=reflect(d,n);
  float fres=pow5(1.-abs(dot(n,d)));
  float tang=(abs(n.x)>.5?p.z:p.x);
  float lengthSide=(abs(n.x)>.5?box.z:box.x);
  float stripe=tang+p.y*.13;
  float edge=min(sides.x,sides.y);
  vec3 edgeCol=vec3(.31,.52,.61);
  vec3 dark=vec3(.175,.323,.402);
  vec3 shine=vec3(.91,1.,1.);
  if(lightMode!=0){
    vec3 ambient=sqrt(roomRGB());
    float direct=sat(dot(n,sunDir));
    vec3 lamp=sqrt(keyLight());
    edgeCol*=ambient+.63*lamp*(.45+direct);
    dark*=ambient+.29*lamp*direct;
    shine=shine*ambient+lamp*(.24+.43*direct);
  }
  if(abs(n.y)>.5) {
    if(n.y<0.){
      col=floorLight(p.xz);
      col=mix(col,edgeCol,.54*lineAt(edge,.52,.55));
      return col;
    }
    float footprint=px*length(vec2(1.,(sides.x<sides.y?d.x:d.z)/max(abs(d.y),.01)));
    float band=1.-smoothstep(rim-footprint*.5,rim+footprint*.5,edge);
    vec3 c=mix(vec3(.39,.581,.628),shine,lineAt(edge,.32,.3));
    c=mix(c,dark,.69*lineAt(edge,rim,.27)+.65*lineAt(edge,0.,.22));
    c=mix(c,vec3(.419,.589,.665),smoothstep(.06,.51,footprint));
    return mix(col,c,band);
  }
  float e=max(sides.x,sides.y);
  float h=p.y+base,k=box.y-p.y;
  float glint=.054+.056*exp(-sq((stripe-.20*lengthSide)/3.6))+.063*exp(-sq((stripe-.81*lengthSide)/1.7));
  float f=glint+.163*fres;
  vec3 pane=lightMode==0?white:sqrt(roomRGB());
  col=mix(col,pane*vec3(.7,.865,.946),front?f:f*.83);
  col+=pane*(.11*lineAt(stripe,lengthSide*.7,1.7)+.054*lineAt(stripe,lengthSide*.7-3.1,.42))*sat(p.y*.05);
  if(lightMode!=0)col+=.53*sqrt(keyLight())*pow(sat(dot(r,sunDir)),128.);
  col+=.014*clamp(env(r),0.,1.);
  // Glass joints at the four corners, the cut edge and the heavy bottom.
  float b=1.-smoothstep(1.04-px,1.04+px,e);
  vec3 joint=mix(edgeCol,shine,.31+.45*lineAt(e,.42,.28));
  joint=mix(joint,dark,.67*lineAt(e,.12,.22)+.61*lineAt(e,.78,.23));
  col=mix(col,joint,b*(front?.87:.59));
  col=mix(col,shine,.69*lineAt(e,1.14,.15+px*.45));
  if(h<base+.28) {
    float x=clamp(h/base,0.,1.);
    vec3 baseCol=mix(vec3(.21,.41,.49),vec3(.8,.93,.96),smoothstep(.0,.69,x));
    if(lightMode!=0)baseCol*=pane+.25*sqrt(keyLight());
    baseCol=mix(baseCol,dark,.73*lineAt(x,.94,.17));
    baseCol+=.3*lineAt(x,.25,.12);
    col=mix(col,baseCol,.8*(1.-smoothstep(base,base+.22,h)));
  }
  col=mix(col,dark,.71*lineAt(k,.095,.165+px*.86));
  col=mix(col,white,.77*lineAt(k,.33,.15+px*.5));
  return col;
}
vec3 bed(vec2 xz){
  vec3 c=floorLight(xz);
  return c*c;
}
// Longer light paths pick up a muted blue tint. The thin leading
// edge stays nearly neutral and transmits the scene behind it.
vec3 opticalDepth(float length){
  return exp(-vec3(.036,.022,.012)*length);
}
vec3 transmit(vec3 src,float dist){
  vec3 attenuation=opticalDepth(dist);
  return mix(vec3(.013,.037,.085),src,attenuation);
}
// Look up the surface above a reflection in a side pane. Ripples, shelves of
// white water and the floor are also visible through the transparent front.
vec3 bounce(vec3 q,vec3 dir){
  float farSide=max(.01,faceEnd(q+dir*.04,dir));
  float s=farSide;
  bool wetWall=true;
  for(int k=0;k<52;k++){
    float t=1.18+float(k)*2.41;
    if(t>=farSide)break;
    if(field(q+dir*t)<ISO){s=t;wetWall=false;break;}
  }
  vec3 x=q+dir*s;
  vec3 base=vec3(.28,.369,.461);
  if(!wetWall){
    if(detail>1.){
      float lo=max(0.,s-2.41),hi=s;
      for(int j=0;j<5;j++){
        float mid=(lo+hi)*.5;
        if(field(q+dir*mid)>ISO)lo=mid;else hi=mid;
      }
      s=(lo+hi)*.5;x=q+dir*s;
    }
    vec3 outN=normalAt(x-dir*(detail>1.?0.:.72),1.38/sqrt(detail));
    if(dot(outN,dir)<0.)outN=-outN;
    vec3 bend=refract(dir,-outN,1.333);
    float cosine=sat(dot(dir,outN));
    vec3 ref=reflect(dir,outN);
    vec3 roof=min(env(bend),vec3(1.45));
    vec3 indirect=mix(vec3(.04,.071,.119),vec3(.369,.47,.554),sat(-ref.y));
    if(detail>1. && ref.y<-.08){
      float t=faceEnd(x+ref*.01,ref);
      vec3 a=x+ref*t;
      if(a.y<.15)indirect=mix(indirect,transmit(bed(a.xz),t),.7);
    }
    base=mix(indirect,roof,smoothstep(.65,.77,cosine));
    base+=vec3(.63,.66,.68)*textureLod(volume,x/box,0.).g*foamLevel;
  }else{
    if(x.y<.2)base=bed(x.xz);
    else base=mix(base,vec3(.849,.88,.939),.64*smoothstep(.59,.73,abs(dot(dir,exitNormal(x)))));
  }
  return transmit(base,s);
}
// Trace the air gap below an overturning sheet. A second interface can
// reflect the room, let light through to the floor, or carry whitewater.
vec3 secondary(vec3 p,vec3 ray,vec3 sky,float extent){
  float reach=min(extent,faceEnd(p+ray*.025,ray));
  float stepSize=.44/detail;
  float s=.36/detail;
  float prev=s;
  bool clear=false;
  for(int j=0;j<44;j++){
    if(s>=reach)break;
    float f=field(p+ray*s);
    if(f<ISO-.055)clear=true;
    if(clear && f>ISO){
      vec3 q=p+ray*mix(prev,s,.5);
      vec3 N=normalAt(q,1.4/detail);
      if(dot(ray,N)>0.)N=-N;
      vec3 into=refract(ray,N,.7502);
      float distance=faceEnd(q,into);
      vec3 hit=q+into*distance;
      vec3 floorCol=hit.y<.1?bed(hit.xz)*vec3(.63,.7,.82):vec3(.45,.562,.657);
      vec3 behind=transmit(floorCol,distance);
      float air=textureLod(volume,q/box,0.).g;
      float reflection=.021+.92*pow5(1.-sat(-dot(ray,N)));
      vec3 reflected=min(env(reflect(ray,N)),vec3(1.12));
      vec3 water=mix(behind,reflected,reflection);
      water=mix(water,vec3(.765,.82,.882),1.-exp(-air*foamLevel*2.));
      return mix(water,sky,.12+.88*smoothstep(extent*.7,extent,s));
    }
    prev=s;
    s+=stepSize;
    stepSize=min(1.58,stepSize*1.135);
  }
  return sky;
}
vec3 water(inout vec3 p,vec3 rd,vec3 face,float phi,bool wall){
  vec3 surf=normalAt(p,1./detail);
  if(!wall){
    // Follow the volumetric surface around overturning waves. Where the
    // surface is single valued, match the lens used to project light.
    vec3 broad=normalAt(p,2.42/sqrt(detail));
    surf=normalize(mix(surf,broad,.52*smoothstep(.27,.913,dot(surf,broad))));
    vec3 sheet=waveSheet(p.xz);
    float aligned=smoothstep(.42,.84,surf.y)*(1.-smoothstep(.4,2.1,abs(sheet.x-p.y)*detail));
    float pixel=length(p-eye)/(focus*max(.12,abs(dot(surf,rd))));
    vec3 wave=ripples(p.xz,mix(p.y,sheet.x,aligned),pixel);
    vec3 curl=normalize(surf-vec3(wave.y,0.,wave.z)*max(.53,surf.y));
    surf=normalize(mix(curl,sheetNormal(sheet,wave),aligned));
    // Shift the hit along the view ray to account for the subcell wave height.
    float stepRay=wave.x*max(0.,surf.y)/min(-.24,dot(surf,rd));
    p=clamp(p+rd*stepRay,vec3(.0001),box-.0001);
  }
  vec3 N=wall?face:surf;
  if(dot(N,rd)>0.)N=-N;
  float co=sat(-dot(N,rd));
  vec3 tr=refract(rd,N,.7502);
  vec3 refl=reflect(rd,N);
  float F=.0204+.9796*pow5(1.-co);
  float end=max(.0,faceEnd(p+tr*.005,tr)),dist=end;
  bool air=false;
  float old=max(ISO,phi),prev=0.;
  float front=textureLod(volume,p/box,0.).g;
  float vapor=front*.45,weight=1.;
  for(int i=0;i<240;++i){
    float s=min(end,.69/detail+float(i)*1.53/sqrt(detail));
    if(s<=prev)break;
    vec2 water=textureLod(volume,(p+tr*s)/box,0.).rg;
    if(water.r<ISO){
      dist=max(.0,s-(s-prev)*(ISO-water.r)/max(.001,old-water.r));
      air=true;break;
    }
    vapor+=water.g*weight;
    weight*=pow(.86,1./sqrt(detail));
    old=water.r;prev=s;
  }
  vec3 q=p+tr*dist;
  vec3 B=air?-normalAt(q,1.17/detail):-exitNormal(q);
  if(air){
    vec2 r=-ripples(q.xz,q.y,.25).yz;
    float strength=1.2+1.6*smoothstep(1.,6.,p.y-column(p.xz).r*box.y);
    B=normalize(B-strength*vec3(r.x,.6*(r.x-r.y),r.y));
  }
  float incidence=sat(-dot(tr,B));
  float tir=1.-smoothstep(.648,.70,incidence);
  vec3 through=refract(tr,B,1.333),ir=reflect(tr,B);
  vec3 under;
  if(!air && B.y>.5){
    under=bed(q.xz);
    float shadow=smoothstep(.5,29.,column(q.xz).r*box.y);
    under*=mix(vec3(.853,.887,.935),vec3(.483,.549,.662),shadow);
    // Partial reflection at the bottom glass plate.
    if(tir>.05)under=mix(under,bounce(q,ir),(detail>1.?.38:.31)*tir);
  }else{
    vec3 exitLight=mix(vec3(.57,.64,.705),min(env(through),vec3(2.65)),air?.78:.12);
    if(through.y<-.018){
      vec2 farXZ=q.xz-through.xz*q.y/through.y;
)GLSL"
R"GLSL(      vec2 off=abs(farXZ-.5*box.xz)-box.xz*.5;
      vec3 groundColor=ground(q,through);
      exitLight=mix(bed(clamp(farXZ,vec2(.015),box.xz-.015)),groundColor*groundColor,smoothstep(.0,1.,max(off.x,off.y)));
    }
    if(detail>1. && air && tir<.99 && incidence>.662 && through.y<.36){
      exitLight=secondary(q,through,exitLight,46.);
    }
    under=exitLight;
    if(tir>.001)under=mix(exitLight,bounce(q,ir),tir);
    if(air){
      // Multiple small interfaces in turbulent sheets scatter transmitted light.
      float aeration=textureLod(volume,(q-tr*.7)/box,0.).g;
      float thin=1.-smoothstep(.3,8.5,dist);
      float strength=clamp(aeration*.92+.09*thin,.0,.78);
      vec3 film=vec3(.509,.622,.736)*(.58+.36*abs(B.y));
      under=mix(under,film,strength);
    }
    if(!air){
      vec3 edge=min(q,box-q);
      float e=abs(B.x)>.5?edge.z:edge.x;
      under*=1.-.53*exp(-.92*max(.0,min(e,q.y)));
      float h=column(q.xz).r*box.y;
      float sub=max(.0,h-q.y);
      // Grazing light is concentrated most strongly just beneath the waterline.
      vec2 inward=B.xz*(1.+sub*.52);
      float shaft=textureLod(concentrated,(q.xz+inward)/box.xz,1.35+log2(detail)*.6).r;
      under*=mix(vec3(1.08,1.055,1.03),vec3(.366,.424,.517),smoothstep(.0,32.,sub));
      if(lightMode==0)under+=vec3(.33,.36,.39)*(shaft-.12)*exp(-.036*sub);
      else{
        // A side pane intercepts the beam at its own height, often well
        // before the refracted ray would have reached the bottom.
        vec3 inside=clamp(q+B*.35,vec3(.05),box-vec3(.05));
        float flux=textureLod(shafts,inside/box,0.).r;
        under*=.37+.44*roomRGB();
        under+=keyLight()*(.095*flux+.22*max(.0,flux-.88));
      }
    }
  }
  float depth=max(.0,column(p.xz).r*box.y-p.y);
  float deep=smoothstep(1.,55.,depth+dist*.15);
  vec3 body=transmit(under,dist);
  if(lightMode==0 && detail>1. && dist>1.){
    // Integrate the in-scattered portion of the focused light along
    // the refracted path. This adds depth beneath a turbulent surface.
    vec3 tint=vec3(.025,.041,.057);
    float rays=0.;
    for(int i=0;i<6;i++){
      float t=(float(i)+.5)/6.;
      vec3 rayPos=p+tr*(dist*t);
      vec2 sunFoot=rayPos.xz+rayPos.y*vec2(.047,-.037);
      float light=textureLod(concentrated,sunFoot/box.xz,2.1+.055*rayPos.y).r;
      rays+=clamp(light-.13,-.13,.67)*exp(-.024*dist*t);
    }
    body+=tint*rays*min(1.,dist*.045);
  }
  vec3 indirect=roomRGB();
  vec3 direct=keyLight();
  if(lightMode!=0){
    // Integrate only up to the next air interface or the glass. Optical
    // attenuation on the way to the camera is separate from incident flux.
    vec3 energy=vec3(0.);
    float dt=dist/16.;
    vec3 fade=opticalDepth(dt);
    vec3 visible=sqrt(fade);
    for(int i=0;i<16;++i){
      vec3 samplePos=p+tr*((float(i)+.5)*dt);
      float flux=textureLod(shafts,samplePos/box,0.).r;
      energy+=(.54*flux+.70*pow(max(.0,flux-.48),1.46))*visible;
      visible*=fade;
    }
    float forwardGain=.74+.52*sq(sat(dot(tr,sunDir)));
    vec3 scatterColor=mix(vec3(.0048,.011,.018),vec3(.012,.016,.020),float(lightMode==2));
    body*=mix(vec3(1.),.53+.47*indirect,.65);
    body+=haze*forwardGain*direct*energy*dt*scatterColor;
  }
  body*=1.-vec3(.28,.28,.25)*deep;
  vec3 scatter=mix(vec3(.369,.46,.561),vec3(.119,.194,.293),deep);
  if(lightMode!=0)scatter*=indirect*.8+direct*.5;
  float entrained=max(0.,vapor-.113);
  body=mix(body,scatter,1.-exp(-entrained*(wall?.094:.195)*foamLevel));
  vec3 reflected=env(refl);
  // One luminous patch of sky moves as a soft band across a wave.
  if(!wall && lightMode==0){
    float key=sat(dot(refl,normalize(vec3(-.52,.563,-.725))));
    reflected+=vec3(1.,.993,.957)*1.98*pow(key,67.);
  }
  if(detail>1. && !wall && F>.047 && refl.y<.45){
    vec3 other=secondary(p,refl,reflected,32.);
    reflected=mix(reflected,other,smoothstep(.047,.16,F));
  }
  vec3 color=mix(body,reflected,wall?F*.27:F);
  if(!wall && lightMode!=0){
    vec3 halfway=normalize(sunDir-rd);
    float glints=pow(sat(dot(N,halfway)),270.);
    color+=direct*glints*(.24+2.35*F)*smoothstep(0.,.18,dot(N,sunDir));
  }
  if(wall){
    float edge=1.-smoothstep(ISO,ISO+.041,phi);
    color=mix(color,vec3(.067,.117,.179),.39*edge);
    color*=1.-.18*(1.-smoothstep(.0,1.5,p.y));
  }
  // Restrict white caps to clusters of bubbles. Thin out the foam against
  // the container where drifting bubbles collect even on a quiet surface.
  float edge=min(min(p.x,box.x-p.x),min(p.z,box.z-p.z));
  float contact=mix(.26,1.,smoothstep(.05,2.33,edge));
  float cluster=smoothstep(.18,.73,front*(detail>1.?1.23:1.));
  float froth=(1.-exp(-front*cluster*(detail>1.?.94:.71)*foamLevel))*(wall?.1:contact);
  float ambient=.61+.37*sat(.43+dot(surf,vec3(-.42,.81,.23))*.72);
  vec3 foamColor=vec3(.882,.927,.976)*ambient;
  if(lightMode!=0){
    float incident=sat(.26+.74*dot(surf,sunDir));
    foamColor=vec3(.9,.94,.98)*(indirect*.75+direct*incident*1.12);
  }
  color=mix(color,foamColor,froth);
  // Roll off the brightest parts of reflected windows smoothly.
  vec3 over=max(color-.72,vec3(0.));
  color=min(color,.72)+over/(1.+over*4.12);
  return sqrt(max(color,vec3(0.)));
}
#ifndef PATH_PASS
void main(){
  vec2 xy=(gl_FragCoord.xy-center)/focus;
  vec3 rd=normalize(forward+right*xy.x+up*xy.y)+vec3(1.e-7);
  vec3 ro=eye;
  vec3 nf,nb,nearN,farN;
  vec2 outer=bounds(vec3(-rim,-base,-rim),box+vec3(rim,0.,rim),ro,rd,nf,nb);
  vec3 col=ground(ro,rd);
  float surfaceMask=0.;
  gl_FragDepth=1.;
  if(outer.x<outer.y && outer.x>.0) {
    vec2 inner=bounds(vec3(0.),box,ro,rd,nearN,farN);
    vec3 a=ro+rd*outer.x,b=ro+rd*outer.y;
    float px=clamp(outer.x/focus,.06,.7);
    col=glass(col,b,rd,nb,false,px);
    if(dots==0 && inner.x<inner.y) {
      vec3 start=ro+rd*inner.x;
      float len=inner.y-inner.x;
      float s=0.;
      float phi=field(start);
      bool wall=phi>=ISO && nearN.y<.5;
      bool hit=(phi>=ISO);
      if(!hit) {
        // Jump directly to the outgoing plane of an empty eight-voxel brick.
        // The one-voxel halo includes trilinear contributions at seams.
        float knownWetEnd=-1.;
        vec3 invRay=1./rd;
        vec3 side=step(vec3(0.),rd);
        float brickWidth=8./detail;
        for(int i=0;i<1300;i++){
          if(s>=len)break;
          if(detail>=3. && s>=knownWetEnd){
            vec3 p=start+rd*s;
            ivec3 coord=clamp(ivec3(floor(p/brickWidth)),ivec3(0),textureSize(bricks,0)-1);
            vec3 boundsT=((vec3(coord)+side)*brickWidth-p)*invRay;
            knownWetEnd=s+max(.0001,min(boundsT.x,min(boundsT.y,boundsT.z)))+.0001;
            if(texelFetch(bricks,coord,0).x==0u){
              s=knownWetEnd;
              phi=0.;
              continue;
            }
          }
          float t=min(s+(detail>1. && phi<.007?1.8:.80)/detail,len);
          float f=field(start+rd*t);
          if(f>=ISO) {
            // Refine the bracket at a grazing hit. A fixed correction
            // distance leaves horizontal steps across nearly flat water.
            float low=s,high=t,lo=phi,hi=f;
            for(int j=0;j<2;j++){
              s=mix(low,high,(ISO-lo)/max(.00001,hi-lo));
              float value=field(start+rd*s);
              if(value<ISO){low=s;lo=value;}else{high=s;hi=value;}
            }
            s=mix(low,high,(ISO-lo)/max(.00001,hi-lo));
            phi=ISO;
            hit=true;break;
          }
          s=t; phi=f;
        }
      }
      if(hit) {
        vec3 p=start+rd*s;
        col=water(p,rd,nearN,phi,wall);
        surfaceMask=wall?0.:1.;
        gl_FragDepth=linearZ(dot(p-eye,forward));
      }
    }
    col=glass(col,a,rd,nf,true,px);
  }
  outColor=vec4(col,surfaceMask);
}
#endif
)GLSL";

inline constexpr char pointvert[] =
R"GLSL(layout(location=0) in vec3 particle;
layout(location=1) in float foam;
layout(location=3) in vec4 velocity;
uniform int compactPoints;
out vec3 trail;
flat out vec3 dotRect;
uniform sampler2D distanceTex;
out float fade;
out vec3 tint;
out float depth;
void main(){
  vec3 point=particle*box;
  vec3 rel=point-eye;
  float z=dot(rel,forward);
  vec2 pixel=center+focus*vec2(dot(rel,right),dot(rel,up))/z;
  float phi=field(point);
  vec2 uv=pixel/res*2.-1.;
  gl_Position=vec4(uv,linearZ(z)*2.-1.,1.);
  // High-density water markers store only position and aeration. The
  // separate spray bank keeps per-droplet velocity for motion streaks.
  float variation=compactPoints!=0?.55:velocity.w*.5+.5;
  float radius=dots==1?.464:mix(.072,.228,variation*variation)*(.8+.33*smoothstep(.065,.29,phi));
  fade=1.;
  if(dots==0){
    float dz=z-textureLod(distanceTex,pixel/res,0.).r*1200.;
    fade=1.-.93*smoothstep(.20,ISO,phi);
    if(phi>ISO+.017 || dz>.17){
      radius=.032+.107*variation;
      fade=min(1.,foamLevel)*.35*foam*exp(-max(.0,dz)*.085)*(.55+.44*variation);
      if(fade<.025 || dz<-.7)gl_Position.x=2.;
      fade=-fade;
    }
  }
  float projected=2.*focus*radius/z/(dots==1?detail:pow(detail,.73));
  float size=max(1.,projected);
  // Preserve coverage when a small drop is rasterized as a one-pixel point.
  if(dots==0)fade*=clamp(projected*projected,.08,1.);
  // Approximate the short exposure of a moving droplet, keeping coverage
  // constant while the projected velocity changes with the camera.
  vec2 motion=compactPoints!=0?vec2(0.):vec2(dot(velocity.xyz,right),dot(velocity.xyz,up))*vec2(1.,-1.)*216.;
  float speed=length(motion);
  float stretch=dots==0&&fade>0.&&detail>1.?1.+min(2.8,.002*speed*focus/(z*size)):1.;
  trail=vec3(speed>.001?motion/speed:vec2(1.,0.),stretch);
  gl_PointSize=size*stretch;
  dotRect=vec3(pixel,gl_PointSize);
  depth=z;
  float h=point.y/box.y;
  float light=sat(.25+h*.97-.22*point.x/box.x+.47*(1.-phi));
  tint=mix(vec3(.015,.168,.55),vec3(.09,.78,1.),light);
}
)GLSL";

inline constexpr char pointfrag[] =
R"GLSL(in vec3 tint;
in vec3 trail;
flat in vec3 dotRect;
in float fade;
in float depth;
out vec4 outColor;
void main(){
  vec2 p=(gl_FragCoord.xy-dotRect.xy)*vec2(2.,-2.)/dotRect.z;
  p=vec2(dot(p,trail.xy),dot(p,vec2(-trail.y,trail.x))*trail.z);
  float r=dot(p,p);
  if(r>1.)discard;
  vec3 n=vec3(p,sqrt(1.-r));
  vec3 light=vec3(-.41,-.61,.67);
  if(lightMode!=0)light=vec3(dot(sunDir,right),-dot(sunDir,up),-dot(sunDir,forward));
  float spec=pow(sat(dot(n,normalize(light+vec3(.0,.0,1.)))),23.);
  float fres=pow5(1.-n.z);
  vec3 c=tint*(.54+.56*sat(dot(n,light)))+.62*spec+.32*fres;
  if(dots==0) {
    c=mix(vec3(.784,.868,.948),vec3(.135,.245,.371),smoothstep(-.91,.32,-p.y));
    c+=.41*spec+fres*.37+.35*pow(max(.0,n.z),6.);
    c*=.74+.26*n.z; c=mix(c,vec3(.775,.834,.904),.39);
  }
  float alpha=1.;
  if(dots==0){
    alpha=(1.-smoothstep(.52,1.,r))*abs(fade)/sqrt(trail.z);
    if(detail>1. && fade>0.)alpha*=.60;
    if(fade<0.) c=vec3(.831,.887,.94);
  }
  if(lightMode!=0)c*=sqrt(.73*roomRGB()+keyLight()*(.24+.53*sat(dot(n,light))));
  outColor=vec4(c,alpha);
  gl_FragDepth=linearZ(depth-(dots==0?.18:.464/detail)*n.z);
}
)GLSL";

inline constexpr char foamvert[] =
R"GLSL(layout(location=2) in vec4 bubble;
layout(location=4) in vec4 mistSpeed;
out vec3 streak;
flat out vec3 sprayRect;
uniform sampler2D distanceTex;
out vec3 shade;
out float opacity;
out float kind;
out float scale;
void main(){
  vec3 p=bubble.xyz*box,rel=p-eye;
  float packedValue=round(bubble.w*65535.);
  float life=mod(packedValue,256.)/255.;
  float z=dot(rel,forward);
  vec2 pixel=center+focus*vec2(dot(rel,right),dot(rel,up))/z;
  gl_Position=vec4(2.*pixel/res-1.,0.,1.);
  float dz=z-textureLod(distanceTex,pixel/res,0.).x*1200.;
  vec2 water=textureLod(volume,p/box,0.).rg;
  float variation=floor(packedValue/256.)/255.;
  float radius,alpha;
  // Dry spray, a layer of surface bubbles, then progressively blue-tinted
  // and less visible air below the waterline.
  if(dz<-.55 && water.r<ISO){
    kind=0.;
    radius=.05+.135*variation*variation;
    alpha=.35;
    shade=mix(vec3(.608,.712,.798),vec3(.938,.961,.989),variation);
  }else{
    kind=1.;
    float deep=max(dz,0.);
    float foamSkin=1.-smoothstep(.39,.74,water.r);
    float top=(1.-smoothstep(.0,2.6,deep))*foamSkin;
    // A dense patch reads as a connected layer of foam. Isolated
    // bubbles on calm water have much less contrast.
    float coverage=smoothstep(.053,.54,water.g);
    float edge=min(min(p.x,box.x-p.x),min(p.z,box.z-p.z));
    float contact=mix(.38,1.,smoothstep(.0,1.85,edge));
    radius=(.031+.105*variation*variation+.067*top)*(.92+.23*coverage);
    alpha=(.263+.299*top)*exp(-deep*.16)*(.17+.83*coverage)*contact;
    shade=mix(vec3(.417,.547,.686),vec3(.951,.969,.986),exp(-deep*.111)*(.81+.19*top));
    shade*=.88+.12*sat((p.y-column(p.xz).x*box.y+5.)*.18);
    if(dz>26.||dz< -1.6)gl_Position.x=2.;
  }
  opacity=min(1.,life*alpha*foamLevel);
  if(lightMode!=0){
    float lit=kind<.5?1.:min(1.6,.38+textureLod(shafts,bubble.xyz,0.).r);
    shade*=sqrt(roomRGB()*.68+keyLight()*(.68*lit));
  }
  float projected=focus*radius*2./(z*pow(detail,.86));
  scale=max(1.,projected);
  opacity*=clamp(projected*projected,.08,1.);
  vec2 motion=vec2(dot(mistSpeed.xyz,right),-dot(mistSpeed.xyz,up))*216.;
  float speed=length(motion);
  float stretch=kind<.5&&detail>1.?1.+min(2.2,.0018*speed*focus/(z*scale)):1.;
  streak=vec3(speed>.001?motion/speed:vec2(1.,0.),stretch);
  opacity/=stretch;
  gl_PointSize=scale*stretch;
  sprayRect=vec3(pixel,gl_PointSize);
}
)GLSL";

inline constexpr char foamfrag[] =
R"GLSL(in vec3 shade;
in vec3 streak;
flat in vec3 sprayRect;
in float opacity;
in float kind;
in float scale;
out vec4 outColor;
void main(){
  vec2 d=(gl_FragCoord.xy-sprayRect.xy)*vec2(2.,-2.)/sprayRect.z;
  d=vec2(dot(d,streak.xy),dot(d,vec2(-streak.y,streak.x))*streak.z);
  float r=dot(d,d);
  if(r>1.)discard;
  float alpha=opacity*(1.-smoothstep(.12,1.,r));
  vec3 rgb=shade*(.987-.055*r);
  if(kind<.5)rgb*=.95+.12*d.y;
  else if(scale>2.){
    // Resolve the faint curved rim and thinner center of a bubble only
    // where it covers several pixels. Keep small bubbles continuous.
    float t=smoothstep(2.,5.,scale);
    float radial=sqrt(r);
    float rim=smoothstep(.32,.77,radial);
    float edge=1.-smoothstep(max(.38,1.-1.95/scale),1.,radial);
    alpha=mix(alpha,opacity*(.66+.34*rim)*edge,t);
    rgb*=1.-t*(.088*(1.-rim)+.053*d.y);
  }
  outColor=vec4(rgb,alpha);
}
)GLSL";

inline constexpr char finish[] =
R"GLSL(// Mild directional edge filtering keeps the thin rim and highlights stable in motion.
uniform sampler2D picture;
uniform int reconstructed;
out vec4 outColor;
float luma(vec3 c){return dot(c,vec3(.27,.58,.15));}
void main(){
  // DLSS and DLAA already resolve edges at display resolution. Avoid
  // softening them again or modulating them with a jittered material mask.
  if(reconstructed!=0){
    outColor=vec4(texelFetch(picture,ivec2(gl_FragCoord.xy),0).rgb,1.);
    return;
  }
  vec2 px=1./res,uv=gl_FragCoord.xy*px;
  vec4 sampleColor=texture(picture,uv);
  vec3 c=sampleColor.rgb;
  vec3 n=textureOffset(picture,uv,ivec2(0,1)).rgb;
  vec3 s=textureOffset(picture,uv,ivec2(0,-1)).rgb;
  vec3 w=textureOffset(picture,uv,ivec2(-1,0)).rgb;
  vec3 e=textureOffset(picture,uv,ivec2(1,0)).rgb;
  float v=luma(c),a=luma(n),b=luma(s),f=luma(w),g=luma(e);
  float lo=min(min(a,b),min(f,g)),hi=max(max(a,b),max(f,g));
  if(max(v,hi)-min(v,lo)>.047){
    vec2 dir=vec2(a-b,f-g);
    dir/=max(.048,max(abs(dir.x),abs(dir.y)));
    vec3 along=.5*(textureLod(picture,uv+dir*px*.79,0.).rgb+textureLod(picture,uv-dir*px*.79,0.).rgb);
    vec3 avg=(n+s+e+w)*.25;
    float mixAmt=smoothstep(.05,.24,abs(v-luma(avg)));
    c=mix(mix(c,along,.47),avg,.32*mixAmt);
  }
  if(sampleColor.a>.85){
    // Restore local contrast on coherent crests only. Limit the boost and
    // skip isolated highlights so subpixel spray stays soft in motion.
    vec2 u=vec2(2.6,2.6)*px;
    vec3 low=.25*(textureLod(picture,uv+u,0.).rgb+textureLod(picture,uv-u,0.).rgb+
                  textureLod(picture,uv+u*vec2(-1.,1.),0.).rgb+textureLod(picture,uv+u*vec2(1.,-1.),0.).rgb);
    float detail=luma(c-low);
    float continuity=1.-smoothstep(.014,.053,abs(v-.25*(a+b+f+g)));
    c+=clamp(detail*.18,-.016,.016)*continuity;
  }
  outColor=vec4(c,1.);
}
)GLSL";

inline constexpr char occupancy[] =
R"GLSL(// One workgroup per 8^3 brick. A trilinear sample at each 2^3
// block's midpoint is its average. If any texel can cross the ISO
// threshold, its average must be at least ISO / 8. An extra texel on
// both faces prevents skipping an interpolated surface at brick seams.
layout(local_size_x=5,local_size_y=5,local_size_z=5) in;
layout(binding=0) uniform sampler3D volume;
layout(binding=0, r8ui) writeonly uniform uimage3D bricks;
shared uint occupied;
void main(){
    if(gl_LocalInvocationIndex==0u)occupied=0u;
    barrier();
    ivec3 brick=ivec3(gl_WorkGroupID);
    ivec3 sampleCoord=brick*8+ivec3(gl_LocalInvocationID)*2;
    float avg=textureLod(volume,vec3(sampleCoord)/vec3(textureSize(volume,0)),0.).r;
    if(avg>.038)atomicOr(occupied,1u);
    barrier();
    if(gl_LocalInvocationIndex==0u)imageStore(bricks,brick,uvec4(occupied,0,0,0));
}
)GLSL";

} // namespace dam_shaders
