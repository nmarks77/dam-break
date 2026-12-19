// Lighting and dielectric surface materials for the DXR path.
// Coordinates and texture row order match the OpenGL path, including
// the bottom-left origin of the camera's jittered pixel position.
static const float3 box = float3(100.,52.,46.);
// Source spectrum and diffuse room illumination, in linear RGB.
float3 sourceRGB(){
  return lightMode==2?float3(1.,.455,.155):
         lightMode==3?float3(.26,.665,1.):float3(1.,.958,.842);
}
float3 roomRGB(){
  return lightMode==2?float3(.215,.264,.455):
         lightMode==3?float3(.025,.067,.165):float3(.63,.748,.85);
}
float3 keyLight(){
  return sourceRGB()*(keyPower*sqrt(max(.0,sunDir.y)));
}
static const float ISO=.361;
static const float3 white=1.;
float sat(float a){return clamp(a,0.,1.);}
float sq(float a){return a*a;}
float pow5(float a){return sq(sq(a))*a;}
float field(float3 p){return volume.SampleLevel(linearSampler,p/box,0.).r;}
float2 column(float2 uv){return pool.SampleLevel(linearSampler,uv/box.xz,0.).rg;}
float linearZ(float z){return z/1200.;}
// Cubic B-spline interpolation with four hardware-filtered samples. The
// surface and the light rays share the same continuous, floating-point slopes.
float3 waveSheet(float2 q){
  q*=detail;
  float2 f=frac(q-.5), cellPos=q-f;
  float2 a=1.-f, k0=a*a*a/6., k3=f*f*f/6.;
  float2 k1=(2./3.)-f*f+.5*f*f*f;
  float2 low=k0+k1, high=1.-low;
  float2 p=(cellPos-k0/low)/(box.xz*detail), t=(cellPos+1.+k3/high)/(box.xz*detail);
  float3 h=lerp(lerp(pool.SampleLevel(linearSampler,p,0.).rgb,pool.SampleLevel(linearSampler,float2(t.x,p.y),0.).rgb,high.x),
             lerp(pool.SampleLevel(linearSampler,float2(p.x,t.y),0.).rgb,pool.SampleLevel(linearSampler,t,0.).rgb,high.x),high.y);
  if(detail>1.){
    float2 coord=q/(box.xz*detail);
    float2 spread=float2(.53,.53)/box.xz;
    float2 other=spread*float2(-1.,1.);
    float2 smoothSlope=.25*(pool.SampleLevel(linearSampler,coord+spread,0.).gb+pool.SampleLevel(linearSampler,coord-spread,0.).gb+
                           pool.SampleLevel(linearSampler,coord+other,0.).gb+pool.SampleLevel(linearSampler,coord-other,0.).gb);
    h.gb=lerp(h.gb,smoothSlope,.58*(1.-smoothstep(.25,1.7,length(smoothSlope-h.gb))));
  }
  return float3(h.r*box.y,h.gb);
}
// Height and its two analytic derivatives. All passes use this spectrum.
// The last band fades before the crests become smaller than a pixel.
float3 ripples(float2 q,float h,float pixel){
  float2 x=q-flow.xy;
  float t=flow.z;
  float2 theta=float2(dot(x,float2(.31,.14))-t*3.7,dot(x,float2(.17,-.34))+t*2.4);
  x+=.47*sin(theta)+h*float2(.139,-.187);
  const float4 kx1=float4(.88,-1.17,1.63,1.95);
  const float4 kz1=float4(-.49,-.70,.45,-.68);
  const float4 kx2=float4(-2.36,2.69,-2.12,3.72);
  const float4 kz2=float4(.33,1.32,-2.71,-.81);
  const float4 kx3=float4(3.53,-4.44,4.98,-5.21);
  const float4 kz3=float4(2.32,1.03,-1.68,-3.02);
  const float4 kx4=float4(-5.66,4.08,7.36,-7.05);
  const float4 kz4=float4(3.45,5.9,1.48,-4.38);
  float4 a=x.x*kx1+x.y*kz1-float4(19.4,22.6,25.2,27.9)*t+float4(.41,5.,2.,.1);
  float4 b=x.x*kx2+x.y*kz2-float4(30.,33.7,36.3,38.3)*t+float4(4.,6.,3.,1.);
  float4 c=x.x*kx3+x.y*kz3-float4(40.7,42.4,45.5,49.2)*t+float4(1.,4.,2.,6.);
  float4 d=x.x*kx4+x.y*kz4-float4(51.,53.5,55.2,58.1)*t+float4(1.,3.2,2.1,.35);
  float ua=.0137,ub=.0048,uc=.00192*(1.-smoothstep(.21,.61,pixel));
  float ud=.00087*(1.-smoothstep(.14,.38,pixel));
  float4 u=ua*cos(a),v=ub*cos(b),w=uc*cos(c),r=ud*cos(d);
  float y=dot(ua*sin(a)+ub*sin(b)+uc*sin(c)+ud*sin(d),float4(1.,1.,1.,1.));
  float2 g=float2(dot(u,kx1)+dot(v,kx2)+dot(w,kx3)+dot(r,kx4),
              dot(u,kz1)+dot(v,kz2)+dot(w,kz3)+dot(r,kz4));
  float2 warp=.47*cos(theta)*g;
  g+=float2(.31,.14)*warp.x+float2(.17,-.34)*warp.y;
  return -float3(y,g)*(1.05*sqrt(flow.w));
}
float3 sheetNormal(float3 sheet, float3 wave){
  return normalize(float3(-sheet.y-wave.y,1.,-sheet.z-wave.z));
}
static const float rim=.67;
static const float base=1.18;
static const float3 fog=float3(.86,.896,.938);


float3 normalAt(float3 p,float s) {
  float2 d=float2(s,0.);
  return normalize(float3(field(p-d.xyy)-field(p+d.xyy),
                        field(p-d.yxy)-field(p+d.yxy),
                        field(p-d.yyx)-field(p+d.yyx))+float3(0.,.00001,0.));
}
float sdRect(float2 p,float2 b){
  float2 d=abs(p)-b;
  return length(max(d,0.))+min(0.,max(d.x,d.y));
}
float2 bounds(float3 a,float3 b,float3 ro,float3 rd,out float3 n,out float3 m){
  float3 ia=(a-ro)/rd,ib=(b-ro)/rd;
  float3 t0=min(ia,ib),t1=max(ia,ib);
  float nearT=max(t0.x,max(t0.y,t0.z)),farT=min(t1.x,min(t1.y,t1.z));
  n=-sign(rd)*step(nearT,t0); m=sign(rd)*step(t1,farT);
  return float2(nearT,farT);
}
float faceEnd(float3 p,float3 d) {
  float3 t=(lerp(float3(0.,0.,0.),box,step(0.,d))-p)/(d+1.e-7);
  return min(t.x,min(t.y,t.z));
}
float3 exitNormal(float3 p){
  float3 d=min(p,box-p);
  return d.x<d.y && d.x<d.z?float3(sign(p.x-box.x*.5),0.,0.):
  d.y<d.z?float3(0.,sign(p.y-box.y*.5),0.):float3(0.,0.,sign(p.z-box.z*.5));
}
float grid(float2 p,float width) {
  float2 d=abs(frac(p/8.+.5)-.5)*8.;
  return 1.-smoothstep(.008,max(width,.12),min(d.x,d.y));
}

float3 ground(float3 ro,float3 rd){
  float t=(-base-.03-ro.y)/min(-.001,rd.y);
  float2 p=ro.xz+t*rd.xz-box.xz*.5;
  float radial=length(p*float2(.85,1.));
  float d=sdRect(p,box.xz*.5+rim);
  float shade=sdRect(p-float2(3.,-2.),box.xz*.5);
  float h=column(p+box.xz*.5-float2(4.,-1.)).r;
  float3 col=lerp(float3(.95,.966,.989),fog,smoothstep(30.,158.,radial));
  col-=float3(.174,.129,.087)*exp(-max(0.,shade)*.082);
  col-=float3(.24,.183,.135)*exp(-max(d,0.)*.49);
  col-=float3(.17,.085,.025)*exp(-max(shade,0.)*.11)*smoothstep(0.,.32,h);
  float w=max(.13,.67*t/focus);
  if(lightMode!=0){
    // Project the fluid silhouette onto the table along the light, keeping
    // a soft contact shadow from the glass even when the tank is empty.
    float3 start=float3(p.x+box.x*.5,-base,p.y+box.z*.5);
    float3 a,b;
    float2 hit=bounds(float3(0.,0.,0.),box,start,sunDir+1.e-6,a,b);
    float depth=0.;
    if(hit.y>hit.x){
      float stepDist=(hit.y-hit.x)/16.;
      for(int i=0;i<16;++i){
        float3 pos=start+sunDir*(hit.x+(float(i)+.5)*stepDist);
        float level=column(pos.xz).r*box.y;
        depth+=smoothstep(-2.5,2.5,level-pos.y)*stepDist;
      }
    }
    float shadow=1.-exp(-depth*.073);
    float v=dot(p,normalize(sunDir.xz+.0001));
    float lateral=length(p-sunDir.xz*dot(p,sunDir.xz)/max(.001,dot(sunDir.xz,sunDir.xz)));
    float falloff=exp(-.00024*sq(lateral)-.000063*sq(v-49.));
    float warm=lightMode==2?1.:0.;
    float3 ambient=lightMode==3?float3(.008,.018,.053):
                 lightMode==2?float3(.049,.047,.118):float3(.525,.634,.765);
    float3 illumination=ambient*(1.-.37*exp(-max(d,0.)*.28));
    illumination+=keyLight()*(.036+(.64+.9*warm)*falloff)*(1.-.87*shadow);
    illumination*=1.-.24*exp(-max(d,0.)*.34);
    illumination*=1.-.15*grid(p,w)*(1.-smoothstep(38.,104.,radial))*min(1.,.23/w);
    float3 backdrop=ambient*(.7+.6*sat(rd.y+.4));
    float halo=pow(sat(dot(rd,sunDir)),7.);
    backdrop+=sourceRGB()*keyPower*(.017+.94*halo);
    illumination=lerp(illumination,backdrop,smoothstep(-.31,-.012,rd.y));
    illumination*=1.-.17*sq((pixelXY.x/res.x-.5)*1.8);
    return sqrt(illumination/(1.+.34*illumination));
  }
  col-=float3(.09,.074,.049)*grid(p,w)*(1.-smoothstep(43.,116.,radial))*min(1.,.2/w);
  float2 screen=pixelXY/res;
  col=lerp(col,fog,smoothstep(-.105,-.012,rd.y));
  return col+float3(.044,.038,.028)*smoothstep(.0,1.,screen.y)-float3(.048,.045,.038)*sq((screen.x-.5)*1.83);
}
// Diffuse daylight and broad window reflections in linear light. Smooth
// transitions keep the small, rapidly turning wave facets from flashing.
float softbox(float2 p,float2 b,float s){
  float2 a=smoothstep(-s,s,b-abs(p));
  return a.x*a.y;
}

float3 env(float3 r){
  float y=r.y;
  float3 sky=lerp(float3(.014,.023,.039),float3(.795,.871,.97),smoothstep(.12,.875,y));
  sky=lerp(sky,float3(.72,.775,.84),1.-smoothstep(-.34,.016,y));
  float2 rear=r.xy/max(.001,-r.z), west=r.zy/max(.001,-r.x);
  float2 roof=r.xz/max(.001,y);
  float window=softbox(rear-float2(-.12,.484),float2(.68,.097),.06);
  float left=softbox(west-float2(-.04,.485),float2(.785,.223),.12);
  float top=softbox(roof-float2(-.54,.045),float2(.315,1.22),.091);
  float fill=softbox(roof-float2(.77,-.33),float2(.145,1.42),.085);
  float3 room=sky+float3(.966,.984,1.)*(window*1.91+left*1.58+top*2.45+fill*1.62);
  if(lightMode==0)return room;
  float a=sat(dot(r,sunDir));
  return room*roomRGB()+sourceRGB()*keyPower*(.38*pow(a,9.)+2.6*pow(a,128.)+11.*pow(a,1550.));
}

float3 floorLight(float2 xz){
  float2 p=xz-box.xz*.5;
  float d=max(0.,-sdRect(p,box.xz*.5));
  float2 uv=xz/box.xz;
  // A finite light source softens tightly focused rays with depth.
  float level=column(xz).r;
  float lod=clamp(log2(1.+5.25*level)+log2(detail)*.55,.42,4.5);
  float caustic=concentrated.SampleLevel(linearSampler,uv,lod).r;
  float lens=(caustic-.145)*smoothstep(.014,.092,level);
  float3 c=float3(.854,.879,.902)+lens*float3(.685,.717,.757);
  c-=float3(.223,.194,.153)*exp(-d*.47);
  // Average fine lines across the pixel to avoid broken or dotted tiles.
  float footprint=clamp(480./focus,.18,.72);
  c-=float3(.183,.18,.179)*grid(p,footprint)*(.214/footprint);
  if(lightMode!=0){
    float volumeLight=shafts.SampleLevel(linearSampler,float3(uv.x,.005,uv.y),0.).r;
    float wet=smoothstep(.01,.07,level);
    float flux=lerp(1.,min(4.,.22*volumeLight+caustic*5.8)*smoothstep(0.,.27,volumeLight),wet);
    float3 tile=float3(.86,.91,.95)-.15*grid(p,footprint)*(.214/footprint);
    float3 energy=roomRGB()*.52+keyLight()*(.91*flux);
    return sqrt(max(float3(0.,0.,0.),energy*tile*(1.-.46*exp(-d*.47))));
  }
  return c;
}
// Thin, clear glass with distinct inner and outer bevels.
float lineAt(float x,float v,float s){
  return 1.-smoothstep(.0,s,abs(x-v));
}

float3 glass(float3 col,float3 p,float3 d,float3 n,bool front,float px){
  float2 sides=.5*box.xz+rim-abs(p.xz-box.xz*.5);
  float3 r=reflect(d,n);
  float fres=pow5(1.-abs(dot(n,d)));
  float tang=(abs(n.x)>.5?p.z:p.x);
  float lengthSide=(abs(n.x)>.5?box.z:box.x);
  float stripe=tang+p.y*.13;
  float edge=min(sides.x,sides.y);
  float3 edgeCol=float3(.31,.52,.61);
  float3 dark=float3(.175,.323,.402);
  float3 shine=float3(.91,1.,1.);
  if(lightMode!=0){
    float3 ambient=sqrt(roomRGB());
    float direct=sat(dot(n,sunDir));
    float3 lamp=sqrt(keyLight());
    edgeCol*=ambient+.63*lamp*(.45+direct);
    dark*=ambient+.29*lamp*direct;
    shine=shine*ambient+lamp*(.24+.43*direct);
  }
  if(abs(n.y)>.5) {
    if(n.y<0.){
      col=floorLight(p.xz);
      col=lerp(col,edgeCol,.54*lineAt(edge,.52,.55));
      return col;
    }
    float footprint=px*length(float2(1.,(sides.x<sides.y?d.x:d.z)/max(abs(d.y),.01)));
    float band=1.-smoothstep(rim-footprint*.5,rim+footprint*.5,edge);
    float3 c=lerp(float3(.39,.581,.628),shine,lineAt(edge,.32,.3));
    c=lerp(c,dark,.69*lineAt(edge,rim,.27)+.65*lineAt(edge,0.,.22));
    c=lerp(c,float3(.419,.589,.665),smoothstep(.06,.51,footprint));
    return lerp(col,c,band);
  }
  float e=max(sides.x,sides.y);
  float h=p.y+base,k=box.y-p.y;
  float glint=.054+.056*exp(-sq((stripe-.20*lengthSide)/3.6))+.063*exp(-sq((stripe-.81*lengthSide)/1.7));
  float f=glint+.163*fres;
  float3 pane=lightMode==0?white:sqrt(roomRGB());
  col=lerp(col,pane*float3(.7,.865,.946),front?f:f*.83);
  col+=pane*(.11*lineAt(stripe,lengthSide*.7,1.7)+.054*lineAt(stripe,lengthSide*.7-3.1,.42))*sat(p.y*.05);
  if(lightMode!=0)col+=.53*sqrt(keyLight())*pow(sat(dot(r,sunDir)),128.);
  col+=.014*clamp(env(r),0.,1.);
  // Glass joints at the four corners, the cut edge and the heavy bottom.
  float b=1.-smoothstep(1.04-px,1.04+px,e);
  float3 joint=lerp(edgeCol,shine,.31+.45*lineAt(e,.42,.28));
  joint=lerp(joint,dark,.67*lineAt(e,.12,.22)+.61*lineAt(e,.78,.23));
  col=lerp(col,joint,b*(front?.87:.59));
  col=lerp(col,shine,.69*lineAt(e,1.14,.15+px*.45));
  if(h<base+.28) {
    float x=clamp(h/base,0.,1.);
    float3 baseCol=lerp(float3(.21,.41,.49),float3(.8,.93,.96),smoothstep(.0,.69,x));
    if(lightMode!=0)baseCol*=pane+.25*sqrt(keyLight());
    baseCol=lerp(baseCol,dark,.73*lineAt(x,.94,.17));
    baseCol+=.3*lineAt(x,.25,.12);
    col=lerp(col,baseCol,.8*(1.-smoothstep(base,base+.22,h)));
  }
  col=lerp(col,dark,.71*lineAt(k,.095,.165+px*.86));
  col=lerp(col,white,.77*lineAt(k,.33,.15+px*.5));
  return col;
}

float3 bed(float2 xz){
  float3 c=floorLight(xz);
  return c*c;
}
// Longer light paths pick up a muted blue tint. The thin leading
// edge stays nearly neutral and transmits the scene behind it.
float3 opticalDepth(float length){
  return exp(-float3(.036,.022,.012)*length);
}
float3 transmit(float3 src,float dist){
  float3 attenuation=opticalDepth(dist);
  return lerp(float3(.013,.037,.085),src,attenuation);
}
