#pragma once

// Direct sunlight scattered inside the tank. The first pass gets the same
// common GLSL as the water and floor shaders. Clear the R32UI image before
// dispatching. At 200 x 104 x 92 the two images together take 10.95 MiB.
namespace dam_shaders {
inline constexpr char photons[] =
R"GLSL(layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(binding=0,r32ui) uniform uimage3D flux;

// March toward the light over the measured wave heights. A widening
// penumbra prevents a distant crest from flickering across a ray at grazing
// incidence. This is a height-field approximation, not a closed mesh.
float sunVisibility(vec2 start,float h) {
    float visibility=1.;
    float t=.82;
    for(int i=0;i<9;++i){
        vec2 uv=start+sunDir.xz*t;
        if(any(lessThan(uv,vec2(0.))) || any(greaterThanEqual(uv,box.xz)))break;
        float y=h+sunDir.y*t;
        if(y>=box.y)break;
        float delta=textureLod(pool,uv/box.xz,0.).r*box.y-y;
        float blur=.2+.046*t;
        visibility=min(visibility,1.-smoothstep(.04,blur,delta));
        t=t*1.58+.61;
    }
    return visibility;
}

void main(){
    ivec3 size=imageSize(flux);
    ivec2 src=ivec2(gl_GlobalInvocationID.xy);
    ivec2 rays=size.xz*3;
    if(any(greaterThanEqual(src,rays)))return;
    vec2 uv=(vec2(src)+.5)*(box.xz/vec2(rays));
    vec3 sheet=waveSheet(uv);
    if(sheet.x<=.05)return;
    vec3 wave=ripples(uv,sheet.x,0.);
    vec3 N=sheetNormal(sheet,wave);
    float h=clamp(sheet.x+wave.x,0.,box.y);
    float cosine=sat(dot(N,sunDir));
    if(cosine<=0. || h<=0.)return;
    vec3 ray=refract(-sunDir,N,.7502);
    if(ray.y>=-.015)return;

    // Incident power is proportional to the projected surface patch.
    // Normalize against a horizontal patch, then apply Fresnel transmission.
    float weight=min(2.5,cosine/max(.1,N.y*sunDir.y));
    weight*=.9796*(1.-pow5(1.-cosine))*sunVisibility(uv,h);
    if(weight<.001)return;
    vec2 cells=vec2(size.xz)/box.xz;
    float dy=box.y/float(size.y);
    float stepLength=dy/(-ray.y);
    float top=h/dy;
    int first=min(size.y-1,int(top));
    float t=(top-float(first)-.5)*stepLength;
    vec2 stepXZ=ray.xz*stepLength*cells;
    vec2 pos=uv*cells+ray.xz*t*cells;

    // Each photon contributes once per intersected layer. Even if all
    // 165,600 rays meet at one voxel, 2.5 * 4096 * 165600 fits in uint.
    // The four-tap splat avoids moving a whole quantum at a cell crossing.
    float attenuation=exp(-.014*stepLength);
    float energy=weight*4096.*exp(-.014*t);
    for(int y=first;y>=0;--y){
        float q=energy*sat(top-float(y));
        vec2 point=y==first && t<0. ? uv*cells : pos;
        if(any(lessThan(point,vec2(0.))) || any(greaterThanEqual(point,vec2(size.xz))))break;
        vec2 coord=clamp(point-.5,vec2(0.),vec2(size.xz)-1.);
        ivec2 ij=min(ivec2(coord),size.xz-2);
        vec2 f=coord-vec2(ij);
        uvec4 val=uvec4(q*vec4(1.-f.x,f.x,1.-f.x,f.x)*vec4(1.-f.y,1.-f.y,f.y,f.y)+.5);
        ivec3 at=ivec3(ij.x,y,ij.y);
        imageAtomicAdd(flux,at,val.x);
        imageAtomicAdd(flux,at+ivec3(1,0,0),val.y);
        imageAtomicAdd(flux,at+ivec3(0,0,1),val.z);
        imageAtomicAdd(flux,at+ivec3(1,0,1),val.w);
        pos+=stepXZ;
        energy*=attenuation;
    }
}
)GLSL";

inline constexpr char irradiance[] =
R"GLSL(layout(local_size_x=8,local_size_y=4,local_size_z=4) in;
layout(binding=0,r32ui) readonly uniform uimage3D flux;
layout(binding=1,r16f) writeonly uniform image3D beam;
// A one-voxel apron avoids extra global reads for the 3 x 3 x 3 filter.
shared float tile[360];
float smoothRow(int k) {
    return tile[k]*.60+(tile[k-1]+tile[k+1])*.20;
}
float smoothPlane(int k) {
    return smoothRow(k)*.60+(smoothRow(k-60)+smoothRow(k+60))*.20;
}
void main(){
    ivec3 size=imageSize(flux);
    ivec3 base=ivec3(gl_WorkGroupID)*ivec3(8,4,4)-1;
    for(int k=int(gl_LocalInvocationIndex);k<360;k+=128) {
        ivec3 src=base+ivec3(k%10,(k/10)%6,k/60);
        tile[k]=float(imageLoad(flux,clamp(src,ivec3(0),size-1)).r);
    }
    barrier();
    ivec3 dst=ivec3(gl_GlobalInvocationID);
    if(any(greaterThanEqual(dst,imageSize(beam))))return;
    ivec3 offset=ivec3(gl_LocalInvocationID)+1;
    int k=offset.x+10*offset.y+60*offset.z;
    float v=smoothPlane(k)*.75+(smoothPlane(k-10)+smoothPlane(k+10))*.125;
    // Nine incident rays per horizontal cell at 4096 flux units per ray.
    imageStore(beam,dst,vec4(min(8.,v/(9.*4096.)),0.,0.,1.));
}
)GLSL";
} // namespace dam_shaders
