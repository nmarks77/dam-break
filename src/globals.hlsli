// Root constants mirror DxrParams. Texture origin matches the GL renderer.
cbuffer CameraData : register(b0) {
    float3 eye; float focus;
    float3 right; float foamLevel;
    float3 up; float detail;
    float3 forward; float keyPower;
    float2 center; float2 res;
    float4 flow;
    float3 sunDir; float haze;
    float3 prevEye; float pad0;
    float3 prevRight; float pad1;
    float3 prevUp; float pad2;
    float3 prevForward; float pad3;
    float3 prevProjection; float pad4;
    uint traceWidth,traceHeight,pathsPerPixel,maxDepth;
    uint sequence,historyOK,lightMode,phase;
    uint sampleNumber,neuralMode;
    float2 previousJitter;
};
Texture3D<float2> volume : register(t0);
Texture2D<float4> pool : register(t1);
Texture3D<float> shafts : register(t2);
Texture2D<float> concentrated : register(t3);
RaytracingAccelerationStructure waterAS : register(t4);
SamplerState linearSampler : register(s0);

static float2 pixelXY;
uint hash32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
float rand01(inout uint s) {
    s += 0x9e3779b9u;
    return (float(hash32(s)>>9) + .5f) * (1.f / 8388608.f);
}
