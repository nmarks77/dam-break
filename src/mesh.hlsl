// One Marching Cubes thread per cell, including half-cells at the tank
// boundary. Uniform clamping extends the surface to each wall without
// generating faces for the tank itself. The glass remains analytic.
Texture3D<float2> density : register(t0);
RWStructuredBuffer<float3> vertices : register(u0);
RWByteAddressBuffer counts : register(u1);
cbuffer Mesh : register(b0) { uint R; uint capacity; };

static const float iso = .361;
static const uint3 tank = uint3(100,52,46);

// Packed cases built from the six face contours. Checkerboard faces isolate
// wet corners consistently in both cells. A shortest-diagonal triangulation
// avoids extra edges on shared faces. The first nibble counts triangles,
// followed by three 4-bit edge IDs per triangle, wound out of the water.
// Corner index = dx + 2*dy + 4*dz. Edge index = 4*axis + u + 2*v,
// where u,v are the transverse corner bits in increasing axis order.
static const uint2 cases[256] = {
    uint2(0x00000000u,0x00000000u), uint2(0x00000841u,0x00000000u), uint2(0x00005901u,0x00000000u), uint2(0x05985842u,0x00000000u),
    uint2(0x00004a11u,0x00000000u), uint2(0x08a10812u,0x00000000u), uint2(0x04a15902u,0x00000000u), uint2(0x858a5a13u,0x00000059u),
    uint2(0x00001b51u,0x00000000u), uint2(0x01b50842u,0x00000000u), uint2(0x01b91902u,0x00000000u), uint2(0x4b941b43u,0x00000098u),
    uint2(0x0ab54a52u,0x00000000u), uint2(0x58a50853u,0x000000abu), uint2(0xb4b94903u,0x0000004au), uint2(0x0ab98a92u,0x00000000u),
    uint2(0x00006821u,0x00000000u), uint2(0x02640242u,0x00000000u), uint2(0x06825902u,0x00000000u), uint2(0x96496923u,0x00000045u),
    uint2(0x06824a12u,0x00000000u), uint2(0x10260613u,0x0000006au), uint2(0x24a15903u,0x00000068u), uint2(0xa52a5a14u,0x00059226u),
    uint2(0x06821b52u,0x00000000u), uint2(0x52640243u,0x0000001bu), uint2(0x21b91903u,0x00000068u), uint2(0x4b941b44u,0x00026492u),
    uint2(0x54a56823u,0x000000abu), uint2(0xa2a50254u,0x000ab526u), uint2(0xb4b94904u,0x0006824au), uint2(0xb6b96923u,0x0000006au),
    uint2(0x00002971u,0x00000000u), uint2(0x02970842u,0x00000000u), uint2(0x05725202u,0x00000000u), uint2(0x58572873u,0x00000084u),
    uint2(0x02974a12u,0x00000000u), uint2(0x78a10813u,0x00000029u), uint2(0x15725203u,0x0000004au), uint2(0x858a5a14u,0x00057252u),
    uint2(0x02971b52u,0x00000000u), uint2(0x71b50843u,0x00000029u), uint2(0x77201703u,0x0000001bu), uint2(0x2b241b44u,0x000284b7u),
    uint2(0x54a52973u,0x000000abu), uint2(0x58a50854u,0x000297abu), uint2(0x24b24204u,0x0004abb7u), uint2(0x78a72873u,0x000000abu),
    uint2(0x08976872u,0x00000000u), uint2(0x69640943u,0x00000097u), uint2(0x85785803u,0x00000076u), uint2(0x05765642u,0x00000000u),
    uint2(0x76874a13u,0x00000089u), uint2(0x19710914u,0x0006a176u), uint2(0x85785804u,0x0004a176u), uint2(0xa57a5a13u,0x00000076u),
    uint2(0x76871b53u,0x00000089u), uint2(0x69640944u,0x0001b597u), uint2(0x61681804u,0x0001b717u), uint2(0x6b641b43u,0x000000b7u),
    uint2(0x7ab54a54u,0x00089768u), uint2(0x707a0a55u,0xab576a09u), uint2(0x0b604b05u,0x4abb7668u), uint2(0x0ab76a72u,0x00000000u),
    uint2(0x00003a61u,0x00000000u), uint2(0x03a60842u,0x00000000u), uint2(0x03a65902u,0x00000000u), uint2(0x85843a63u,0x00000059u),
    uint2(0x04634312u,0x00000000u), uint2(0x18610813u,0x00000063u), uint2(0x34315903u,0x00000046u), uint2(0x35835314u,0x00059886u),
    uint2(0x03a61b52u,0x00000000u), uint2(0x61b50843u,0x0000003au), uint2(0x61b91903u,0x0000003au), uint2(0x4b941b44u,0x0003a698u),
    uint2(0x4b463b63u,0x000000b5u), uint2(0x38350854u,0x0003b586u), uint2(0xb4b94904u,0x00046343u), uint2(0x6b963b63u,0x00000098u),
    uint2(0x03a83822u,0x00000000u), uint2(0x42340243u,0x0000003au), uint2(0x83825903u,0x0000003au), uint2(0x53593924u,0x0003a434u),
    uint2(0x24234313u,0x00000048u), uint2(0x02310212u,0x00000000u), uint2(0x34315904u,0x00048242u), uint2(0x25235313u,0x00000059u),
    uint2(0x83821b53u,0x0000003au), uint2(0x42340244u,0x0001b53au), uint2(0x21b91904u,0x0003a838u), uint2(0x4b941b45u,0x3a423492u),
    uint2(0x43483824u,0x0003b535u), uint2(0x52350253u,0x0000003bu), uint2(0xb4b94905u,0x48242343u), uint2(0x03b93922u,0x00000000u),
    uint2(0x03a62972u,0x00000000u), uint2(0x62970843u,0x0000003au), uint2(0x65725203u,0x0000003au), uint2(0x58572874u,0x0003a684u),
    uint2(0x74634313u,0x00000029u), uint2(0x18610814u,0x00029763u), uint2(0x15725204u,0x00046343u), uint2(0x35835315u,0x57252886u),
    uint2(0x62971b53u,0x0000003au), uint2(0x71b50844u,0x0003a629u), uint2(0x77201704u,0x0003a61bu), uint2(0x2b241b45u,0x3a6284b7u),
    uint2(0x63b62974u,0x000b54b4u), uint2(0x38350855u,0x2973b586u), uint2(0x24b24205u,0x46343bb7u), uint2(0xb8b72874u,0x00063b86u),
    uint2(0x7a873a73u,0x00000089u), uint2(0x39340944u,0x0003a497u), uint2(0xa5a85804u,0x00057353u), uint2(0x5a573a73u,0x000000a4u),
    uint2(0x34934314u,0x00048997u), uint2(0x19710913u,0x00000073u), uint2(0x85385805u,0x57331434u), uint2(0x05735312u,0x00000000u),
    uint2(0x73a71b54u,0x000897a8u), uint2(0x39340945u,0x1b53a497u), uint2(0x81781805u,0x1b773a7au), uint2(0x4b741b44u,0x0003a473u),
    uint2(0x53583875u,0x8975483bu), uint2(0x30930354u,0x0003b597u), uint2(0x03b74802u,0x00000000u), uint2(0x00003b71u,0x00000000u),
    uint2(0x00007b31u,0x00000000u), uint2(0x07b30842u,0x00000000u), uint2(0x07b35902u,0x00000000u), uint2(0x85847b33u,0x00000059u),
    uint2(0x07b34a12u,0x00000000u), uint2(0x38a10813u,0x0000007bu), uint2(0x34a15903u,0x0000007bu), uint2(0x858a5a14u,0x0007b359u),
    uint2(0x03751352u,0x00000000u), uint2(0x51350843u,0x00000037u), uint2(0x71791903u,0x00000013u), uint2(0x93941344u,0x00098437u),
    uint2(0xa75a7a33u,0x00000054u), uint2(0x58a50854u,0x000375a3u), uint2(0x94394904u,0x0004a337u), uint2(0x878a7a33u,0x00000079u),
    uint2(0x07b36822u,0x00000000u), uint2(0x32640243u,0x0000007bu), uint2(0x36825903u,0x0000007bu), uint2(0x96496924u,0x0007b345u),
    uint2(0x36824a13u,0x0000007bu), uint2(0x10260614u,0x0007b36au), uint2(0x24a15904u,0x0007b368u), uint2(0xa52a5a15u,0x7b359226u),
    uint2(0x23751353u,0x00000068u), uint2(0x52640244u,0x00037513u), uint2(0x71791904u,0x00068213u), uint2(0x93941345u,0x26492437u),
    uint2(0xa7a36824u,0x00054a75u), uint2(0xa2a50255u,0x375a3526u), uint2(0x94394905u,0x6824a337u), uint2(0x96a96924u,0x000a37a7u),
    uint2(0x09b32932u,0x00000000u), uint2(0x32930843u,0x0000009bu), uint2(0x35325203u,0x0000005bu), uint2(0x38432834u,0x0005b345u),
    uint2(0x32934a13u,0x0000009bu), uint2(0x38a10814u,0x0009b329u), uint2(0x35325204u,0x0004a15bu), uint2(0x858a5a15u,0x5b353252u),
    uint2(0x53251353u,0x00000029u), uint2(0x51350844u,0x00029532u), uint2(0x01321202u,0x00000000u), uint2(0x43241343u,0x00000028u),
    uint2(0x39532934u,0x0004a354u), uint2(0x58a50855u,0x295325a3u), uint2(0x34324203u,0x0000004au), uint2(0x08a32832u,0x00000000u),
    uint2(0x969b6b33u,0x00000068u), uint2(0x49b40944u,0x000364b3u), uint2(0x85385804u,0x0005b336u), uint2(0xb64b6b33u,0x00000045u),
    uint2(0xb6b34a14u,0x00068969u), uint2(0x69610915u,0x6a1b369bu), uint2(0x85385805u,0x4a15b336u), uint2(0x656a5a14u,0x0005b353u),
    uint2(0x83851354u,0x00089536u), uint2(0x39340945u,0x36451395u), uint2(0x61681803u,0x00000013u), uint2(0x03641342u,0x00000000u),
    uint2(0x39436935u,0x6899544au), uint2(0x06a30952u,0x00000000u), uint2(0x83804304u,0x0004a336u), uint2(0x00006a31u,0x00000000u),
    uint2(0x07ba7a62u,0x00000000u), uint2(0xa7a60843u,0x0000007bu), uint2(0xa7a65903u,0x0000007bu), uint2(0x65985844u,0x0007ba7au),
    uint2(0xb46b4b13u,0x00000067u), uint2(0x18610814u,0x0007b167u), uint2(0xb4b15904u,0x00067b46u), uint2(0x18715815u,0x5988677bu),
    uint2(0x7a751a53u,0x000000a6u), uint2(0x51a50844u,0x000a67a7u), uint2(0x71791904u,0x0001a616u), uint2(0x61691945u,0x9846791au),
    uint2(0x06754652u,0x00000000u), uint2(0x78750853u,0x00000086u), uint2(0x94694903u,0x00000067u), uint2(0x07987862u,0x00000000u),
    uint2(0xa7a87823u,0x0000007bu), uint2(0xb2b40244u,0x000ba427u), uint2(0x87825904u,0x0007ba7au), uint2(0x2a527a25u,0x7baa4559u),
    uint2(0xb42b4b14u,0x00048227u), uint2(0x10270713u,0x0000007bu), uint2(0xb4b15905u,0x48227b42u), uint2(0xb2b15214u,0x00059227u),
    uint2(0x5a851a54u,0x00027582u), uint2(0xa2a40245u,0x51a75a27u), uint2(0x71791905u,0x1a882718u), uint2(0x07921a42u,0x00000000u),
    uint2(0x87587823u,0x00000054u), uint2(0x02750252u,0x00000000u), uint2(0x74794904u,0x00048242u), uint2(0x00007921u,0x00000000u),
    uint2(0x69b62963u,0x000000bau), uint2(0x62960844u,0x000ba69bu), uint2(0x25a25204u,0x0005baa6u), uint2(0x424b2b65u,0xba645b28u),
    uint2(0x949b4b14u,0x00046242u), uint2(0x18610815u,0x9b162969u), uint2(0x25b25205u,0xb14b46b6u), uint2(0x02865b12u,0x00000000u),
    uint2(0x2a251a54u,0x000295a6u), uint2(0x51a50845u,0x295a62a2u), uint2(0x66201603u,0x0000001au), uint2(0x21a21244u,0x000284a6u),
    uint2(0x49462963u,0x00000095u), uint2(0x58650854u,0x00029562u), uint2(0x04624202u,0x00000000u), uint2(0x00002861u,0x00000000u),
    uint2(0x09ba9a82u,0x00000000u), uint2(0x49b40943u,0x000000bau), uint2(0xa5a85803u,0x0000005bu), uint2(0x05ba5a42u,0x00000000u),
    uint2(0x949b4b13u,0x00000048u), uint2(0x09b10912u,0x00000000u), uint2(0x85b85804u,0x000b14b4u), uint2(0x00005b11u,0x00000000u),
    uint2(0x5a851a53u,0x00000089u), uint2(0xa9a40944u,0x00051a95u), uint2(0x01a81802u,0x00000000u), uint2(0x00001a41u,0x00000000u),
    uint2(0x08954852u,0x00000000u), uint2(0x00000951u,0x00000000u), uint2(0x00004801u,0x00000000u), uint2(0x00000000u,0x00000000u)
};

groupshared float tile[9*9*5];

void fetchSample(uint i, int3 origin, int3 high)
{
    int3 delta = int3(i%9, (i/9)%9, i/81);
    tile[i] = density.Load(int4(clamp(origin + delta, 0, high), 0)).x;
}

float3 edgePoint(uint edge, uint base, uint3 cell, float invR)
{
    uint axis = edge >> 2;
    uint u = edge & 1, v = (edge >> 1) & 1;
    uint3 start = axis == 0 ? uint3(0,u,v) : (axis == 1 ? uint3(u,0,v) : uint3(u,v,0));
    uint stride = axis == 0 ? 1 : (axis == 1 ? 9 : 81);
    uint i = base + start.x + 9*start.y + 81*start.z;
    float lo = tile[i], hi = tile[i+stride];
    // All edges are evaluated in positive axis order from identical lattice
    // coordinates, so neighboring cells produce bit-identical shared points.
    float t = (iso-lo)/(hi-lo);
    float3 stepDir = float3(axis==0, axis==1, axis==2);
    float3 lattice = float3(cell + start) - .5 + t*stepDir;
    return clamp(lattice * invR, 0., float3(tank));
}

[numthreads(8,8,4)]
void main(uint3 cell : SV_DispatchThreadID, uint3 local : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    int3 dims = int3(tank * R);
    int3 origin = int3(cell - local) - 1;
    fetchSample(lane, origin, dims-1);
    if (lane < 405-256) fetchSample(lane+256, origin, dims-1);
    GroupMemoryBarrierWithGroupSync();
    if (any(cell > uint3(dims))) return;

    uint base = local.x + 9*local.y + 81*local.z;
    uint mask = (tile[base] >= iso ? 1u : 0u)
              | (tile[base+1] >= iso ? 2u : 0u)
              | (tile[base+9] >= iso ? 4u : 0u)
              | (tile[base+10] >= iso ? 8u : 0u)
              | (tile[base+81] >= iso ? 16u : 0u)
              | (tile[base+82] >= iso ? 32u : 0u)
              | (tile[base+90] >= iso ? 64u : 0u)
              | (tile[base+91] >= iso ? 128u : 0u);
    if (mask == 0u || mask == 255u) return;

    // Reserve contiguous triangles with one atomic per nonempty wave.
    // The counter retains the full required size even on overflow. Never
    // publish a partial triangle past the end of the allocation.
    uint2 codes = cases[mask];
    uint n = codes.x & 15u;
    uint prefix = WavePrefixSum(n);
    uint total = WaveActiveSum(n);
    uint offset = 0;
    if (WaveIsFirstLane()) counts.InterlockedAdd(0, total, offset);
    uint first = WaveReadLaneFirst(offset) + prefix;
    if (first >= capacity) return;
    n = min(n, capacity-first);
    float invR = rcp(float(R));
    [loop] for (uint i=0; i<n; ++i) {
        uint index = 3*(first+i);
        vertices[index]   = edgePoint((codes.x>>4) & 15u, base, cell, invR);
        vertices[index+1] = edgePoint((codes.x>>8) & 15u, base, cell, invR);
        vertices[index+2] = edgePoint((codes.x>>12) & 15u, base, cell, invR);
        codes.x = (codes.x>>12) | (codes.y<<20);
        codes.y >>= 12;
    }
}
