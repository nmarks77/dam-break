#pragma once

struct ID3D12Device;
struct ID3D12Resource;
struct ID3D12GraphicsCommandList;
struct Ngx;

struct NgxFrame {
    // All inputs are at render resolution, in NON_PIXEL_SHADER_RESOURCE
    // state. The full-resolution output must be a UAV. No UI or tone map.
    ID3D12Resource *hdr{}, *output{}, *depth{}, *motion{};
    ID3D12Resource *normal{}, *diffuse{}, *specular{}, *hitDist{};
    // Unjittered row-vector matrices. Motion is current-to-previous in
    // input pixels, excluding camera jitter. Roughness lives in normal.w.
    float worldToView[16]{}, viewToClip[16]{};
    float jx{}, jy{}, ms{};
    bool reset{};
};

// One session owns a single active feature and borrows its D3D12 device.
// Finish the previous submission before changing dimensions or destroying.
Ngx* ngxCreate(ID3D12Device*);
void ngxDestroy(Ngx*) noexcept;
void ngxDimensions(Ngx*, int quality, bool rr, unsigned outW, unsigned outH,
                   unsigned& inW, unsigned& inH);
void ngxEvaluate(Ngx*, ID3D12GraphicsCommandList*, const NgxFrame&);
