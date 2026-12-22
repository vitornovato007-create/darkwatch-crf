// The title's Direct3D 8 calls drawn with Vulkan 1.1, dynamic rendering and a timeline semaphore. The SDK's
// translated shaders are HLSL, which glslang turns into SPIR-V (vk_shader.cpp).
#include <volk.h>
#include <vulkan/vulkan_android.h>
#include <android/native_window.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

#include <dxgiformat.h>
#include <imgui.h>
#include <backends/imgui_impl_vulkan.h>

#include "app/app.h"
#include "common/aspect.h"
#include "common/options.h"
#include "core/log.h"
#include "d3d/gpu_frame.h"
#include "common/graphics_view.h"
#include "graphics_camera.h"
#include "gpu/backend.h"
#include "gpu/shaders.h"
#include "gpu/texture.h"
#include "gpu/vertex.h"
#include "host.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "vk_shader.h"

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr VkDeviceSize kUploadSize = 32ull << 20;  // per frame: vertices, indices, constants, texture staging
constexpr VkDeviceSize kUboRange = 3072;           // b0 and b1: 192 vertex constants, DrawConstants under it
constexpr VkDeviceSize kUboAlign = 256;
constexpr VkFormat kBgra = VK_FORMAT_B8G8R8A8_UNORM;
constexpr uint32_t kSetsPerPool = 1024;
static_assert(sizeof(DrawConstants) <= kUboRange);

// Darkwatch Mali quirks (from the Xbox-ports survey, analysis/xbox-ports-survey.md §9).
// Origin: PES5-Android (datfooldive), native/vulkan.cpp:1567-1570 (Mali-G57 topology quirk)
// and :1598-1601 (unconditional CPU DXT decode). Both are OFF by default: this host keeps
// Black-Android's behaviour until a Mali device proves otherwise; flip a toggle, rebuild,
// and the log lines below say which path was taken.
// - kDwDecodeDxtOnCpuAlways: PES5 forces CPU DXT decode on EVERY GPU ("Mali-G57 has no BC
//   textures, and the BC uploads Adreno's would take... were never tried on a phone"). Here
//   the Black rule is kept by default (decode only when the GPU lacks BC); setting this true
//   decodes on the CPU even where BC exists, removing one class of upload bug.
// - kDwMaliForceRenderPasses: PES5 disables dynamic state on ARM Mali (vendor 0x13B5) because
//   "Mali-G57 draws with the dynamic topology and strides wrong". This host has no extended
//   dynamic state at all, so the analogue here is forcing the render-pass path (dynamic_ =
//   false) on Mali instead of dynamic rendering; the host already supports both paths.
constexpr uint32_t kDwVendorArm = 0x13B5;
constexpr bool kDwDecodeDxtOnCpuAlways = false;
constexpr bool kDwMaliForceRenderPasses = false;

const char* kBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    float4 c = 0;
    int n = max((int)opts.z, 1);
    float2 px = fwidth(i.uv);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    c.rgb *= opts.w;
    if (opts.x > 0) c.rgb = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
)";

// the screen filters, the frame onto the screen through one of them. src.xy a texel of the frame, src.z seconds for
// what moves (grain, VHS), src.w the colour look. pscrt: crt.x the lines, a whole number of pixels each so they never
// beat against the screen's; crt.y how dark the gaps between them are, crt.z the tube's curve, crt.w the phosphor
// mask's dimming; look.x the corners' shade, look.y the brightness the lines and mask take back. post.x HDR on,
// post.y FXAA on; both go before the filter, psplain is them alone
const char* kFilterHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; float4 crt; float4 look; float4 src; float4 post; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float3 Fetch(float2 uv) {
    float3 c = img.SampleLevel(ls, uv, 0).rgb;
    if (opts.x > 0) c = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return c;
}
float Luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }
float Noise(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float Corners(float2 uv, float k) { return pow(saturate(16 * uv.x * uv.y * (1 - uv.x) * (1 - uv.y)), k); }

// a Reinhard tone map against the console's overbright look, with the saturation and the shadows it loses given back
float3 Tone(float3 c) {
    if (post.x <= 0) return c;
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    float shadow = 1 - smoothstep(0, 0.8, l);
    c = lerp(l, c, 1 + shadow);
    float3 mapped = pow(max(c / (c + 1), 0), 1 / 2.2);
    c = lerp(c, mapped, 0.8);
    return saturate(c * (1 - shadow * 0.5));
}

// FXAA: across an edge the luma's direction says, two taps or four, the four unless they reach past the corners
float3 Fxaa(float2 uv) {
    float2 px = src.xy;
    float3 m = Fetch(uv);
    float nw = Luma(Fetch(uv + float2(-1, -1) * px)), ne = Luma(Fetch(uv + float2(1, -1) * px));
    float sw = Luma(Fetch(uv + float2(-1, 1) * px)), se = Luma(Fetch(uv + float2(1, 1) * px));
    float lm = Luma(m);
    float lo = min(lm, min(min(nw, ne), min(sw, se))), hi = max(lm, max(max(nw, ne), max(sw, se)));
    if (hi - lo < max(0.0312, hi * 0.125)) return m;
    float2 dir = float2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    float reduce = max((nw + ne + sw + se) * (0.25 / 8), 1.0 / 128);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), -8, 8) * px;
    float3 a = 0.5 * (Fetch(uv + dir * (1.0 / 3 - 0.5)) + Fetch(uv + dir * (2.0 / 3 - 0.5)));
    float3 b = a * 0.5 + 0.25 * (Fetch(uv - dir * 0.5) + Fetch(uv + dir * 0.5));
    float lb = Luma(b);
    return lb < lo || lb > hi ? a : b;
}

// the frame at a point with what the graphics settings add before a filter
float3 Frame(float2 uv) { return Tone(post.y > 0 ? Fxaa(uv) : Fetch(uv)); }

float4 psplain(O i) : SV_Target { return float4(Frame(i.uv), 1); }

float4 pscrt(O i) : SV_Target {
    float2 cc = i.uv * 2 - 1;
    cc *= 1 + crt.z * cc.yx * cc.yx;
    if (any(abs(cc) > 1)) return float4(0, 0, 0, 1);
    float2 uv = cc * 0.5 + 0.5;
    float3 c = Frame(uv);
    // the beam is brightest at a line's middle, and a bright one spreads over the gap
    float f = frac(uv.y * crt.x);
    float gap = cos(3.14159265 * f);
    float scan = 1 - crt.y * gap * gap;
    scan = lerp(scan, 1, saturate(Luma(c)) * 0.4);
    // an aperture grille: each column of pixels one of the phosphors
    float col = fmod(floor(i.p.x), 3);
    float3 grille = 1 - crt.w * float3(col != 0, col != 1, col != 2);
    return float4(saturate(c * scan * grille * Corners(uv, look.x) * look.y), 1);
}

// contrast adaptive: an edge gains what its neighbours lack, less where it is near black or white already
float4 pssharpen(O i) : SV_Target {
    float3 c = Fetch(i.uv);
    float3 n = Fetch(i.uv - float2(0, src.y)), s = Fetch(i.uv + float2(0, src.y));
    float3 w = Fetch(i.uv - float2(src.x, 0)), e = Fetch(i.uv + float2(src.x, 0));
    float3 lo = min(c, min(min(n, s), min(w, e))), hi = max(c, max(max(n, s), max(w, e)));
    float3 amp = sqrt(saturate(min(lo, 1 - hi) / max(hi, 1e-4)));
    return float4(Tone(saturate(c + (4 * c - n - s - w - e) * amp * 0.35)), 1);
}

float4 pscolor(O i) : SV_Target {
    float2 uv = i.uv;
    float t = src.z;
    int mode = (int)src.w;
    if (mode == 4) {
        // VHS: lines torn sideways a little, a band of worse tracking rolling down
        float row = floor(uv.y * 240);
        float band = saturate(1 - abs(frac(uv.y - t * 0.07) - 0.5) * 12);
        uv.x += (Noise(float2(row, floor(t * 30))) - 0.5) * (0.0015 + band * 0.006);
    }
    float3 c = Frame(uv);
    if (mode == 0) {  // vibrant
        c = lerp(Luma(c), c, 1.35);
        c = (c - 0.5) * 1.08 + 0.5;
    } else if (mode == 1) {  // noir: black and white, hard, grain
        float l = saturate((Luma(c) - 0.5) * 1.35 + 0.5);
        l += (Noise(i.p.xy + frac(t) * 97) - 0.5) * 0.05;
        c = l * Corners(uv, 0.35);
    } else if (mode == 2) {  // sepia
        c = float3(dot(c, float3(0.393, 0.769, 0.189)), dot(c, float3(0.349, 0.686, 0.168)),
                   dot(c, float3(0.272, 0.534, 0.131)));
        c *= Corners(uv, 0.2);
    } else if (mode == 3) {  // night vision: brightened green, grain, faint lines, a dark rim
        float l = pow(saturate(Luma(c)), 0.7) * 1.5;
        l += (Noise(i.p.xy + frac(t) * 131) - 0.5) * 0.12;
        l *= 1 - 0.12 * fmod(floor(i.p.y), 2);
        c = float3(0.25, 1.0, 0.35) * l * Corners(uv, 0.6);
    } else if (mode == 4) {  // VHS: colour bleeding sideways, washed out, grain
        float off = src.x * 2.5;
        c.r = Fetch(uv + float2(off, 0)).r;
        c.b = Fetch(uv - float2(off, 0)).b;
        c = lerp(Luma(c), c, 0.8) * 0.95 + 0.03;
        c += (Noise(i.p.xy + frac(t) * 173) - 0.5) * 0.06;
    }
    return float4(saturate(c), 1);
}
)";

const char* kDepthHlsl = R"(
Texture2D<float> img : register(t0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float psmain(O i) : SV_Depth { return img.SampleLevel(ps, i.uv, 0); }
)";

// ---- the console's values as Vulkan's

float Bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

void Color(uint32_t argb, float* o) {
    o[0] = ((argb >> 16) & 255) / 255.0f;
    o[1] = ((argb >> 8) & 255) / 255.0f;
    o[2] = (argb & 255) / 255.0f;
    o[3] = (argb >> 24) / 255.0f;
}

VkBlendFactor Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 0x306: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return alpha ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 0x8003: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// D3DCMP_NEVER 0x200 to ALWAYS 0x207: VkCompareOp has the same order, and the shaders take the same numbers
uint32_t CmpIndex(uint32_t v) { return v >= 0x200 && v <= 0x207 ? v - 0x200 : 7; }
VkCompareOp Cmp(uint32_t v) { return VkCompareOp(CmpIndex(v)); }

VkStencilOp StencilOp(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

VkSamplerAddressMode Address(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

// the input assembler's formats the SDK's vertex.cpp names
VkFormat VertexFormat(uint32_t dxgi) {
    switch (dxgi) {
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_SINT: return VK_FORMAT_R16G16B16A16_SINT;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_SINT;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16_SINT: return VK_FORMAT_R16_SINT;
        case DXGI_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        default: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
}

// ---- DXT on the CPU, for GPUs without BC textures (most phones)

void Rgb565(uint16_t c, uint8_t* bgr) {
    bgr[2] = uint8_t((c >> 11) * 255 / 31);
    bgr[1] = uint8_t(((c >> 5) & 63) * 255 / 63);
    bgr[0] = uint8_t((c & 31) * 255 / 31);
}

// one 4x4 block's colours, BGRA, out 16 x 4 bytes; dxt1 alpha for the 3 colour mode
void ColourBlock(const uint8_t* b, bool dxt1, uint8_t* out) {
    uint16_t c0 = uint16_t(b[0] | b[1] << 8), c1 = uint16_t(b[2] | b[3] << 8);
    uint8_t pal[4][4] = {};
    Rgb565(c0, pal[0]);
    Rgb565(c1, pal[1]);
    for (int i = 0; i < 4; i++) pal[i][3] = 255;
    for (int k = 0; k < 3; k++) {
        if (c0 > c1 || !dxt1) {
            pal[2][k] = uint8_t((2 * pal[0][k] + pal[1][k]) / 3);
            pal[3][k] = uint8_t((pal[0][k] + 2 * pal[1][k]) / 3);
        } else {
            pal[2][k] = uint8_t((pal[0][k] + pal[1][k]) / 2);
            pal[3][k] = 0;
        }
    }
    if (dxt1 && c0 <= c1) pal[3][3] = 0;
    uint32_t bits = uint32_t(b[4] | b[5] << 8 | b[6] << 16 | uint32_t(b[7]) << 24);
    for (int i = 0; i < 16; i++) std::memcpy(out + i * 4, pal[(bits >> (i * 2)) & 3], 4);
}

// a level of DXT1, 3 or 5 blocks (bw x bh per slice, row_pitch bytes a block row) into w x h BGRA texels
void DecodeDxt(Host host, const std::vector<uint8_t>& in, uint32_t row_pitch, uint32_t w, uint32_t h, uint32_t z,
               std::vector<uint8_t>& out) {
    uint32_t block = host == Host::BC1 ? 8 : 16;
    uint32_t bw = std::max(1u, (w + 3) / 4), bh = std::max(1u, (h + 3) / 4);
    out.assign(size_t(w) * h * z * 4, 0);
    uint8_t px[64];
    for (uint32_t s = 0; s < z; s++)
        for (uint32_t by = 0; by < bh; by++)
            for (uint32_t bx = 0; bx < bw; bx++) {
                size_t at = (size_t(s) * bh + by) * row_pitch + size_t(bx) * block;
                if (at + block > in.size()) continue;
                const uint8_t* b = &in[at];
                ColourBlock(host == Host::BC1 ? b : b + 8, host == Host::BC1, px);
                if (host == Host::BC2) {
                    for (int i = 0; i < 16; i++) px[i * 4 + 3] = uint8_t(((b[i / 2] >> ((i & 1) * 4)) & 15) * 17);
                } else if (host == Host::BC3) {
                    uint8_t a[8] = {b[0], b[1]};
                    if (a[0] > a[1]) {
                        for (int i = 1; i < 7; i++) a[i + 1] = uint8_t(((7 - i) * a[0] + i * a[1]) / 7);
                    } else {
                        for (int i = 1; i < 5; i++) a[i + 1] = uint8_t(((5 - i) * a[0] + i * a[1]) / 5);
                        a[6] = 0;
                        a[7] = 255;
                    }
                    uint64_t bits = 0;
                    for (int i = 0; i < 6; i++) bits |= uint64_t(b[2 + i]) << (8 * i);
                    for (int i = 0; i < 16; i++) px[i * 4 + 3] = a[(bits >> (3 * i)) & 7];
                }
                for (uint32_t y = 0; y < 4 && by * 4 + y < h; y++)
                    for (uint32_t x = 0; x < 4 && bx * 4 + x < w; x++)
                        std::memcpy(&out[((size_t(s) * h + by * 4 + y) * w + bx * 4 + x) * 4], px + (y * 4 + x) * 4, 4);
            }
}

// ---- device memory: 64 MB blocks per memory type, first fit inside them; big allocations get their own

class Allocator {
public:
    struct Alloc {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize off = 0, size = 0;
        uint8_t* map = nullptr;
        int block = -1;  // -1: memory of its own
    };

    void Init(VkPhysicalDevice pd, VkDevice dev) {
        dev_ = dev;
        vkGetPhysicalDeviceMemoryProperties(pd, &props_);
    }

    bool Get(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, VkMemoryPropertyFlags nice, bool linear, Alloc& out) {
        int type = Type(r.memoryTypeBits, want | nice);
        if (type < 0) type = Type(r.memoryTypeBits, want);
        if (type < 0) return false;
        bool host = props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        std::lock_guard lock(m_);
        if (r.size > kBlock / 4) {
            out = {};
            if (!Allocate(uint32_t(type), r.size, out.mem)) return false;
            out.size = r.size;
            if (host) vkMapMemory(dev_, out.mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&out.map));
            return true;
        }
        for (size_t i = 0; i < blocks_.size(); i++) {
            Block& b = blocks_[i];
            if (b.type != uint32_t(type) || b.linear != linear) continue;
            if (Carve(b, r, out)) {
                out.block = int(i);
                return true;
            }
        }
        Block b;
        b.type = uint32_t(type);
        b.linear = linear;
        if (!Allocate(b.type, kBlock, b.mem)) return false;
        if (host) vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.map));
        b.free[0] = kBlock;
        blocks_.push_back(std::move(b));
        Carve(blocks_.back(), r, out);
        out.block = int(blocks_.size() - 1);
        return true;
    }

    void Free(Alloc& a) {
        if (!a.mem) return;
        std::lock_guard lock(m_);
        if (a.block < 0) {
            vkFreeMemory(dev_, a.mem, nullptr);
        } else {
            auto& free = blocks_[size_t(a.block)].free;
            auto it = free.emplace(a.off, a.size).first;
            if (auto next = std::next(it); next != free.end() && it->first + it->second == next->first) {
                it->second += next->second;
                free.erase(next);
            }
            if (it != free.begin()) {
                auto prev = std::prev(it);
                if (prev->first + prev->second == it->first) {
                    prev->second += it->second;
                    free.erase(it);
                }
            }
        }
        a = {};
    }

    bool HostCoherent(const Alloc& a) const {
        uint32_t type = a.block < 0 ? own_type_ : blocks_[size_t(a.block)].type;
        return props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

private:
    static constexpr VkDeviceSize kBlock = 64ull << 20;
    struct Block {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t type = 0;
        bool linear = false;
        uint8_t* map = nullptr;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset to size
    };

    int Type(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < props_.memoryTypeCount; i++)
            if ((bits >> i & 1) && (props_.memoryTypes[i].propertyFlags & want) == want) return int(i);
        return -1;
    }

    bool Allocate(uint32_t type, VkDeviceSize size, VkDeviceMemory& mem) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = size;
        ai.memoryTypeIndex = type;
        own_type_ = type;
        if (vkAllocateMemory(dev_, &ai, nullptr, &mem) == VK_SUCCESS) return true;
        LOGE("vulkan: out of device memory (%llu bytes)", (unsigned long long)size);
        return false;
    }

    bool Carve(Block& b, const VkMemoryRequirements& r, Alloc& out) {
        for (auto it = b.free.begin(); it != b.free.end(); ++it) {
            VkDeviceSize o = it->first, s = it->second;
            VkDeviceSize at = (o + r.alignment - 1) / r.alignment * r.alignment;
            if (at + r.size > o + s) continue;
            b.free.erase(it);
            if (at > o) b.free[o] = at - o;
            if (at + r.size < o + s) b.free[at + r.size] = o + s - at - r.size;
            out.mem = b.mem;
            out.off = at;
            out.size = r.size;
            out.map = b.map ? b.map + at : nullptr;
            return true;
        }
        return false;
    }

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties props_{};
    std::vector<Block> blocks_;
    uint32_t own_type_ = 0;
    std::mutex m_;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;    // sampled: every level, a depth image's depth alone
    VkImageView attach = VK_NULL_HANDLE;  // as a render target: level 0, depth and stencil
    Allocator::Alloc mem;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 1, h = 1, d = 1, layers = 1, levels = 1;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool depth = false, stencil = false;
    explicit operator bool() const { return image != VK_NULL_HANDLE; }
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    Allocator::Alloc mem;
};

// a console surface the renderer draws into
struct Target {
    Image img;
    bool depth = false;
    uint32_t gw = 0, gh = 0, w = 0, h = 0;
    uint32_t data = 0, bytes = 0;
    uint64_t epoch = 0, sig = 0;  // last lock seen, guest memory as last matched
    bool drawn = false;           // the GPU wrote it since the last readback
    uint64_t frame = ~0ull;       // v21: last present the GPU drew into it (~0 = never drawn / freshly cleared)
    std::vector<uint8_t> read;    // what Sync left in guest memory
    Image fb;                     // copy read by draws that sample the target they render to
};

struct Tex {
    Image img;
    TextureDesc d;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    bool decode = false;  // DXT decoded on the CPU
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;
};

struct PsoKey {
    uint64_t vs;
    uint64_t ps;
    uint32_t regs;
    uint32_t topo;  // Topology, strip at bit 4
    uint32_t has_rt;
    uint32_t has_ds;
    uint32_t elements[16];  // per register: DXGI format, buffer << 8, offset << 16
    uint32_t strides[16];
    uint32_t buffers;
    uint32_t blend, src, dst, op, wmask;
    uint32_t zen, zwrite, zfunc;
    uint32_t sten, sfunc, smask, swmask, sfail, szfail, spass;
    uint32_t cull, ccw, fill;
    int32_t zbias;
    float zslope;
    uint32_t rtfmt;
};

struct BlitOptions {
    bool gamma = false;
    bool alpha = false;
    uint32_t taps = 1;
    float mul = 1;
    bool over = false;  // premultiplied over the target, which keeps its alpha
};

struct DrawTextures {
    TexInfo info[4];
    VkImageView view[4] = {};
    VkFormat fmt[4] = {};
    uint32_t levels[4] = {1, 1, 1, 1};
    bool rt[4] = {};
    float k[4] = {1, 1, 1, 1};
    float wide[4] = {};
    bool blur[4] = {};
    uint32_t gw[4] = {};  // a render target's guest width, 0 for any other texture
    bool movie0 = false;  // v7: stage 0 bound the 1024x512 movie texture as guest
    uint32_t movie0_addr = 0;  // v8: its guest address (draw/present sample gates)
    uint32_t tex_addr[4] = {};  // v19: guest address of the bound texture (0 = none/describe failed)
    uint32_t tex_w[4] = {};     // v19: its guest width in texels
    uint32_t tex_h[4] = {};     // v19: its guest height in texels
    Target* tgt[4] = {};        // v21: the bound render target per stage (null for guest textures)
};

struct DrawShaders {
    bool prog = false;
    bool fixed_transform = false;
    FixedKey fk;
    uint64_t vkey = 0, vh = 0, pkey = 0, ph = 0;
    VkShaderModule vs = VK_NULL_HANDLE, ps = VK_NULL_HANDLE;
};

struct GuestExtent {
    uint32_t w, h;
};

// ---- what the console's state asks of a draw

// the game's 2D layer leaves oPos.w at 0: screen space, drawn with w = 1 as XYZRHW is
std::string VertexProgram(const VertexShader& vs, uint16_t regs, uint64_t decode) {
    const std::string clamp = "    p.w = magclamp(p.w);\n";
    const std::string screen_space = "    p.w = p.w == 0 ? 1 : magclamp(p.w);\n";
    std::string src = VertexProgramHlsl(vs.program, regs, decode);
    size_t at = src.find(clamp);
    if (at != std::string::npos) src.replace(at, clamp.size(), screen_space);
    return src;
}

// a point list writes its size: Vulkan leaves it undefined otherwise; empty when the source has no main to wrap
std::string PointsHlsl(const std::string& src) {
    size_t at = src.find("VOut main(");
    if (at == std::string::npos) return {};
    size_t p = at + 10, sp = src.find(' ', p);
    std::string type = src.substr(p, sp - p);
    // the module's entry point is named main: the program's own main goes by another name
    std::string out = src;
    out.replace(at, 10, "VOut vs_body(");
    return out + "\nVOut main_points(" + type + " i, out float psize : PSIZE) { psize = 1; return vs_body(i); }\n";
}

bool UnitTexcoords(const Assembled& a) {
    constexpr float kLo = -1e-4f, kHi = 1.0001f;
    constexpr uint32_t kSmallDrawVertices = 4096;
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > kSmallDrawVertices) return false;
    bool any = false;
    for (int r = 0; r < 16; r++) {
        const VertexElement& e = a.elements[size_t(r)];
        if (!(a.regs >> r & 1) || e.format != DXGI_FORMAT_R32G32_FLOAT) continue;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        for (uint32_t v = 0; v < a.vertex_count; v++) {
            float uv[2];
            std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
            if (!(uv[0] >= kLo && uv[0] <= kHi && uv[1] >= kLo && uv[1] <= kHi)) return false;
        }
        any = true;
    }
    return any;
}

// v10 diagnostic: the UVs the vertex shader actually receives for the texture
// coordinate set FixedKey points at (register r = 9 + (fk.tex[0]&3)), plus the
// position z/rhw of vertex 0. Two layouts, like UnitTexcoords above:
//  - converted path (a.vertices non-empty): every element is a float4 in
//    a.vertices, vertex_count * nregs * 4 floats, element k at offset k*16,
//    nregs = buffers[0].stride/16. NOTE: elements[r].format is
//    R32G32B32A32_FLOAT here, not R32G32_FLOAT — the v10 report's §6.4 check
//    as written would never match the converted path, so both formats are
//    accepted, each in its own layout.
//  - raw path: the element's own buffer/offset, UV register format
//    R32G32_FLOAT.
// Up to 4 vertices; "uvreg=absent" when the register is missing, the format
// is not a float2/float4 UV, or the data is out of range; "uv=none" when the
// draw has no vertices at all.
static void MovieUvText(const Assembled& a, uint32_t fktex0, char* out, size_t out_size) {
    uint32_t r = 9 + (fktex0 & 3);
    if (r >= 16 || !((a.regs >> r) & 1)) {
        std::snprintf(out, out_size, "uvreg=absent");
        return;
    }
    if (!a.vertex_count) {
        std::snprintf(out, out_size, "uv=none");
        return;
    }
    if (!a.vertices.empty()) {
        if (!a.buffer_count || !a.buffers[0].stride || a.buffers[0].stride % 16) {
            std::snprintf(out, out_size, "uvreg=absent");
            return;
        }
        uint32_t nregs = a.buffers[0].stride / 16;
        const VertexElement& e = a.elements[size_t(r)];
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT || e.offset % 16 || e.offset / 16 >= nregs ||
            a.vertices.size() < size_t(a.vertex_count) * nregs * 4) {
            std::snprintf(out, out_size, "uvreg=absent");
            return;
        }
        uint32_t k = e.offset / 16;
        uint32_t nv = std::min(a.vertex_count, 4u);
        std::string s;
        for (uint32_t v = 0; v < nv; v++) {
            const float* f = &a.vertices[(size_t(v) * nregs + k) * 4];
            char tmp[48];
            // first vertex carries the "uv=" prefix so the literal `uv=(`
            // is in the binary (the log line is greppable as one string).
            std::snprintf(tmp, sizeof(tmp), v ? "(%.4f,%.4f)" : "uv=(%.4f,%.4f)", double(f[0]), double(f[1]));
            s += tmp;
        }
        const VertexElement& e0 = a.elements[0];
        if ((a.regs & 1) && e0.format == DXGI_FORMAT_R32G32B32A32_FLOAT && !(e0.offset % 16) &&
            e0.offset / 16 < nregs) {
            const float* f0 = &a.vertices[(e0.offset / 16) * 4];
            char tmp[64];
            std::snprintf(tmp, sizeof(tmp), " z0=%.3f rhw0=%.3f", double(f0[2]), double(f0[3]));
            s += tmp;
        }
        std::snprintf(out, out_size, "%s", s.c_str());
        return;
    }
    const VertexElement& e = a.elements[size_t(r)];
    if (e.format != DXGI_FORMAT_R32G32_FLOAT || e.buffer >= a.buffer_count || e.offset + 8 > a.buffers[e.buffer].stride) {
        std::snprintf(out, out_size, "uvreg=absent");
        return;
    }
    const VertexBuffer& vb = a.buffers[e.buffer];
    if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) {
        std::snprintf(out, out_size, "uvreg=absent");
        return;
    }
    uint32_t nv = std::min(a.vertex_count, 4u);
    std::string s;
    for (uint32_t v = 0; v < nv; v++) {
        float uv[2];
        std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
        char tmp[48];
        // first vertex carries the "uv=" prefix so the literal `uv=(` is in
        // the binary (the log line is greppable as one string).
        std::snprintf(tmp, sizeof(tmp), v ? "(%.4f,%.4f)" : "uv=(%.4f,%.4f)", double(uv[0]), double(uv[1]));
        s += tmp;
    }
    const VertexElement& e0 = a.elements[0];
    if ((a.regs & 1) && e0.format == DXGI_FORMAT_R32G32B32A32_FLOAT && e0.buffer < a.buffer_count &&
        e0.offset + 16 <= a.buffers[e0.buffer].stride) {
        const VertexBuffer& vb0 = a.buffers[e0.buffer];
        if (vb0.src && vb0.stride && uint64_t(a.vertex_count) * vb0.stride <= vb0.bytes) {
            float pos[4];
            std::memcpy(pos, vb0.src + e0.offset, sizeof(pos));
            char tmp[64];
            std::snprintf(tmp, sizeof(tmp), " z0=%.3f rhw0=%.3f", double(pos[2]), double(pos[3]));
            s += tmp;
        }
    }
    std::snprintf(out, out_size, "%s", s.c_str());
}

constexpr uint32_t kTaddressWrap = 1;
constexpr uint32_t kTaddressClamp = 3;

bool AnyStageWraps(const State& s) {
    for (const auto& t : s.tss)
        if (t[kTssAddressU] == kTaddressWrap || t[kTssAddressV] == kTaddressWrap) return true;
    return false;
}

constexpr uint32_t kFmtD16 = 0x2C;
constexpr uint32_t kFmtLinD16 = 0x30;
uint8_t ShadowDepthKind(uint32_t format) { return format == kFmtD16 || format == kFmtLinD16 ? 2 : 1; }

uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }

constexpr uint32_t kSigWholeMax = 65536;
constexpr uint32_t kSigSamples = 64;
constexpr uint32_t kSigSampleBytes = 64;

uint64_t MemSig(uint32_t data, uint32_t total) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    uint64_t sig = Hash(&total, sizeof(total));
    if (total <= kSigWholeMax) return Hash(p, total, sig);
    for (uint32_t i = 0; i < kSigSamples; i++) {
        const uint8_t* sample = p + uint64_t(total - kSigSampleBytes) * i / (kSigSamples - 1);
        sig = Hash(sample, kSigSampleBytes, sig);
    }
    return sig;
}

bool Changed(const Target& t) {
    if (t.drawn || t.read.empty()) return false;
    uint32_t row = t.gw * 4, pitch = GuestPitch(t.gw);
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++)
        if (std::memcmp(p + size_t(y) * pitch, &t.read[size_t(y) * row], row)) return true;
    return false;
}

bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !Changed(t)) return false;
    t.sig = sig;
    return true;
}

std::vector<uint8_t> LatchCpuChanges(Target& t) {
    std::vector<uint8_t> px(t.read.size(), 0);
    uint32_t guest_pitch = GuestPitch(t.gw);
    const uint8_t* guest = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++)
        for (uint32_t x = 0; x < t.gw; x++) {
            const uint8_t* c = guest + size_t(y) * guest_pitch + x * 4;
            size_t i = (size_t(y) * t.gw + x) * 4;
            if (!std::memcmp(c, &t.read[i], 4)) continue;
            std::memcpy(&t.read[i], c, 4);
            std::memcpy(&px[i], c, 3);
            px[i + 3] = 255;
        }
    return px;
}

TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.img && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    constexpr uint32_t kFmtP8 = 0x0B, kPaletteCommon = 0, kPaletteData = 4, kPaletteSizeShift = 30;
    if (d.format != kFmtP8 || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + kPaletteData));
    uint32_t size_code = kernel::R32(header + kPaletteCommon) >> kPaletteSizeShift;
    size_t bytes = (std::size(palette.colours) >> size_code) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = Hash(palette.colours, sizeof(palette.colours));
}

constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;

uint32_t SimpleState(const State& s, uint32_t method) { return s.simple[method >> 2]; }

DrawShaders ClassifyShaders(const State& s, const Assembled& a) {
    DrawShaders sh;
    sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    if (!sh.prog) sh.fk = MakeFixedKey(s);
    return sh;
}

void EnsureProgramHash(const State& s) {
    if (!s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
}

constexpr uint64_t kDeclarationSalt = 0x10000;
constexpr uint64_t kPretransformedSalt = 0x5A5A;
constexpr uint64_t kPointsSalt = 0x9017;
constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh) {
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : Hash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = Hash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (!sh.prog) vkey = Hash(&sh.fk, sizeof(sh.fk), vkey);
    if (a.topology == Topology::Points) vkey ^= kPointsSalt;
    return vkey;
}

std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh) {
    if (sh.prog) return VertexProgram(*s.vs, a.regs, a.decode);
    return FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
}

void KeyBlend(const State& s, PsoKey& k) {
    k.blend = SimpleState(s, kMBlendEnable) != 0;
    if (k.blend) {
        k.src = SimpleState(s, kMSrcBlend);
        k.dst = SimpleState(s, kMDestBlend);
        k.op = SimpleState(s, kMBlendOp);
    }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    // console ARGB bytes to Vulkan's RGBA bits
    k.wmask = ((cw >> 16) & 1) | ((cw >> 8) & 1) << 1 | (cw & 1) << 2 | ((cw >> 24) & 1) << 3;
}

void KeyRasterizer(const State& s, const Assembled& a, PsoKey& k) {
    constexpr uint32_t kCullCw = 0x900;
    uint32_t cull = s.rs[kRsCullMode];
    k.cull = cull != 0 && a.topology == Topology::Triangles;
    k.ccw = cull == kCullCw;
    k.fill = s.rs[kRsFillMode];
}

constexpr float kAlphaTestAlways = 7.0f;

// FOG off leaves the constants as fog disabled: the shaders' fog factor is then 1, the colour as drawn
void FillFogConstants(const State& s, DrawConstants& c) {
    if (!s.rs[kRsFogEnable] || !game::Opt().fog) return;
    c.fog[0] = Bits(s.rs[kRsFogStart]);
    c.fog[1] = Bits(s.rs[kRsFogEnd]);
    c.fog[2] = Bits(s.rs[kRsFogDensity]);
    c.fog[3] = float(s.rs[kRsFogTableMode]);
}

// v23 diagnostic: `fog:` — the fog the shaders actually get. The user
// suspects the fog ("névoa") is the stain, and the aim screenshot shows the
// whole scene red-tinted with a huge pale surface, so the next log has to
// show whether the fog start/end/density/mode/color change when aiming.
// Logged once per second and whenever any value changes significantly
// (color by >0.005, start/end/density by >0.001, mode or either gate
// flipped), so a fog change during aim is caught even inside the 1 s
// cadence; a 250 ms floor bounds the rate if the game animates the fog
// every frame. The values are read from the same render state
// FillFogConstants/FillSurfaceConstants fill, so they are exactly what the
// shaders get. Nothing here changes rendering: logging only.
static void LogFogConstants(const State& s) {
    static std::chrono::steady_clock::time_point last{};
    static float ls = 0, le = 0, ld = 0, lr = 0, lg = 0, lb = 0, la = 0;
    static uint32_t lm = 0;
    static bool lrs = false, lopt = false, first = true;
    const float start = Bits(s.rs[kRsFogStart]);
    const float end = Bits(s.rs[kRsFogEnd]);
    const float density = Bits(s.rs[kRsFogDensity]);
    const uint32_t mode = s.rs[kRsFogTableMode];
    float col[4] = {};
    Color(s.rs[kRsFogColor], col);
    const bool rs_fog = s.rs[kRsFogEnable] != 0;
    const bool opt_fog = game::Opt().fog;
    auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::milliseconds(250)) return;
    const bool changed = first || mode != lm || rs_fog != lrs || opt_fog != lopt ||
        std::fabs(start - ls) > 0.001f || std::fabs(end - le) > 0.001f || std::fabs(density - ld) > 0.001f ||
        std::fabs(col[0] - lr) > 0.005f || std::fabs(col[1] - lg) > 0.005f || std::fabs(col[2] - lb) > 0.005f ||
        std::fabs(col[3] - la) > 0.005f;
    if (!changed && now - last < std::chrono::seconds(1)) return;
    last = now;
    first = false;
    ls = start; le = end; ld = density; lm = mode;
    lr = col[0]; lg = col[1]; lb = col[2]; la = col[3];
    lrs = rs_fog; lopt = opt_fog;
    LOGI("fog: start=%.4g end=%.4g density=%.4g mode=%u color=(%.3f,%.3f,%.3f,%.3f) rs_fog=%d opt_fog=%d",
         start, end, density, mode, col[0], col[1], col[2], col[3], int(rs_fog), int(opt_fog));
}

// v24 diagnostic: `cam:` — the camera values behind the displaced dust.
// REA (analysis/v23-dust-displaced.md) proved two differences between the
// particle projection and the world projection: (1) the particle projection
// (sub_001CD874) reads the camera's projX/projY (+0x70/+0x74) and near/far
// (+0x80/+0x84) but NOT the view-window offset ox/oy (+0x78/+0x7c) that the
// world projection (sub_00128AB0) embeds (`fld [esi+0x78]; fmul
// [esi+0x70]`, stored to 0x492D24); (2) particles and world read TWO
// different camera globals — particles 0x4DF1A0, world 0x4DF160 (both
// absolute guest addresses holding a pointer to the camera struct). If ox/oy
// != 0 the whole particle layer translates against the world; if the two
// pointers diverge the particle layer uses a different view/projection. The
// particle draws themselves are invisible to every log (no texture < 128x72
// in any session), so this reads the camera values directly from guest
// memory once per second. Guards: a null pointer, an uncommitted page
// (mem::IsCommitted) or a non-finite float logs zeros, never a crash — the
// guest mapping is a 4 GB reservation with only committed pages readable.
// Nothing here changes rendering: logging only.
static void LogCameraDiag() {
    static std::chrono::steady_clock::time_point last{};
    auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(1)) return;
    last = now;
    const uint32_t world = mem::IsCommitted(0x4DF160) ? kernel::R32(0x4DF160) : 0;
    const uint32_t part = mem::IsCommitted(0x4DF1A0) ? kernel::R32(0x4DF1A0) : 0;
    auto field = [](uint32_t cam, uint32_t off) {
        if (!cam) return 0.0f;
        const uint32_t va = cam + off;
        if (!mem::IsCommitted(va)) return 0.0f;
        const float v = *static_cast<const float*>(kernel::HostPtr(va));
        return std::isfinite(v) ? v : 0.0f;
    };
    const float ox = field(part, 0x78), oy = field(part, 0x7c);
    const float projx = field(part, 0x70), projy = field(part, 0x74);
    const float nearp = field(part, 0x80), farp = field(part, 0x84);
    const float wox = field(world, 0x78), woy = field(world, 0x7c);
    LOGI("cam: world=%08X part=%08X ox=%.4g oy=%.4g projx=%.4g projy=%.4g near=%.4g far=%.4g wox=%.4g woy=%.4g",
         unsigned(world), unsigned(part), ox, oy, projx, projy, nearp, farp, wox, woy);
}

void FillSurfaceConstants(const State& s, GuestExtent size, DrawConstants& c) {
    c.surf[0] = float(size.w);
    c.surf[1] = float(size.h);
    c.surf[2] = 1.0f / s.zscale;
    Color(s.rs[kRsFogColor], c.fog_color);
    c.misc[0] = float(SimpleState(s, kMAlphaRef) & 0xFF);
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(CmpIndex(SimpleState(s, kMAlphaFunc))) : kAlphaTestAlways;
    c.misc[2] = float(CmpIndex(s.rs[kRsShadowFunc]));
    c.misc[3] = s.rs[kRsSpecularEnable] ? 1.0f : 0.0f;
}

void FillCombinerConstants(const State& s, DrawConstants& c) {
    for (int i = 0; i < 8; i++) {
        Color(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]);
        Color(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]);
    }
    Color(SimpleState(s, kMPsFinalConstant0), c.pc[16]);
    Color(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
    Color(s.rs[kRsTextureFactor], c.tfactor);
}

constexpr float kGlowBoxTexels = 3.0f;
constexpr float kBlurTapTexels = 7.0f / 6;

void FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c) {
    c.texsize[i][0] = float(d.width);
    c.texsize[i][1] = float(d.height);
    // the console samples pixels at integer positions, the host half a pixel on: targets are read half a texel back
    if (!stages.rt[i]) return;
    float k = stages.k[i];
    c.texsize[i][2] = -0.5f / (float(d.width) * k);
    c.texsize[i][3] = -0.5f / (float(d.height) * k);
    if (stages.wide[i] > 0) {
        bool blur = stages.blur[i];
        float fw = blur ? kBlurTapTexels : kGlowBoxTexels;
        float per_texel = blur ? 1.0f : 0.5f;
        float n = std::ceil(fw * stages.wide[i] * per_texel);
        c.spread[i][0] = fw / (n * float(d.width) * k);
        c.spread[i][1] = fw / (n * float(d.height) * k);
        c.spread[i][2] = n;
    }
}

void FillTextureConstants(const State& s, const DrawTextures& stages, DrawConstants& c) {
    for (int i = 0; i < 4; i++) {
        TextureDesc d;
        if (s.textures[size_t(i)] && Describe(s.textures[size_t(i)], d)) FillTexelConstants(i, d, stages, c);
        const auto& t = s.tss[size_t(i)];
        c.bump[i][0] = Bits(t[kTssBumpEnvMat00]);
        c.bump[i][1] = Bits(t[kTssBumpEnvMat01]);
        c.bump[i][2] = Bits(t[kTssBumpEnvMat10]);
        c.bump[i][3] = Bits(t[kTssBumpEnvMat11]);
        c.bumpl[i][0] = Bits(t[kTssBumpEnvLScale]);
        c.bumpl[i][1] = Bits(t[kTssBumpEnvLOffset]);
    }
}

void MatMul(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++)
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
}

void Transpose(const float* m, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
}

void InverseTranspose3x3(const float* wv, float* n) {
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++)
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (col + 1) % 3, c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
}

constexpr size_t kTsView = 2;
constexpr size_t kTsProjection = 3;
constexpr size_t kTsTexture0 = 16;
constexpr size_t kTsWorld = 256;

// v25 diagnostic: `emit:` — the emitter values behind the displaced dust.
// REA (analysis/v23-dust-displaced.md + the v25 probe) proved the billboard
// builder sub_001C6AEE reads the emitter's position array from
// [emitter+0x3CC] (float3 per particle) and an optional transform matrix
// (param_3; D3D row-major, translation at +0x30 — verified via
// sub_0010CD60, which transforms out = in.x*row0 + in.y*row1 + in.z*row2
// + row3). The v24 `cam:` log killed candidates 1-3 (the particle camera
// IS the world camera, ox/oy are 0); what is left is candidate 4 — the
// emitter position is computed from a stale vehicle matrix. The probe
// (DarkwatchParticleEmitProbe, called at the entry of sub_001C6AEE on the
// game thread) records the last emitter build; this logs it once per
// second next to the camera world position (from the view matrix in the
// render state: D3D row-major, camera pos = -(t . R^T)), so one line shows
// whether the emitter tracks the vehicle/player or lags it. Guards: the
// probe sanitizes non-finite floats to 0; a missing probe (no particle
// build yet) logs zeros. Nothing here changes rendering: logging only.
static void LogEmitterDiag(const State& s) {
    static std::chrono::steady_clock::time_point last{};
    auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(1)) return;
    last = now;
    EmitProbeSample sample{};
    DarkwatchParticleEmitSample(sample);
    const auto& v = s.transforms[kTsView];
    float cam[3] = {};
    cam[0] = -(v[12] * v[0] + v[13] * v[4] + v[14] * v[8]);
    cam[1] = -(v[12] * v[1] + v[13] * v[5] + v[14] * v[9]);
    cam[2] = -(v[12] * v[2] + v[13] * v[6] + v[14] * v[10]);
    for (float& c : cam) if (!std::isfinite(c)) c = 0.0f;
    float ep[3] = {sample.pos[0], sample.pos[1], sample.pos[2]};
    float mt[3] = {sample.mt[0], sample.mt[1], sample.mt[2]};
    for (float& c : ep) if (!std::isfinite(c)) c = 0.0f;
    for (float& c : mt) if (!std::isfinite(c)) c = 0.0f;
    LOGI("emit: em=%08X ep=(%.4g,%.4g,%.4g) mtx=%08X mt=(%.4g,%.4g,%.4g) cam=(%.4g,%.4g,%.4g) n=%u",
         unsigned(sample.emitter), ep[0], ep[1], ep[2],
         unsigned(sample.mtx), mt[0], mt[1], mt[2],
         cam[0], cam[1], cam[2], unsigned(sample.calls));
}

void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c) {
    float wv[16], wvp[16];
    MatMul(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
    MatMul(wv, s.transforms[kTsProjection].data(), wvp);
    const auto& v = s.viewport;
    float sx = float(v.w) / size.w, sy = float(v.h) / size.h;
    float ox = (2.0f * v.x + v.w) / size.w - 1, oy = 1 - (2.0f * v.y + v.h) / size.h;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul(wvp, vpm, full);
    Transpose(full, c.wvp);
    Transpose(wv, c.wv);
    float n[16] = {};
    InverseTranspose3x3(wv, n);
    Transpose(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose(s.transforms[kTsTexture0 + size_t(t)].data(), c.tm[t]);
}

void LightToView(const std::array<uint32_t, 26>& l, const float* vm, float (&o)[7][4]) {
    float f[26];
    std::memcpy(f, l.data(), sizeof(f));
    for (int j = 0; j < 4; j++) {
        o[0][j] = f[1 + j];
        o[1][j] = f[5 + j];
        o[2][j] = f[9 + j];
    }
    const float* pos = f + 13;
    const float* dir = f + 16;
    for (int j = 0; j < 3; j++) {
        o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
        o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
    }
    o[3][3] = f[19];
    o[4][3] = f[20];
    o[5][0] = f[21];
    o[5][1] = f[22];
    o[5][2] = f[23];
    o[6][0] = std::cos(f[24] * 0.5f);
    o[6][1] = std::cos(f[25] * 0.5f);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    const float* vm = s.transforms[kTsView].data();
    for (int i = 0; i < 8; i++)
        if ((fk.types >> (i * 2)) & 3) LightToView(s.lights[size_t(i)], vm, c.lt[i]);
}

struct GuestRect {
    int32_t left, top, right, bottom;
};
GuestRect ReadGuestRect(uint32_t rects, uint32_t i) {
    uint32_t r = rects + i * 16;
    return {int32_t(kernel::R32(r)), int32_t(kernel::R32(r + 4)), int32_t(kernel::R32(r + 8)),
            int32_t(kernel::R32(r + 12))};
}
void ReadGuestPoint(uint32_t points, uint32_t i, int32_t& x, int32_t& y) {
    x = int32_t(kernel::R32(points + i * 8));
    y = int32_t(kernel::R32(points + i * 8 + 4));
}
uint32_t ScaleUnsigned(int32_t v, float sc) { return uint32_t(uint32_t(v) * sc); }

uint64_t TargetMapKey(uint32_t data, bool depth) { return uint64_t(data) << 1 | (depth ? 1 : 0); }

// ---- layouts: the stages and accesses an image's layout stands for

void LayoutMasks(VkImageLayout l, VkPipelineStageFlags& st, VkAccessFlags& ac) {
    switch (l) {
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            st = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ac = VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            st = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ac = VK_ACCESS_TRANSFER_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            st = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
            ac = VK_ACCESS_SHADER_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            ac = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            st = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            ac = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            st = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
            ac = 0;
            break;
        default:
            st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            ac = 0;
            break;
    }
}

bool HasStencil(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT;
}

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override = default;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override { Submit(true, false); }
    void SetGamma(const uint8_t* ramp) override {
        std::memcpy(ramp_, ramp, sizeof(ramp_));
        ramp_dirty_ = true;
    }
    void WaitGpuFrame(uint64_t n);

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        Buffer upload;
        VkDeviceSize used = 0;
        uint64_t value = 0;  // the timeline's value once the GPU is past this frame
        std::vector<Image> images;
        std::vector<Buffer> buffers;
        std::vector<VkDescriptorPool> pools;
        size_t pool_at = 0;  // the descriptor pool sets come from
        std::unordered_map<uint64_t, VkDescriptorSet> sets;
        VkSemaphore acquire = VK_NULL_HANDLE;
    };
    struct Alloc {
        VkBuffer buf;
        VkDeviceSize off;
        uint8_t* cpu;
    };
    struct Late {
        Buffer rb[kFrames];
        Image down;
        uint64_t fence[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        uint32_t gw = 0, gh = 0, next = 0;
    };

    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    VkCommandBuffer Cb() { return CurrentFrame().cb; }

    // Init, in order
    bool CreateInstance();
    bool CreateSurface();
    bool PickDevice();
    bool CreateDevice();
    bool CreateSwapchain();
    void DestroySwapchain();
    bool CreateLayouts();
    bool CreateFrames();
    bool CreateFixedImages();
    bool InitUi();

    // memory and objects
    bool CreateImage(Image& im, VkFormat fmt, uint32_t w, uint32_t h, uint32_t d, uint32_t layers, uint32_t levels,
                     VkImageUsageFlags usage, VkImageViewType vt, bool cube = false);
    bool CreateBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage, bool host);
    void Destroy(Image& im);
    void Destroy(Buffer& b);
    void Retire(Image& im) {
        if (rend_color_ == &im || rend_depth_ == &im) EndRender();
        if (im) CurrentFrame().images.push_back(im);
        im = {};
    }
    void Retire(Buffer& b) {
        if (b.buf) CurrentFrame().buffers.push_back(b);
        b = {};
    }
    Alloc Upload(VkDeviceSize size, VkDeviceSize align = 16);
    Alloc Constants(const void* data, size_t bytes);

    // command recording
    void Begin();
    void Submit(bool wait, bool present);
    void WaitValue(uint64_t v);
    uint64_t Completed();
    VkFence SubmitFence(uint64_t value);
    void PollFences();
    void ResetFrame(Frame& f);
    void Transition(Image& im, VkImageLayout to);
    void BeginRender(Image* color, Image* depth);
    void EndRender();
    // without dynamic rendering: render passes that only load and store, and framebuffers per pair of views
    VkRenderPass Pass(VkFormat color, VkFormat depth, bool clear = false);
    VkFramebuffer Framebuffer(VkFormat color_fmt, VkFormat depth_fmt, VkImageView color, VkImageView depth,
                              uint32_t w, uint32_t h);
    void DropFramebuffers(VkImageView v);
    void SetViewport(float x, float y, float w, float h);
    void SetScissor(int32_t x0, int32_t y0, int32_t x1, int32_t y1);
    VkDescriptorSet Set(const VkImageView views[4], const VkSampler samplers[4]);
    void BindSet(VkDescriptorSet set, VkDeviceSize vc, VkDeviceSize dc);

    // shaders and pipelines
    VkShaderModule Module(const std::string& src, const char* entry, vkshader::Stage stage, uint64_t& hash);
    VkPipeline FullScreenPipeline(const char* hlsl, const char* ps_entry, VkFormat color, VkFormat depth, bool over);
    VkPipeline EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps);
    VkSampler Sampler(const VkSamplerCreateInfo& ci);
    VkSampler StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp);

    // targets
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    void UploadTarget(Target& t, const Surface& s);
    bool PixelImage(Image& im, const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    void Blit(Image& dst, const VkRect2D& to, Image& src, const float uvrect[4], const BlitOptions& o);
    Image* Feedback(Target& t);
    bool DepthCopy(const State& s);
    bool Shrink(Image& src, uint32_t w, uint32_t h, Image& down, uint32_t taps = 1);
    Image* CopySource(Target& t, Image& down);
    bool ReadBack(Image& im, uint32_t w, uint32_t h, std::vector<uint8_t>& out);

    // draws
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh);
    bool BindStageTextures(const State& s, DrawTextures& stages);
    VkImageView BindTexture(const State& s, int stage, DrawTextures& stages);
    bool GlowComposite(const State& s, const DrawTextures& stages) const;
    VkImageView BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                  DrawTextures& stages);
    VkImageView BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                 DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours);
    void BuildPipelineKey(const State& s, const Assembled& a, const DrawShaders& sh, PsoKey& k);
    void KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k);
    void ClearTarget(Target& t, const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                     float z, uint32_t stencil);

    // present
    bool AcquireImage(uint32_t& index);
    void DrawFrame(Target* t, uint32_t index);
    void RenderUi();
    void UploadGammaRamp();
    void UploadSkin();
    void ReleaseOldTextures();
    void ApplySettings();
    void SavePipelineCache();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    uint32_t surface_epoch_ = 0;
    VkPhysicalDevice pd_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    VkPhysicalDeviceFeatures feats_{};
    uint32_t api_ = VK_API_VERSION_1_1;
    uint32_t qfam_ = 0;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::vector<const char*> dev_exts_;
    bool bc_ = false;
    VkFormat depth_fmt_ = VK_FORMAT_D24_UNORM_S8_UINT;
    bool depth_linear_ = false;
    bool r32f_linear_ = false;
    Allocator alloc_;
    PFN_vkCmdBeginRenderingKHR begin_rendering_ = nullptr;
    PFN_vkCmdEndRenderingKHR end_rendering_ = nullptr;
    PFN_vkWaitSemaphoresKHR wait_semaphores_ = nullptr;
    PFN_vkGetSemaphoreCounterValueKHR counter_value_ = nullptr;
    bool dynamic_ = true;  // dynamic rendering; Vulkan 1.1 drivers (older Adrenos) only have render passes
    bool timeline_ok_ = true;  // without it a fence per submit stands in for the timeline's values
    struct Pending {
        uint64_t value;
        VkFence fence;
    };
    std::mutex fence_lock_;  // the game thread waits on frames too
    std::vector<Pending> pending_;
    std::vector<VkFence> spare_fences_;
    uint64_t fenced_ = 0;  // the highest value whose fence signalled
    std::unordered_map<uint64_t, VkRenderPass> passes_;
    struct Fb {
        VkImageView color, depth;
        VkFramebuffer fb;
    };
    std::unordered_map<uint64_t, Fb> framebuffers_;

    VkSwapchainKHR swap_ = VK_NULL_HANDLE;
    VkFormat swap_fmt_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swap_extent_{};
    std::vector<VkImage> swap_images_;
    std::vector<VkImageView> swap_views_;
    std::vector<VkSemaphore> swap_done_;
    bool vsync_ = true;
    bool swap_stale_ = false;
    bool surface_lost_ = false;  // the driver said the window is gone: the surface is made again too
    uint32_t surface_failures_ = 0;  // presents in a row without a surface, for the log
    uint32_t present_index_ = 0;  // the image the frame's submit signals the present of

    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    size_t cache_saved_ = 0;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    std::atomic<uint64_t> value_{0};
    Frame frames_[kFrames];
    uint64_t frame_ = 0;

    // the rendering under way: its attachments
    bool rendering_ = false;
    Image* rend_color_ = nullptr;
    Image* rend_depth_ = nullptr;

    std::unordered_map<uint64_t, VkShaderModule> modules_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;
    std::unordered_map<uint64_t, VkPipeline> pipelines_;
    std::unordered_map<uint64_t, VkSampler> samplers_;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint64_t, Tex> textures_;
    Image lut_;
    Image dummy_[3];  // 2D, 3D, cube
    VkSampler linear_ = VK_NULL_HANDLE, point_ = VK_NULL_HANDLE;
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool ui_ = false;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    Image skin_;  // the touch controls' button skins (touch.cpp), made once
    bool skin_tried_ = false;
    bool gamma_ = false;
    Target* draw_rt_ = nullptr;
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640, guest_h_ = 480;
    float scale_ = 1.0f;
    Assembled asm_;
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;
    std::atomic<uint64_t> presents_seen_{0};
    std::atomic<uint64_t> present_value_[kFrames + 1] = {};
    uint64_t presents_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

#define VK_CHECK(x)                                                    \
    do {                                                               \
        VkResult _r = (x);                                             \
        if (_r != VK_SUCCESS) {                                        \
            LOGE("vulkan: %s failed (%d)", #x, int(_r));               \
            return false;                                              \
        }                                                              \
    } while (0)

// ---- Init

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    vkshader::Init(app::ExeDir() / "shadercache");
    if (!CreateInstance() || !CreateSurface() || !PickDevice() || !CreateDevice()) return false;
    alloc_.Init(pd_, dev_);
    if (!CreateLayouts() || !CreateFrames() || !CreateSwapchain() || !CreateFixedImages()) return false;
    Begin();
    ui_ = InitUi();
    scale_ = app::RenderScale(guest_h_);
    LOGI("vulkan: %ux%u guest, %ux%u screen, render scale %.3f", width, height, swap_extent_.width,
         swap_extent_.height, scale_);
    return true;
}

bool VulkanBackend::CreateInstance() {
    // This Android host creates its surface with vkCreateAndroidSurfaceKHR directly.
    // Keeping the extension list here avoids SDL loading a second Vulkan loader.
    std::vector<const char*> exts{
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
    };
    uint32_t loader = VK_API_VERSION_1_1;
    vkEnumerateInstanceVersion(&loader);
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = app::kGame.log;
    ai.pEngineName = "XboxXBE-Recomp";
    ai.apiVersion = std::min<uint32_t>(loader, VK_API_VERSION_1_3);
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    ci.enabledExtensionCount = uint32_t(exts.size());
    ci.ppEnabledExtensionNames = exts.data();
    VK_CHECK(vkCreateInstance(&ci, nullptr, &instance_));
    volkLoadInstance(instance_);
    return true;
}

// the epoch is taken only once the surface is made: until then each present tries again
bool VulkanBackend::CreateSurface() {
    uint32_t epoch = host::SurfaceEpoch();
    // Android has not handed the window back yet (resuming, or a surface change): wait for it without asking SDL,
    // which only fails, and log the outage once, not every present
    SDL_PropertiesID props = SDL_GetWindowProperties(host::Window());
    void* native_window_ptr = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr);
    if (!native_window_ptr) {
        if (surface_failures_++ == 0) LOGI("vulkan: waiting for Android's window");
        return false;
    }
    auto* native_window = static_cast<ANativeWindow*>(native_window_ptr);
    if (!native_window) {
        if (surface_failures_++ == 0) LOGE("vulkan: Android native window is unavailable");
        return false;
    }
    if (!vkCreateAndroidSurfaceKHR) {
        if (surface_failures_++ == 0) LOGE("vulkan: VK_KHR_android_surface entry point is unavailable");
        return false;
    }
    VkAndroidSurfaceCreateInfoKHR surface_info{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    surface_info.window = native_window;
    VkResult surface_result = vkCreateAndroidSurfaceKHR(instance_, &surface_info, nullptr, &surface_);
    if (surface_result != VK_SUCCESS) {
        surface_ = VK_NULL_HANDLE;
        if (surface_failures_++ == 0) LOGE("vulkan: vkCreateAndroidSurfaceKHR failed (%d)", int(surface_result));
        return false;
    }
    if (surface_failures_) LOGI("vulkan: surface made after %u tries", surface_failures_ + 1);
    surface_failures_ = 0;
    surface_epoch_ = epoch;
    surface_lost_ = false;
    return true;
}

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    return std::any_of(list.begin(), list.end(), [&](const VkExtensionProperties& e) { return !std::strcmp(e.extensionName, name); });
}

bool VulkanBackend::PickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(instance_, &n, pds.data());
    // rejections are reported, not warned: release logs drop warnings and these are what a bug report needs
    if (pds.empty()) LOGE("vulkan: the driver lists no GPU");
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        LOGR("GPU: %s, Vulkan %u.%u.%u, driver %08X", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
             VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion), p.driverVersion);
        if (p.apiVersion < VK_API_VERSION_1_1) {
            LOGE("vulkan: %s is below Vulkan 1.1", p.deviceName);
            continue;
        }
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> ext(en);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, ext.data());
        uint32_t api = std::min<uint32_t>(p.apiVersion, VK_API_VERSION_1_3);
        bool swapchain = HasExtension(ext, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        bool dynamic = api >= VK_API_VERSION_1_3 || HasExtension(ext, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        if (!swapchain) {
            LOGE("vulkan: %s lacks swapchain", p.deviceName);
            continue;
        }
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
        for (uint32_t q = 0; q < qn; q++) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(pd, q, surface_, &present);
            if (!(qs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) || !present) continue;
            pd_ = pd;
            props_ = p;
            api_ = api;
            qfam_ = q;
            dev_exts_ = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
            auto want = [&](const char* name) {
                if (HasExtension(ext, name)) dev_exts_.push_back(name);
            };
            if (api < VK_API_VERSION_1_3) {
                want(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
                want(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
                want(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
            }
            dynamic_ = dynamic;
            // Darkwatch quirk (PES5-Android, vulkan.cpp:1567-1570): Mali-G57 draws dynamic
            // topology/strides wrong, so PES5 disables dynamic state on ARM. This host has no
            // extended dynamic state; the analogue is forcing render passes on Mali. Off by
            // default (kDwMaliForceRenderPasses); when on, the log names the GPU.
            if (kDwMaliForceRenderPasses && p.vendorID == kDwVendorArm) {
                dynamic_ = false;
                LOGR("vulkan: %s is Mali, forcing render passes (Darkwatch Mali quirk)", p.deviceName);
            }
            // the 1.1 drivers' timeline extension lost the device on the first submit (Mali-G76): fences there
            timeline_ok_ = api >= VK_API_VERSION_1_2;
            if (!dynamic_) LOGR("vulkan: no dynamic rendering, using render passes");
            if (!timeline_ok_) LOGR("vulkan: Vulkan 1.1, using fences for timeline semaphores");
            return true;
        }
        LOGE("vulkan: %s has no graphics queue that can present", p.deviceName);
    }
    LOGE("vulkan: no GPU with Vulkan 1.1 that can present");
    return false;
}

bool VulkanBackend::CreateDevice() {
    VkPhysicalDeviceTimelineSemaphoreFeaturesKHR ts{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR};
    VkPhysicalDeviceDynamicRenderingFeaturesKHR dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR};
    // the chain holds only what is used: a 1.1 driver may not know the rest
    auto chain = [&]() -> void* {
        ts.pNext = nullptr;
        dr.pNext = timeline_ok_ ? &ts : nullptr;
        return dynamic_ ? (void*)&dr : timeline_ok_ ? (void*)&ts : nullptr;
    };
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, chain()};
    vkGetPhysicalDeviceFeatures2(pd_, &f2);
    if (timeline_ok_ && !ts.timelineSemaphore) {
        LOGR("vulkan: timeline semaphores not supported, using fences");
        timeline_ok_ = false;
    }
    if (dynamic_ && !dr.dynamicRendering) {
        LOGR("vulkan: dynamic rendering listed but not supported, using render passes");
        dynamic_ = false;
    }
    feats_ = {};
    feats_.samplerAnisotropy = f2.features.samplerAnisotropy;
    feats_.fillModeNonSolid = f2.features.fillModeNonSolid;
    feats_.textureCompressionBC = f2.features.textureCompressionBC;
    bc_ = feats_.textureCompressionBC;
    VkPhysicalDeviceFeatures2 on{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, chain()};
    on.features = feats_;
    dr.dynamicRendering = VK_TRUE;
    ts.timelineSemaphore = VK_TRUE;
    float prio = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = qfam_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &on};
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &qi;
    ci.enabledExtensionCount = uint32_t(dev_exts_.size());
    ci.ppEnabledExtensionNames = dev_exts_.data();
    VK_CHECK(vkCreateDevice(pd_, &ci, nullptr, &dev_));
    volkLoadDevice(dev_);
    vkGetDeviceQueue(dev_, qfam_, 0, &queue_);
    bool core13 = api_ >= VK_API_VERSION_1_3, core12 = api_ >= VK_API_VERSION_1_2;
    begin_rendering_ = reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(
        vkGetDeviceProcAddr(dev_, core13 ? "vkCmdBeginRendering" : "vkCmdBeginRenderingKHR"));
    end_rendering_ = reinterpret_cast<PFN_vkCmdEndRenderingKHR>(
        vkGetDeviceProcAddr(dev_, core13 ? "vkCmdEndRendering" : "vkCmdEndRenderingKHR"));
    wait_semaphores_ = reinterpret_cast<PFN_vkWaitSemaphoresKHR>(
        vkGetDeviceProcAddr(dev_, core12 ? "vkWaitSemaphores" : "vkWaitSemaphoresKHR"));
    counter_value_ = reinterpret_cast<PFN_vkGetSemaphoreCounterValueKHR>(
        vkGetDeviceProcAddr(dev_, core12 ? "vkGetSemaphoreCounterValue" : "vkGetSemaphoreCounterValueKHR"));
    if ((dynamic_ && (!begin_rendering_ || !end_rendering_)) || (timeline_ok_ && (!wait_semaphores_ || !counter_value_))) {
        LOGE("vulkan: device functions missing");
        return false;
    }
    // the depth buffer: 24 bit with stencil as on the console where the GPU has it
    auto usable = [&](VkFormat f) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(pd_, f, &fp);
        VkFormatFeatureFlags need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        return (fp.optimalTilingFeatures & need) == need;
    };
    depth_fmt_ = usable(VK_FORMAT_D24_UNORM_S8_UINT) ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(pd_, depth_fmt_, &fp);
    depth_linear_ = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    vkGetPhysicalDeviceFormatProperties(pd_, VK_FORMAT_R32_SFLOAT, &fp);
    r32f_linear_ = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    LOGI("vulkan: depth %s, BC textures %s", depth_fmt_ == VK_FORMAT_D24_UNORM_S8_UINT ? "D24S8" : "D32S8",
         bc_ ? "on the GPU" : "decoded on the CPU");
    return true;
}

bool VulkanBackend::CreateSwapchain() {
    if (!surface_) return false;
    VkSurfaceCapabilitiesKHR caps;
    VkResult cr = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd_, surface_, &caps);
    if (cr != VK_SUCCESS) {
        if (cr == VK_ERROR_SURFACE_LOST_KHR) surface_lost_ = true;
        LOGE("vulkan: surface capabilities failed (%d)", int(cr));
        return false;
    }
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd_, surface_, &n, formats.data());
    if (formats.empty()) return false;
    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    // the window's own size, landscape; Android's compositor turns the picture with the screen
    int w, h;
    host::WindowPixels(w, h);
    if (w <= 0 || h <= 0) {
        w = int(caps.currentExtent.width);
        h = int(caps.currentExtent.height);
    }
    if (w <= 0 || h <= 0) return false;
    vsync_ = app::Get().vsync;
    uint32_t pn = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd_, surface_, &pn, nullptr);
    std::vector<VkPresentModeKHR> modes(pn);
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd_, surface_, &pn, modes.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync_) {
        for (VkPresentModeKHR m : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR})
            if (std::find(modes.begin(), modes.end(), m) != modes.end()) {
                mode = m;
                break;
            }
    }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = std::max(caps.minImageCount, 3u);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = chosen.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = {uint32_t(w), uint32_t(h)};
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                          ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                          : caps.currentTransform;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                            ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                            : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = swap_;
    // retiring the old chain gives its images back to the window: the GPU must be done drawing them
    if (swap_) vkQueueWaitIdle(queue_);
    VkSwapchainKHR fresh = VK_NULL_HANDLE;
    VkResult sr = vkCreateSwapchainKHR(dev_, &ci, nullptr, &fresh);
    if (sr != VK_SUCCESS) {
        if (sr == VK_ERROR_SURFACE_LOST_KHR || sr == VK_ERROR_NATIVE_WINDOW_IN_USE_KHR) surface_lost_ = true;
        LOGE("vulkan: swap chain %dx%d failed (%d)", w, h, int(sr));
        return false;
    }
    DestroySwapchain();
    swap_ = fresh;
    swap_fmt_ = chosen.format;
    swap_extent_ = ci.imageExtent;
    uint32_t count = 0;
    vkGetSwapchainImagesKHR(dev_, swap_, &count, nullptr);
    swap_images_.resize(count);
    vkGetSwapchainImagesKHR(dev_, swap_, &count, swap_images_.data());
    for (VkImage im : swap_images_) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = swap_fmt_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView v = VK_NULL_HANDLE;
        vkCreateImageView(dev_, &vi, nullptr, &v);
        swap_views_.push_back(v);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        vkCreateSemaphore(dev_, &si, nullptr, &s);
        swap_done_.push_back(s);
    }
    swap_stale_ = false;
    LOGI("vulkan: swap chain %ux%u, %u images, %s", w, h, count, vsync_ ? "vsync" : "no vsync");
    return true;
}

// the old chain's views and semaphores; the chain itself when it is not being replaced
void VulkanBackend::DestroySwapchain() {
    if (!swap_) return;
    vkQueueWaitIdle(queue_);
    for (VkImageView v : swap_views_) {
        DropFramebuffers(v);
        vkDestroyImageView(dev_, v, nullptr);
    }
    for (VkSemaphore s : swap_done_) vkDestroySemaphore(dev_, s, nullptr);
    swap_views_.clear();
    swap_done_.clear();
    swap_images_.clear();
    vkDestroySwapchainKHR(dev_, swap_, nullptr);
    swap_ = VK_NULL_HANDLE;
}

bool VulkanBackend::CreateLayouts() {
    VkDescriptorSetLayoutBinding b[vkshader::kBindings] = {};
    for (uint32_t i = 0; i < vkshader::kBindings; i++) {
        b[i].binding = i;
        b[i].descriptorCount = 1;
        b[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                              : i < vkshader::kBindingSamplers ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                                               : VK_DESCRIPTOR_TYPE_SAMPLER;
        b[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = vkshader::kBindings;
    li.pBindings = b;
    VK_CHECK(vkCreateDescriptorSetLayout(dev_, &li, nullptr, &set_layout_));
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &set_layout_;
    VK_CHECK(vkCreatePipelineLayout(dev_, &pi, nullptr, &layout_));
    // pipelines from earlier runs: building them is what stutters on a phone
    std::vector<char> blob;
    std::ifstream f(app::ExeDir() / "shadercache" / "pipelines.bin", std::ios::binary);
    if (f) blob.assign(std::istreambuf_iterator<char>(f), {});
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = blob.size();
    ci.pInitialData = blob.data();
    if (vkCreatePipelineCache(dev_, &ci, nullptr, &cache_) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        VK_CHECK(vkCreatePipelineCache(dev_, &ci, nullptr, &cache_));
    }
    cache_saved_ = blob.size();
    return true;
}

bool VulkanBackend::CreateFrames() {
    VkSemaphoreTypeCreateInfoKHR ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    if (timeline_ok_) VK_CHECK(vkCreateSemaphore(dev_, &si, nullptr, &timeline_));
    for (Frame& f : frames_) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = qfam_;
        VK_CHECK(vkCreateCommandPool(dev_, &pi, nullptr, &f.pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev_, &ai, &f.cb));
        if (!CreateBuffer(f.upload, kUploadSize,
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          true))
            return false;
        VkSemaphoreCreateInfo bi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(dev_, &bi, nullptr, &f.acquire));
    }
    return true;
}

bool VulkanBackend::CreateFixedImages() {
    constexpr VkImageUsageFlags kSampled = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!CreateImage(lut_, kBgra, 256, 1, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_2D) ||
        !CreateImage(dummy_[0], kBgra, 1, 1, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_2D) ||
        !CreateImage(dummy_[1], kBgra, 1, 1, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_3D) ||
        !CreateImage(dummy_[2], kBgra, 1, 1, 1, 6, 1, kSampled, VK_IMAGE_VIEW_TYPE_CUBE, true))
        return false;
    VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
    sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sc.maxLod = VK_LOD_CLAMP_NONE;
    linear_ = Sampler(sc);
    sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
    sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    point_ = Sampler(sc);
    // the first frame's commands: the fixed images cleared to black, the ramp the identity
    Begin();
    VkClearColorValue black{};
    for (Image* im : {&lut_, &dummy_[0], &dummy_[1], &dummy_[2]}) {
        Transition(*im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, im->layers};
        vkCmdClearColorImage(Cb(), im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &r);
        Transition(*im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    for (int i = 0; i < 768; i++) ramp_[i] = uint8_t(i & 255);
    UploadGammaRamp();
    Submit(true, false);
    // Submit(true) began the next recording; Init begins once more
    vkEndCommandBuffer(Cb());
    vkResetCommandPool(dev_, CurrentFrame().pool, 0);
    return true;
}

bool VulkanBackend::InitUi() {
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = 16;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(dev_, &pi, nullptr, &ui_pool_) != VK_SUCCESS) return false;
    std::lock_guard lock(app::UiLock());
    if (!ImGui::GetCurrentContext()) return false;
    ImGui_ImplVulkan_InitInfo ii{};
    ii.Instance = instance_;
    ii.PhysicalDevice = pd_;
    ii.Device = dev_;
    ii.QueueFamily = qfam_;
    ii.Queue = queue_;
    ii.DescriptorPool = ui_pool_;
    ii.MinImageCount = 2;
    ii.ImageCount = uint32_t(std::max<size_t>(swap_images_.size(), 2));
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = dynamic_;
    ii.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swap_fmt_;
    if (!dynamic_) ii.RenderPass = Pass(swap_fmt_, VK_FORMAT_UNDEFINED);
    ImGui::GetIO().BackendRendererName = "vulkan";
    return ImGui_ImplVulkan_Init(&ii);
}

// ---- memory and objects

bool VulkanBackend::CreateImage(Image& im, VkFormat fmt, uint32_t w, uint32_t h, uint32_t d, uint32_t layers,
                                uint32_t levels, VkImageUsageFlags usage, VkImageViewType vt, bool cube) {
    im = {};
    im.fmt = fmt;
    im.w = w;
    im.h = h;
    im.d = d;
    im.layers = layers;
    im.levels = levels;
    im.depth = fmt == depth_fmt_;
    im.stencil = im.depth && HasStencil(fmt);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    ci.imageType = d > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, d};
    ci.mipLevels = levels;
    ci.arrayLayers = layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(dev_, &ci, nullptr, &im.image) != VK_SUCCESS) return false;
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(dev_, im.image, &r);
    if (!alloc_.Get(r, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, im.mem) ||
        vkBindImageMemory(dev_, im.image, im.mem.mem, im.mem.off) != VK_SUCCESS) {
        Destroy(im);
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.image;
    vi.viewType = vt;
    vi.format = fmt;
    vi.subresourceRange = {VkImageAspectFlags(im.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0,
                           levels, 0, layers};
    if (usage & VK_IMAGE_USAGE_SAMPLED_BIT) vkCreateImageView(dev_, &vi, nullptr, &im.view);
    if (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = {VkImageAspectFlags(im.depth ? VK_IMAGE_ASPECT_DEPTH_BIT | (im.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
                                                           : VK_IMAGE_ASPECT_COLOR_BIT),
                               0, 1, 0, 1};
        vkCreateImageView(dev_, &vi, nullptr, &im.attach);
    }
    return true;
}

bool VulkanBackend::CreateBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
    b = {};
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage;
    if (vkCreateBuffer(dev_, &ci, nullptr, &b.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(dev_, b.buf, &r);
    VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags nice = host && (usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
    if (!alloc_.Get(r, want, nice, true, b.mem) || vkBindBufferMemory(dev_, b.buf, b.mem.mem, b.mem.off) != VK_SUCCESS) {
        Destroy(b);
        return false;
    }
    return true;
}

void VulkanBackend::Destroy(Image& im) {
    if (im.view) vkDestroyImageView(dev_, im.view, nullptr);
    DropFramebuffers(im.attach);
    if (im.attach) vkDestroyImageView(dev_, im.attach, nullptr);
    if (im.image) vkDestroyImage(dev_, im.image, nullptr);
    alloc_.Free(im.mem);
    im = {};
}

void VulkanBackend::Destroy(Buffer& b) {
    if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
    alloc_.Free(b.mem);
    b = {};
}

// bytes in this frame's ring; a big upload gets a buffer of its own, released with the frame. A full ring flushes:
// callers upload before they begin rendering and bind
VulkanBackend::Alloc VulkanBackend::Upload(VkDeviceSize size, VkDeviceSize align) {
    if (size > kUploadSize / 4) {
        Buffer b;
        if (!CreateBuffer(b, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          true))
            return {VK_NULL_HANDLE, 0, nullptr};
        Alloc a{b.buf, 0, b.mem.map};
        CurrentFrame().buffers.push_back(b);
        return a;
    }
    Frame* f = &CurrentFrame();
    VkDeviceSize o = (f->used + align - 1) / align * align;
    if (o + size > kUploadSize) {
        Submit(true, false);
        f = &CurrentFrame();
        o = 0;
    }
    f->used = o + size;
    return {f->upload.buf, o, f->upload.mem.map + o};
}

VulkanBackend::Alloc VulkanBackend::Constants(const void* data, size_t bytes) {
    Alloc a = Upload(kUboRange, kUboAlign);
    std::memcpy(a.cpu, data, std::min<size_t>(bytes, kUboRange));
    return a;
}

// ---- command recording

void VulkanBackend::Begin() {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(Cb(), &bi);
    rendering_ = false;
    rend_color_ = rend_depth_ = nullptr;
}

uint64_t VulkanBackend::Completed() {
    if (!timeline_ok_) {
        std::lock_guard lock(fence_lock_);
        PollFences();
        return fenced_;
    }
    uint64_t v = 0;
    counter_value_(dev_, timeline_, &v);
    return v;
}

// the signalled fences, oldest first, back to the spares; called with fence_lock_ held
void VulkanBackend::PollFences() {
    size_t done = 0;
    while (done < pending_.size() && vkGetFenceStatus(dev_, pending_[done].fence) == VK_SUCCESS) {
        fenced_ = pending_[done].value;
        vkResetFences(dev_, 1, &pending_[done].fence);
        spare_fences_.push_back(pending_[done].fence);
        done++;
    }
    pending_.erase(pending_.begin(), pending_.begin() + done);
}

// the fence the submit of this value signals; called with fence_lock_ held
VkFence VulkanBackend::SubmitFence(uint64_t value) {
    VkFence f = VK_NULL_HANDLE;
    if (!spare_fences_.empty()) {
        f = spare_fences_.back();
        spare_fences_.pop_back();
    } else {
        VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(dev_, &ci, nullptr, &f) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    pending_.push_back({value, f});
    return f;
}

void VulkanBackend::WaitValue(uint64_t v) {
    if (!v || Completed() >= v) return;
    if (!timeline_ok_) {
        // the lock is held through the wait so no fence is reset under it; the GPU needs no thread to get there
        std::lock_guard lock(fence_lock_);
        for (const Pending& p : pending_)
            if (p.value >= v) {
                vkWaitForFences(dev_, 1, &p.fence, VK_TRUE, UINT64_MAX);
                break;
            }
        PollFences();
        return;
    }
    VkSemaphoreWaitInfoKHR wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &v;
    wait_semaphores_(dev_, &wi, UINT64_MAX);
}

// the frame's garbage freed and its pools reset, once the GPU is past it
void VulkanBackend::ResetFrame(Frame& f) {
    WaitValue(f.value);
    for (Image& im : f.images) Destroy(im);
    for (Buffer& b : f.buffers) Destroy(b);
    f.images.clear();
    f.buffers.clear();
    for (VkDescriptorPool p : f.pools) vkResetDescriptorPool(dev_, p, 0);
    f.pool_at = 0;
    f.sets.clear();
    f.used = 0;
}

// present: the frame's last commands, waiting on the acquired image and signalling its present semaphore
void VulkanBackend::Submit(bool wait, bool present) {
    EndRender();
    Frame& f = CurrentFrame();
    vkEndCommandBuffer(f.cb);
    uint64_t signal = ++value_;
    // without the timeline only the present semaphore is signalled, and a fence tells when the GPU is past
    VkSemaphore signals[2] = {timeline_, VK_NULL_HANDLE};
    uint64_t values[2] = {signal, 0};
    uint32_t first = timeline_ok_ ? 0 : 1;
    VkTimelineSemaphoreSubmitInfoKHR ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR};
    ti.signalSemaphoreValueCount = present ? 2 : 1;
    ti.pSignalSemaphoreValues = values;
    uint64_t wait_value = 0;
    ti.waitSemaphoreValueCount = present ? 1 : 0;
    ti.pWaitSemaphoreValues = &wait_value;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, timeline_ok_ ? &ti : nullptr};
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (present) {
        signals[1] = swap_done_[present_index_];
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &f.acquire;
        si.pWaitDstStageMask = &stage;
    }
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.cb;
    si.signalSemaphoreCount = (present ? 2 : 1) - first;
    si.pSignalSemaphores = signals + first;
    VkResult r;
    if (timeline_ok_) {
        r = vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE);
    } else {
        std::lock_guard lock(fence_lock_);
        r = vkQueueSubmit(queue_, 1, &si, SubmitFence(signal));
    }
    if (r != VK_SUCCESS)
        LOGE("vulkan: submit %llu%s failed (%d)", (unsigned long long)signal, present ? " (present)" : "", int(r));
    f.value = signal;
    if (wait) {
        ResetFrame(f);
        vkResetCommandPool(dev_, f.pool, 0);
        Begin();
    }
}

void VulkanBackend::Transition(Image& im, VkImageLayout to) {
    if (im.layout == to) return;
    EndRender();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    VkPipelineStageFlags src, dst;
    LayoutMasks(im.layout, src, b.srcAccessMask);
    LayoutMasks(to, dst, b.dstAccessMask);
    if (im.layout == VK_IMAGE_LAYOUT_UNDEFINED) src = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    b.oldLayout = im.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image;
    VkImageAspectFlags aspect = im.depth ? VK_IMAGE_ASPECT_DEPTH_BIT | (im.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
                                         : VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange = {aspect, 0, im.levels, 0, im.layers};
    vkCmdPipelineBarrier(Cb(), src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
    im.layout = to;
}

// a rendering over the whole of the attachments, which keep what they hold; the one under way carries on when it
// has the same ones
void VulkanBackend::BeginRender(Image* color, Image* depth) {
    if (rendering_ && color == rend_color_ && depth == rend_depth_) return;
    EndRender();
    if (color) Transition(*color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (depth) Transition(*depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    // the renderings before wrote the same attachments: their writes come first
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkPipelineStageFlags st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    vkCmdPipelineBarrier(Cb(), st, st, 0, 1, &mb, 0, nullptr, 0, nullptr);
    rendering_ = true;
    rend_color_ = color;
    rend_depth_ = depth;
    if (!dynamic_) {
        Image* any = color ? color : depth;
        VkFormat cf = color ? color->fmt : VK_FORMAT_UNDEFINED, df = depth ? depth->fmt : VK_FORMAT_UNDEFINED;
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = Pass(cf, df);
        bi.framebuffer = Framebuffer(cf, df, color ? color->attach : VK_NULL_HANDLE, depth ? depth->attach : VK_NULL_HANDLE,
                                     any->w, any->h);
        bi.renderArea = {{0, 0}, {any->w, any->h}};
        vkCmdBeginRenderPass(Cb(), &bi, VK_SUBPASS_CONTENTS_INLINE);
        return;
    }
    VkRenderingAttachmentInfoKHR ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingAttachmentInfoKHR da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingInfoKHR ri{VK_STRUCTURE_TYPE_RENDERING_INFO_KHR};
    Image* any = color ? color : depth;
    ri.renderArea = {{0, 0}, {any->w, any->h}};
    ri.layerCount = 1;
    if (color) {
        ca.imageView = color->attach;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
    }
    if (depth) {
        da.imageView = depth->attach;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.pDepthAttachment = &da;
        if (depth->stencil) ri.pStencilAttachment = &da;
    }
    begin_rendering_(Cb(), &ri);
}

void VulkanBackend::EndRender() {
    if (!rendering_) return;
    if (dynamic_)
        end_rendering_(Cb());
    else
        vkCmdEndRenderPass(Cb());
    rendering_ = false;
    rend_color_ = rend_depth_ = nullptr;
}

// the layouts stay the attachment ones throughout, as with dynamic rendering: barriers outside do the transitions.
// pipelines only need a compatible pass, which load ops are not part of
VkRenderPass VulkanBackend::Pass(VkFormat color, VkFormat depth, bool clear) {
    const uint64_t k[3] = {uint64_t(color), uint64_t(depth), uint64_t(clear)};
    uint64_t key = Hash(k, sizeof(k));
    if (auto it = passes_.find(key); it != passes_.end()) return it->second;
    VkAttachmentDescription at[2] = {};
    VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dr{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    uint32_t n = 0;
    if (color != VK_FORMAT_UNDEFINED) {
        at[n] = {0, color, VK_SAMPLE_COUNT_1_BIT, clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                 VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        cr.attachment = n++;
        sp.colorAttachmentCount = 1;
        sp.pColorAttachments = &cr;
    }
    if (depth != VK_FORMAT_UNDEFINED) {
        at[n] = {0, depth, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        dr.attachment = n++;
        sp.pDepthStencilAttachment = &dr;
    }
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = n;
    ci.pAttachments = at;
    ci.subpassCount = 1;
    ci.pSubpasses = &sp;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(dev_, &ci, nullptr, &rp) != VK_SUCCESS) LOGE("vulkan: render pass failed");
    passes_[key] = rp;
    return rp;
}

VkFramebuffer VulkanBackend::Framebuffer(VkFormat color_fmt, VkFormat depth_fmt, VkImageView color, VkImageView depth,
                                         uint32_t w, uint32_t h) {
    const uint64_t k[4] = {uint64_t(color), uint64_t(depth), w, h};
    uint64_t key = Hash(k, sizeof(k));
    if (auto it = framebuffers_.find(key); it != framebuffers_.end()) return it->second.fb;
    VkImageView views[2];
    uint32_t n = 0;
    if (color) views[n++] = color;
    if (depth) views[n++] = depth;
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    ci.renderPass = Pass(color_fmt, depth_fmt);
    ci.attachmentCount = n;
    ci.pAttachments = views;
    ci.width = w;
    ci.height = h;
    ci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(dev_, &ci, nullptr, &fb) != VK_SUCCESS) LOGE("vulkan: framebuffer %ux%u failed", w, h);
    framebuffers_[key] = {color, depth, fb};
    return fb;
}

// a view's framebuffers go with it, once the GPU is past them
void VulkanBackend::DropFramebuffers(VkImageView v) {
    if (!v || framebuffers_.empty()) return;
    for (auto it = framebuffers_.begin(); it != framebuffers_.end();) {
        if (it->second.color == v || it->second.depth == v) {
            vkDestroyFramebuffer(dev_, it->second.fb, nullptr);
            it = framebuffers_.erase(it);
        } else {
            ++it;
        }
    }
}

// in the D3D convention, y down from the top: a negative height turns Vulkan's clip space the same way up
void VulkanBackend::SetViewport(float x, float y, float w, float h) {
    VkViewport vp{x, y + h, w, -h, 0, 1};
    vkCmdSetViewport(Cb(), 0, 1, &vp);
}

void VulkanBackend::SetScissor(int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    VkRect2D r{{std::max(x0, 0), std::max(y0, 0)}, {uint32_t(std::max(x1 - std::max(x0, 0), 0)), uint32_t(std::max(y1 - std::max(y0, 0), 0))}};
    vkCmdSetScissor(Cb(), 0, 1, &r);
}

// the draw's descriptor set: the ring at b0 and b1 (offsets bound with it), the views and samplers; one per
// combination a frame
VkDescriptorSet VulkanBackend::Set(const VkImageView views[4], const VkSampler samplers[4]) {
    Frame& f = CurrentFrame();
    uint64_t key = Hash(views, sizeof(VkImageView) * 4, Hash(samplers, sizeof(VkSampler) * 4));
    if (auto it = f.sets.find(key); it != f.sets.end()) return it->second;
    VkDescriptorSet set = VK_NULL_HANDLE;
    for (;;) {
        if (f.pool_at == f.pools.size()) {
            VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kSetsPerPool * 2},
                                             {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSetsPerPool * 4},
                                             {VK_DESCRIPTOR_TYPE_SAMPLER, kSetsPerPool * 4}};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets = kSetsPerPool;
            pi.poolSizeCount = 3;
            pi.pPoolSizes = sizes;
            VkDescriptorPool p = VK_NULL_HANDLE;
            if (vkCreateDescriptorPool(dev_, &pi, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
            f.pools.push_back(p);
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = f.pools[f.pool_at];
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout_;
        if (vkAllocateDescriptorSets(dev_, &ai, &set) == VK_SUCCESS) break;
        f.pool_at++;
    }
    VkDescriptorBufferInfo bi{f.upload.buf, 0, kUboRange};
    VkDescriptorImageInfo ii[4], si[4];
    VkWriteDescriptorSet w[vkshader::kBindings];
    for (uint32_t i = 0; i < vkshader::kBindings; i++) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        if (i < 2) {
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            w[i].pBufferInfo = &bi;
        } else if (i < vkshader::kBindingSamplers) {
            uint32_t s = i - vkshader::kBindingTextures;
            ii[s] = {VK_NULL_HANDLE, views[s] ? views[s] : dummy_[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            w[i].pImageInfo = &ii[s];
        } else {
            uint32_t s = i - vkshader::kBindingSamplers;
            si[s] = {samplers[s] ? samplers[s] : point_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            w[i].pImageInfo = &si[s];
        }
    }
    vkUpdateDescriptorSets(dev_, vkshader::kBindings, w, 0, nullptr);
    f.sets[key] = set;
    return set;
}

void VulkanBackend::BindSet(VkDescriptorSet set, VkDeviceSize vc, VkDeviceSize dc) {
    uint32_t offs[2] = {uint32_t(vc), uint32_t(dc)};
    vkCmdBindDescriptorSets(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &set, 2, offs);
}

// ---- shaders and pipelines

VkShaderModule VulkanBackend::Module(const std::string& src, const char* entry, vkshader::Stage stage, uint64_t& hash) {
    uint64_t seed = Hash(entry, std::strlen(entry), stage == vkshader::Stage::Vertex ? 1 : 2);
    hash = Hash(src.data(), src.size(), seed);
    if (auto it = modules_.find(hash); it != modules_.end()) return it->second;
    std::vector<uint32_t> spirv;
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkshader::Compile(src, entry, stage, hash, spirv)) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spirv.size() * 4;
        ci.pCode = spirv.data();
        if (vkCreateShaderModule(dev_, &ci, nullptr, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
    }
    modules_[hash] = m;
    return m;
}

// a full screen pass: the triangle from SV_VertexID, solid, no culling; depth set: writes depth only
VkPipeline VulkanBackend::FullScreenPipeline(const char* hlsl, const char* ps_entry, VkFormat color, VkFormat depth,
                                             bool over) {
    uint64_t key = Hash(hlsl, std::strlen(hlsl), uint64_t(color) << 32 | uint64_t(depth) << 1 | (over ? 1 : 0));
    key = Hash(ps_entry, std::strlen(ps_entry), key);
    if (auto it = pipelines_.find(key); it != pipelines_.end()) return it->second;
    uint64_t hv, hp;
    VkShaderModule vs = Module(hlsl, "vs", vkshader::Stage::Vertex, hv);
    VkShaderModule ps = Module(hlsl, ps_entry, vkshader::Stage::Pixel, hp);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vs && ps) {
        VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = ps;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = ds.depthWriteEnable = depth != VK_FORMAT_UNDEFINED;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        if (over) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = color != VK_FORMAT_UNDEFINED ? 1 : 0;
        cb.pAttachments = &ba;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfoKHR rinfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
        rinfo.colorAttachmentCount = cb.attachmentCount;
        rinfo.pColorAttachmentFormats = &color;
        rinfo.depthAttachmentFormat = depth;
        rinfo.stencilAttachmentFormat = HasStencil(depth) ? depth : VK_FORMAT_UNDEFINED;
        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, dynamic_ ? &rinfo : nullptr};
        if (!dynamic_) pi.renderPass = Pass(color, depth);
        pi.stageCount = 2;
        pi.pStages = st;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vp;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = layout_;
        // Darkwatch robustness (reSOT v0.3.4: "rejected pipelines no longer close the game (Mali)"):
        // a rejected pipeline is a skipped draw, never a crash — the draw site already returns
        // on a null pipe. The failure is logged naming the step and the GPU (DW5 v1.0 pattern:
        // an error that names the step that failed and the GPU), so a Mali bug report has what
        // it needs; release logs drop warnings, so this is LOGE.
        if (vkCreateGraphicsPipelines(dev_, cache_, 1, &pi, nullptr, &pipe) != VK_SUCCESS) {
            LOGE("vulkan: full-screen pipeline creation failed on %s (vendor %04X, driver %08X): draw skipped",
                 props_.deviceName, props_.vendorID, props_.driverVersion);
            pipe = VK_NULL_HANDLE;
        }
    }
    pipelines_[key] = pipe;
    return pipe;
}

VkPipeline VulkanBackend::EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps) {
    uint64_t h = Hash(&k, sizeof(k));
    if (auto it = pipelines_.find(h); it != pipelines_.end()) return it->second;
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = ps;
    st[1].pName = "main";
    // the attributes at their register's location, as vk_shader.cpp numbers the inputs
    VkVertexInputBindingDescription vb[16];
    VkVertexInputAttributeDescription va[16];
    uint32_t na = 0;
    for (uint32_t i = 0; i < k.buffers; i++) vb[i] = {i, k.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        va[na++] = {r, (e >> 8) & 0xFF, VertexFormat(e & 0xFF), e >> 16};
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = k.buffers;
    vi.pVertexBindingDescriptions = vb;
    vi.vertexAttributeDescriptionCount = na;
    vi.pVertexAttributeDescriptions = va;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    Topology topo = Topology(k.topo & 0xF);
    bool strip = k.topo >> 4;
    ia.topology = topo == Topology::Points ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                  : topo == Topology::Lines ? (strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST)
                                            : (strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    constexpr uint32_t kFillWireframe = 0x1B01;
    rs.polygonMode = k.fill == kFillWireframe && feats_.fillModeNonSolid ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.cullMode = k.cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rs.frontFace = k.ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = k.zbias != 0 || k.zslope != 0;
    rs.depthBiasConstantFactor = float(k.zbias);
    rs.depthBiasSlopeFactor = k.zslope;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = k.zen;
    ds.depthWriteEnable = k.zwrite;
    ds.depthCompareOp = Cmp(k.zfunc);
    ds.stencilTestEnable = k.sten;
    VkStencilOpState so{StencilOp(k.sfail), StencilOp(k.spass), StencilOp(k.szfail), Cmp(k.sfunc), k.smask, k.swmask, 0};
    ds.front = ds.back = so;
    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = k.blend;
    ba.srcColorBlendFactor = Blend(k.src, false);
    ba.dstColorBlendFactor = Blend(k.dst, false);
    ba.colorBlendOp = BlendOp(k.op);
    ba.srcAlphaBlendFactor = Blend(k.src, true);
    ba.dstAlphaBlendFactor = Blend(k.dst, true);
    ba.alphaBlendOp = BlendOp(k.op);
    ba.colorWriteMask = k.wmask;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = k.has_rt ? 1 : 0;
    cb.pAttachments = &ba;
    VkDynamicState dyn[4] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                             VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 4;
    dy.pDynamicStates = dyn;
    VkFormat color = VkFormat(k.rtfmt);
    VkPipelineRenderingCreateInfoKHR rinfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    rinfo.colorAttachmentCount = cb.attachmentCount;
    rinfo.pColorAttachmentFormats = &color;
    rinfo.depthAttachmentFormat = k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED;
    rinfo.stencilAttachmentFormat = k.has_ds && HasStencil(depth_fmt_) ? depth_fmt_ : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, dynamic_ ? &rinfo : nullptr};
    if (!dynamic_) pi.renderPass = Pass(k.has_rt ? color : VK_FORMAT_UNDEFINED, k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED);
    pi.stageCount = 2;
    pi.pStages = st;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dy;
    pi.layout = layout_;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev_, cache_, 1, &pi, nullptr, &pipe) != VK_SUCCESS) {
        // Darkwatch robustness (reSOT v0.3.4 + DW5 v1.0, see the full-screen pipeline above):
        // name the step and the GPU; the draw site returns on a null pipe, so the game keeps
        // running with that draw skipped instead of closing.
        LOGE("vulkan: graphics pipeline creation failed on %s (vendor %04X, driver %08X): draw skipped",
             props_.deviceName, props_.vendorID, props_.driverVersion);
        pipe = VK_NULL_HANDLE;
    }
    pipelines_[h] = pipe;
    return pipe;
}

VkSampler VulkanBackend::Sampler(const VkSamplerCreateInfo& ci) {
    uint64_t key = Hash(&ci.magFilter, sizeof(VkSamplerCreateInfo) - offsetof(VkSamplerCreateInfo, magFilter));
    if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(dev_, &ci, nullptr, &s);
    samplers_[key] = s;
    return s;
}

// fixed border colours only: the console's nearest
VkBorderColor Border(uint32_t argb) {
    if ((argb >> 24) < 128) return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    uint32_t sum = ((argb >> 16) & 255) + ((argb >> 8) & 255) + (argb & 255);
    return sum >= 384 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
}

VkSampler VulkanBackend::StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp) {
    VkSamplerCreateInfo sd{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter], min = t[kTssMinFilter], mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    bool filterable = stages.fmt[i] != VK_FORMAT_R32_SFLOAT || r32f_linear_;
    sd.minFilter = lin(min) && filterable ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.magFilter = lin(mag) && filterable ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.mipmapMode = mip == kTexfLinear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    uint32_t aniso = app::Get().aniso;
    bool mipped = mip && stages.levels[i] > 1;
    if (aniso && lin(min) && mipped && !stages.info[i].shadow) an = aniso;
    if (an > 1 && feats_.samplerAnisotropy) {
        sd.anisotropyEnable = VK_TRUE;
        sd.maxAnisotropy = std::min(float(an), props_.limits.maxSamplerAnisotropy);
    }
    uint32_t u = t[kTssAddressU], v = t[kTssAddressV];
    sd.addressModeU = Address(clamp && u == kTaddressWrap ? kTaddressClamp : u);
    sd.addressModeV = Address(clamp && v == kTaddressWrap ? kTaddressClamp : v);
    sd.addressModeW = Address(t[kTssAddressW]);
    float limit = props_.limits.maxSamplerLodBias;
    sd.mipLodBias = std::clamp(Bits(t[kTssMipLodBias]), -limit, limit);
    sd.minLod = std::min(float(t[kTssMaxMipLevel]), float(stages.levels[i] - 1));
    sd.maxLod = mip ? VK_LOD_CLAMP_NONE : sd.minLod;
    sd.borderColor = Border(t[kTssBorderColor]);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, Vulkan r OP texel
        static const uint8_t swap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        bool linear = (lin(min) || lin(mag)) && depth_linear_;
        sd.minFilter = sd.magFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sd.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sd.compareEnable = VK_TRUE;
        sd.compareOp = VkCompareOp(swap[CmpIndex(s.rs[kRsShadowFunc])]);
        sd.anisotropyEnable = VK_FALSE;
        sd.maxAnisotropy = 1;
    }
    return Sampler(sd);
}

// ---- targets

Target* VulkanBackend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data), gw, gh;
    SurfaceSize(s, gw, gh);
    auto it = targets_.find(TargetMapKey(data, depth));
    if (it == targets_.end() || it->second.gw != gw || it->second.gh != gh) return nullptr;
    return &it->second;
}

void VulkanBackend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (draw_rt_ == &it->second) draw_rt_ = nullptr;
    if (draw_ds_ == &it->second) draw_ds_ = nullptr;
    Retire(it->second.img);
    Retire(it->second.fb);
    targets_.erase(it);
}

Target* VulkanBackend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data), gw, gh;
    SurfaceSize(s, gw, gh);
    uint64_t key = TargetMapKey(data, depth);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second.gw == gw && it->second.gh == gh) return &it->second;
    if (it != targets_.end()) ReleaseTarget(it);
    Target t;
    t.depth = depth;
    t.gw = gw;
    t.gh = gh;
    t.w = std::max(1u, uint32_t(std::lround(gw * scale_)));
    t.h = std::max(1u, uint32_t(std::lround(gh * scale_)));
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    if (!CreateImage(t.img, depth ? depth_fmt_ : kBgra, t.w, t.h, 1, 1, 1, usage, VK_IMAGE_VIEW_TYPE_2D)) {
        LOGE("vulkan: no %ux%u target", t.w, t.h);
        return nullptr;
    }
    // a new target starts cleared
    Transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (depth) {
        VkClearDepthStencilValue one{1, 0};
        VkImageSubresourceRange r{VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | (t.img.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)), 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(Cb(), t.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &one, 1, &r);
    } else {
        VkClearColorValue black{};
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(Cb(), t.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &r);
    }
    t.data = data;
    t.bytes = depth ? gw * gh * 4 : GuestPitch(gw) * gh;
    t.epoch = DirtyEpoch(data);
    t.sig = MemSig(data, t.bytes);
    Target& ref = targets_[key];
    ref = std::move(t);
    return &ref;
}

// BGRA pixels into a new w x h image, left readable
bool VulkanBackend::PixelImage(Image& im, const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h) {
    if (!CreateImage(im, kBgra, w, h, 1, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_VIEW_TYPE_2D))
        return false;
    Alloc a = Upload(VkDeviceSize(w) * h * 4, 16);
    if (!a.cpu) return false;
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * w * 4, &px[size_t(y) * pitch], w * 4);
    Transition(im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(Cb(), a.buf, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return true;
}

// CPU pixels of a colour surface into its target, scaled; after a Sync only the changed ones, over the picture
void VulkanBackend::UploadTarget(Target& t, const Surface& s) {
    TextureDesc d;
    if (!DescribeSurface(s, d) && !Describe(s.header, d)) return;
    if (Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    Image tex;
    if (!PixelImage(tex, px, pitch, d.width, d.height)) return;
    float uv[4] = {0, 0, 1, 1};
    Blit(t.img, {{0, 0}, {t.w, t.h}}, tex, uv, {.alpha = true, .over = over});
    Retire(tex);
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// src over the rect of dst through the blit shader: its constants first, then the rendering
void VulkanBackend::Blit(Image& dst, const VkRect2D& to, Image& src, const float uvrect[4], const BlitOptions& o) {
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3], o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f,
                  float(o.taps), o.mul};
    Alloc cb = Constants(c, sizeof(c));
    VkPipeline pipe = FullScreenPipeline(kBlitHlsl, "psmain", dst.fmt, VK_FORMAT_UNDEFINED, o.over);
    if (!pipe) return;
    Transition(src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    const VkImageView views[4] = {src.view, lut_.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkSampler samplers[4] = {linear_, point_, point_, point_};
    VkDescriptorSet set = Set(views, samplers);
    BeginRender(&dst, nullptr);
    vkCmdBindPipeline(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    BindSet(set, cb.off, cb.off);
    SetViewport(float(to.offset.x), float(to.offset.y), float(to.extent.width), float(to.extent.height));
    SetScissor(0, 0, int32_t(dst.w), int32_t(dst.h));
    vkCmdDraw(Cb(), 3, 1, 0, 0);
}

// a copy of the target to read while drawing to it
Image* VulkanBackend::Feedback(Target& t) {
    if (!t.fb && !CreateImage(t.fb, t.img.fmt, t.w, t.h, 1, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_IMAGE_VIEW_TYPE_2D))
        return nullptr;
    Transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(t.fb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageAspectFlags aspect = t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCopy c{{aspect, 0, 0, 1}, {0, 0, 0}, {aspect, 0, 0, 1}, {0, 0, 0}, {t.w, t.h, 1}};
    vkCmdCopyImage(Cb(), t.img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.fb.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(t.fb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return &t.fb;
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool VulkanBackend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1)
        return false;
    auto di = targets_.find(TargetMapKey(mem::VirtualFromPhysical(s.rt.data), true));
    auto si = targets_.find(TargetMapKey(d.data, true));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    Target& dst = di->second;
    Target& src = si->second;
    Alloc cb = Constants(nullptr, 0);
    VkPipeline pipe = FullScreenPipeline(kDepthHlsl, "psmain", VK_FORMAT_UNDEFINED, depth_fmt_, false);
    if (!pipe) return false;
    Transition(src.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    const VkImageView views[4] = {src.img.view, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkSampler samplers[4] = {linear_, point_, point_, point_};
    VkDescriptorSet set = Set(views, samplers);
    BeginRender(nullptr, &dst.img);
    vkCmdBindPipeline(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    BindSet(set, cb.off, cb.off);
    SetViewport(0, 0, float(dst.w), float(dst.h));
    SetScissor(0, 0, int32_t(dst.w), int32_t(dst.h));
    vkCmdDraw(Cb(), 3, 1, 0, 0);
    dst.drawn = true;
    return true;
}

// src filtered into a new w x h BGRA image, left as a copy source
bool VulkanBackend::Shrink(Image& src, uint32_t w, uint32_t h, Image& down, uint32_t taps) {
    if (!down || down.w != w || down.h != h) {
        Retire(down);
        if (!CreateImage(down, kBgra, w, h, 1, 1, 1,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D))
            return false;
    }
    float uv[4] = {0, 0, 1, 1};
    Blit(down, {{0, 0}, {w, h}}, src, uv, {.alpha = true, .taps = taps});
    Transition(down, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    return true;
}

// the target as a guest sized BGRA copy source: itself, or shrunk into down
Image* VulkanBackend::CopySource(Target& t, Image& down) {
    if (t.depth) return nullptr;
    if (t.w != t.gw || t.h != t.gh) {
        uint32_t taps = uint32_t(std::ceil(float(t.w) / t.gw - 1e-3f));
        return Shrink(t.img, t.gw, t.gh, down, std::max(taps, 1u)) ? &down : nullptr;
    }
    Transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    return &t.img;
}

// a copy source to the CPU, rows packed; waits for the GPU
bool VulkanBackend::ReadBack(Image& im, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    Buffer rb;
    if (!CreateBuffer(rb, VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) return false;
    VkBufferImageCopy c{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(Cb(), im.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &c);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(Cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    Submit(true, false);
    out.assign(rb.mem.map, rb.mem.map + size_t(w) * h * 4);
    Destroy(rb);
    return true;
}

// ---- draws

void VulkanBackend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    if (auto it = shader_src_.find(sh.vkey); it != shader_src_.end()) {
        sh.vh = it->second;
        sh.vs = modules_[sh.vh];
        return;
    }
    std::string src = VertexHlsl(s, a, sh);
    const char* entry = "main";
    if (a.topology == Topology::Points) {
        std::string points = PointsHlsl(src);
        if (!points.empty()) {
            src = std::move(points);
            entry = "main_points";
        }
    }
    sh.vs = Module(src, entry, vkshader::Stage::Vertex, sh.vh);
    shader_src_[sh.vkey] = sh.vh;
}

void VulkanBackend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh) {
    if (auto it = shader_src_.find(sh.pkey ^ kPixelKeySalt); it != shader_src_.end()) {
        sh.ph = it->second;
        sh.ps = modules_[sh.ph];
        return;
    }
    sh.ps = Module(PixelHlsl(pk), "main", vkshader::Stage::Pixel, sh.ph);
    shader_src_[sh.pkey ^ kPixelKeySalt] = sh.ph;
}

constexpr float kUpscaledMin = 1.01f;

VkImageView VulkanBackend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                             DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    stages.tgt[stage] = &t;  // v21: remember the bound target for `effect: draw`
    if (&t == draw_ds_) return VK_NULL_HANDLE;
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    stages.gw[stage] = t.depth ? 0 : t.gw;
    if (!t.depth && LatchCpuWrite(t)) {
        // v4 branch-B diagnostic: the CPU-write upload ran for the movie texture.
        if (d.width == 1024 && d.height == 512)
            LOG_FIRST(4, "movie: target upload data=%08X target_gw=%u target_gh=%u", d.data, t.gw, t.gh);
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    Target* rt = draw_rt_;
    float k = float(t.w) / (t.gw * stages.k[stage]);
    bool blur = rt && t.gw < guest_w_ && rt->gw < guest_w_;
    if (!t.depth && box && k > kUpscaledMin && rt && rt != &t && (blur || t.gw > rt->gw || t.gh > rt->gh)) {
        stages.wide[stage] = k;
        stages.blur[stage] = blur;
        info.flags |= kTexWide;
    }
    stages.fmt[stage] = t.img.fmt;
    if (feedback) {
        Image* fb = Feedback(t);
        return fb ? fb->view : VK_NULL_HANDLE;
    }
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    Transition(t.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return t.img.view;
}

bool VulkanBackend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    Retire(tx.img);
    tx = Tex{};
    tx.d = d;
    bool bc = fi.compressed;
    tx.decode = bc && (!bc_ || kDwDecodeDxtOnCpuAlways);  // Darkwatch quirk, see above: PES5 decodes DXT on the CPU unconditionally
    switch (fi.host) {
        case Host::BC1: tx.fmt = VK_FORMAT_BC1_RGBA_UNORM_BLOCK; break;
        case Host::BC2: tx.fmt = VK_FORMAT_BC2_UNORM_BLOCK; break;
        case Host::BC3: tx.fmt = VK_FORMAT_BC3_UNORM_BLOCK; break;
        case Host::R32F: tx.fmt = VK_FORMAT_R32_SFLOAT; break;
        default: tx.fmt = kBgra; break;
    }
    if (tx.decode) tx.fmt = kBgra;
    uint32_t w = d.width, h = d.height;
    tx.levels = d.levels;
    if (bc && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    VkImageViewType vt = d.cube ? VK_IMAGE_VIEW_TYPE_CUBE : d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    if (!CreateImage(tx.img, tx.fmt, w, h, d.cube ? 1 : d.depth, d.cube ? 6 : 1, tx.levels,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, vt, d.cube)) {
        textures_.erase(key);
        return false;
    }
    return true;
}

// v7 diagnostic (video loss after upload): the v4 LOG_FIRST caps died in the
// intro (bind 16, upload 4), so the menu movie was invisible in the log.
// First-seen per guest address instead, separately for bind (slot 0) and
// upload (slot 1): one line per distinct movie texture address.
static bool FirstMovieAddr(uint32_t addr, int slot) {
    static uint32_t seen[2][8] = {};
    static size_t n[2] = {};
    for (size_t i = 0; i < n[slot]; i++)
        if (seen[slot][i] == addr) return false;
    if (n[slot] >= 8) return false;
    seen[slot][n[slot]++] = addr;
    return true;
}

// v8 diagnostic: FirstMovieAddr (v7) is first-only per address, which is
// right for bind/upload, but the v4 LOG_FIRST(4) caps on decoded/raw/draw/
// present died in the intro's first 0.12 s, so the menu movie (82BA3080)
// never appeared in the log. SampleMovieAddr keeps the per-address set
// (cap 8 addresses, slots 2-7) and adds a ~2 s throttle per address: the
// first sample of an address always logs, later samples only after the
// interval. That guarantees the menu texture is sampled and late intro
// frames show up, without flooding the log (at most one line per 2 s per
// address per site).
static bool SampleMovieAddr(uint32_t addr, int slot) {
    static uint32_t seen[8][8] = {};
    static size_t n[8] = {};
    static std::chrono::steady_clock::time_point last[8][8] = {};
    using clock = std::chrono::steady_clock;
    auto now = clock::now();
    for (size_t i = 0; i < n[slot]; i++)
        if (seen[slot][i] == addr) {
            if (now - last[slot][i] >= std::chrono::seconds(2)) {
                last[slot][i] = now;
                return true;
            }
            return false;
        }
    if (n[slot] >= 8) return false;
    seen[slot][n[slot]] = addr;
    last[slot][n[slot]] = now;
    n[slot]++;
    return true;
}

// v8: slot ids for SampleMovieAddr (slots 0-1 belong to FirstMovieAddr).
enum MovieSampleSlot {
    kMovieDecoded = 2,   // `movie: decoded` in UploadTexture
    kMovieRaw = 3,       // `movie: guest raw` in BindGuestTexture
    kMovieDraw = 4,      // `movie: draw pipe=` in Draw()
    kMovieDrawSkip = 5,  // `movie: draw skipped glow/shader=` in Draw()
    kMoviePresent = 6,   // `movie: present draws=` in Present()
    kMoviePair = 7,      // `movie: pair` in Draw() (v10)
};

// v19 diagnostic: `ghost: draw` — which draw puts content in the sky's
// upper-left region (guest coords x < 45% of width, y < 50% of height),
// where the ghost smudge appears on both the S23 (Adreno 740) and the
// Poco X3 Pro (Adreno 640). MSAA is off, it is not an enemy (the user
// aimed and shot: no aim-assist lock, no reaction), and it is not a GPU
// quirk — so the next log has to name the draw: its stage-0 texture
// (guest address, size, whether it is a render target), its shaders and
// its blend/depth state. Overlay (HUD/menu) draws are skipped via
// s.presentation_overlay — the health bar sits inside the region and
// would otherwise flood the log. Throttle: one line per distinct
// (texture address, VS hash) per second, cap 500 lines per session.
// v20: the known intro/menu textures are skipped before the throttle/cap
// accounting (see the exclusion in Draw() below) — in v19 the movie quad
// plus the 256x256 overlay drawn right after it ate the whole 200-line
// budget in the intro/menu (11-116 s) and left no budget for gameplay,
// where the stain actually appears. Nothing here changes rendering:
// this is logging only.
static bool GhostPretransBbox(const Assembled& a, int& x0, int& y0, int& x1, int& y1) {
    // Pretransformed (XYZRHW) draws carry screen-space v0 already in guest
    // pixels (the movie quad's v0.x 123..517 maps to the 640-wide guest
    // screen). Read x,y of register 0 — converted path from a.vertices,
    // raw path from the guest buffer, same reads DumpMovieVerts uses —
    // capped at 256 verts (a quad needs 4; the cap only bounds the cost).
    // For indexed draws the bbox covers every vertex in the buffer, a
    // superset of the drawn primitive: fine for an intersection test.
    if (!a.pretransformed || !a.vertex_count || !((a.regs >> 0) & 1)) return false;
    float mnx = 0, mny = 0, mxx = 0, mxy = 0;
    bool any = false;
    uint32_t nv = std::min(a.vertex_count, 256u);
    if (!a.vertices.empty()) {
        if (!a.buffer_count || !a.buffers[0].stride || a.buffers[0].stride % 16) return false;
        uint32_t nregs = a.buffers[0].stride / 16;
        const VertexElement& e = a.elements[0];
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT || e.offset % 16) return false;
        uint32_t k0 = e.offset / 16;
        if (k0 >= nregs || a.vertices.size() < size_t(a.vertex_count) * nregs * 4) return false;
        for (uint32_t v = 0; v < nv; v++) {
            const float* f = &a.vertices[(size_t(v) * nregs + k0) * 4];
            if (!std::isfinite(f[0]) || !std::isfinite(f[1])) continue;
            if (!any) { mnx = mxx = f[0]; mny = mxy = f[1]; any = true; }
            else { mnx = std::min(mnx, f[0]); mny = std::min(mny, f[1]); mxx = std::max(mxx, f[0]); mxy = std::max(mxy, f[1]); }
        }
    } else {
        const VertexElement& e = a.elements[0];
        if (e.buffer >= a.buffer_count) return false;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint32_t(e.offset) + 8 > vb.stride) return false;
        if (uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        // Only x,y are needed: FLOAT4, FLOAT3 and FLOAT2H all carry them
        // in the first 8 bytes (FLOAT2H's third float is w, not needed).
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT && e.format != DXGI_FORMAT_R32G32B32_FLOAT &&
            e.format != DXGI_FORMAT_R32G32_FLOAT)
            return false;
        for (uint32_t v = 0; v < nv; v++) {
            float xy[2];
            std::memcpy(xy, vb.src + size_t(v) * vb.stride + e.offset, 8);
            if (!std::isfinite(xy[0]) || !std::isfinite(xy[1])) continue;
            if (!any) { mnx = mxx = xy[0]; mny = mxy = xy[1]; any = true; }
            else { mnx = std::min(mnx, xy[0]); mny = std::min(mny, xy[1]); mxx = std::max(mxx, xy[0]); mxy = std::max(mxy, xy[1]); }
        }
    }
    if (!any) return false;
    x0 = int(std::floor(mnx)); y0 = int(std::floor(mny));
    x1 = int(std::ceil(mxx)); y1 = int(std::ceil(mxy));
    return true;
}

// v25 diagnostic: screen bbox for a 3D draw — project its vertices through
// world*view*projection (the same matrices FillTransformConstants uses) and
// map NDC to guest pixels with the viewport. The ghost/aim logs could not
// name the white stain because 3D draws carry no screen bbox ("a 3D draw has
// no screen bbox without running the VS"); this runs the fixed-function
// transform on the CPU instead (capped at 256 verts, like GhostPretransBbox).
// Correct for fixed-transform draws (the standard 3D shader); a custom VS
// that transforms vertices itself would give a wrong bbox — the line still
// carries tex/vhash so the analysis can tell. Vertices behind the camera
// (w <= 0) are skipped; if none project, false.
static bool Ghost3dBbox(const State& s, const Assembled& a, int& x0, int& y0, int& x1, int& y1) {
    if (a.pretransformed || !a.vertex_count) return false;
    float wv[16], wvp[16];
    MatMul(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
    MatMul(wv, s.transforms[kTsProjection].data(), wvp);
    const float vpw = float(s.viewport.w), vph = float(s.viewport.h);
    const float vpx = float(s.viewport.x), vpy = float(s.viewport.y);
    float mnx = 0, mny = 0, mxx = 0, mxy = 0;
    bool any = false;
    auto project = [&](float px, float py, float pz) {
        const float cx = px * wvp[0] + py * wvp[4] + pz * wvp[8] + wvp[12];
        const float cy = px * wvp[1] + py * wvp[5] + pz * wvp[9] + wvp[13];
        const float cw = px * wvp[3] + py * wvp[7] + pz * wvp[11] + wvp[15];
        if (!(cw > 1e-6f)) return;
        const float nx = cx / cw, ny = cy / cw;
        if (!std::isfinite(nx) || !std::isfinite(ny)) return;
        const float sx = (nx + 1.0f) * 0.5f * vpw + vpx;
        const float sy = (1.0f - ny) * 0.5f * vph + vpy;
        if (!std::isfinite(sx) || !std::isfinite(sy)) return;
        if (!any) { mnx = mxx = sx; mny = mxy = sy; any = true; }
        else { mnx = std::min(mnx, sx); mny = std::min(mny, sy); mxx = std::max(mxx, sx); mxy = std::max(mxy, sy); }
    };
    uint32_t nv = std::min(a.vertex_count, 256u);
    if (!a.vertices.empty()) {
        if (!a.buffer_count || !a.buffers[0].stride || a.buffers[0].stride % 16) return false;
        uint32_t nregs = a.buffers[0].stride / 16;
        const VertexElement& e = a.elements[0];
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT && e.format != DXGI_FORMAT_R32G32B32_FLOAT ||
            e.offset % 16) return false;
        uint32_t k0 = e.offset / 16;
        if (k0 >= nregs || a.vertices.size() < size_t(a.vertex_count) * nregs * 4) return false;
        for (uint32_t v = 0; v < nv; v++) {
            const float* f = &a.vertices[(size_t(v) * nregs + k0) * 4];
            if (!std::isfinite(f[0]) || !std::isfinite(f[1]) || !std::isfinite(f[2])) continue;
            project(f[0], f[1], f[2]);
        }
        if (!any) return false;
    } else {
        const VertexElement& e = a.elements[0];
        if (e.buffer >= a.buffer_count) return false;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint32_t(e.offset) + 12 > vb.stride) return false;
        if (uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT && e.format != DXGI_FORMAT_R32G32B32_FLOAT) return false;
        for (uint32_t v = 0; v < nv; v++) {
            float xyz[3];
            std::memcpy(xyz, vb.src + size_t(v) * vb.stride + e.offset, 12);
            if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) continue;
            project(xyz[0], xyz[1], xyz[2]);
        }
        if (!any) return false;
    }
    x0 = int(std::floor(mnx)); y0 = int(std::floor(mny));
    x1 = int(std::ceil(mxx)); y1 = int(std::ceil(mxy));
    return true;
}

// v27: the white stain that appears when aiming in first person. Evidence
// (analysis/v26-test-log.md): a huge white marble-veined surface fills the
// bottom of the screen when aiming; the `aim: draw` bbox never identifies
// it — the object is so close to the camera that its vertices fail to
// project (no bbox) or explode to degenerate bboxes. The camera does not
// move in first-person aim (the host never moves it; `emit:` cam is
// constant across the aim cluster); only the FOV narrows. The object is a
// large 3D surface straddling the camera's near plane, so the part of it
// beyond the near plane fills the screen when the FOV narrows. The fix:
// while aiming in first person, skip 3D draws that straddle the near plane
// AND are large in world space. The size test preserves the viewmodel (the
// gun is ~0.3 units across); a wall/rock is several units. The skip runs
// after all diagnostics (so `aim: draw` still logs the draw) and before
// BeginRender (so it contributes nothing to the frame).
static void AimCamParams(const State& s, float eye[3], float fwd[3], float& near_plane) {
    const auto& v = s.transforms[kTsView];
    // Camera position, same derivation as LogEmitterDiag (D3D row-major,
    // camera pos = -(t . R^T)).
    eye[0] = -(v[12] * v[0] + v[13] * v[4] + v[14] * v[8]);
    eye[1] = -(v[12] * v[1] + v[13] * v[5] + v[14] * v[9]);
    eye[2] = -(v[12] * v[2] + v[13] * v[6] + v[14] * v[10]);
    // Forward is the third column of the view rotation: the view-space
    // depth of a point is dot(world - eye, (v[2], v[6], v[10])).
    fwd[0] = v[2]; fwd[1] = v[6]; fwd[2] = v[10];
    for (int i = 0; i < 3; i++) if (!std::isfinite(eye[i])) eye[i] = 0.0f;
    for (int i = 0; i < 3; i++) if (!std::isfinite(fwd[i])) fwd[i] = 0.0f;
    // Near plane from the D3D perspective projection: proj[10] =
    // far/(far-near), proj[14] = -near*far/(far-near), so near =
    // -proj[14]/proj[10]. The game uses 0.3; fall back to it when the
    // projection is not a standard perspective.
    const auto& p = s.transforms[kTsProjection];
    near_plane = 0.3f;
    if (std::isfinite(p[10]) && std::isfinite(p[14]) && p[10] != 0.0f) {
        const float n = -p[14] / p[10];
        if (std::isfinite(n) && n > 0.01f && n < 5.0f) near_plane = n;
    }
}

static uint32_t g_aimcam_skipped = 0;  // v27: draws skipped by the near-plane rule (cumulative)
static uint32_t g_aimcam_bboxskip = 0;  // v28: draws skipped by the degenerate-bbox rule (cumulative)

// True when this 3D draw should be skipped during first-person aim: it
// straddles the camera's near plane (some vertices between the camera and
// the near plane, or behind the camera, and some beyond it) and it is large
// in world space. Both conditions are needed: the viewmodel also sits close
// to the camera, but it is small. Mirrors Ghost3dBbox's vertex access (model
// positions, first 256 vertices); the world bbox diagonal is a lower bound.
static bool AimNearPlaneSkip(const State& s, const Assembled& a) {
    if (a.pretransformed || !a.vertex_count) return false;
    float eye[3], fwd[3], near_plane = 0.3f;
    AimCamParams(s, eye, fwd, near_plane);
    const auto& w = s.transforms[kTsWorld];
    float mn_depth = 0, mx_depth = 0;
    float mn[3] = {}, mx[3] = {};
    bool any = false;
    auto visit = [&](float px, float py, float pz) {
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) return;
        const float wx = px * w[0] + py * w[4] + pz * w[8] + w[12];
        const float wy = px * w[1] + py * w[5] + pz * w[9] + w[13];
        const float wz = px * w[2] + py * w[6] + pz * w[10] + w[14];
        if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz)) return;
        const float depth = (wx - eye[0]) * fwd[0] + (wy - eye[1]) * fwd[1] + (wz - eye[2]) * fwd[2];
        if (!std::isfinite(depth)) return;
        if (!any) {
            mn_depth = mx_depth = depth;
            mn[0] = mx[0] = wx; mn[1] = mx[1] = wy; mn[2] = mx[2] = wz;
            any = true;
        } else {
            mn_depth = std::min(mn_depth, depth); mx_depth = std::max(mx_depth, depth);
            mn[0] = std::min(mn[0], wx); mn[1] = std::min(mn[1], wy); mn[2] = std::min(mn[2], wz);
            mx[0] = std::max(mx[0], wx); mx[1] = std::max(mx[1], wy); mx[2] = std::max(mx[2], wz);
        }
    };
    uint32_t nv = std::min(a.vertex_count, 256u);
    if (!a.vertices.empty()) {
        if (!a.buffer_count || !a.buffers[0].stride || a.buffers[0].stride % 16) return false;
        uint32_t nregs = a.buffers[0].stride / 16;
        const VertexElement& e = a.elements[0];
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT && e.format != DXGI_FORMAT_R32G32B32_FLOAT ||
            e.offset % 16) return false;
        uint32_t k0 = e.offset / 16;
        if (k0 >= nregs || a.vertices.size() < size_t(a.vertex_count) * nregs * 4) return false;
        for (uint32_t v = 0; v < nv; v++) {
            const float* f = &a.vertices[(size_t(v) * nregs + k0) * 4];
            visit(f[0], f[1], f[2]);
        }
    } else {
        const VertexElement& e = a.elements[0];
        if (e.buffer >= a.buffer_count) return false;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint32_t(e.offset) + 12 > vb.stride) return false;
        if (uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT && e.format != DXGI_FORMAT_R32G32B32_FLOAT) return false;
        for (uint32_t v = 0; v < nv; v++) {
            float xyz[3];
            std::memcpy(xyz, vb.src + size_t(v) * vb.stride + e.offset, 12);
            visit(xyz[0], xyz[1], xyz[2]);
        }
    }
    if (!any) return false;
    // Straddles the near plane: part of the object is between the camera
    // and the near plane (or behind the camera) and part is beyond it.
    if (!(mn_depth < near_plane && mx_depth > near_plane)) return false;
    // Large in world space (the viewmodel is ~0.3 units; a wall/rock is
    // several units). The diagonal is a lower bound (first 256 vertices).
    const float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
    const float diag = std::sqrt(dx * dx + dy * dy + dz * dz);
    return std::isfinite(diag) && diag > 1.0f;
}

// v23: the ghost budget is time-windowed (see DiagWindowTick below) —
// session 23's 500-line cap was reached at 64.662 s and the log went blind
// for the rest of the 19-minute session. The throttle table lives at file
// scope so the window tick can reset it with the budget.
struct GhostEntry { uint32_t tex; uint64_t vh; std::chrono::steady_clock::time_point last; };
static GhostEntry g_ghost_seen[32] = {};
static size_t g_ghost_n = 0;
static uint32_t g_ghost_total = 0;
constexpr uint32_t kGhostCap = 500;
static bool SampleGhost(uint32_t tex, uint64_t vh) {
    if (g_ghost_total >= kGhostCap) return false;
    auto now = std::chrono::steady_clock::now();
    for (size_t i = 0; i < g_ghost_n; i++)
        if (g_ghost_seen[i].tex == tex && g_ghost_seen[i].vh == vh) {
            if (now - g_ghost_seen[i].last >= std::chrono::seconds(1)) { g_ghost_seen[i].last = now; g_ghost_total++; return true; }
            return false;
        }
    if (g_ghost_n >= 32) return false;
    g_ghost_seen[g_ghost_n++] = {tex, vh, now};
    g_ghost_total++;
    return true;
}

// v11 diagnostic: dump the generated vertex shader source of the movie
// draw, once per session, so the next log shows what the game's
// programmable VS writes to oT0/oPos/oD0. The v10 `movie: draw` line
// proved the pixel shader is fixed-function (ff0op=4, s.ps null) and the
// view/alpha/depth state is innocent, but its `uvreg=absent` only measures
// register 9 — the fixed-VS convention — while the movie draw uses the
// game's programmable VS (sh.prog=1, inputs v0/v1/v2 only), so the UV
// question is undecided until the generated source is read. The source is
// regenerated here with the same VertexHlsl call EnsureVertexShader uses
// (same State/Assembled/DrawShaders, plus the Points wrap), so it is
// exactly what was compiled — no source is cached. Logged line by line
// (one LOGI per source line) so no log line is ever truncated.
static void DumpMovieVsSrc(const State& s, const Assembled& a, const DrawShaders& sh) {
    static bool dumped = false;
    if (dumped) return;
    dumped = true;
    std::string src = VertexHlsl(s, a, sh);
    if (a.topology == Topology::Points) {
        std::string points = PointsHlsl(src);
        if (!points.empty()) src = std::move(points);
    }
    LOGI("movie: vs src begin vhash=%016llX vkey=%016llX regs=%04X decode=%016llX prog=%d ghash=%016llX bytes=%zu",
         (unsigned long long)sh.vh, (unsigned long long)sh.vkey, unsigned(a.regs),
         (unsigned long long)a.decode, int(sh.prog),
         (unsigned long long)(sh.prog && s.vs ? s.vs->hash : 0), src.size());
    size_t pos = 0;
    while (pos < src.size()) {
        size_t nl = src.find('\n', pos);
        std::string line = src.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        LOGI("movie: vs src %s", line.c_str());
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    LOGI("movie: vs src end vhash=%016llX", (unsigned long long)sh.vh);
}

// v21 diagnostic: `effect: draw` / `effect: target` — the D955F world effect.
// The v20 log proved the effect samples the previous frame's 640x480 render
// targets (83EC4000/83D98000) with vhash A55F7ED6792FDB7C and composites them
// over the current frame; the stain is that composite shifted by camera
// motion. What the v20 log could NOT say is WHY it is visible on Android:
// a stale target (drawn more than one present ago), a target never drawn
// (freshly cleared = black), or the shader's own alpha/UVs. The frame index
// decides staleness: a correct previous-frame target was drawn last present
// (stale=1); stale=0 means it is the current backbuffer; stale>=2 or -1
// means older than one frame / never drawn. The deferred `effect: target`
// line (Present()) reads the target back at guest size and reports its mean
// colour + black fraction, so the log shows what the effect actually saw.
// The shader source is dumped once per session (`effect: vs src` /
// `effect: ps src`) so the log shows exactly what the shader does.
// Nothing here changes rendering: this is logging only (plus one
// once-per-second 640x480 readback in Present()).
constexpr uint64_t kEffectVHash = 0xA55F7ED6792FDB7Cull;
constexpr uint64_t kEffectPHash = 0xCBAC679C6BE40124ull;  // v22: the effect PS hash (session-16 `effect: ps src`)
constexpr uint32_t kEffectCap = 200;
static uint32_t g_effect_total = 0;
static uint32_t g_effect_target_addr = 0;
static bool g_effect_target_pending = false;
static std::chrono::steady_clock::time_point g_effect_target_last{};
// v23: file scope so DiagWindowTick can reset the table with the budget.
static uint32_t g_effect_seen[8] = {};
static size_t g_effect_n = 0;
static std::chrono::steady_clock::time_point g_effect_last[8] = {};
static bool SampleEffectAddr(uint32_t addr) {
    using clock = std::chrono::steady_clock;
    auto now = clock::now();
    if (g_effect_total >= kEffectCap) return false;
    for (size_t i = 0; i < g_effect_n; i++)
        if (g_effect_seen[i] == addr) {
            if (now - g_effect_last[i] >= std::chrono::seconds(1)) { g_effect_last[i] = now; g_effect_total++; return true; }
            return false;
        }
    if (g_effect_n >= 8) return false;
    g_effect_seen[g_effect_n] = addr; g_effect_last[g_effect_n] = now; g_effect_n++; g_effect_total++;
    return true;
}

// v23 diagnostic: `aim: draw` — same throttle shape as SampleGhost, own
// budget (300 per 60 s window). See the aim block in Draw().
constexpr uint32_t kAimCap = 300;
static uint32_t g_aim_total = 0;
struct AimEntry { uint32_t tex; uint64_t vh; std::chrono::steady_clock::time_point last; };
static AimEntry g_aim_seen[32] = {};
static size_t g_aim_n = 0;
static bool SampleAim(uint32_t tex, uint64_t vh) {
    if (g_aim_total >= kAimCap) return false;
    auto now = std::chrono::steady_clock::now();
    for (size_t i = 0; i < g_aim_n; i++)
        if (g_aim_seen[i].tex == tex && g_aim_seen[i].vh == vh) {
            if (now - g_aim_seen[i].last >= std::chrono::seconds(1)) { g_aim_seen[i].last = now; g_aim_total++; return true; }
            return false;
        }
    if (g_aim_n >= 32) return false;
    g_aim_seen[g_aim_n++] = {tex, vh, now};
    g_aim_total++;
    return true;
}

// v23: time-windowed diagnostic budgets. The v19/v20/v21 per-session caps
// went blind early — session 23: ghost cap (500) reached at 64.662 s,
// effect cap (200) at ~105 s — leaving the aim periods (163 s+) with no
// coverage in a 19-minute session. Every 60 s of session time the budgets
// (and their per-pair throttle tables) reset, so later gameplay stays
// covered. Called once per Draw(); the steady_clock read is the same cost
// the samplers already pay. Nothing here changes rendering.
static std::chrono::steady_clock::time_point g_diag_window_start{};
static void DiagWindowTick() {
    auto now = std::chrono::steady_clock::now();
    if (g_diag_window_start == std::chrono::steady_clock::time_point{}) g_diag_window_start = now;
    if (now - g_diag_window_start < std::chrono::seconds(60)) return;
    g_diag_window_start = now;
    g_ghost_total = 0; g_ghost_n = 0;
    g_effect_total = 0; g_effect_n = 0;
    g_aim_total = 0; g_aim_n = 0;
}
static void DumpEffectShaders(const State& s, const Assembled& a, const DrawShaders& sh, const PixelKey& pk) {
    static bool dumped = false;
    if (dumped) return;
    dumped = true;
    std::string vs = VertexHlsl(s, a, sh);
    if (a.topology == Topology::Points) {
        std::string points = PointsHlsl(vs);
        if (!points.empty()) vs = std::move(points);
    }
    LOGI("effect: vs src begin vhash=%016llX vkey=%016llX regs=%04X decode=%016llX prog=%d ghash=%016llX bytes=%zu",
         (unsigned long long)sh.vh, (unsigned long long)sh.vkey, unsigned(a.regs),
         (unsigned long long)a.decode, int(sh.prog),
         (unsigned long long)(sh.prog && s.vs ? s.vs->hash : 0), vs.size());
    size_t pos = 0;
    while (pos < vs.size()) {
        size_t nl = vs.find('\n', pos);
        std::string line = vs.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        LOGI("effect: vs src %s", line.c_str());
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    LOGI("effect: vs src end vhash=%016llX", (unsigned long long)sh.vh);
    std::string ps = PixelHlsl(pk);
    LOGI("effect: ps src begin phash=%016llX pkey=%016llX bytes=%zu",
         (unsigned long long)sh.ph, (unsigned long long)sh.pkey, ps.size());
    pos = 0;
    while (pos < ps.size()) {
        size_t nl = ps.find('\n', pos);
        std::string line = ps.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        LOGI("effect: ps src %s", line.c_str());
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    LOGI("effect: ps src end phash=%016llX", (unsigned long long)sh.ph);
}

// v12 diagnostic: the movie quad's vertices and the constants the shaders
// read for it, once per session, on the first movie draw. The v11 log
// proved the generated VS innocent (oT0.xy = v2.xy, oD0 = v1, oPos from
// v0/c[96]/c[97]) and the fixed PS multiplies diffuse by texture, so the
// black frame is decided by the values themselves: v1 is the diffuse the PS
// multiplies by, c[96]/c[97] place the quad, and fog/fogcolor can still
// darken it. v1 is logged as a float4 AFTER decode — converted-path values
// are already post-Convert, raw-path D3DCOLOR bytes are decoded here the
// same way Convert does in vertex.cpp (B G R A -> R G B A / 255) — so the
// logged v1 is exactly what the VS receives as i.v1, in both paths.
// The draw's path, from the v10/v11 logs: RAW (a.vertices empty).
// XBE_RAW_VERTICES defaults to 1 (vertex.cpp:79-82), the Android CMake
// defines no override, and neither log shows a "vertex: converted" line
// at the movie draw — v10's 32 lines are all gameplay (t >= 191.782,
// v1 type 0x14/0x34, stride 3/9) while the movie draw ran from t = 11.036,
// and v11 has no converted line at all in 54 s. Both branches are
// implemented anyway, like MovieUvText above: the converted branch reads
// the float4s out of a.vertices, the raw branch reads the guest buffers
// in buffer order (the movie draw is unindexed, idx=0, so buffer order is
// draw order; MovieUvText does the same).
static void DumpMovieVerts(const State& s, const Assembled& a, const DrawConstants& c) {
    static bool dumped = false;
    if (dumped) return;
    dumped = true;
    const char* path = a.vertices.empty() ? "raw" : "conv";
    LOGI("movie: verts path=%s regs=%04X verts=%u draw=%u idx=%u topo=%u decode=%016llX",
         path, unsigned(a.regs), a.vertex_count, a.draw_count, a.index_count, uint32_t(a.topology),
         (unsigned long long)a.decode);
    uint32_t nv = std::min(a.vertex_count, 4u);
    if (!nv) {
        LOGI("movie: verts unavailable reason=no-vertices");
    } else if (!a.vertices.empty()) {
        // converted path: every element is a float4 in a.vertices,
        // vertex_count * nregs * 4 floats, element k at offset k*16,
        // nregs = buffers[0].stride/16 (same layout MovieUvText uses).
        uint32_t nregs = 0;
        bool ok = a.buffer_count && a.buffers[0].stride && !(a.buffers[0].stride % 16);
        if (ok) {
            nregs = a.buffers[0].stride / 16;
            ok = a.vertices.size() >= size_t(a.vertex_count) * nregs * 4;
        }
        auto conv_k = [&](int r) -> int {
            if (!((a.regs >> r) & 1)) return -1;
            const VertexElement& e = a.elements[size_t(r)];
            if (e.format != DXGI_FORMAT_R32G32B32A32_FLOAT || e.offset % 16) return -1;
            uint32_t k = e.offset / 16;
            return k < nregs ? int(k) : -1;
        };
        if (!ok) {
            LOGI("movie: verts unavailable reason=conv-layout stride=%u verts_size=%zu",
                 a.buffer_count ? a.buffers[0].stride : 0, a.vertices.size());
        } else {
            int k0 = conv_k(0), k1 = conv_k(1), k2 = conv_k(2);
            if (k0 < 0 || k1 < 0 || k2 < 0) {
                LOGI("movie: verts unavailable reason=conv-reg-missing k0=%d k1=%d k2=%d", k0, k1, k2);
            } else {
                for (uint32_t v = 0; v < nv; v++) {
                    const float* f0 = &a.vertices[(size_t(v) * nregs + k0) * 4];
                    const float* f1 = &a.vertices[(size_t(v) * nregs + k1) * 4];
                    const float* f2 = &a.vertices[(size_t(v) * nregs + k2) * 4];
                    LOGI("movie: verts [%u] path=conv v0=(%.4f,%.4f,%.4f,%.4f) v1=(%.4f,%.4f,%.4f,%.4f) v1hex=-------- v2=(%.4f,%.4f)",
                         v, double(f0[0]), double(f0[1]), double(f0[2]), double(f0[3]),
                         double(f1[0]), double(f1[1]), double(f1[2]), double(f1[3]),
                         double(f2[0]), double(f2[1]));
                }
            }
        }
    } else {
        // raw path: each element in its own guest buffer at its own offset,
        // vertex v at src + v*stride (dense from first_vertex, or gathered
        // in draw order — same indexing MovieUvText uses). v0/v2 are read
        // per their DXGI format (FLOAT3 w=1, FLOAT2H w=3rd float, FLOAT2);
        // v1 is the D3DCOLOR DWORD (B8G8R8A8_UNORM, bytes B G R A) decoded
        // to float4 R G B A, with the raw DWORD kept as v1hex.
        auto raw_elem = [&](int r, uint32_t need, const VertexBuffer** vb_out) -> const VertexElement* {
            if (r < 0 || r >= 16 || !((a.regs >> r) & 1)) return nullptr;
            const VertexElement& e = a.elements[size_t(r)];
            if (e.buffer >= a.buffer_count) return nullptr;
            const VertexBuffer& vb = a.buffers[e.buffer];
            if (!vb.src || !vb.stride || uint32_t(e.offset) + need > vb.stride) return nullptr;
            if (uint64_t(a.vertex_count) * vb.stride > vb.bytes) return nullptr;
            if (vb_out) *vb_out = &vb;
            return &e;
        };
        // read plan per register: kind 0 = unavailable, else the float
        // count the format carries (v0/v2) or the colour layout (v1).
        // v0: 4 = FLOAT4, 3 = FLOAT3 (w=1), 2 = FLOAT2 (z=0,w=1),
        // 5 = FLOAT2H (x,y,w=3rd float). v1: 6 = D3DCOLOR B8G8R8A8_UNORM,
        // 7 = R8G8B8A8_UNORM, 4 = FLOAT4. v2: 4/3/2 as v0 (first two used).
        const VertexBuffer *vb0 = nullptr, *vb1 = nullptr, *vb2 = nullptr;
        const VertexElement *e0 = raw_elem(0, 4, &vb0), *e1 = raw_elem(1, 4, &vb1),
                            *e2 = raw_elem(2, 4, &vb2);
        int k0 = 0, k1 = 0, k2 = 0;
        if (e0) {
            if (e0->format == DXGI_FORMAT_R32G32B32A32_FLOAT) k0 = 4;
            // FLOAT3 and FLOAT2H share R32G32B32_FLOAT (vertex.cpp HostFormat):
            // only the decode nibble tells them apart (kDecodeFloat2H = 5).
            else if (e0->format == DXGI_FORMAT_R32G32B32_FLOAT)
                k0 = ((a.decode >> (0 * 4)) & 0xF) == kDecodeFloat2H ? 5 : 3;
            else if (e0->format == DXGI_FORMAT_R32G32_FLOAT) k0 = 2;
        }
        if (e1) {
            if (e1->format == DXGI_FORMAT_B8G8R8A8_UNORM) k1 = 6;
            else if (e1->format == DXGI_FORMAT_R8G8B8A8_UNORM) k1 = 7;
            else if (e1->format == DXGI_FORMAT_R32G32B32A32_FLOAT) k1 = 4;
        }
        if (e2) {
            if (e2->format == DXGI_FORMAT_R32G32B32A32_FLOAT) k2 = 4;
            else if (e2->format == DXGI_FORMAT_R32G32B32_FLOAT) k2 = 3;
            else if (e2->format == DXGI_FORMAT_R32G32_FLOAT) k2 = 2;
            else if (e2->format == DXGI_FORMAT_R32_FLOAT) k2 = 1;
        }
        // raw_elem only guaranteed 4 bytes from the offset: re-check the
        // full read against the stride, so a FLOAT4 never reads into the
        // next vertex.
        auto fits = [](const VertexElement* e, const VertexBuffer* vb, uint32_t bytes) {
            return e && vb && uint32_t(e->offset) + bytes <= vb->stride;
        };
        if (k0 && !fits(e0, vb0, k0 == 4 ? 16u : k0 == 3 || k0 == 5 ? 12u : 8u)) k0 = 0;
        if (k1 && !fits(e1, vb1, k1 == 4 ? 16u : 4u)) k1 = 0;
        if (k2 && !fits(e2, vb2, k2 == 4 ? 16u : k2 == 3 ? 12u : k2 == 2 ? 8u : 4u)) k2 = 0;
        if (!k0 || !k1 || !k2) {
            LOGI("movie: verts unavailable reason=raw-reg k0=%d k1=%d k2=%d fmt0=%u fmt1=%u fmt2=%u",
                 k0, k1, k2, e0 ? unsigned(e0->format) : 0, e1 ? unsigned(e1->format) : 0,
                 e2 ? unsigned(e2->format) : 0);
        } else {
            for (uint32_t v = 0; v < nv; v++) {
                float p0[4] = {0, 0, 0, 1}, p1[4] = {0, 0, 0, 1}, p2[2] = {0, 0};
                char hex1[16];
                std::snprintf(hex1, sizeof(hex1), "--------");
                const uint8_t* s0 = vb0->src + size_t(v) * vb0->stride + e0->offset;
                const uint8_t* s1 = vb1->src + size_t(v) * vb1->stride + e1->offset;
                const uint8_t* s2 = vb2->src + size_t(v) * vb2->stride + e2->offset;
                if (k0 == 4 || k0 == 3 || k0 == 5) {
                    std::memcpy(p0, s0, (k0 == 4 ? 16 : 12));
                    if (k0 == 5) { p0[3] = p0[2]; p0[2] = 0; }  // FLOAT2H: x y w
                } else {  // k0 == 2: FLOAT2, z=0, w=1
                    std::memcpy(p0, s0, 8);
                }
                if (k1 == 6 || k1 == 7) {
                    uint32_t dw;
                    std::memcpy(&dw, s1, 4);
                    std::snprintf(hex1, sizeof(hex1), "%08X", dw);
                    if (k1 == 6) {  // D3DCOLOR bytes B G R A
                        p1[0] = s1[2] / 255.0f; p1[1] = s1[1] / 255.0f;
                        p1[2] = s1[0] / 255.0f; p1[3] = s1[3] / 255.0f;
                    } else {  // R8G8B8A8_UNORM bytes R G B A
                        p1[0] = s1[0] / 255.0f; p1[1] = s1[1] / 255.0f;
                        p1[2] = s1[2] / 255.0f; p1[3] = s1[3] / 255.0f;
                    }
                } else {  // k1 == 4: FLOAT4
                    std::memcpy(p1, s1, 16);
                }
                std::memcpy(p2, s2, k2 == 1 ? 4 : 8);
                LOGI("movie: verts [%u] path=raw v0=(%.4f,%.4f,%.4f,%.4f) v1=(%.4f,%.4f,%.4f,%.4f) v1hex=%s v2=(%.4f,%.4f)",
                     v, double(p0[0]), double(p0[1]), double(p0[2]), double(p0[3]),
                     double(p1[0]), double(p1[1]), double(p1[2]), double(p1[3]), hex1,
                     double(p2[0]), double(p2[1]));
            }
        }
    }
    // constants the shaders read for this draw, logged even when the verts
    // are unreadable: c96/c97 are s.vsc[96]/s.vsc[97] — the VC cbuffer is
    // uploaded with Constants(s.vsc.data(), sizeof(s.vsc)), so the shader
    // reads exactly these values (oPos.xyz = v0.xyz*c[96] + c[97]).
    // fogp = c.fog: start/end/density/mode (mode 1=EXP, 2=EXP2, 3=LINEAR;
    // all zero = fog off, FillFogConstants left c{} zeroed). fogcolor =
    // c.fog_color RGBA. misc = c.misc: alpha ref 0-255, alpha func index
    // (7=ALWAYS), shadow func index, specular 0/1.
    LOGI("movie: consts c96=(%.4f,%.4f,%.4f,%.4f) c97=(%.4f,%.4f,%.4f,%.4f) fogp=(%.4f,%.4f,%.4f,%.4f) fogcolor=(%.4f,%.4f,%.4f,%.4f) misc=(%.4f,%.4f,%.4f,%.4f)",
         double(s.vsc[96][0]), double(s.vsc[96][1]), double(s.vsc[96][2]), double(s.vsc[96][3]),
         double(s.vsc[97][0]), double(s.vsc[97][1]), double(s.vsc[97][2]), double(s.vsc[97][3]),
         double(c.fog[0]), double(c.fog[1]), double(c.fog[2]), double(c.fog[3]),
         double(c.fog_color[0]), double(c.fog_color[1]), double(c.fog_color[2]), double(c.fog_color[3]),
         double(c.misc[0]), double(c.misc[1]), double(c.misc[2]), double(c.misc[3]));
}

// v13 diagnostic: raw s.vsc slots at the first movie draw of the session,
// once per session (same static-bool pattern as DumpMovieVerts above).
// The v12 log proved the movie quad collapses because c96=(0,0,16777215,1)
// and c97=(0,0,0,0): oPos.xyz = v0.xyz*c[96] + c[97] = (0,0,0) on all 4
// verts. The movie VS's c0/c1 come from the shader declaration's `def`s,
// and the host may load declaration constants 96 slots low (D3D register
// + 96 is the hardware numbering in state.h, but ParseDeclaration stores
// the raw register in vs.constants and LoadVertexProgramHandle loads it
// with LoadVertexConstants(reg, ...) with no bias). If so, the defs land
// in vsc[0]/vsc[1] while the shader reads vsc[96]/vsc[97]. This dump
// decides it by number: vsc[0]=(1,1,1,1) and vsc[1]=(0,0,0,0) proves the
// off-by-96; anything else in vsc[0] rules it out. vsc[58]/vsc[59] are the
// SDK viewport constants (sanity: scale ~320/-240, z ~16777215); vsc[94..99]
// is the neighbourhood of c96/c97 as the shader reads them.
static void DumpMovieVsc(const State& s) {
    static bool dumped = false;
    if (dumped) return;
    dumped = true;
    for (int i = 0; i < 8; i++)
        LOGI("movie: vsc [%d]=(%.4f,%.4f,%.4f,%.4f)", i,
             double(s.vsc[i][0]), double(s.vsc[i][1]), double(s.vsc[i][2]), double(s.vsc[i][3]));
    LOGI("movie: vsc [58]=(%.4f,%.4f,%.4f,%.4f)",
         double(s.vsc[58][0]), double(s.vsc[58][1]), double(s.vsc[58][2]), double(s.vsc[58][3]));
    LOGI("movie: vsc [59]=(%.4f,%.4f,%.4f,%.4f)",
         double(s.vsc[59][0]), double(s.vsc[59][1]), double(s.vsc[59][2]), double(s.vsc[59][3]));
    for (int i = 94; i < 100; i++)
        LOGI("movie: vsc [%d]=(%.4f,%.4f,%.4f,%.4f)", i,
             double(s.vsc[i][0]), double(s.vsc[i][1]), double(s.vsc[i][2]), double(s.vsc[i][3]));
}

// v7 diagnostic: hex head of a byte buffer for the log (16 bytes -> 32 chars).
static void HexHead(const uint8_t* p, size_t len, char* out) {
    size_t n = len < 16 ? len : 16;
    for (size_t i = 0; i < n; i++) std::snprintf(out + i * 2, 3, "%02X", p[i]);
    out[n * 2] = 0;
}

// v7 diagnostic: draw order within the current present (Draw() counts,
// Present() reports the total when the movie quad was drawn). Reset when
// presents_ advances.
static uint64_t g_draws_seen_present = 0;
static uint32_t g_draws_this_present = 0;
static bool g_movie_in_present = false;
// v8: guest address of the last movie quad drawn (set in Draw() with
// g_movie_in_present); Present() uses it for the per-address present gate.
static uint32_t g_last_movie_addr = 0;
// v10: a pair sample was already logged in this present (Draw() resets it
// together with g_movie_in_present when presents_ advances).
static bool g_movie_pair_done = false;

void VulkanBackend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                  const uint32_t* colours) {
    Transition(tx.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px, decoded;
    bool bc = fi.compressed && !tx.decode;
    uint32_t block = fi.host == Host::BC1 ? 8 : 16;
    for (uint32_t f = 0; f < faces; f++)
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            // v7 diagnostic: the decoded frame's stats decide decode vs downstream.
            // A8R8G8B8 (fmt 0x06): px is BGRA, pitch bytes per row. Sampled every
            // 4th texel — plenty for a mean, cheap enough to run per new frame.
            if (d.width == 1024 && d.height == 512 && l == 0 && f == 0 && pitch >= 4 && !px.empty()) {
                uint32_t rows = std::min(d.height, uint32_t(px.size() / pitch));
                uint64_t sr = 0, sg = 0, sb = 0, n = 0, black = 0;
                for (uint32_t y = 0; y < rows; y += 4)
                    for (uint32_t x = 0; x < d.width; x += 4) {
                        const uint8_t* t = &px[size_t(y) * pitch + size_t(x) * 4];
                        uint32_t b = t[0], g = t[1], r = t[2];
                        sr += r; sg += g; sb += b; n++;
                        if ((299 * r + 587 * g + 114 * b) / 1000 < 8) black++;
                    }
                if (n) {
                    char head[33];
                    HexHead(px.data(), px.size(), head);
                    // v8: was LOG_FIRST(4) — died in the intro's first 0.12 s.
                    // Per-address sample + 2 s throttle, so the menu texture
                    // (82BA3080) and late intro frames are logged.
                    if (SampleMovieAddr(d.data, kMovieDecoded))
                        LOGI("movie: decoded data=%08X meanR=%.0f meanG=%.0f meanB=%.0f black=%.2f head=%s",
                             d.data, double(sr) / double(n), double(sg) / double(n), double(sb) / double(n),
                             double(black) / double(n), head);
                }
            }
            uint32_t mw = std::max(tx.img.w >> l, 1u), mh = std::max(tx.img.h >> l, 1u), md = std::max(tx.img.d >> l, 1u);
            const std::vector<uint8_t>* src = &px;
            if (tx.decode) {
                DecodeDxt(fi.host, px, pitch, mw, mh, md, decoded);
                pitch = mw * 4;
                src = &decoded;
            }
            // rows as Vulkan reads them packed: block rows for DXT, texel rows else
            uint32_t row = bc ? std::max(1u, (mw + 3) / 4) * block : mw * 4;
            uint32_t rows = bc ? std::max(1u, (mh + 3) / 4) : mh;
            size_t src_rows = pitch ? src->size() / pitch / md : 0;
            Alloc a = Upload(VkDeviceSize(row) * rows * md, 16);
            if (!a.cpu) continue;
            for (uint32_t z = 0; z < md; z++)
                for (uint32_t y = 0; y < rows; y++) {
                    uint8_t* dst = a.cpu + (size_t(z) * rows + y) * row;
                    if (y < src_rows) std::memcpy(dst, &(*src)[(size_t(z) * src_rows + y) * pitch], std::min(pitch, row));
                    else std::memset(dst, 0, row);
                }
            VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, l, f, 1}, {0, 0, 0}, {mw, mh, md}};
            vkCmdCopyBufferToImage(Cb(), a.buf, tx.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        }
    Transition(tx.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

VkImageView VulkanBackend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                            DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    Tex& tx = textures_[key];
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return VK_NULL_HANDLE;
    Tex& t = textures_[key];
    if (t.frame != presents_ + 1 || !same || t.palette != palette.hash) {
        t.frame = presents_ + 1;
        t.palette = palette.hash;
        uint64_t sig = MemSig(d.data, TotalSize(d)) ^ DirtyEpoch(d.data) ^ palette.hash;
        if (sig != t.sig || !same) {
            t.sig = sig;
            // v4 branch-B diagnostic: log the first uploads of the movie texture
            // with the content signature, so the device log proves fresh frames
            // arrive in the texture's memory. v7: first upload per distinct guest
            // address (the LOG_FIRST(4) cap died in the intro; the menu movie at
            // another address was invisible).
            if (d.width == 1024 && d.height == 512) {
                if (FirstMovieAddr(d.data, 1))
                    LOGI("movie: guest upload data=%08X sig=%016llX", d.data, (unsigned long long)sig);
                // v7: the raw guest bytes' mean + head, next to the decoded stats
                // above: decoded ~0 with raw high proves DecodeLevel destroys the
                // frame; both ~0 means the CRI wrote black.
                const uint8_t* raw = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
                size_t total = TotalSize(d);
                if (raw && total) {
                    uint64_t sum = 0, cnt = 0;
                    for (size_t i = 0; i < total; i += 16) { sum += raw[i]; cnt++; }
                    char head[33];
                    HexHead(raw, total, head);
                    // v8: was LOG_FIRST(4) — same intro-cap death as `decoded`.
                    if (SampleMovieAddr(d.data, kMovieRaw))
                        LOGI("movie: guest raw data=%08X mean=%.0f head=%s img=%016llX view=%016llX",
                             d.data, cnt ? double(sum) / double(cnt) : 0.0, head,
                             (unsigned long long)(uintptr_t)t.img.image,
                             (unsigned long long)(uintptr_t)t.img.view);
                }
            }
            UploadTexture(t, d, fi, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), palette.va ? palette.colours : nullptr);
        }
    }
    Transition(t.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    stages.fmt[stage] = t.fmt;
    stages.levels[stage] = t.levels;
    return t.img.view;
}

VkImageView VulkanBackend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    info = {};
    stages.rt[stage] = false;
    stages.gw[stage] = 0;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    stages.fmt[stage] = kBgra;
    stages.levels[stage] = 1;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) {
        // v4 branch-B diagnostic: a stage whose texture cannot be described reads black.
        LOG_FIRST(4, "movie: bind stage=%d describe failed header=%08X", stage, s.textures[size_t(stage)]);
        return VK_NULL_HANDLE;
    }
    const FormatInfo& fi = Format(d.format);
    // v19: remember the stage's guest texture identity for `ghost: draw`
    // (Draw() only sees stages.info/view — the TextureDesc lives here).
    stages.tex_addr[stage] = d.data;
    stages.tex_w[stage] = d.width;
    stages.tex_h[stage] = d.height;
    info.kind = TextureKind(d);
    info.rect = d.linear;
    auto tit = targets_.find(TargetMapKey(d.data, fi.depth));
    // v4 branch-B diagnostic: the movie texture is the 1024x512 POT surface the CRI
    // copy fills each new frame (640x480 frame). Log how it binds — as a render
    // target (with the target's guest size) or as a guest texture — so the device
    // log proves where the decoded frame goes.
    if (d.width == 1024 && d.height == 512) {
        const bool as_target = tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed;
        // v7: first bind per distinct guest address + linear/pitch/levels.
        // linear=1 would revive the `rect` UV-division hypothesis (v7 video
        // report §5); linear=0 kills it with one line.
        if (FirstMovieAddr(d.data, 0))
            LOGI("movie: bind stage=%d data=%08X fmt=0x%02X %ux%u depth=%d cube=%d target=%d target_gw=%u target_gh=%u as_target=%d linear=%d pitch=%u levels=%u",
                 stage, d.data, d.format, d.width, d.height, d.depth, int(d.cube), tit != targets_.end(),
                 tit != targets_.end() ? tit->second.gw : 0, tit != targets_.end() ? tit->second.gh : 0, int(as_target),
                 int(d.linear), d.pitch, d.levels);
        if (stage == 0 && !as_target) { stages.movie0 = true; stages.movie0_addr = d.data; }
    }
    if (tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed)
        return BindTargetTexture(s, stage, d, tit->second, true, stages);
    return BindGuestTexture(s, stage, d, fi, stages);
}

bool VulkanBackend::BindStageTextures(const State& s, DrawTextures& stages) {
    for (int i = 0; i < 4; i++) stages.view[i] = BindTexture(s, i, stages);
    // a stage without a texture reads a black one of its kind
    for (int i = 0; i < 4; i++) {
        if (stages.view[i]) continue;
        uint8_t kind = stages.info[i].kind;
        stages.view[i] = dummy_[kind == kTex3D ? 1 : kind == kTexCube ? 2 : 0].view;
        if (stages.info[i].shadow) stages.info[i].shadow = 0;
    }
    return true;
}

constexpr float kDepth24Max = 16777215.0f;

void VulkanBackend::KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k) {
    k.zen = s.rs[kRsZEnable] != 0;
    if (k.zen) {
        k.zwrite = SimpleState(s, kMZWriteEnable) != 0;
        k.zfunc = SimpleState(s, kMZFunc);
    }
    k.sten = s.rs[kRsStencilEnable] != 0;
    if (k.sten) {
        k.sfunc = SimpleState(s, kMStencilFunc);
        k.smask = SimpleState(s, kMStencilMask) & 0xFF;
        k.swmask = SimpleState(s, kMStencilWriteMask) & 0xFF;
        k.sfail = s.rs[kRsStencilFail];
        k.szfail = SimpleState(s, kMStencilZFail);
        k.spass = SimpleState(s, kMStencilPass);
    }
    if (a.topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable)) {
        k.zbias = int32_t(std::lround(Bits(SimpleState(s, kMDepthOffset)) * kDepth24Max / s.zscale));
        k.zslope = Bits(SimpleState(s, kMSlopeScale)) * (draw_ds_ ? float(draw_ds_->w) / draw_ds_->gw : 1.0f);
    }
}

void VulkanBackend::BuildPipelineKey(const State& s, const Assembled& a, const DrawShaders& sh, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = sh.vh;
    k.ps = sh.ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++)
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    k.buffers = a.buffer_count;
    for (uint32_t i = 0; i < a.buffer_count; i++) k.strides[i] = a.buffers[i].stride;
    k.topo = uint32_t(a.topology) | (a.strip ? 0x10 : 0);
    k.has_rt = draw_rt_ != nullptr;
    k.has_ds = draw_ds_ != nullptr;
    k.rtfmt = draw_rt_ ? uint32_t(draw_rt_->img.fmt) : 0;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, k);
    KeyRasterizer(s, a, k);
}

// the glow's last step: a render target at most half the frame's width added (blend ONE onto the frame) over a
// full size target. BLOOM off skips it, the glow passes before it then go unseen. A composite done any other way
// (one pass mixing both, alpha blended) is left alone, so the frame never goes black for it
bool VulkanBackend::GlowComposite(const State& s, const DrawTextures& stages) const {
    constexpr uint32_t kBlendOne = 1;
    if (!draw_rt_ || draw_rt_->gw < guest_w_ || !SimpleState(s, kMBlendEnable) || SimpleState(s, kMDestBlend) != kBlendOne)
        return false;
    for (int i = 0; i < 4; i++) {
        if (!stages.gw[i] || stages.gw[i] * 2 > draw_rt_->gw) continue;
        // each kind once in the log, to tell what it took
        static std::set<uint64_t> seen;
        uint64_t kind = uint64_t(stages.gw[i]) << 32 | SimpleState(s, kMSrcBlend) << 16 | draw_rt_->gw;
        if (seen.size() < 16 && seen.insert(kind).second)
            LOGR("vulkan: bloom off skips %u wide onto %u wide, src blend %u", stages.gw[i], draw_rt_->gw,
                 SimpleState(s, kMSrcBlend));
        return true;
    }
    return false;
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    DiagWindowTick();  // v23: re-arm the time-windowed diagnostic budgets
    // v7 diagnostic: this draw's index within the current present (resets when
    // presents_ advances). Present() reports the total when the movie was drawn.
    if (presents_ != g_draws_seen_present) {
        g_draws_seen_present = presents_;
        g_draws_this_present = 0;
        g_movie_in_present = false;
        g_movie_pair_done = false;
    }
    uint32_t my_draw = g_draws_this_present++;
    if (DepthCopy(s)) return;
    Assembled& a = asm_;
    if (!Assemble(s, prim, start, count, indices, a)) return;

    // the targets, CPU writes to them first
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h)) ds = nullptr;
    if (!rt && !ds) return;
    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
    draw_rt_ = rt;
    draw_ds_ = ds;

    DrawShaders sh = ClassifyShaders(s, a);
    if (sh.prog) EnsureProgramHash(s);
    sh.vkey = VertexKey(s, a, sh);
    EnsureVertexShader(s, a, sh);

    DrawTextures stages;
    if (!BindStageTextures(s, stages) || !draw_rt_ && !draw_ds_) return;
    if (!game::Opt().bloom && GlowComposite(s, stages)) {
        // v8: was LOG_FIRST(4); per-address sample + 2 s throttle.
        if (stages.movie0 && SampleMovieAddr(stages.movie0_addr, kMovieDrawSkip))
            LOGI("movie: draw skipped glow=1 draw=%u", my_draw);
        return;
    }
    PixelKey pk = MakePixelKey(s, stages.info);
    sh.pkey = Hash(&pk, sizeof(pk));
    EnsurePixelShader(pk, sh);
    if (!sh.vs || !sh.ps) {
        // v8: was LOG_FIRST(4); per-address sample + 2 s throttle.
        if (stages.movie0 && SampleMovieAddr(stages.movie0_addr, kMovieDrawSkip))
            LOGI("movie: draw skipped shader=1 draw=%u", my_draw);
        return;
    }

    PsoKey k;
    BuildPipelineKey(s, a, sh, k);
    VkPipeline pipe = EnsurePipeline(k, sh.vs, sh.ps);
    // v7 diagnostic: the movie quad's draw state — shader hashes, stage-0 sampler
    // states, viewport/scissor, and this draw's index in the present. pipe=0 means
    // the pipeline was rejected and the draw is skipped (reSOT rule). The total
    // draws of the present are in `movie: present draws=` (Present()).
    // v10: flags only here — the `movie: draw` line itself moved after Set()
    // (below) so it can carry the descriptor set handle; a pipe==0 draw still
    // sets the flags and returns before Set(), so it no longer logs a draw line.
    if (stages.movie0) {
        g_movie_in_present = true;
        g_last_movie_addr = stages.movie0_addr;
    }
    if (!pipe) return;  // Darkwatch: rejected pipeline → draw skipped, never a crash (reSOT v0.3.4)

    // everything uploaded before the rendering: a full ring flushes
    VkDeviceSize need = 2 * kUboRange + 1024;
    for (uint32_t i = 0; i < a.buffer_count; i++) need += a.buffers[i].bytes + 16;
    need += VkDeviceSize(a.index_count) * 4 + 16;
    if (need < kUploadSize / 4 && CurrentFrame().used + need > kUploadSize) Submit(true, false);
    GuestExtent size;
    SurfaceSize(draw_rt_ ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    FillSurfaceConstants(s, size, c);
    FillFogConstants(s, c);
    LogFogConstants(s);  // v23: `fog:` — the fog the shaders actually get
    LogCameraDiag();  // v24: `cam:` — the camera values behind the displaced dust
    LogEmitterDiag(s);  // v25: `emit:` — the emitter values behind the displaced dust
    FillCombinerConstants(s, c);
    FillTextureConstants(s, stages, c);
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c);
        FillLightConstants(s, sh.fk, c);
    }
    Alloc vc = Constants(s.vsc.data(), sizeof(s.vsc));
    Alloc dc = Constants(&c, sizeof(c));
    VkBuffer vbufs[16];
    VkDeviceSize voffs[16];
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc v = Upload(std::max<uint32_t>(b.bytes, 4), 16);
        if (b.src && b.bytes) std::memcpy(v.cpu, b.src, b.bytes);
        vbufs[i] = v.buf;
        voffs[i] = v.off;
    }
    Alloc ib{};
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
        ib = Upload(ibytes, 4);
        std::memcpy(ib.cpu, a.index_src, ibytes);
    }
    bool clamp = AnyStageWraps(s) && UnitTexcoords(a);
    VkSampler samplers[4];
    for (int i = 0; i < 4; i++) samplers[i] = StageSampler(s, i, stages, clamp);
    VkDescriptorSet set = Set(stages.view, samplers);

    // v10 diagnostic: the draw's full state, same fields for the movie quad and
    // for the first working quad of the same present, so the log decides the
    // §6.5 table by number. Logged after Set() so the descriptor set handle is
    // in the line (pipe is always 1 here — a pipe==0 draw returned above).
    // Field sources (all verified against the real structs): sh.prog,
    // a.pretransformed, a.topology, a.draw_count (verts), a.index_count (idx),
    // a.regs, a.decode, sh.fk.tex[0]&3, pk.ff[0][0..2], pk.tex_modes&0x1F,
    // PsoKey k.blend/k.src/k.dst/k.op/k.wmask, k.zen/k.zfunc/k.zwrite,
    // k.sten, SimpleState(s,kMAlphaTestEnable), SimpleState(s,kMAlphaRef)&0xFF,
    // CmpIndex(SimpleState(s,kMAlphaFunc)); view/set are stages.view[0]/set.
    // UVs come from MovieUvText (v10 helper above UnitTexcoords).
    if (stages.movie0 || (!stages.movie0 && g_movie_in_present && !g_movie_pair_done &&
                           stages.info[0].kind != kTexNone)) {
        const auto& t0 = s.tss[0];
        char uv[256];
        MovieUvText(a, sh.fk.tex[0] & 3, uv, sizeof(uv));
        if (stages.movie0) {
            // v11: dump the generated VS source once per session (see
            // DumpMovieVsSrc above) — the movie draw's VS is the game's
            // programmable one, and only its source shows what oT0 gets.
            DumpMovieVsSrc(s, a, sh);
            // v12: dump the movie quad's vertices and the constants the
            // shaders read for it, once per session (see DumpMovieVerts
            // above) — the VS source is innocent, so the values decide.
            DumpMovieVerts(s, a, c);
            // v13: dump the raw s.vsc slots at this same first movie draw,
            // once per session (see DumpMovieVsc above) — decides whether
            // the declaration `def`s landed 96 slots low (vsc[0]/vsc[1])
            // instead of where the shader reads them (vsc[96]/vsc[97]).
            DumpMovieVsc(s);
            // v8: was LOG_FIRST(4) — died in the intro; per-address sample +
            // 2 s throttle so the menu quad's draw state is logged.
            if (SampleMovieAddr(stages.movie0_addr, kMovieDraw))
                LOGI("movie: draw pipe=%d vhash=%016llX phash=%016llX min=%u mag=%u mip=%u addrU=%u addrV=%u vp=%d,%d,%d,%d scissor=%d draw=%u prog=%d pretrans=%d topo=%u verts=%u idx=%u regs=%04X decode=%016llX fktex0=%u ff0op=%u ff0a1=%u ff0a2=%u mode0=%u blend=%u/%u/%u/%u wmask=%x zen=%u zf=%u zw=%u sten=%u at=%u ref=%u afunc=%u view=%016llX set=%016llX %s",
                     pipe ? 1 : 0, (unsigned long long)sh.vh, (unsigned long long)sh.ph,
                     t0[kTssMinFilter], t0[kTssMagFilter], t0[kTssMipFilter], t0[kTssAddressU], t0[kTssAddressV],
                     int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
                     int(s.scissor_count), my_draw,
                     int(sh.prog), int(a.pretransformed), uint32_t(a.topology), a.draw_count, a.index_count,
                     unsigned(a.regs), (unsigned long long)a.decode,
                     sh.fk.tex[0] & 3, pk.ff[0][0], pk.ff[0][1], pk.ff[0][2], pk.tex_modes & 0x1F,
                     k.blend, k.src, k.dst, k.op, k.wmask, k.zen, k.zfunc, k.zwrite, k.sten,
                     SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaRef) & 0xFF,
                     CmpIndex(SimpleState(s, kMAlphaFunc)),
                     (unsigned long long)(uintptr_t)stages.view[0], (unsigned long long)(uintptr_t)set, uv);
        } else if (SampleMovieAddr(g_last_movie_addr, kMoviePair)) {
            // v10: first non-movie draw with a real stage-0 texture in a
            // present that drew the movie quad — the working quad to compare
            // against. One pair line per present, throttled 2 s per movie
            // address (slot 7); the flag is set only when the line logs, so a
            // throttled present retries on the next present.
            g_movie_pair_done = true;
            LOGI("movie: pair pipe=%d vhash=%016llX phash=%016llX min=%u mag=%u mip=%u addrU=%u addrV=%u vp=%d,%d,%d,%d scissor=%d draw=%u prog=%d pretrans=%d topo=%u verts=%u idx=%u regs=%04X decode=%016llX fktex0=%u ff0op=%u ff0a1=%u ff0a2=%u mode0=%u blend=%u/%u/%u/%u wmask=%x zen=%u zf=%u zw=%u sten=%u at=%u ref=%u afunc=%u view=%016llX set=%016llX %s",
                 pipe ? 1 : 0, (unsigned long long)sh.vh, (unsigned long long)sh.ph,
                 t0[kTssMinFilter], t0[kTssMagFilter], t0[kTssMipFilter], t0[kTssAddressU], t0[kTssAddressV],
                 int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
                 int(s.scissor_count), my_draw,
                 int(sh.prog), int(a.pretransformed), uint32_t(a.topology), a.draw_count, a.index_count,
                 unsigned(a.regs), (unsigned long long)a.decode,
                 sh.fk.tex[0] & 3, pk.ff[0][0], pk.ff[0][1], pk.ff[0][2], pk.tex_modes & 0x1F,
                 k.blend, k.src, k.dst, k.op, k.wmask, k.zen, k.zfunc, k.zwrite, k.sten,
                 SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaRef) & 0xFF,
                 CmpIndex(SimpleState(s, kMAlphaFunc)),
                 (unsigned long long)(uintptr_t)stages.view[0], (unsigned long long)(uintptr_t)set, uv);
        }
    }

    // v19 diagnostic: `ghost: draw` — log every draw that can put pixels
    // in the ghost region (guest coords x < 45% of the render-target
    // width, y < 50% of its height; the target is 640x480 in-game, so the
    // region is x < 288, y < 240). Pretransformed draws get a screen bbox
    // from v0 (GhostPretransBbox), intersected with the viewport; 3D draws
    // cannot get a screen bbox without running the VS, so they log as
    // background/sky candidates (no depth write) or when they sample a
    // large texture (>= 256x256) — the sky dome, a fullscreen effect quad
    // sampling the previous frame, or a big stale render target all match
    // one of those. texwh/rt name the texture at a glance: rt=1 means the
    // draw samples a render target (the previous-frame effect source).
    // Runs after Set() so pipe/view/set are final; pipe==0 draws already
    // returned above and draw nothing, so they cannot be the ghost.
    if (!s.presentation_overlay) {
        const int rx1 = int(0.45f * float(size.w));
        const int ry1 = int(0.50f * float(size.h));
        bool hit = false;
        char tail[128] = {};
        if (a.pretransformed) {
            int bx0, by0, bx1, by1;
            if (GhostPretransBbox(a, bx0, by0, bx1, by1)) {
                int vx0 = std::max(bx0, int(s.viewport.x));
                int vy0 = std::max(by0, int(s.viewport.y));
                int vx1 = std::min(bx1, int(s.viewport.x + s.viewport.w));
                int vy1 = std::min(by1, int(s.viewport.y + s.viewport.h));
                if (vx0 < rx1 && vy0 < ry1 && vx1 > 0 && vy1 > 0) {
                    hit = true;
                    std::snprintf(tail, sizeof(tail), "bbox=%d,%d,%d,%d", vx0, vy0, vx1, vy1);
                }
            }
        } else if (k.zwrite == 0 || (stages.tex_w[0] >= 256 && stages.tex_h[0] >= 256)) {
            hit = true;
            std::snprintf(tail, sizeof(tail), "3d=1");
        }
        // v20: skip the known intro/menu textures BEFORE the throttle/cap
        // accounting — they are already identified (v19 log) and would eat
        // the budget again before gameplay starts. A NEW overlay in
        // gameplay will show under its own address.
        if (hit) {
            uint32_t t0 = stages.tex_addr[0];
            if (t0 == 0x82EA3080u || t0 == 0x82BA3080u || t0 == 0x82EE3080u || t0 == 0x82FC4100u)
                hit = false;
        }
        if (hit && SampleGhost(stages.tex_addr[0], sh.vh))
            LOGI("ghost: draw tex=%016llX view=%016llX texwh=%ux%u rt=%u vhash=%016llX phash=%016llX blend=%u/%u/%u/%u wmask=%x zen=%u zf=%u zw=%u vp=%d,%d,%d,%d scissor=%d draw=%u pretrans=%d %s",
                 (unsigned long long)stages.tex_addr[0], (unsigned long long)(uintptr_t)stages.view[0],
                 stages.tex_w[0], stages.tex_h[0], stages.rt[0] ? 1u : 0u,
                 (unsigned long long)sh.vh, (unsigned long long)sh.ph,
                 k.blend, k.src, k.dst, k.op, k.wmask, k.zen, k.zfunc, k.zwrite,
                 int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
                 int(s.scissor_count), my_draw, int(a.pretransformed), tail);
    }

    // v28: skip decision for first-person aim, computed once here and used
    // by the `aim: draw` log line below (so the log shows per-draw whether
    // it was skipped and by which rule) and by the skip after diagnostics.
    // NP is the v27 near-plane rule (AimNearPlaneSkip, unchanged); BB is
    // the v28 degenerate-bbox rule: a 3D, non-pretransformed draw with a
    // regular texture (rt==0, never a render target) whose Ghost3dBbox
    // extends more than 2000px beyond the 640x480 guest viewport
    // (x1 < -2000 || y1 < -2000 || x2 > 2640 || y2 > 2480). The v27 test
    // proved the near-plane rule fires (3807 draws) but misses the white
    // stain, whose draws carry huge/degenerate bboxes; this rule targets
    // that observed symptom directly. Skip if EITHER rule returns true.
    bool aim_skip_np = false, aim_skip_bb = false;
    if (input::AimHeld() &&
        darkwatch::view::Snapshot(0).camera_mode == darkwatch::view::CameraMode::FirstPerson &&
        !a.pretransformed && a.vertex_count) {
        aim_skip_np = AimNearPlaneSkip(s, a);
        if (!stages.rt[0]) {
            int bx0, by0, bx1, by1;
            if (Ghost3dBbox(s, a, bx0, by0, bx1, by1)) {
                if (bx0 < -2000 || by0 < -2000 || bx1 > 2640 || by1 > 2480)
                    aim_skip_bb = true;
            }
        }
    }

    // v23 diagnostic: `aim: draw` — while the Sight (aim) button is held,
    // log the draws the ghost region misses: (a) pretransformed draws with
    // a large screen bbox (the pale surface fills ~60% of the screen,
    // bottom-left, y > 50%, outside the ghost region x<45%/y<50%) and
    // (b) pretransformed draws in the sky band (y < 50%) across the full
    // width (the flat red splats floating in the sky), plus (c) 3D
    // candidates by the same rule as ghost (no depth write or a large
    // texture) — a 3D draw has no screen bbox without running the VS.
    // Same line format as `ghost: draw` so the next analysis parses it
    // identically. Own budget (300 per 60 s window, same 1 s per
    // (texture, VS hash) throttle) and the v20 exclusion of the 4
    // intro/menu textures. Only while aim is held (input::AimHeld()).
    // Nothing here changes rendering: logging only.
    if (input::AimHeld() && !s.presentation_overlay) {
        const int ay1 = int(0.50f * float(size.h));
        bool ahit = false;
        char atail[160] = {};
        if (a.pretransformed) {
            int bx0, by0, bx1, by1;
            if (GhostPretransBbox(a, bx0, by0, bx1, by1)) {
                int vx0 = std::max(bx0, int(s.viewport.x));
                int vy0 = std::max(by0, int(s.viewport.y));
                int vx1 = std::min(bx1, int(s.viewport.x + s.viewport.w));
                int vy1 = std::min(by1, int(s.viewport.y + s.viewport.h));
                const int w = vx1 - vx0, h = vy1 - vy0;
                // (a) large area: >= 25% of the screen; (b) sky band, at
                // least 32 guest px wide (the splats are ~6-13% of width).
                if ((w > 0 && h > 0 && int64_t(w) * h >= int64_t(size.w) * size.h / 4) ||
                    (vy0 < ay1 && w >= 32 && h > 0)) {
                    ahit = true;
                    std::snprintf(atail, sizeof(atail), "bbox=%d,%d,%d,%d", vx0, vy0, vx1, vy1);
                }
            }
        } else if (k.zwrite == 0 || (stages.tex_w[0] >= 256 && stages.tex_h[0] >= 256)) {
            ahit = true;
            std::snprintf(atail, sizeof(atail), "3d=1");
        }
        if (ahit) {
            uint32_t t0 = stages.tex_addr[0];
            if (t0 == 0x82EA3080u || t0 == 0x82BA3080u || t0 == 0x82EE3080u || t0 == 0x82FC4100u)
                ahit = false;
        }
        if (ahit && SampleAim(stages.tex_addr[0], sh.vh)) {
            // v25: 3D draws get their screen bbox too (Ghost3dBbox projects the
            // vertices through world*view*projection on the CPU). Pretransformed
            // draws already carry bbox= in atail from the rule above; without
            // this the white stain — a 3D object in the foreground — could never
            // be identified by position. Computed only for logged lines.
            if (!a.pretransformed) {
                int gx0, gy0, gx1, gy1;
                if (Ghost3dBbox(s, a, gx0, gy0, gx1, gy1))
                    std::snprintf(atail, sizeof(atail), "3d=1 bbox=%d,%d,%d,%d", gx0, gy0, gx1, gy1);
            }
            // v28: append the skip decision to the log line so the next log
            // shows per-draw whether it was skipped and by which rule.
            {
                const char* sk = aim_skip_np ? (aim_skip_bb ? "NP+BB" : "NP")
                                             : (aim_skip_bb ? "BB" : "-");
                size_t alen = std::strlen(atail);
                std::snprintf(atail + alen, sizeof(atail) - alen, " skip=%s", sk);
            }
            LOGI("aim: draw tex=%016llX view=%016llX texwh=%ux%u rt=%u vhash=%016llX phash=%016llX blend=%u/%u/%u/%u wmask=%x zen=%u zf=%u zw=%u vp=%d,%d,%d,%d scissor=%d draw=%u pretrans=%d %s",
                 (unsigned long long)stages.tex_addr[0], (unsigned long long)(uintptr_t)stages.view[0],
                 stages.tex_w[0], stages.tex_h[0], stages.rt[0] ? 1u : 0u,
                 (unsigned long long)sh.vh, (unsigned long long)sh.ph,
                 k.blend, k.src, k.dst, k.op, k.wmask, k.zen, k.zfunc, k.zwrite,
                 int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
                 int(s.scissor_count), my_draw, int(a.pretransformed), atail);
        }
    }

    // v21 diagnostic: `effect: draw` — the D955F world effect (v20 log: it
    // samples the previous frame's 640x480 render targets with vhash
    // A55F7ED6792FDB7C). The target's frame index decides staleness; the
    // deferred `effect: target` line (Present()) reports what the target
    // actually contains. Runs regardless of presentation_overlay (the hash
    // alone identifies the effect); fb=1 means the sampled target IS the
    // current backbuffer (a feedback draw).
    if (stages.rt[0] && stages.tgt[0] && sh.vh == kEffectVHash) {
        Target& tgt = *stages.tgt[0];
        uint64_t tf = tgt.frame;
        long long stale = (tf == ~0ull) ? -1 : (long long)presents_ - (long long)tf;
        DumpEffectShaders(s, a, sh, pk);
        if (SampleEffectAddr(stages.tex_addr[0])) {
            char uv[256];
            MovieUvText(a, sh.fk.tex[0] & 3, uv, sizeof(uv));
            LOGI("effect: draw tex=%08X texwh=%ux%u tgtframe=%llu presents=%llu stale=%lld fb=%d draw=%u vp=%d,%d,%d,%d blend=%u/%u/%u/%u zen=%u zf=%u zw=%u %s",
                 stages.tex_addr[0], stages.tex_w[0], stages.tex_h[0],
                 (unsigned long long)tf, (unsigned long long)presents_, stale,
                 int(stages.tgt[0] == draw_rt_), my_draw,
                 int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
                 k.blend, k.src, k.dst, k.op, k.zen, k.zfunc, k.zwrite, uv);
            g_effect_target_addr = stages.tex_addr[0];
            g_effect_target_pending = true;
        }
    }

    // v22: factor 0 — the user chose to DISABLE the effect entirely. The
    // stain is the effect working as the game asked (session-16 log: the
    // target is the correct previous frame, the shader is the game's own);
    // a 0.5 attenuation was first approved, then he changed it to 0 before
    // the build. The draw is skipped here, after all diagnostics ran and
    // before BeginRender, so it contributes nothing to the frame and the
    // stain is gone completely. Gated on BOTH hashes (vhash + phash) so no
    // other draw is affected; the PS source itself is untouched, so phash
    // stays CBAC679C6BE40124 and the v21 diagnostics keep identifying the
    // pair. `effect: attenuated 0` fires once per session on the first
    // skipped draw, proving the shipped build has the disable active.
    if (sh.vh == kEffectVHash && sh.ph == kEffectPHash) {
        static bool attenuated_logged = false;
        if (!attenuated_logged) {
            attenuated_logged = true;
            LOGI("effect: attenuated 0");
        }
        return;
    }

    // v27: the white stain (see AimNearPlaneSkip above). While aiming in
    // first person, log the aim camera once per second (`aimcam:`, proof
    // line) and skip large 3D draws that straddle the near plane. The skip
    // is after all diagnostics (so `aim: draw` still logs the draw) and
    // before BeginRender (so it contributes nothing to the frame). First
    // person only; third-person rendering is untouched, and the viewmodel
    // is preserved by the size test in AimNearPlaneSkip.
    if (input::AimHeld() &&
        darkwatch::view::Snapshot(0).camera_mode == darkwatch::view::CameraMode::FirstPerson) {
        static std::chrono::steady_clock::time_point aimcam_last{};
        const auto aimcam_now = std::chrono::steady_clock::now();
        if (aimcam_now - aimcam_last >= std::chrono::seconds(1)) {
            aimcam_last = aimcam_now;
            float eye[3], fwd[3], near_plane = 0.3f;
            AimCamParams(s, eye, fwd, near_plane);
            LOGI("aimcam: eye=(%.4g,%.4g,%.4g) fwd=(%.4g,%.4g,%.4g) near=%.4g skip=%u bboxskip=%u",
                 eye[0], eye[1], eye[2], fwd[0], fwd[1], fwd[2], near_plane,
                 unsigned(g_aimcam_skipped), unsigned(g_aimcam_bboxskip));
        }
        if (!a.pretransformed && (aim_skip_np || aim_skip_bb)) {
            if (aim_skip_np) g_aimcam_skipped++;
            if (aim_skip_bb) g_aimcam_bboxskip++;
            return;
        }
    }

    // the rendering
    BeginRender(draw_rt_ ? &draw_rt_->img : nullptr, draw_ds_ ? &draw_ds_->img : nullptr);
    if (draw_rt_) { draw_rt_->drawn = true; draw_rt_->frame = presents_; }  // v21: last present drawn into
    if (draw_ds_) { draw_ds_->drawn = true; draw_ds_->frame = presents_; }
    vkCmdBindPipeline(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    BindSet(set, vc.off, dc.off);
    Target& bt = draw_rt_ ? *draw_rt_ : *draw_ds_;
    float W = float(bt.w), H = float(bt.h);
    SetViewport(0, 0, W, H);
    float sc = W / size.w;
    int32_t x0 = int32_t(s.viewport.x * sc), y0 = int32_t(s.viewport.y * sc);
    int32_t x1 = int32_t((s.viewport.x + s.viewport.w) * sc), y1 = int32_t((s.viewport.y + s.viewport.h) * sc);
    if (s.scissor_count) {
        x0 = std::max(x0, int32_t(s.scissors[0] * sc));
        y0 = std::max(y0, int32_t(s.scissors[1] * sc));
        x1 = std::min(x1, int32_t(s.scissors[2] * sc));
        y1 = std::min(y1, int32_t(s.scissors[3] * sc));
    }
    SetScissor(std::clamp(x0, 0, int32_t(W)), std::clamp(y0, 0, int32_t(H)), std::clamp(x1, 0, int32_t(W)),
               std::clamp(y1, 0, int32_t(H)));
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    vkCmdSetBlendConstants(Cb(), bf);
    vkCmdSetStencilReference(Cb(), VK_STENCIL_FACE_FRONT_AND_BACK, SimpleState(s, kMStencilRef) & 0xFF);
    if (a.buffer_count) vkCmdBindVertexBuffers(Cb(), 0, a.buffer_count, vbufs, voffs);
    if (a.index_count) {
        vkCmdBindIndexBuffer(Cb(), ib.buf, ib.off, a.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(Cb(), a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        vkCmdDraw(Cb(), a.draw_count, 1, 0, 0);
    }
}

VkRect2D ScaledRect(const Target& t, int x0, int y0, int x1, int y1) {
    float sc = float(t.w) / t.gw;
    int32_t l = std::clamp(int32_t(x0 * sc), 0, int32_t(t.w)), tp = std::clamp(int32_t(y0 * sc), 0, int32_t(t.h));
    int32_t r = std::clamp(int32_t(x1 * sc), 0, int32_t(t.w)), b = std::clamp(int32_t(y1 * sc), 0, int32_t(t.h));
    return {{l, tp}, {uint32_t(std::max(r - l, 0)), uint32_t(std::max(b - tp, 0))}};
}

void VulkanBackend::ClearTarget(Target& t, const State& s, uint32_t count, const uint8_t* rects, uint32_t flags,
                                uint32_t color, float z, uint32_t stencil) {
    std::vector<VkClearRect> rs;
    auto add = [&](const VkRect2D& r) {
        if (r.extent.width && r.extent.height) rs.push_back({r, 0, 1});
    };
    if (count && rects) {
        for (uint32_t i = 0; i < count; i++) {
            int32_t r[4];
            std::memcpy(r, rects + size_t(i) * sizeof(r), sizeof(r));
            add(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        add(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    t.drawn = true;
    if (rs.empty()) return;
    VkClearAttachment ca{};
    if (t.depth) {
        ca.aspectMask = ((flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                        ((flags & kClearStencil) && t.img.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        if (!ca.aspectMask) return;
        ca.clearValue.depthStencil = {std::clamp(z, 0.0f, 1.0f), stencil & 0xFF};
        BeginRender(nullptr, &t.img);
    } else {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        Color(color, ca.clearValue.color.float32);
        BeginRender(&t.img, nullptr);
    }
    vkCmdClearAttachments(Cb(), 1, &ca, uint32_t(rs.size()), rs.data());
}

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                          float z, uint32_t stencil) {
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    for (Target* t : {rt, ds})
        if (t) ClearTarget(*t, s, count, rects, flags, color, z, stencil);
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                         uint32_t dst_points) {
    Target* src_t = FindTarget(src, false);
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "vulkan: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Target* dst_t = EnsureTarget(dst, false);
    src_t = FindTarget(src, false);
    if (!dst_t || !src_t || src_t == dst_t) return;
    Transition(src_t->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(dst_t->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    float dst_scale = float(dst_t->w) / dst_t->gw;
    bool listed = count && src_rects;
    uint32_t n = listed ? count : 1;
    std::vector<VkImageCopy> regions;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t l = 0, t = 0, r = std::min(src_t->w, dst_t->w), b = std::min(src_t->h, dst_t->h), dx = 0, dy = 0;
        if (listed) {
            GuestRect g = ReadGuestRect(src_rects, i);
            l = ScaleUnsigned(g.left, dst_scale);
            t = ScaleUnsigned(g.top, dst_scale);
            r = std::min(ScaleUnsigned(g.right, dst_scale), src_t->w);
            b = std::min(ScaleUnsigned(g.bottom, dst_scale), src_t->h);
            dx = l;
            dy = t;
            if (dst_points) {
                int32_t px, py;
                ReadGuestPoint(dst_points, i, px, py);
                dx = ScaleUnsigned(px, dst_scale);
                dy = ScaleUnsigned(py, dst_scale);
            }
        }
        if (r <= l || b <= t || dx >= dst_t->w || dy >= dst_t->h) continue;
        r = std::min(r, l + dst_t->w - dx);
        b = std::min(b, t + dst_t->h - dy);
        regions.push_back({{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           {int32_t(l), int32_t(t), 0},
                           {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           {int32_t(dx), int32_t(dy), 0},
                           {r - l, b - t, 1}});
    }
    if (!regions.empty())
        vkCmdCopyImage(Cb(), src_t->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_t->img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()), regions.data());
    dst_t->drawn = true;
}

// ---- read-backs

void VulkanBackend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn) return;
    Target& t = it->second;
    Image down;
    Image* src = CopySource(t, down);
    std::vector<uint8_t> px;
    bool ok = src && ReadBack(*src, t.gw, t.gh, px);
    Destroy(down);  // ReadBack waited for the GPU
    if (!ok) return;
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

void VulkanBackend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool VulkanBackend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint64_t done = Completed(), now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        if (finished && recent && (best < 0 || l.fence[i] > l.fence[best])) best = i;
    }
    if (best < 0) return false;
    if (l.fence[best] > l.delivered) {
        const uint8_t* p = l.rb[best].mem.map;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.gw * 4, l.gw * 4);
        l.delivered = l.fence[best];
    }
    return true;
}

void VulkanBackend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end()) return;
    Target& t = it->second;
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) {
        for (Buffer& b : l.rb) Retire(b);
        Retire(l.down);
        l = Late{};
        l.gw = t.gw;
        l.gh = t.gh;
    }
    uint32_t slot = l.next;
    if (l.fence[slot] > Completed()) return;
    Image* src = CopySource(t, l.down);
    if (!src) return;
    if (!l.rb[slot].buf && !CreateBuffer(l.rb[slot], VkDeviceSize(t.gw) * t.gh * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
        return;
    EndRender();
    VkBufferImageCopy c{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {t.gw, t.gh, 1}};
    vkCmdCopyImageToBuffer(Cb(), src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l.rb[slot].buf, 1, &c);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(Cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    l.fence[slot] = value_ + 1;  // the next Submit carries it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

// ---- present

// the swap chain made again when Android gave a new window, the size or vsync changed; the surface too when the
// window is new, lost, or could not be made last time. false: nothing to show on, the frame is dropped
bool VulkanBackend::AcquireImage(uint32_t& index) {
    if (!host::Foreground()) return false;
    if (!surface_ || surface_lost_ || host::SurfaceEpoch() != surface_epoch_) {
        if (surface_) LOGI("vulkan: new surface (%s)", surface_lost_ ? "lost" : "new window");
        DestroySwapchain();
        if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
        if (!CreateSurface()) return false;
        swap_stale_ = true;
    }
    int w, h;
    host::WindowPixels(w, h);
    if (!swap_ || swap_stale_ || uint32_t(w) != swap_extent_.width || uint32_t(h) != swap_extent_.height ||
        app::Get().vsync != vsync_) {
        if (!CreateSwapchain()) return false;
    }
    // a bounded wait: a window Android is taking away may never hand an image back
    constexpr uint64_t kAcquireTimeout = 500'000'000;
    for (int tries = 0; tries < 2; tries++) {
        VkResult r = vkAcquireNextImageKHR(dev_, swap_, kAcquireTimeout, CurrentFrame().acquire, VK_NULL_HANDLE, &index);
        // suboptimal is left alone: Android says so every frame on a turned screen, where only the compositor's
        // rotation differs, and making the chain again each frame freed images the GPU was still drawing (Mali)
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) return true;
        if (r == VK_TIMEOUT || r == VK_NOT_READY) return false;
        if (r == VK_ERROR_SURFACE_LOST_KHR) {
            surface_lost_ = true;
            return false;
        }
        if (r != VK_ERROR_OUT_OF_DATE_KHR || !CreateSwapchain()) return false;
    }
    return false;
}

void VulkanBackend::DrawFrame(Target* t, uint32_t index) {
    EndRender();
    VkCommandBuffer cb = Cb();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = swap_images_[index];
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
    // the frame letterboxed to the game's aspect over black
    float aspect = game::Aspect();
    float w = float(swap_extent_.width), h = float(swap_extent_.height);
    float vw = std::min(w, h * aspect), vh = vw / aspect;
    uint32_t filter = std::min(game::Opt().screen_filter, 8u);
    uint32_t crt = filter <= 2 ? filter : 0;
    bool fxaa = game::Opt().anti_aliasing == 1, ssaa = game::Opt().anti_aliasing == 2;
    bool post = game::Opt().hdr || fxaa;
    // opts.z: the taps a side over each screen pixel, 2 averaging SSAA's samples
    float c[24] = {0, 0, 1, 1, gamma_ ? 1.0f : 0.0f, 0, ssaa ? 2.0f : 1.0f, 1};
    c[20] = game::Opt().hdr ? 1.0f : 0.0f;
    c[21] = fxaa ? 1.0f : 0.0f;
    if (t) {
        // a texel of the frame, seconds that wrap before a float loses them, the colour look (4 vibrant on)
        using clock = std::chrono::steady_clock;
        float secs = std::fmod(std::chrono::duration<float>(clock::now().time_since_epoch()).count(), 1000.0f);
        float src[4] = {1.0f / float(t->img.w), 1.0f / float(t->img.h), secs, float(filter >= 4 ? filter - 4 : 0)};
        std::memcpy(c + 16, src, sizeof(src));
    }
    if (crt) {
        // light, then strong: the gaps' darkness, the curve, the mask's dimming, the corners' shade
        constexpr float kGap[] = {0.35f, 0.6f};
        constexpr float kCurve[] = {0.02f, 0.045f};
        constexpr float kMask[] = {0.15f, 0.3f};
        constexpr float kCorner[] = {0.1f, 0.2f};
        int k = int(crt) - 1;
        // the game's lines, as many screen pixels each as come nearest
        float per = std::max(1.0f, std::round(vh / float(guest_h_)));
        float lines = std::floor(vh / per);
        // on average a line keeps 1 - gap / 2 and the mask 1 - 2 mask / 3: that much taken back, most of it
        float kept = (1 - kGap[k] / 2) * (1 - 2 * kMask[k] / 3);
        float rest[8] = {lines, kGap[k], kCurve[k], kMask[k], kCorner[k], 1 + (1 / kept - 1) * 0.8f, 0, 0};
        std::memcpy(c + 8, rest, sizeof(rest));
    }
    Alloc cbuf = Constants(c, sizeof(c));
    const char* hlsl = filter || post ? kFilterHlsl : kBlitHlsl;
    const char* entry = crt ? "pscrt" : filter == 3 ? "pssharpen" : filter ? "pscolor" : post ? "psplain" : "psmain";
    VkPipeline pipe = t ? FullScreenPipeline(hlsl, entry, swap_fmt_, VK_FORMAT_UNDEFINED, false) : VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (pipe) {
        Transition(t->img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        const VkImageView views[4] = {t->img.view, lut_.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
        const VkSampler samplers[4] = {linear_, point_, point_, point_};
        set = Set(views, samplers);
    }
    VkRenderingAttachmentInfoKHR ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    ca.imageView = swap_views_[index];
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0, 0, 0, 1}};
    VkRenderingInfoKHR ri{VK_STRUCTURE_TYPE_RENDERING_INFO_KHR};
    ri.renderArea = {{0, 0}, swap_extent_};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    if (dynamic_) {
        begin_rendering_(cb, &ri);
    } else {
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = Pass(swap_fmt_, VK_FORMAT_UNDEFINED, true);
        bi.framebuffer = Framebuffer(swap_fmt_, VK_FORMAT_UNDEFINED, swap_views_[index], VK_NULL_HANDLE,
                                     swap_extent_.width, swap_extent_.height);
        bi.renderArea = ri.renderArea;
        bi.clearValueCount = 1;
        bi.pClearValues = &ca.clearValue;
        vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    }
    if (pipe) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        BindSet(set, cbuf.off, cbuf.off);
        SetViewport((w - vw) / 2, (h - vh) / 2, vw, vh);
        SetScissor(0, 0, int32_t(w), int32_t(h));
        vkCmdDraw(cb, 3, 1, 0, 0);
    }
    RenderUi();
    if (dynamic_)
        end_rendering_(cb);
    else
        vkCmdEndRenderPass(cb);
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = 0;
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &b);
}

void VulkanBackend::RenderUi() {
    if (!ui_) return;
    std::lock_guard lock(app::UiLock());
    ImGui_ImplVulkan_NewFrame();
    ui::NewFrame(float(swap_extent_.width), float(swap_extent_.height));
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    touch::Draw();
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), Cb());
}

void VulkanBackend::UploadGammaRamp() {
    ramp_dirty_ = false;
    Alloc a = Upload(256 * 4, 16);
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        uint8_t* p = a.cpu + i * 4;
        p[0] = ramp_[512 + i];
        p[1] = ramp_[256 + i];
        p[2] = ramp_[i];
        p[3] = 255;
        identity &= ramp_[i] == i && ramp_[256 + i] == i && ramp_[512 + i] == i;
    }
    gamma_ = !identity;
    Transition(lut_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {256, 1, 1}};
    vkCmdCopyBufferToImage(Cb(), a.buf, lut_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// the touch controls' skins as an ImGui texture; without them the controls keep their drawn icons
void VulkanBackend::UploadSkin() {
    skin_tried_ = true;
    std::vector<uint8_t> rgba;
    uint32_t w = 0, h = 0;
    if (!ui_ || !touch::LoadSkin(rgba, w, h)) return;
    constexpr VkImageUsageFlags kSampled = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!CreateImage(skin_, VK_FORMAT_R8G8B8A8_UNORM, w, h, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_2D)) return;
    Alloc a = Upload(rgba.size(), 16);
    if (!a.cpu) {
        Destroy(skin_);
        return;
    }
    std::memcpy(a.cpu, rgba.data(), rgba.size());
    Transition(skin_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(Cb(), a.buf, skin_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(skin_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    std::lock_guard lock(app::UiLock());
    VkDescriptorSet set = ImGui_ImplVulkan_AddTexture(linear_, skin_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    touch::SetSkinTexture(uint64_t(reinterpret_cast<uintptr_t>(set)));
}

void VulkanBackend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;
    constexpr size_t kTexturesKept = 1024;  // a phone has less memory than a PC: fewer kept
    constexpr uint64_t kIdleFrames = 600;
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            Retire(it->second.img);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void VulkanBackend::ApplySettings() {
    float want = app::RenderScale(guest_h_);
    if (std::fabs(want - scale_) <= 1e-4f) return;
    Submit(true, false);
    for (auto& [key, t] : targets_) {
        Retire(t.img);
        Retire(t.fb);
    }
    targets_.clear();
    draw_rt_ = draw_ds_ = nullptr;
    scale_ = want;
    LOGI("vulkan: render scale %.3f", scale_);
}

void VulkanBackend::SavePipelineCache() {
    size_t size = 0;
    if (vkGetPipelineCacheData(dev_, cache_, &size, nullptr) != VK_SUCCESS || size == cache_saved_) return;
    std::vector<char> blob(size);
    if (vkGetPipelineCacheData(dev_, cache_, &size, blob.data()) != VK_SUCCESS) return;
    std::filesystem::path p = app::ExeDir() / "shadercache" / "pipelines.bin", tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        f.write(blob.data(), std::streamsize(size));
    }
    std::error_code ec;
    std::filesystem::rename(tmp, p, ec);
    cache_saved_ = size;
}

void VulkanBackend::Present(const Surface& front) {
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (ramp_dirty_) UploadGammaRamp();
    if (!skin_tried_) UploadSkin();
    uint32_t index = 0;
    bool shown = AcquireImage(index);
    if (shown) {
        present_index_ = index;
        DrawFrame(t, index);
    }
    Submit(false, shown);
    present_value_[presents_ % (kFrames + 1)].store(value_);
    if (shown) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &swap_done_[index];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swap_;
        pi.pImageIndices = &index;
        VkResult r = vkQueuePresentKHR(queue_, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) swap_stale_ = true;
        if (r == VK_ERROR_SURFACE_LOST_KHR) surface_lost_ = true;
    }
    presents_++;
    presents_seen_.store(presents_);
    // v7 diagnostic: total draws of the present that just went out, when it drew
    // the movie quad — paired with `movie: draw ... draw=%u` (index within the
    // present) it closes the covered-by-a-later-draw hypothesis.
    // v8: was LOG_FIRST(4) — died in the intro; gated per-address (the last
    // movie texture drawn, from Draw()) + 2 s throttle, with the address on
    // the line so the present can be tied to its texture.
    if (g_movie_in_present && SampleMovieAddr(g_last_movie_addr, kMoviePresent))
        LOGI("movie: present draws=%u addr=%08X", g_draws_this_present, g_last_movie_addr);
    g_movie_in_present = false;
    frame_++;
    Frame& next = CurrentFrame();
    ResetFrame(next);
    vkResetCommandPool(dev_, next.pool, 0);
    Begin();
    ReleaseOldTextures();
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
    if (presents_ % 600 == 0) SavePipelineCache();
    dynres::Frame();
    ApplySettings();

    // v21 diagnostic: `effect: target` — read back the render target the
    // D955F effect sampled (recorded by `effect: draw` in Draw()) at guest
    // size and report its mean colour + black fraction, so the log shows
    // what the effect actually saw. Runs after Begin() (a fresh command
    // buffer, no render pass active); ReadBack submits + re-begins, the
    // same pattern Sync() already uses. Once per second, within the shared
    // 200-line effect budget. The target still holds the previous present's
    // content here: the game rendered this present into the other
    // backbuffer, so the readback is exactly what the effect sampled.
    if (g_effect_target_pending && g_effect_total < kEffectCap) {
        auto now = std::chrono::steady_clock::now();
        if (now - g_effect_target_last >= std::chrono::seconds(1)) {
            g_effect_target_last = now;
            g_effect_target_pending = false;
            auto it = targets_.find(TargetMapKey(g_effect_target_addr, false));
            if (it != targets_.end()) {
                Target& t = it->second;
                Image down;
                Image* src = CopySource(t, down);
                std::vector<uint8_t> px;
                bool ok = src && ReadBack(*src, t.gw, t.gh, px);
                Destroy(down);
                if (ok && px.size() >= size_t(t.gw) * t.gh * 4) {
                    uint64_t sr = 0, sg = 0, sb = 0, n = 0, black = 0;
                    uint32_t pitch = t.gw * 4;
                    for (uint32_t y = 0; y < t.gh; y += 4)
                        for (uint32_t x = 0; x < t.gw; x += 4) {
                            const uint8_t* c = &px[size_t(y) * pitch + size_t(x) * 4];
                            uint32_t b = c[0], g = c[1], r = c[2];
                            sr += r; sg += g; sb += b; n++;
                            if ((299 * r + 587 * g + 114 * b) / 1000 < 8) black++;
                        }
                    long long stale = (t.frame == ~0ull) ? -1 : (long long)presents_ - (long long)t.frame;
                    if (n) {
                        LOGI("effect: target tex=%08X tgtframe=%llu presents=%llu stale=%lld meanR=%.0f meanG=%.0f meanB=%.0f black=%.2f",
                             g_effect_target_addr, (unsigned long long)t.frame,
                             (unsigned long long)presents_, stale,
                             double(sr) / double(n), double(sg) / double(n), double(sb) / double(n),
                             double(black) / double(n));
                        g_effect_total++;
                    }
                }
            }
        }
    }
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void VulkanBackend::WaitGpuFrame(uint64_t n) { WaitValue(present_value_[n % (kFrames + 1)].load()); }

VulkanBackend* g_vulkan = nullptr;

}  // namespace

std::unique_ptr<Backend> CreateBackend() {
    auto backend = std::make_unique<VulkanBackend>();
    g_vulkan = backend.get();
    return backend;
}

void WaitGpuFrame(uint64_t n) {
    if (g_vulkan) g_vulkan->WaitGpuFrame(n);
}

}  // namespace gpu
