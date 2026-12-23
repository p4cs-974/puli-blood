#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant half GAIN_LUT[4] = { 0.62h, 0.86h, 1.12h, 1.48h };
constant float INV_SQRT_512 = 0.044194173824159216f;
constant float ATTN_SCALE = 0.08838834764831845f; // 128^-0.5

// ============================================================================
// 1. Load-time weight unpacking & conversion kernels (run once on GPU)
// ============================================================================

// The five trits of a byte as 2-bit codes (0 -> 3, 1 -> 0, 2 -> 1), first trit highest.
constant ushort TRITS[256] = {
    1023, 255, 511, 831, 63, 319, 895, 127, 383, 975, 207, 463, 783, 15, 271, 847,
    79, 335, 991, 223, 479, 799, 31, 287, 863, 95, 351, 1011, 243, 499, 819, 51,
    307, 883, 115, 371, 963, 195, 451, 771, 3, 259, 835, 67, 323, 979, 211, 467,
    787, 19, 275, 851, 83, 339, 1015, 247, 503, 823, 55, 311, 887, 119, 375, 967,
    199, 455, 775, 7, 263, 839, 71, 327, 983, 215, 471, 791, 23, 279, 855, 87,
    343, 1020, 252, 508, 828, 60, 316, 892, 124, 380, 972, 204, 460, 780, 12, 268,
    844, 76, 332, 988, 220, 476, 796, 28, 284, 860, 92, 348, 1008, 240, 496, 816,
    48, 304, 880, 112, 368, 960, 192, 448, 768, 0, 256, 832, 64, 320, 976, 208,
    464, 784, 16, 272, 848, 80, 336, 1012, 244, 500, 820, 52, 308, 884, 116, 372,
    964, 196, 452, 772, 4, 260, 836, 68, 324, 980, 212, 468, 788, 20, 276, 852,
    84, 340, 1021, 253, 509, 829, 61, 317, 893, 125, 381, 973, 205, 461, 781, 13,
    269, 845, 77, 333, 989, 221, 477, 797, 29, 285, 861, 93, 349, 1009, 241, 497,
    817, 49, 305, 881, 113, 369, 961, 193, 449, 769, 1, 257, 833, 65, 321, 977,
    209, 465, 785, 17, 273, 849, 81, 337, 1013, 245, 501, 821, 53, 309, 885, 117,
    373, 965, 197, 453, 773, 5, 261, 837, 69, 325, 981, 213, 469, 789, 21, 277,
    853, 85, 341, 1023, 255, 511, 831, 63, 319, 895, 127, 383, 975, 207, 463, 783,
};

// Unpack base-3 bytes (5 trits/byte) into 2-bit sign/exponent uint32 words: 16 trits always lie within 4 bytes.
// grid: (K/16, M, 1)
kernel void unpack_base3_ternary(
    device const uchar* q_raw [[buffer(0)]],
    device uint* q_out        [[buffer(1)]],
    constant uint4& p         [[buffer(2)]], // x=M, y=K
    uint2 gid                 [[thread_position_in_grid]])
{
    uint K16 = p.y >> 4;
    if (gid.y >= p.x || gid.x >= K16) return;
    uint first = gid.y * p.y + (gid.x << 4); // the largest matrix has 2^28 trits
    uint at = first / 5u, skip = first - at * 5u;
    ulong codes = ((ulong)TRITS[q_raw[at]] << 30) | ((ulong)TRITS[q_raw[at + 1]] << 20) | ((ulong)TRITS[q_raw[at + 2]] << 10) | (ulong)TRITS[q_raw[at + 3]];
    q_out[gid.y * K16 + gid.x] = rotate((uint)(codes >> (8u - 2u * skip)), 16u);
}

// Convert ternary u8 log-scales to half: 2^((s - 128) / 24)
kernel void unpack_tern_scales(
    device const uchar* s_u8 [[buffer(0)]],
    device half* s_out       [[buffer(1)]],
    constant uint4& p        [[buffer(2)]], // x=count
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= p.x) return;
    float v = exp2(((float)s_u8[gid] - 128.0f) * (1.0f / 24.0f));
    s_out[gid] = (half)v;
}

// Convert F16 array to F32
kernel void conv_f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst      [[buffer(1)]],
    constant uint4& p      [[buffer(2)]], // x=count
    uint gid               [[thread_position_in_grid]])
{
    if (gid >= p.x) return;
    dst[gid] = (float)src[gid];
}

// Convert BF16 norm weight to F32, optionally adding 1.0 for centered norms
kernel void conv_bf16_norm(
    device const ushort* src [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant uint4& p        [[buffer(2)]], // x=count, y=centered(0 or 1)
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= p.x) return;
    uint bits = ((uint)src[gid]) << 16;
    float v = as_type<float>(bits);
    dst[gid] = p.y ? (v + 1.0f) : v;
}

// ============================================================================
// 2. Token embedding (3-bit packed + 512-pt Hadamard + d + RMSNorm)
// ============================================================================

// Step A: unpack 3-bit embeddings, apply 512-pt Hadamard and d[col]
// Dispatch: grid = (N * (D/512), 1, 1) threadgroups, threads = (64, 1, 1)
kernel void embed_3bit_hadamard(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* emb_q    [[buffer(1)]], // [V, 2496]
    device const half* emb_s     [[buffer(2)]], // [V, 104]
    device const half* emb_d     [[buffer(3)]], // [6656]
    device float* out_x          [[buffer(4)]], // [N, 6656]
    constant uint4& p            [[buffer(5)]], // x=N, y=D(6656)
    uint lid                     [[thread_position_in_threadgroup]],
    uint blk                     [[threadgroup_position_in_grid]])
{
    uint D = p.y;
    uint blocks_per_tok = D >> 9; // 13
    uint tok = blk / blocks_per_tok;
    uint b = blk % blocks_per_tok;
    if (tok >= p.x) return;

    uint tid = token_ids[tok];
    // 512 elements = 64 groups of 8 elements (each 8 elements = 3 bytes in emb_q)
    // Thread lid handles triplet (b * 64 + lid)
    uint triplet = (b << 6) + lid;
    ulong q_off = (ulong)tid * (ulong)((D * 3u) >> 3) + (ulong)(triplet * 3u);
    uint y24 = (uint)emb_q[q_off] | ((uint)emb_q[q_off + 1] << 8) | ((uint)emb_q[q_off + 2] << 16);

    uint col_base = (b << 9) + (lid << 3);
    float s_val = (float)emb_s[(ulong)tid * (ulong)(D >> 6) + (ulong)(col_base >> 6)];

    threadgroup float z[512];
    for (uint k = 0; k < 8u; k++) {
        uint code = (y24 >> (3u * k)) & 7u;
        z[(lid << 3) + k] = ((float)code - 3.5f) * s_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 512-pt Radix-8 Hadamard (3 stages, identical to rot512)
    float v[8];
    #define R8_EMB for (uint h = 4u; h; h >>= 1u) \
        for (uint k = 0u; k < 8u; k++) \
            if (!(k & h)) { float a = v[k], b2 = v[k + h]; v[k] = a + b2; v[k + h] = a - b2; }

    for (uint k = 0u; k < 8u; k++) v[k] = z[lid + 64u * k];
    R8_EMB
    for (uint k = 0u; k < 8u; k++) z[lid + 64u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o = (lid / 8u) * 64u + (lid % 8u);
    for (uint k = 0u; k < 8u; k++) v[k] = z[o + 8u * k];
    R8_EMB
    for (uint k = 0u; k < 8u; k++) z[o + 8u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 8u; k++) v[k] = z[lid * 8u + k];
    R8_EMB
    for (uint k = 0u; k < 8u; k++) {
        uint j = lid * 8u + k;
        uint col = (b << 9) + j;
        out_x[(ulong)tok * (ulong)D + (ulong)col] = (v[k] * INV_SQRT_512) * (float)emb_d[col];
    }
    #undef R8_EMB
}

// ============================================================================
// 3. RMSNorm (plain, weighted, and fused post-norm + residual add)
// ============================================================================

// Dispatch: grid = (N, 1, 1) threadgroups, threads = (256 or 1024, 1, 1)
kernel void rms_norm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y       [[buffer(2)]],
    constant uint4& p     [[buffer(3)]], // x=N, y=D, z=has_weight(0/1)
    constant float4& fp   [[buffer(4)]], // x=eps
    uint lid              [[thread_position_in_threadgroup]],
    uint width            [[threads_per_threadgroup]],
    uint tid_sg           [[thread_index_in_simdgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint tok              [[threadgroup_position_in_grid]])
{
    if (tok >= p.x) return;
    uint D = p.y;
    device const float* px = x + (ulong)tok * (ulong)D;
    device float* py = y + (ulong)tok * (ulong)D;

    float sum_sq = 0.0f;
    for (uint i = lid; i < D; i += width) {
        float v = px[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[32];
    if (tid_sg == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg == 0u) {
        float val = (tid_sg < width / 32u) ? sg_sums[tid_sg] : 0.0f;
        total = simd_sum(val);
        if (tid_sg == 0u) sg_sums[0] = rsqrt(total / (float)D + fp.x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    if (p.z) {
        for (uint i = lid; i < D; i += width) {
            py[i] = px[i] * inv_rms * w[i];
        }
    } else {
        for (uint i = lid; i < D; i += width) {
            py[i] = px[i] * inv_rms;
        }
    }
}

// Fused: x[tok, :] += rms_norm(y[tok, :], eps, w)
// Dispatch: grid = (N, 1, 1) threadgroups, threads = (256 or 1024, 1, 1)
kernel void rms_norm_residual_add(
    device float* x       [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant uint4& p     [[buffer(3)]], // x=N, y=D
    constant float4& fp   [[buffer(4)]], // x=eps
    uint lid              [[thread_position_in_threadgroup]],
    uint width            [[threads_per_threadgroup]],
    uint tid_sg           [[thread_index_in_simdgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint tok              [[threadgroup_position_in_grid]])
{
    if (tok >= p.x) return;
    uint D = p.y;
    device float* px = x + (ulong)tok * (ulong)D;
    device const float* py = y + (ulong)tok * (ulong)D;

    float sum_sq = 0.0f;
    for (uint i = lid; i < D; i += width) {
        float v = py[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg_sums[32];
    if (tid_sg == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float val = (tid_sg < width / 32u) ? sg_sums[tid_sg] : 0.0f;
        float total = simd_sum(val);
        if (tid_sg == 0u) sg_sums[0] = rsqrt(total / (float)D + fp.x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint i = lid; i < D; i += width) {
        px[i] += py[i] * inv_rms * w[i];
    }
}

// ============================================================================
// 4. Sign-flip + 512-point Hadamard + optional reorder -> FP16
// ============================================================================

// Dispatch: grid = (N * (K/512), 1, 1) threadgroups, threads = (64, 1, 1)
kernel void rot512_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* d [[buffer(1)]],
    device half* y        [[buffer(2)]],
    constant uint4& p     [[buffer(3)]], // x=N, y=K, z=ordered(0/1)
    uint i                [[thread_position_in_threadgroup]],
    uint blk              [[threadgroup_position_in_grid]])
{
    uint K = p.y;
    uint bpt = K >> 9;
    uint tok = blk / bpt;
    uint b = blk % bpt;
    if (tok >= p.x) return;

    threadgroup float z[512];
    float v[8];
    device const float* px = x + (ulong)tok * (ulong)K + (ulong)(b << 9);
    device const float* pd = d + (b << 9);

    #define R8 for (uint h = 4u; h; h >>= 1u) \
        for (uint k = 0u; k < 8u; k++) \
            if (!(k & h)) { float a = v[k], b2 = v[k + h]; v[k] = a + b2; v[k + h] = a - b2; }

    for (uint k = 0u; k < 8u; k++) v[k] = px[i + 64u * k] * pd[i + 64u * k];
    R8
    for (uint k = 0u; k < 8u; k++) z[i + 64u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o = (i / 8u) * 64u + (i % 8u);
    for (uint k = 0u; k < 8u; k++) v[k] = z[o + 8u * k];
    R8
    for (uint k = 0u; k < 8u; k++) z[o + 8u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 8u; k++) v[k] = z[i * 8u + k];
    R8
    bool ord = (p.z != 0u);
    device half* py = y + (ulong)blk * 512ul;
    for (uint k = 0u; k < 8u; k++) {
        uint j = i * 8u + k;
        uint dst = ord ? ((j & ~15u) + 2u * (j & 7u) + ((j >> 3u) & 1u)) : j;
        py[dst] = (half)(v[k] * INV_SQRT_512);
    }
    #undef R8
}

// ============================================================================
// 5. Ternary Decode GEMV (N = 1) — multi-simdgroup high-bandwidth kernel
// ============================================================================

// 4 simdgroups/TG, each simdgroup computes 4 rows => 16 rows/TG!
// Dispatch: grid = (M / 16, 1, 1) threadgroups, threads = (32, 4, 1)
kernel void tern_gemv_decode(
    device const half* x  [[buffer(0)]], // [K] (ordered=1)
    device const uint* q  [[buffer(1)]], // [M, K/16]
    device const uchar* g [[buffer(2)]], // [M, K/64]
    device const half* s  [[buffer(3)]], // [M, K/128]
    device const float* r [[buffer(4)]], // [M]
    device float* y       [[buffer(5)]], // [M]
    constant uint4& p     [[buffer(6)]], // x=M, y=K
    uint l                [[thread_index_in_simdgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint tgid             [[threadgroup_position_in_grid]])
{
    uint M = p.x, K = p.y;
    uint K16 = K >> 4;
    uint K64 = K >> 6;
    uint K128 = K >> 7;
    uint first = tgid * 16u + sg * 4u;
    if (first >= M) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const half4* X = (device const half4*)x;
    constexpr uint2 M2 = uint2(0xC000C000u);

    device const uint* q0 = q + (ulong)(first + 0u) * K16;
    device const uint* q1 = q + (ulong)(first + 1u) * K16;
    device const uint* q2 = q + (ulong)(first + 2u) * K16;
    device const uint* q3 = q + (ulong)(first + 3u) * K16;

    device const uchar* g0 = g + (ulong)(first + 0u) * K64;
    device const uchar* g1 = g + (ulong)(first + 1u) * K64;
    device const uchar* g2 = g + (ulong)(first + 2u) * K64;
    device const uchar* g3 = g + (ulong)(first + 3u) * K64;

    device const half* s0 = s + (ulong)(first + 0u) * K128;
    device const half* s1 = s + (ulong)(first + 1u) * K128;
    device const half* s2 = s + (ulong)(first + 2u) * K128;
    device const half* s3 = s + (ulong)(first + 3u) * K128;

    for (uint c = l; c < K16; c += 32u) {
        half4 a = X[4u * c + 0u];
        half4 b = X[4u * c + 1u];
        half4 d = X[4u * c + 2u];
        half4 e = X[4u * c + 3u];

        uint gc = c >> 2;
        uint gs = (c & 3u) << 1;
        uint sc = c >> 3;

        #define ACC_ROW(QI, GI, SI, ACC) { \
            uint w = QI[c]; \
            half4 wa = as_type<half4>(uint2(w, w << 2) & M2); \
            half4 wb = as_type<half4>(uint2(w << 4, w << 6) & M2); \
            half4 wd = as_type<half4>(uint2(w << 8, w << 10) & M2); \
            half4 we = as_type<half4>(uint2(w << 12, w << 14) & M2); \
            half f = GAIN_LUT[(GI[gc] >> gs) & 3u] * SI[sc]; \
            ACC += (float)((dot(wa, a) + dot(wb, b) + dot(wd, d) + dot(we, e)) * f); \
        }
        ACC_ROW(q0, g0, s0, acc0)
        ACC_ROW(q1, g1, s1, acc1)
        ACC_ROW(q2, g2, s2, acc2)
        ACC_ROW(q3, g3, s3, acc3)
        #undef ACC_ROW
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (l == 0u) {
        y[first + 0u] = acc0 * r[first + 0u] * 0.5f;
        y[first + 1u] = acc1 * r[first + 1u] * 0.5f;
        y[first + 2u] = acc2 * r[first + 2u] * 0.5f;
        y[first + 3u] = acc3 * r[first + 3u] * 0.5f;
    }
}

// ============================================================================
// 6. Ternary matmul for several tokens
// ============================================================================

// 2..8 tokens: every weight word is loaded and decoded once and used for DOT_W tokens. X is ordered (rot512 z=1).
// Rows past N in the last token group read scratch and are not stored.
// Token i of row i is summed in FP32 and the rest in FP16: at 4 rows that runs 1.13x faster than 2 rows all in FP16 (bench/dotv.m).
// Dispatch: grid = (ceil(M / 16), ceil(N / DOT_W), 1) threadgroups, threads = (32, 4, 1); 4 rows per simdgroup
constant constexpr uint DOT_W = 4, DOT_ROWS = 4;
kernel void tern_dot_small(
    device const half* X  [[buffer(0)]], // [N, K] (ordered=1)
    device const uint* q  [[buffer(1)]], // [M, K/16]
    device const uchar* g [[buffer(2)]], // [M, K/64]
    device const half* s  [[buffer(3)]], // [M, K/128]
    device const float* r [[buffer(4)]], // [M]
    device float* Y       [[buffer(5)]], // [N, M]
    constant uint4& p     [[buffer(6)]], // x=N, y=M, z=K
    uint l                [[thread_index_in_simdgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint2 tgid            [[threadgroup_position_in_grid]])
{
    const uint N = p.x, M = p.y, K = p.z;
    const uint first = (tgid.x * 4u + sg) * DOT_ROWS, t0 = tgid.y * DOT_W;
    if (first >= M) return;
    constexpr uint2 M2 = uint2(0xC000C000u);
    float acc[DOT_ROWS][DOT_W] = {{0.0f}};
    for (uint c = l; c < K / 16u; c += 32u) {
        half4 x[DOT_W][4];
        for (uint t = 0; t < DOT_W; t++) {
            device const half4* xp = (device const half4*)(X + (t0 + t) * K) + 4u * c;
            for (uint i = 0; i < 4u; i++) x[t][i] = xp[i];
        }
        for (uint i = 0; i < DOT_ROWS; i++) {
            const uint row = first + i, w = q[row * (K / 16u) + c];
            const half4 wa = as_type<half4>(uint2(w, w << 2) & M2);
            const half4 wb = as_type<half4>(uint2(w << 4, w << 6) & M2);
            const half4 wd = as_type<half4>(uint2(w << 8, w << 10) & M2);
            const half4 we = as_type<half4>(uint2(w << 12, w << 14) & M2);
            const half f = GAIN_LUT[(g[row * (K / 64u) + c / 4u] >> (2u * (c & 3u))) & 3u] * s[row * (K / 128u) + c / 8u];
            for (uint t = 0; t < DOT_W; t++) {
                if (t == i)
                    acc[i][t] += (dot(float4(wa), float4(x[t][0])) + dot(float4(wb), float4(x[t][1]))
                                + dot(float4(wd), float4(x[t][2])) + dot(float4(we), float4(x[t][3]))) * float(f);
                else
                    acc[i][t] += float((dot(wa, x[t][0]) + dot(wb, x[t][1]) + dot(wd, x[t][2]) + dot(we, x[t][3])) * f);
            }
        }
    }
    for (uint i = 0; i < DOT_ROWS; i++)
        for (uint t = 0; t < DOT_W; t++) {
            const float v = simd_sum(acc[i][t]);
            if (l == 0u && t0 + t < N) Y[(t0 + t) * M + first + i] = v * r[first + i] * 0.5f;
        }
}

// Prefill on Metal 4 matmul2d. One simdgroup owns a TM x TN tile of Y and decodes its own weights into registers:
// no threadgroup memory, no barriers. On Apple9 a lane of the right operand holds k = k0 + 8b of the columns
// noff + 8j + {0, 1}, element b * (TN / 4) + 2j + {0, 1}.
constant constexpr uint GEMM_TM = 32, GEMM_TN = 32, GEMM_KC = 64, GEMM_SG = 4;
constant constexpr matmul2d_descriptor GEMM_DESC =
    matmul2d_descriptor(GEMM_TM, GEMM_TN, GEMM_KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// Decode(row, k_block, k0) returns the weights k0 and k0 + 8 of the 16-weight group k_block of a row, scaled.
struct TernDecode {
    device const uint* q; device const uchar* g; device const half* s; uint K;
    half2 operator()(uint row, uint c, uint k0) const {
        const half f = GAIN_LUT[(g[(ulong)row * (K / 64u) + c / 4u] >> (2u * (c & 3u))) & 3u] * s[(ulong)row * (K / 128u) + c / 8u];
        return as_type<half2>((q[(ulong)row * (K / 16u) + c] << (2u * k0)) & 0xC000C000u) * f;
    }
};
struct Quant4Decode {
    device const uchar* q; device const half* s; uint K;
    half2 operator()(uint row, uint c, uint k0) const {
        device const uchar* b = q + (ulong)row * (K / 2u) + c * 8u + (k0 >> 1);
        const uint sh = 4u * (k0 & 1u);
        return (half2((half)((b[0] >> sh) & 0xFu), (half)((b[4] >> sh) & 0xFu)) - 7.5h) * s[(ulong)row * (K / 64u) + c / 4u];
    }
};
struct Quant8Decode {
    device const char* q; device const half* s; uint K;
    half2 operator()(uint row, uint c, uint k0) const {
        device const char* b = q + (ulong)row * K + c * 16u + k0;
        return half2((half)b[0], (half)b[8]) * s[(ulong)row * (K / 64u) + c / 4u];
    }
};

template <typename Decode>
void gemm_tile(device const half* X, Decode decode, device const float* row_scale, float scale, device float* Y,
               uint N, uint M, uint K, uint m0, uint n0) {
    if (m0 >= N) return;
    matmul2d<GEMM_DESC, execution_simdgroup> op;
    using XT = tensor<device half, extents<int32_t, GEMM_KC, GEMM_TM>, tensor_inline>;
    auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;
    const auto i0 = bT.get_multidimensional_index(uint16_t(0));
    const uint k0 = uint(i0[0]), noff = uint(i0[1]);
    for (uint k = 0; k < K; k += GEMM_KC) {
        XT tX((device half*)X + (ulong)m0 * K + k, extents<int32_t, GEMM_KC, GEMM_TM>(), array<int32_t, 2>{1, int32_t(K)});
        for (uint j = 0; j < GEMM_TN / 8u; j++)
            for (uint pr = 0; pr < 2u; pr++)
                for (uint c = 0; c < GEMM_KC / 16u; c++) {
                    const half2 v = decode(n0 + noff + 8u * j + pr, k / 16u + c, k0);
                    const uint e = 2u * c * (GEMM_TN / 4u) + 2u * j + pr;
                    bT[e] = v.x;
                    bT[e + GEMM_TN / 4u] = v.y;
                }
        op.run(tX, bT, cT);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto ix = cT.get_multidimensional_index(i);
        const uint row = n0 + ix[0], tok = m0 + ix[1];
        if (tok < N) Y[(ulong)tok * M + row] = cT[i] * scale * (row_scale ? row_scale[row] : 1.0f);
    }
}

// All three: M is a multiple of 32; X is in natural order (rot512 z=0).
// Dispatch: grid = (M / 32, ceil(N / 128), 1) threadgroups, threads = (32, 4, 1)
kernel void tern_gemm_prefill(
    device const half* X  [[buffer(0)]], device const uint* q [[buffer(1)]], device const uchar* g [[buffer(2)]],
    device const half* s  [[buffer(3)]], device const float* r [[buffer(4)]], device float* Y [[buffer(5)]],
    constant uint4& p     [[buffer(6)]], // x=N, y=M, z=K
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]])
{
    gemm_tile(X, TernDecode{q, g, s, p.z}, r, 0.5f, Y, p.x, p.y, p.z, (tgid.y * GEMM_SG + sg) * GEMM_TM, tgid.x * GEMM_TN);
}
kernel void quant4_gemm_prefill(
    device const half* X [[buffer(0)]], device const uchar* q [[buffer(1)]], device const half* s [[buffer(2)]],
    device float* Y [[buffer(3)]], constant uint4& p [[buffer(4)]], // x=N, y=M, z=K
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]])
{
    gemm_tile(X, Quant4Decode{q, s, p.z}, nullptr, 1.0f, Y, p.x, p.y, p.z, (tgid.y * GEMM_SG + sg) * GEMM_TM, tgid.x * GEMM_TN);
}
kernel void quant8_gemm_prefill(
    device const half* X [[buffer(0)]], device const char* q [[buffer(1)]], device const half* s [[buffer(2)]],
    device float* Y [[buffer(3)]], constant uint4& p [[buffer(4)]], // x=N, y=M, z=K
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]])
{
    gemm_tile(X, Quant8Decode{q, s, p.z}, nullptr, 1.0f, Y, p.x, p.y, p.z, (tgid.y * GEMM_SG + sg) * GEMM_TM, tgid.x * GEMM_TN);
}

// ============================================================================
// 7. 4-bit & 8-bit Quantized Linear (k_proj, v_proj, lm_head)
// ============================================================================

// Quant4 matmul for both N=1 and N>1: Y[N, M] = X[N, K] @ Q4[M, K]^T
// Dispatch: grid = ((M + 3) / 4, N, 1) threadgroups, threads = (32, 4, 1)
kernel void quant4_matmul(
    device const half* X  [[buffer(0)]], // [N, K] (ordered=0)
    device const uchar* q [[buffer(1)]], // [M, K/2]
    device const half* s  [[buffer(2)]], // [M, K/64]
    device float* Y       [[buffer(3)]], // [N, M]
    constant uint4& p     [[buffer(4)]], // x=N, y=M, z=K
    uint l                [[thread_index_in_simdgroup]],
    uint sg               [[simdgroup_index_in_threadgroup]],
    uint2 tgid            [[threadgroup_position_in_grid]])
{
    uint N = p.x, M = p.y, K = p.z;
    uint row = tgid.x * 4u + sg;
    uint tok = tgid.y;
    if (row >= M || tok >= N) return;

    uint K2 = K >> 1;
    uint K64 = K >> 6;
    device const half* px = X + (ulong)tok * K;
    device const uchar* pq = q + (ulong)row * K2;
    device const half* ps = s + (ulong)row * K64;

    float acc = 0.0f;
    // Each lane processes 2 bytes (= 4 nibbles = 4 cols) per step across K/4
    for (uint gidx = 0u; gidx < K64; gidx++) {
        // 64 cols = 32 bytes => 1 byte (= 2 cols) per lane!
        uchar b = pq[gidx * 32u + l];
        float w0 = (float)(b & 0xFu) - 7.5f;
        float w1 = (float)(b >> 4u) - 7.5f;
        uint col = gidx * 64u + l * 2u;
        float dot2 = w0 * (float)px[col] + w1 * (float)px[col + 1u];
        acc += dot2 * (float)ps[gidx];
    }
    acc = simd_sum(acc);
    if (l == 0u) {
        Y[(ulong)tok * M + row] = acc;
    }
}

// Quant8 matmul (protected v_proj on 18 layers): Y[N, M] = X[N, K] @ Q8[M, K]^T
// Dispatch: grid = ((M + 3) / 4, N, 1) threadgroups, threads = (32, 4, 1)
kernel void quant8_matmul(
    device const half* X [[buffer(0)]], // [N, K] (ordered=0)
    device const char* q [[buffer(1)]], // [M, K] (int8)
    device const half* s [[buffer(2)]], // [M, K/64]
    device float* Y      [[buffer(3)]], // [N, M]
    constant uint4& p    [[buffer(4)]], // x=N, y=M, z=K
    uint l               [[thread_index_in_simdgroup]],
    uint sg              [[simdgroup_index_in_threadgroup]],
    uint2 tgid           [[threadgroup_position_in_grid]])
{
    uint N = p.x, M = p.y, K = p.z;
    uint row = tgid.x * 4u + sg;
    uint tok = tgid.y;
    if (row >= M || tok >= N) return;

    uint K64 = K >> 6;
    device const half* px = X + (ulong)tok * K;
    device const char* pq = q + (ulong)row * K;
    device const half* ps = s + (ulong)row * K64;

    float acc = 0.0f;
    for (uint gidx = 0u; gidx < K64; gidx++) {
        uint col = gidx * 64u + l * 2u;
        float dot2 = (float)pq[col] * (float)px[col] + (float)pq[col + 1u] * (float)px[col + 1u];
        acc += dot2 * (float)ps[gidx];
    }
    acc = simd_sum(acc);
    if (l == 0u) {
        Y[(ulong)tok * M + row] = acc;
    }
}

// ============================================================================
// 8. QK-Norm + RoPE + KV Cache Write
// ============================================================================

// Q-Norm + optional RoPE + scale by qk_scale_factor (3.87)
// Q is [N, 32, 128] FP32 in-place (or -> Q_f16 [N, 32, 128])
// Dispatch: grid = (32, N, 1) threadgroups, threads = (32, 1, 1)
kernel void q_norm_rope(
    device const float* Q_in [[buffer(0)]], // [N, 4096]
    device half* Q_out       [[buffer(1)]], // [N, 4096]
    constant uint4& p        [[buffer(2)]], // x=N, y=kv_offset, z=has_rope(0/1), w=num_heads(32)
    constant float4& fp      [[buffer(3)]], // x=eps, y=qk_scale, z=rope_theta
    uint l                   [[thread_index_in_simdgroup]],
    uint2 tgid               [[threadgroup_position_in_grid]])
{
    uint h = tgid.x;
    uint tok = tgid.y;
    if (tok >= p.x || h >= p.w) return;

    device const float* pq = Q_in + ((ulong)tok * p.w + h) * 128ul;
    device half* po = Q_out + ((ulong)tok * p.w + h) * 128ul;

    // 128 dims / 32 lanes = 4 dims per lane: (l, l+32, l+64, l+96)
    float v0 = pq[l];
    float v1 = pq[l + 32u];
    float v2 = pq[l + 64u];
    float v3 = pq[l + 96u];

    float ss = simd_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float sc = rsqrt(ss * (1.0f / 128.0f) + fp.x) * fp.y;
    v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;

    if (p.z) {
        float pos = (float)(p.y + tok);
        float f0 = pos * pow(fp.z, -float(2u * l) / 128.0f);
        float f1 = pos * pow(fp.z, -float(2u * (l + 32u)) / 128.0f);
        float c0 = cos(f0), s0 = sin(f0);
        float c1 = cos(f1), s1 = sin(f1);
        float r0 = v0 * c0 - v2 * s0;
        float r2 = v2 * c0 + v0 * s0;
        float r1 = v1 * c1 - v3 * s1;
        float r3 = v3 * c1 + v1 * s1;
        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
    }

    po[l]       = (half)v0;
    po[l + 32u] = (half)v1;
    po[l + 64u] = (half)v2;
    po[l + 96u] = (half)v3;
}

// K-Norm + optional RoPE + write K and V into KV cache [cap, 2, 128] (half)
// Dispatch: grid = (2, N, 1) threadgroups, threads = (32, 1, 1)
kernel void kv_norm_rope_write(
    device const float* K_in [[buffer(0)]], // [N, 256]
    device const float* V_in [[buffer(1)]], // [N, 256]
    device half* K_cache     [[buffer(2)]], // [cap, 2, 128]
    device half* V_cache     [[buffer(3)]], // [cap, 2, 128]
    constant uint4& p        [[buffer(4)]], // x=N, y=kv_offset, z=has_rope(0/1), w=cache_cap
    constant float4& fp      [[buffer(5)]], // x=eps, z=rope_theta
    uint l                   [[thread_index_in_simdgroup]],
    uint2 tgid               [[threadgroup_position_in_grid]])
{
    uint h = tgid.x; // 0 or 1
    uint tok = tgid.y;
    if (tok >= p.x || h >= 2u) return;

    device const float* pk = K_in + ((ulong)tok * 2ul + h) * 128ul;
    device const float* pv = V_in + ((ulong)tok * 2ul + h) * 128ul;

    float v0 = pk[l];
    float v1 = pk[l + 32u];
    float v2 = pk[l + 64u];
    float v3 = pk[l + 96u];

    float ss = simd_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float sc = rsqrt(ss * (1.0f / 128.0f) + fp.x);
    v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;

    uint pos = p.y + tok;
    if (p.z) {
        float fpos = (float)pos;
        float f0 = fpos * pow(fp.z, -float(2u * l) / 128.0f);
        float f1 = fpos * pow(fp.z, -float(2u * (l + 32u)) / 128.0f);
        float c0 = cos(f0), s0 = sin(f0);
        float c1 = cos(f1), s1 = sin(f1);
        float r0 = v0 * c0 - v2 * s0;
        float r2 = v2 * c0 + v0 * s0;
        float r1 = v1 * c1 - v3 * s1;
        float r3 = v3 * c1 + v1 * s1;
        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
    }

    uint slot = pos % p.w;
    device half* dkc = K_cache + ((ulong)slot * 2ul + h) * 128ul;
    device half* dvc = V_cache + ((ulong)slot * 2ul + h) * 128ul;

    dkc[l]       = (half)v0;
    dkc[l + 32u] = (half)v1;
    dkc[l + 64u] = (half)v2;
    dkc[l + 96u] = (half)v3;

    dvc[l]       = (half)pv[l];
    dvc[l + 32u] = (half)pv[l + 32u];
    dvc[l + 64u] = (half)pv[l + 64u];
    dvc[l + 96u] = (half)pv[l + 96u];
}

// ============================================================================
// 9. GQA attention (32 Q heads, 2 KV heads, head_dim=128) over a KV ring [cap, 2, 128]
// ============================================================================

constant constexpr float MASKED = -1e30f; // finite: this file is compiled with fast math

// Several query tokens. Threadgroup = 32 query tokens of one head, 2 simdgroups. For every block of 32 key positions:
// S = Q K^T (matmul2d), one step of online softmax per row, then O = O * alpha + P V (each simdgroup owns 64 dims).
// Positions are walked in blocks aligned to 32; cap is a multiple of 32, so a block is contiguous in the ring.
// Dispatch: grid = (32, ceil(N / 32), 1) threadgroups, threads = (32, 2, 1)
constant constexpr uint FQ = 32, FK = 32, HD = 128;
kernel void gqa_attn_prefill(
    device const half* Q       [[buffer(0)]], // [N, 32, 128]
    device const half* K_cache [[buffer(1)]], // [cap, 2, 128]
    device const half* V_cache [[buffer(2)]], // [cap, 2, 128]
    device float* Out          [[buffer(3)]], // [N, 32, 128]
    constant uint4& p          [[buffer(4)]], // x=N, y=kv_offset, z=window(0=full), w=cache_cap
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint2 tgid                 [[threadgroup_position_in_grid]])
{
    threadgroup float sS[FQ * FK];
    threadgroup half sP[FQ * FK];
    threadgroup float sA[FQ], sL[FQ];
    const uint head = tgid.x, q0 = tgid.y * FQ, kvh = head / 16u, QS = 32u * HD, KS = 2u * HD;
    using QT = tensor<device half, extents<int32_t, HD, FQ / 2>, tensor_inline>;
    using KT = tensor<device half, extents<int32_t, HD, FK>, tensor_inline>;
    using ST = tensor<threadgroup float, extents<int32_t, FK, FQ / 2>, tensor_inline>;
    using PT = tensor<threadgroup half, extents<int32_t, FK, FQ>, tensor_inline>;
    using VT = tensor<device half, extents<int32_t, HD / 2, FK>, tensor_inline>;
    constexpr auto dqk = matmul2d_descriptor(FQ / 2, FK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dpv = matmul2d_descriptor(FQ, HD / 2, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroup> qk;
    matmul2d<dpv, execution_simdgroup> pv;
    QT tQ((device half*)Q + (ulong)(q0 + (FQ / 2) * sg) * QS + head * HD, extents<int32_t, HD, FQ / 2>(), array<int32_t, 2>{1, int32_t(QS)});
    auto cO = pv.template get_destination_cooperative_tensor<PT, VT, float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) cO[i] = 0;

    const uint first = p.y + q0, last = p.y + min(q0 + FQ, p.x) - 1u, window = p.z, cap = p.w;
    const uint kmin = (window && first + 1u > window) ? (first + 1u - window) / FK * FK : 0u;
    const uint qpos = first + lane;
    float m_r = MASKED, l_r = 0.0f;
    for (uint kp0 = kmin; kp0 <= last; kp0 += FK) {
        const ulong koff = (ulong)(kp0 % cap) * KS + kvh * HD;
        KT tK((device half*)K_cache + koff, extents<int32_t, HD, FK>(), array<int32_t, 2>{1, int32_t(KS)});
        ST tS(sS + (FQ / 2) * sg * FK, extents<int32_t, FK, FQ / 2>());
        qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mx = m_r, sc[FK];
            for (uint j = 0; j < FK; ++j) {
                const uint kp = kp0 + j;
                const bool ok = kp <= qpos && (!window || kp + window > qpos);
                sc[j] = ok ? sS[lane * FK + j] * ATTN_SCALE : MASKED;
                mx = max(mx, sc[j]);
            }
            const float alpha = exp(m_r - mx);
            float sum = 0.0f;
            for (uint j = 0; j < FK; ++j) {
                const float e = sc[j] == MASKED ? 0.0f : exp(sc[j] - mx);
                sum += e;
                sP[lane * FK + j] = half(e);
            }
            l_r = l_r * alpha + sum;
            m_r = mx;
            sA[lane] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cO.get_capacity(); ++i)
            if (cO.is_valid_element(i)) cO[i] *= sA[cO.get_multidimensional_index(i)[1]];
        PT tP(sP, extents<int32_t, FK, FQ>());
        VT tV((device half*)V_cache + koff + sg * (HD / 2), extents<int32_t, HD / 2, FK>(), array<int32_t, 2>{1, int32_t(KS)});
        pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0u) sL[lane] = l_r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        const auto ix = cO.get_multidimensional_index(i); // (dim within this half, row)
        const uint tok = q0 + ix[1];
        if (tok < p.x) Out[(ulong)tok * QS + head * HD + sg * (HD / 2) + ix[0]] = cO[i] / sL[ix[1]];
    }
}

// A few query tokens, step 1. A simdgroup takes 16 query rows that share a KV head as the rows of one matmul2d, over one
// segment of 128 key positions, and writes a partial result per row: O (not normalized), its max score and its weight sum.
// Row h sees positions lo[h] .. hi[h].
constant constexpr uint DQ = 16, SEG = 128;
void attn_segment(device const half* q_rows, device const half* K_cache, device const half* V_cache, uint KS, uint kv_off, uint cap,
                  uint seg0, uint last, thread const uint* lo, thread const uint* hi,
                  threadgroup float* sS, threadgroup half* sP, device float* part_o, device float2* part_ms, uint lane)
{
    using QT = tensor<device half, extents<int32_t, HD, DQ>, tensor_inline>;
    using KT = tensor<device half, extents<int32_t, HD, FK>, tensor_inline>;
    using ST = tensor<threadgroup float, extents<int32_t, FK, DQ>, tensor_inline>;
    using PT = tensor<threadgroup half, extents<int32_t, FK, DQ>, tensor_inline>;
    constexpr auto dqk = matmul2d_descriptor(DQ, FK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dpv = matmul2d_descriptor(DQ, HD, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dqk, execution_simdgroup> qk;
    matmul2d<dpv, execution_simdgroup> pv;
    QT tQ((device half*)q_rows, extents<int32_t, HD, DQ>(), array<int32_t, 2>{1, int32_t(HD)});
    auto cO = pv.template get_destination_cooperative_tensor<PT, KT, float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) cO[i] = 0;
    float m[DQ], sum[DQ], alpha[DQ];
    for (uint h = 0; h < DQ; h++) { m[h] = MASKED; sum[h] = 0.0f; }

    for (uint kp0 = seg0; kp0 < seg0 + SEG && kp0 <= last; kp0 += FK) {
        const ulong koff = (ulong)(kp0 % cap) * KS + kv_off;
        KT tK((device half*)K_cache + koff, extents<int32_t, HD, FK>(), array<int32_t, 2>{1, int32_t(KS)});
        ST tS(sS, extents<int32_t, FK, DQ>());
        qk.run(tQ, tK, tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint kp = kp0 + lane;
        for (uint h = 0; h < DQ; h++) {
            const bool ok = kp >= lo[h] && kp <= hi[h];
            const float sc = ok ? sS[h * FK + lane] * ATTN_SCALE : MASKED;
            const float mx = max(m[h], simd_max(sc));
            const float e = ok ? exp(sc - mx) : 0.0f;
            alpha[h] = exp(m[h] - mx);
            sum[h] = sum[h] * alpha[h] + simd_sum(e);
            m[h] = mx;
            sP[h * FK + lane] = half(e);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cO.get_capacity(); ++i)
            if (cO.is_valid_element(i)) cO[i] *= alpha[cO.get_multidimensional_index(i)[1]];
        PT tP(sP, extents<int32_t, FK, DQ>());
        KT tV((device half*)V_cache + koff, extents<int32_t, HD, FK>(), array<int32_t, 2>{1, int32_t(KS)});
        pv.run(tP, tV, cO);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        const auto ix = cO.get_multidimensional_index(i);
        part_o[ix[1] * HD + ix[0]] = cO[i];
    }
    if (lane < DQ) part_ms[lane] = float2(m[lane], sum[lane]);
}

// The target: 16 query heads of one token share a KV head.
// Dispatch: grid = (2, segments, tokens) threadgroups, threads = (32, 1, 1); segment 0 starts at p.w, a multiple of 32
kernel void gqa_attn_decode_segment(
    device const half* Q       [[buffer(0)]], // [tokens, 32, 128]
    device const half* K_cache [[buffer(1)]], // [cap, 2, 128]
    device const half* V_cache [[buffer(2)]], // [cap, 2, 128]
    device float* part_o       [[buffer(3)]], // [segments, 32 * tokens, 128]
    device float2* part_ms     [[buffer(4)]], // [segments, 32 * tokens] (max, sum)
    constant uint4& p          [[buffer(5)]], // x=position of token 0, y=window(0=full), z=cache_cap, w=first position
    uint lane                  [[thread_index_in_simdgroup]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint3 grid                 [[threadgroups_per_grid]])
{
    threadgroup float sS[DQ * FK];
    threadgroup half sP[DQ * FK];
    const uint qpos = p.x + tgid.z, row = tgid.z * 32u + tgid.x * DQ, base = tgid.y * 32u * grid.z + row;
    uint lo[DQ], hi[DQ];
    for (uint h = 0; h < DQ; h++) { lo[h] = (p.y && qpos + 1u > p.y) ? qpos + 1u - p.y : 0u; hi[h] = qpos; }
    attn_segment(Q + row * HD, K_cache, V_cache, 2u * HD, tgid.x * HD, p.z, p.w + tgid.y * SEG, qpos, lo, hi, sS, sP,
                 part_o + (ulong)base * HD, part_ms + base, lane);
}

// The drafter: rows are (token of the block, 4 query heads). Every token sees the whole block, and the window before it.
// Dispatch: grid = (8, segments, 1) threadgroups, threads = (32, 1, 1)
kernel void draft_attn_segment(
    device const half* Q       [[buffer(0)]], // [8 kv heads, 4 tokens * 4 heads, 128]
    device const half* K_cache [[buffer(1)]], // [cap, 8, 128]
    device const half* V_cache [[buffer(2)]], // [cap, 8, 128]
    device float* part_o       [[buffer(3)]], // [segments, 128, 128]
    device float2* part_ms     [[buffer(4)]], // [segments, 128]
    constant uint4& p          [[buffer(5)]], // x=position of token 0, y=window, z=cache_cap, w=first position
    uint lane                  [[thread_index_in_simdgroup]],
    uint2 tgid                 [[threadgroup_position_in_grid]])
{
    threadgroup float sS[DQ * FK];
    threadgroup half sP[DQ * FK];
    const uint row = tgid.x * DQ, base = tgid.y * 8u * DQ + row, last = p.x + 3u;
    uint lo[DQ], hi[DQ];
    for (uint h = 0; h < DQ; h++) { const uint qpos = p.x + h / 4u; lo[h] = qpos + 1u > p.y ? qpos + 1u - p.y : 0u; hi[h] = last; }
    attn_segment(Q + row * HD, K_cache, V_cache, 8u * HD, tgid.x * HD, p.z, p.w + tgid.y * SEG, last, lo, hi, sS, sP,
                 part_o + (ulong)base * HD, part_ms + base, lane);
}

// Step 2: merge the segments of one row. Dispatch: grid = (rows, 1, 1) threadgroups, threads = (32, 1, 1)
kernel void attn_merge(
    device const float* part_o   [[buffer(0)]],
    device const float2* part_ms [[buffer(1)]],
    device float* Out            [[buffer(2)]], // [tokens, 32, 128]
    constant uint4& p            [[buffer(3)]], // x=segments, y=rows, z=1: rows are in draft_attn_segment order
    uint l [[thread_index_in_simdgroup]], uint row [[threadgroup_position_in_grid]])
{
    float mx = MASKED;
    for (uint i = l; i < p.x; i += 32u) mx = max(mx, part_ms[i * p.y + row].x);
    mx = simd_max(mx);
    float4 o = 0.0f;
    float total = 0.0f;
    for (uint i = 0; i < p.x; i++) {
        const float2 ms = part_ms[i * p.y + row];
        const float w = ms.y > 0.0f ? exp(ms.x - mx) : 0.0f;
        device const float* po = part_o + ((ulong)i * p.y + row) * HD + l;
        o += w * float4(po[0], po[32], po[64], po[96]);
        total += w * ms.y;
    }
    o /= total;
    const uint kvh = row / DQ, r = row % DQ;
    device float* out = Out + (p.z ? (r / 4u) * 32u + kvh * 4u + r % 4u : row) * HD + l;
    out[0] = o.x; out[32] = o.y; out[64] = o.z; out[96] = o.w;
}

// ============================================================================
// 10. Elementwise activations: Attention Gate & SwiGLU & Logit Softcap Argmax
// ============================================================================

// y[i] = y[i] * sigmoid(g[i])
kernel void attn_gate_mul(
    device float* y       [[buffer(0)]],
    device const float* g [[buffer(1)]],
    constant uint4& p     [[buffer(2)]], // x=count
    uint gid              [[thread_position_in_grid]])
{
    if (gid >= p.x) return;
    float gv = g[gid];
    y[gid] = y[gid] / (1.0f + exp(-gv));
}

// out[i] = g[i] * sigmoid(g[i]) * u[i]
kernel void swiglu_f32(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint4& p     [[buffer(3)]], // x=count
    uint gid              [[thread_position_in_grid]])
{
    if (gid >= p.x) return;
    float gv = g[gid];
    out[gid] = (gv / (1.0f + exp(-gv))) * u[gid];
}

// Token with the largest logit, per row. The logit softcap is monotonic, so it does not change the choice.
// Dispatch: grid = (rows, 1, 1) threadgroups, threads = (1024, 1, 1)
kernel void argmax_rows(
    device const float* logits [[buffer(0)]], // [rows, V]
    device uint* out_id        [[buffer(1)]], // [rows]
    constant uint4& p          [[buffer(2)]], // x=V
    uint lid [[thread_position_in_threadgroup]], uint l [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]])
{
    device const float* x = logits + (ulong)row * p.x;
    float v = MASKED;
    uint id = 0u;
    for (uint i = lid; i < p.x; i += 1024u)
        if (x[i] > v) { v = x[i]; id = i; }
    threadgroup float tv[32];
    threadgroup uint ti[32];
    const float sv = simd_max(v);
    const uint si = simd_min(v == sv ? id : 0xFFFFFFFFu);
    if (l == 0u) { tv[sg] = sv; ti[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float mv = simd_max(tv[l]);
        const uint mi = simd_min(tv[l] == mv ? ti[l] : 0xFFFFFFFFu);
        if (l == 0u) out_id[row] = mi;
    }
}

// ============================================================================
// 11. DFlash2 drafter
// ============================================================================

// Up to 4 tokens per group times a 4-bit matrix; 2 rows per simdgroup, each 16 codes loaded once for all tokens.
// Dispatch: grid = (M / 8, ceil(N / 4), 1) threadgroups, threads = (32, 4, 1)
kernel void quant4_dot_small(
    device const half* X  [[buffer(0)]], // [N, K]
    device const uint2* q [[buffer(1)]], // [M, K/16] of 16 codes, low nibble first
    device const half* s  [[buffer(2)]], // [M, K/64]
    device float* Y       [[buffer(3)]], // [N, M]
    constant uint4& p     [[buffer(4)]], // x=N, y=M, z=K
    uint l [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint N = p.x, M = p.y, K = p.z, first = (tgid.x * 4u + sg) * DOT_ROWS, t0 = tgid.y * DOT_W;
    if (first >= M) return;
    float acc[DOT_ROWS][DOT_W] = {{0.0f}};
    for (uint c = l; c < K / 16u; c += 32u) {
        half4 xe[DOT_W][2], xo[DOT_W][2];
        for (uint t = 0; t < DOT_W; t++) {
            device const half4* xp = (device const half4*)(X + (ulong)(t0 + t) * K) + 4u * c;
            const half4 a = xp[0], b = xp[1], d = xp[2], e = xp[3];
            xe[t][0] = half4(a.xz, b.xz); xo[t][0] = half4(a.yw, b.yw);
            xe[t][1] = half4(d.xz, e.xz); xo[t][1] = half4(d.yw, e.yw);
        }
        for (uint i = 0; i < DOT_ROWS; i++) {
            const uint row = first + i;
            const uint2 w = q[(ulong)row * (K / 16u) + c];
            const uchar4 b0 = as_type<uchar4>(w.x), b1 = as_type<uchar4>(w.y);
            const half4 e0 = half4(b0 & 0xF) - 7.5h, o0 = half4(b0 >> 4) - 7.5h, e1 = half4(b1 & 0xF) - 7.5h, o1 = half4(b1 >> 4) - 7.5h;
            const float f = s[(ulong)row * (K / 64u) + c / 4u];
            for (uint t = 0; t < DOT_W; t++) {
                if (t == i)
                    acc[i][t] += (dot(float4(e0), float4(xe[t][0])) + dot(float4(o0), float4(xo[t][0]))
                                + dot(float4(e1), float4(xe[t][1])) + dot(float4(o1), float4(xo[t][1]))) * f;
                else
                    acc[i][t] += float(dot(e0, xe[t][0]) + dot(o0, xo[t][0]) + dot(e1, xe[t][1]) + dot(o1, xo[t][1])) * f;
            }
        }
    }
    for (uint i = 0; i < DOT_ROWS; i++)
        for (uint t = 0; t < DOT_W; t++) {
            const float v = simd_sum(acc[i][t]);
            if (l == 0u && t0 + t < N) Y[(ulong)(t0 + t) * M + first + i] = v;
        }
}

// Copy a layer's output into feature slot p.y of taps [N, p.w * D]. Dispatch: threads = (D, N, 1)
kernel void tap_copy(device const float* x [[buffer(0)]], device half* taps [[buffer(1)]],
                     constant uint4& p [[buffer(2)]], // y=slot, z=D, w=slots
                     uint2 i [[thread_position_in_grid]])
{
    taps[(ulong)i.y * p.w * p.z + p.y * p.z + i.x] = half(x[(ulong)i.y * p.z + i.x]);
}

kernel void cast_half(device const float* x [[buffer(0)]], device half* y [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    y[i] = half(x[i]);
}

kernel void swiglu_half(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device half* y [[buffer(2)]],
                        uint i [[thread_position_in_grid]])
{
    y[i] = half(g[i] / (1.0f + exp(-g[i])) * u[i]);
}

// Grouped dynamic causal convolution, kernel size 2, groups of 16 channels, over the block:
// y[t] = sum over o in {0, 1} of (base[side][o] + dyn[t][side][o][group]) * x[t - o]. Dispatch: threads = (D, tokens, 1)
inline float draft_conv(device const float* x, device const float* dyn, device const float* base, uint side, uint D, uint2 i)
{
    const uint G = D / 16u, g = i.x / 16u;
    float y = 0.0f;
    for (uint o = 0; o < 2u && o <= i.y; o++)
        y += (base[(side * 2u + o) * D + i.x] + dyn[i.y * 4u * G + (side * 2u + o) * G + g]) * x[(i.y - o) * D + i.x];
    return y;
}
kernel void draft_conv_in(device const float* x [[buffer(0)]], device const float* dyn [[buffer(1)]], device const float* base [[buffer(2)]],
                          device half* y [[buffer(3)]], constant uint4& p [[buffer(4)]], uint2 i [[thread_position_in_grid]])
{
    y[i.y * p.x + i.x] = half(draft_conv(x, dyn, base, 0u, p.x, i));
}
kernel void draft_conv_out_add(device const float* x [[buffer(0)]], device const float* dyn [[buffer(1)]], device const float* base [[buffer(2)]],
                               device float* y [[buffer(3)]], constant uint4& p [[buffer(4)]], uint2 i [[thread_position_in_grid]])
{
    y[i.y * p.x + i.x] += draft_conv(x, dyn, base, 1u, p.x, i);
}

inline void norm_rope_128(thread float4& v, device const float* w, uint l, float eps, float theta, uint pos)
{
    v *= rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + eps) * float4(w[l], w[l + 32u], w[l + 64u], w[l + 96u]);
    const float2 f = float(pos) * pow(float2(theta), -float2(2u * l, 2u * (l + 32u)) / 128.0f);
    const float2 c = cos(f), s = sin(f), a = v.xy, b = v.zw;
    v = float4(a * c - b * s, b * c + a * s);
}

// Dispatch: grid = (32, 4, 1) threadgroups, threads = (32, 1, 1)
kernel void draft_q_norm_rope(device const float* q [[buffer(0)]], device const float* w [[buffer(1)]], device half* y [[buffer(2)]],
                              constant uint4& p [[buffer(3)]], constant float4& fp [[buffer(4)]], // x=position; x=eps, y=theta
                              uint l [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]])
{
    device const float* x = q + (tgid.y * 32u + tgid.x) * HD + l;
    float4 v = float4(x[0], x[32], x[64], x[96]);
    norm_rope_128(v, w, l, fp.x, fp.y, p.x + tgid.y);
    device half* o = y + ((tgid.x / 4u) * DQ + tgid.y * 4u + tgid.x % 4u) * HD + l;
    o[0] = half(v.x); o[32] = half(v.y); o[64] = half(v.z); o[96] = half(v.w);
}

// Dispatch: grid = (8, N, 1) threadgroups, threads = (32, 1, 1)
kernel void draft_kv_write(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]], device const float* w [[buffer(2)]],
                           device half* K_cache [[buffer(3)]], device half* V_cache [[buffer(4)]],
                           constant uint4& p [[buffer(5)]], constant float4& fp [[buffer(6)]], // x=position, y=cache_cap; x=eps, y=theta
                           uint l [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint src = (tgid.y * 8u + tgid.x) * HD + l, pos = p.x + tgid.y, dst = ((pos % p.y) * 8u + tgid.x) * HD + l;
    float4 a = float4(k[src], k[src + 32u], k[src + 64u], k[src + 96u]);
    norm_rope_128(a, w, l, fp.x, fp.y, pos);
    for (uint i = 0; i < 4u; i++) {
        K_cache[dst + 32u * i] = half(a[i]);
        V_cache[dst + 32u * i] = half(v[src + 32u * i]);
    }
}

// The 16 largest logits of a row, largest first, with the softcap applied to their values.
// Every thread owns up to 4 blocks of 64 logits and keeps each block's best that is not taken yet.
// Dispatch: grid = (rows, 1, 1) threadgroups, threads = (1024, 1, 1)
constant constexpr uint TOPK = 16;
kernel void draft_topk(device const float* logits [[buffer(0)]], device uint* cand [[buffer(1)]], device float* score [[buffer(2)]],
                       constant uint4& p [[buffer(3)]], constant float4& fp [[buffer(4)]], // x=V; x=multiplier, y=softcap
                       uint lid [[thread_position_in_threadgroup]], uint l [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]])
{
    device const float* x = logits + (ulong)row * p.x;
    const uint blocks = p.x / 64u;
    float bv[4];
    uint bi[4];
    for (uint j = 0; j < 4u; j++) {
        bv[j] = MASKED; bi[j] = 0xFFFFFFFFu;
        const uint b = lid + 1024u * j;
        if (b < blocks)
            for (uint i = b * 64u; i < b * 64u + 64u; i++)
                if (x[i] > bv[j]) { bv[j] = x[i]; bi[j] = i; }
    }
    threadgroup float tv[32];
    threadgroup uint ti[32];
    for (uint n = 0; n < TOPK; n++) {
        float v = bv[0];
        uint id = bi[0];
        for (uint j = 1; j < 4u; j++)
            if (bv[j] > v) { v = bv[j]; id = bi[j]; }
        const float sv = simd_max(v);
        const uint si = simd_min(v == sv ? id : 0xFFFFFFFFu);
        if (l == 0u) { tv[sg] = sv; ti[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float wv = simd_max(tv[l]);
        const uint wi = simd_min(tv[l] == wv ? ti[l] : 0xFFFFFFFFu);
        if (lid == 0u) { cand[row * TOPK + n] = wi; score[row * TOPK + n] = tanh(wv * fp.x / fp.y) * fp.y; }
        for (uint j = 0; j < 4u; j++) {
            if (bi[j] != wi) continue;
            bv[j] = MASKED; bi[j] = 0xFFFFFFFFu;
            const uint b = wi / 64u;
            for (uint i = b * 64u; i < b * 64u + 64u; i++)
                if ((x[i] < wv || (x[i] == wv && i > wi)) && x[i] > bv[j]) { bv[j] = x[i]; bi[j] = i; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pick the draft tokens left to right: score = logit + sum(pred[previous] * h * succ[candidate]).
// Reads ids[0] (the last real token) and writes ids[1..3]. Dispatch: grid = (1, 1, 1), threads = (512, 1, 1): a simdgroup per candidate
kernel void draft_select(device uint* ids [[buffer(0)]], device const uint* cand [[buffer(1)]], device const float* score [[buffer(2)]],
                         device const float* h [[buffer(3)]], device const half* pred [[buffer(4)]], device const half* succ [[buffer(5)]],
                         uint l [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float ts[TOPK];
    threadgroup uint prev;
    if (sg == 0u && l == 0u) prev = ids[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 0; n < 3u; n++) {
        const uint c = cand[n * TOPK + sg];
        float e = 0.0f;
        for (uint d = l; d < 256u; d += 32u) e += float(pred[(ulong)prev * 256u + d]) * h[n * 256u + d] * float(succ[(ulong)c * 256u + d]);
        e = simd_sum(e) + score[n * TOPK + sg];
        if (l == 0u) ts[sg] = e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = l < TOPK ? ts[l] : MASKED, m = simd_max(v);
            const uint best = simd_min(v == m ? l : 0xFFFFu);
            if (l == 0u) { prev = cand[n * TOPK + best]; ids[n + 1u] = prev; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
