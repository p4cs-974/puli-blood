#include <metal_stdlib>
using namespace metal;
// Ternary matmul by table lookup. One byte code (0..80) = 4 trits; table[code] = signed sum of 4 activations for T tokens.
// Macros: TV (token vectors of 4), R rows per thread, NT threads per group, KT columns per tile.
constant half G[4] = {0.62h, 0.86h, 1.12h, 1.48h};
kernel void lut(device const half* X [[buffer(0)]], device const uint* q [[buffer(1)]], device const uchar* g [[buffer(2)]],
  device const half* s [[buffer(3)]], device const float* r [[buffer(4)]], device float* Y [[buffer(5)]], constant uint4& p [[buffer(6)]],
  uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint N = p.x, M = p.y, K = p.z, t0 = tg.y * TV * 4, row0 = tg.x * NT * R;
  threadgroup half4 tab[(KT/4) * 81][TV];
  float4 acc[R][TV]; for (uint i = 0; i < R; i++) for (uint t = 0; t < TV; t++) acc[i][t] = 0;
  for (uint k0 = 0; k0 < K; k0 += KT) {
    uint kn = min((uint)KT, K - k0);
    for (uint job = tid; job < (kn/4) * 9; job += NT) {
      uint tb = job / 9, a = job % 9; half c0 = half(a/3) - 1, c1 = half(a%3) - 1;
      for (uint t = 0; t < TV; t++) {
        half4 x0, x1, x2, x3; device const half* xp = X + t0*K + t*4*K + k0 + tb*4;
        half4 A = *(device const half4*)(xp), B = *(device const half4*)(xp+K), C = *(device const half4*)(xp+2*K), D = *(device const half4*)(xp+3*K);
        x0 = half4(A.x,B.x,C.x,D.x); x1 = half4(A.y,B.y,C.y,D.y); x2 = half4(A.z,B.z,C.z,D.z); x3 = half4(A.w,B.w,C.w,D.w);
        half4 h = c0*x0 + c1*x1; uint b = tb*81 + a*9;
        half4 m = h - x2, z = h + x2;
        tab[b][t] = m - x3; tab[b+1][t] = m; tab[b+2][t] = m + x3; tab[b+3][t] = h - x3; tab[b+4][t] = h; tab[b+5][t] = h + x3;
        tab[b+6][t] = z - x3; tab[b+7][t] = z; tab[b+8][t] = z + x3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < R; i++) {
      uint row = row0 + i*NT + tid; if (row >= M) break;
      device const uint* qr = q + row*(K/16) + k0/16; device const uchar* gr = g + row*(K/64); device const half* sr = s + row*(K/128);
      for (uint c = 0; c < kn/16; c++) {
        uint w = qr[c], cc = k0/16 + c; half f = G[(gr[cc>>2] >> (2*(cc&3))) & 3] * sr[cc>>3];
        uint b = c*4*81; uint i0 = b + (w & 255), i1 = b + 81 + ((w>>8)&255), i2 = b + 162 + ((w>>16)&255), i3 = b + 243 + (w>>24);
        for (uint t = 0; t < TV; t++) acc[i][t] += float4((tab[i0][t] + tab[i1][t] + tab[i2][t] + tab[i3][t]) * f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < R; i++) { uint row = row0 + i*NT + tid; if (row >= M) break;
    for (uint t = 0; t < TV; t++) for (uint j = 0; j < 4; j++) { uint tok = t0 + t*4 + j; if (tok < N) Y[tok*M + row] = acc[i][t][j] * r[row]; } }
}
