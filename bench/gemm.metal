#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// Tile sweep for the ternary prefill matmul. Each simdgroup owns GM x GN blocks of 8x8; SM x SN simdgroups share the unpacked tile.
constant half G[4] = {0.62h, 0.86h, 1.12h, 1.48h};
#define TMK (GM*8*SM)
#define TNK (GN*8*SN)
#define NT (32*SM*SN)
#define ST (BK+PAD)
kernel void gemm(device const half* X [[buffer(0)]], device const uint* q [[buffer(1)]], device const uchar* g [[buffer(2)]],
  device const half* s [[buffer(3)]], device const float* r [[buffer(4)]], device float* Y [[buffer(5)]], constant uint4& p [[buffer(6)]],
  uint l [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint N = p.x, M = p.y, K = p.z, n0 = tg.x*TNK, m0 = tg.y*TMK, tid = sg*32 + l;
  threadgroup half A[TMK*ST], B[TNK*ST];
  uint sm = (sg / SN)*GM*8, sn = (sg % SN)*GN*8;
  simdgroup_matrix<ACC,8,8> C[GM][GN];
  for (uint i=0;i<GM;i++) for (uint j=0;j<GN;j++) C[i][j] = make_filled_simdgroup_matrix<ACC,8,8>(0);
  constexpr uint2 M2 = uint2(0xC000C000u);
  for (uint k0 = 0; k0 < K; k0 += BK) {
    for (uint j = tid; j < TMK*(BK/16); j += NT) {
      uint row = j/(BK/16), c = j%(BK/16); threadgroup half4* o = (threadgroup half4*)(A + row*ST + c*16); bool ok = m0+row < N;
      device const half4* xp = (device const half4*)(X + (ulong)(ok ? m0+row : 0)*K + k0 + c*16);
      for (uint i=0;i<4;i++) o[i] = ok ? xp[i] : half4(0);
    }
    for (uint j = tid; j < TNK*(BK/16); j += NT) {
      uint row = n0 + j/(BK/16), c = j%(BK/16), cc = k0/16 + c; threadgroup half4* o = (threadgroup half4*)(B + (j/(BK/16))*ST + c*16);
      row = min(row, M-1); uint w = q[(ulong)row*(K/16) + cc]; half f = G[(g[(ulong)row*(K/64) + cc/4] >> (2*(cc&3))) & 3] * s[(ulong)row*(K/128) + cc/8];
      o[0] = as_type<half4>(uint2(w, w<<2) & M2)*f; o[1] = as_type<half4>(uint2(w<<4, w<<6) & M2)*f;
      o[2] = as_type<half4>(uint2(w<<8, w<<10) & M2)*f; o[3] = as_type<half4>(uint2(w<<12, w<<14) & M2)*f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 a[GM], b[GN];
      for (uint i=0;i<GM;i++) simdgroup_load(a[i], A + (sm + i*8)*ST + kk, ST);
      for (uint j=0;j<GN;j++) simdgroup_load(b[j], B + (sn + j*8)*ST + kk, ST, ulong2(0,0), true);
      for (uint i=0;i<GM;i++) for (uint j=0;j<GN;j++) simdgroup_multiply_accumulate(C[i][j], a[i], b[j], C[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // each 8x8 block: store to a small per-simdgroup tile, then scale and write
  threadgroup ACC O[SM*SN][64];
  for (uint i=0;i<GM;i++) for (uint j=0;j<GN;j++) {
    simdgroup_store(C[i][j], O[sg], 8); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e=l;e<64;e+=32) { uint tok = m0+sm+i*8+e/8, row = n0+sn+j*8+e%8; if (tok<N && row<M) Y[(ulong)tok*M+row] = float(O[sg][e])*r[row]*0.5f; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
