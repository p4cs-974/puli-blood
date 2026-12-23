"""One-time: shrink z-lab's DFlash2 drafter (5.5 GB BF16) to the format puli-blood reads (about 1.7 GB).

    python convert_drafter.py ../Puli-DFlash2/model.safetensors drafter.st

Linear layers become 4-bit codes minus 7.5 times one FP16 scale per 64 weights, the same format as Puli's own 4-bit layers.
The scale of each group is the best of 9 by squared error. Norms and convolution kernels become FP32, codebooks FP16."""
import sys
import mlx.core as mx

src, dst = sys.argv[1:3]
w = mx.load(src); out = {}
def quantize(v):
    M, K = v.shape; g = v.astype(mx.float32).reshape(M, K // 64, 64); top = mx.maximum(mx.abs(g).max(-1, keepdims=True), 1e-8) / 7.5
    best = None
    for f in (1.0, 0.96, 0.92, 0.88, 0.84, 0.8, 0.75, 0.7, 0.65):
        s = (top * f).astype(mx.float16).astype(mx.float32); s = mx.maximum(s, 6e-8)
        q = mx.clip(mx.round(g / s + 7.5), 0, 15); e = ((( q - 7.5) * s - g) ** 2).sum(-1, keepdims=True)
        if best is None: best = (e, q, s)
        else: b = e < best[0]; best = tuple(mx.where(b, n, o) for n, o in zip((e, q, s), best))
        mx.eval(*best)
    e, q, s = best; q = q.astype(mx.uint8).reshape(M, K)
    return q[:, 0::2] | (q[:, 1::2] << 4), s.reshape(M, K // 64).astype(mx.float16), (e.sum() / (g ** 2).sum()).item()
for k in sorted(w):
    v = w.pop(k); n = k.removesuffix(".weight")
    if "codebook" in k: out[n] = v.astype(mx.float16)
    elif v.ndim == 2:
        out[n + ".q"], out[n + ".s"], err = quantize(v); print(f"{n:44} {v.shape} relative squared error {err:.4f}", flush=True)
    else: out[n] = v.astype(mx.float32)
    mx.eval([x for kk, x in out.items() if kk.startswith(n)]); del v; mx.clear_cache()
mx.save_safetensors(dst, out)
