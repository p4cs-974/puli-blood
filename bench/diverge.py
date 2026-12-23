"""diverge.py PROMPT_FILE OUR_TOKENS_FILE: force our tokens through MLX and list every step where MLX prefers another token."""
import sys; sys.path.insert(0, "Puli")
import mlx.core as mx, puli_mlx as P
ids = [int(x) for x in open(sys.argv[1]).read().split(",")]; ours = [int(x) for x in open(sys.argv[2]).read().split(",")]
m = P.Puli("Puli"); c = m.cache(); cap, mult = m.c["final_logit_softcapping"], m.c["output_multiplier"]
for i in range(0, len(ids), 2048): y = m(mx.array([ids[i:i+2048]]), c); mx.eval(y)
bad = []; margins = []
for i, t in enumerate(ours):
    l = mx.tanh(y[0, -1].astype(mx.float32) * mult / cap) * cap; top = mx.argsort(-l)[:2].tolist()
    margins.append(l[top[0]].item() - l[top[1]].item())
    if top[0] != t: bad.append((i, t, top[0], round(l[top[0]].item() - l[t].item(), 4)))
    y = m(mx.array([[t]]), c); mx.eval(y)
print(f"{len(ours)} tokens, {len(bad)} disagree (step, ours, mlx, logit gap): {bad}"); print("median top-2 gap", round(sorted(margins)[len(margins)//2], 3))
