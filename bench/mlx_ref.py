"""Reference tokens and speed from puli_mlx.py: mlx_ref.py MAX_NEW FILE... ; DRAFT=1 uses the drafter. The first file runs once untimed, to warm up."""
import hashlib, os, sys, time
sys.path.insert(0, "Puli")
import puli_mlx as P
m = P.Puli("Puli"); d = P.load_drafter("Puli-DFlash2") if os.environ.get("DRAFT") else None
load = lambda f: [int(x) for x in open(f).read().split(",")]
list(P.generate(m, load(sys.argv[2]), 16, 0.0, drafter=d))
for f in sys.argv[2:]:
    ids = load(f); t0 = time.time(); out = []; t1 = None; checks = -1
    for new in P.generate(m, ids, int(sys.argv[1]), 0.0, drafter=d):
        t1 = t1 or time.time(); out += new; checks += 1
    t2 = time.time(); s = ",".join(map(str, out)) + "\n"
    print(f"mlx in={len(ids)} out={len(out)} prefill={len(ids)/(t1-t0):.1f} tok/s decode={(len(out)-1)/(t2-t1):.1f} tok/s step={(t2-t1)/checks*1e3:.1f}ms tokens/step={(len(out)-1)/checks:.2f} tokens={hashlib.md5(s.encode()).hexdigest()[:8]}", flush=True)
