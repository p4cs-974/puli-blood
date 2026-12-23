"""Random weights with the names, types and shapes of Loyal Puli 30B's files, to test the engine without the model.
random_weights.py PULI_FOLDER OUT_FOLDER [FILES]. Reads only the headers of the .st files."""
import json, struct, sys
from pathlib import Path
import numpy as np
src, dst = map(Path, sys.argv[1:3]); dst.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
def values(name, kind, n):
    if kind == "BF16": return np.full(n, 0x3F80, np.uint16)                      # 1.0
    if name.endswith(".d"): return rng.choice(np.array([-1, 1], np.float16), n)
    if name.endswith((".s", ".r")) and kind == "F16": return np.full(n, 0.03 if name.endswith(".s") else 1.0, np.float16)
    if name.endswith(".s") and where == "scales.st": return np.zeros(n, np.uint8)  # 2 ** (-128 / 24): outputs near 1
    return rng.integers(0, 243 if name.endswith(".q") and "layer" in where else 256, n, np.uint8)
for f in sorted(src.glob(sys.argv[3] if len(sys.argv) > 3 else "*.st")):
    where = f.name; raw = f.open("rb"); size = struct.unpack("<Q", raw.read(8))[0]; head = raw.read(size); raw.close()
    with (dst / f.name).open("wb") as out:
        out.write(struct.pack("<Q", size) + head); base = out.tell(); h = json.loads(head); h.pop("__metadata__", None)
        for k, v in h.items():
            a, b = v["data_offsets"]; width = 1 if v["dtype"] in ("U8", "I8") else 2
            out.seek(base + a); out.write(values(k, v["dtype"], (b - a) // width).tobytes())
    print(f.name, end=" ", flush=True)
