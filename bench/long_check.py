"""Past the 16,384-row ring: go back a few tokens after it wrapped, then again in a new process from the saved file. Both must match a
full read. Uses random token ids. long_check.py MODEL_FOLDER [TOKENS]
For a quick run, build a copy with smaller SLIDING_CAP and DRAFT_CAP, name it in PULI_BIN, and pass a few more TOKENS than those."""
import os, random, subprocess, sys, tempfile
from pathlib import Path
here = Path(__file__).resolve().parent.parent; model = sys.argv[1]; long = int(sys.argv[2]) if len(sys.argv) > 2 else 16700
rng = random.Random(2); ids = lambda n: [rng.randrange(1000, 199000) for _ in range(n)]
def run(prompts, folder=""):
    env = dict(os.environ, PULI_DRAFTER=str(here / "drafter.safetensors"), PULI_CACHE=folder)
    r = subprocess.run([os.environ.get("PULI_BIN", here / "puli-blood"), model, here / "kernels/puli.metal", "-"], input="".join(f"24:0:{','.join(map(str, p))}\n" for p in prompts), capture_output=True, text=True, env=env)
    if r.returncode: sys.exit(r.stderr)
    print(*[l for l in r.stderr.splitlines() if any(w in l for w in ("cached=", "saved", "loaded "))], sep="\n", flush=True)
    return [l.split(":")[1] for l in r.stdout.splitlines()]
a = ids(long); b = a[:-5] + ids(9); more = ids(9); nums = lambda r: [int(x) for x in r.split(",") if x]
with tempfile.TemporaryDirectory() as folder:
    _, rewound = run([a, b], folder); c = b + nums(rewound) + more; restored, = run([c], folder)
plain, longer = run([b, b + nums(rewound) + more])
print("rewound:", rewound == plain, " restored:", restored == longer); sys.exit(not (rewound == plain and restored == longer))
