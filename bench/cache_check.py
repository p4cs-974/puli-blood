"""The caches must not change a reply. Every prompt of a session, and of a second process that starts from the saved files, against the
same prompt without any cache. Uses random token ids. cache_check.py MODEL_FOLDER [LONG_TOKENS]"""
import os, random, subprocess, sys, tempfile
from pathlib import Path
here = Path(__file__).resolve().parent.parent; model = sys.argv[1]; long = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
rng = random.Random(1); ids = lambda n: [rng.randrange(1000, 199000) for _ in range(n)]
def run(lines, folder="", n=24):
    env = dict(os.environ, PULI_DRAFTER=str(here / "drafter.safetensors"), PULI_CACHE=folder)
    r = subprocess.run([here / "puli-blood", model, here / "kernels/puli.metal", "-"], input="".join(f"{n}:{m}:{','.join(map(str, p))}\n" for m, p in lines), capture_output=True, text=True, env=env)
    if r.returncode: sys.exit(r.stderr)
    return [l.split(":")[1] for l in r.stdout.splitlines()], [l[13:] for l in r.stderr.splitlines() if any(w in l for w in (" cached=", "saved", "loaded "))]
start = ids(long); a, b, c = start + ids(40), start + ids(60), ids(300)
session = [(long, a), (long, a + ids(30)), (0, c), (long, b), (0, a[:-5] + ids(9))]
with tempfile.TemporaryDirectory() as folder:
    first, log1 = run(session, folder); second, log2 = run([session[3], session[0]], folder)
other = lambda: (0, ids(2))  # shares no start, so the next prompt is read in full
plain = run([x for _, p in session for x in (other(), (0, p))])[0][1::2]
print(*log1, "--- new process", *log2, sep="\n")
ok = [x == y for x, y in zip(first + second, plain + [plain[3], plain[0]])]; print(ok); print("different replies:", len(set(plain)), "of", len(plain))
sys.exit(not all(ok))
