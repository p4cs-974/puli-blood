#!/bin/bash
# race.sh: this build against puli_mlx.py, both with the drafter, alternating twice. Prints speed and token hashes. About 6 minutes.
# Token files: /tmp/puli_toks_{short,med_1k,long_4k}.txt
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
blood() { for f in short med_1k long_4k; do
  e=$(mktemp); h=$(PULI_DRAFTER=$here/drafter.safetensors ./puli-blood ../Puli kernels/puli.metal @/tmp/puli_toks_$f.txt 96 512 2>"$e" | md5 | cut -c1-8)
  echo "blood $(grep -o 'in=.*' "$e" | sed 's/gpu_mem.*//') tokens=$h"; rm "$e"; done; }
mlx() { (cd .. && DRAFT=1 .venv/bin/python puli-blood/bench/mlx_ref.py 96 /tmp/puli_toks_{short,med_1k,long_4k}.txt 2>&1 | grep ^mlx); }
blood; mlx; blood; mlx
