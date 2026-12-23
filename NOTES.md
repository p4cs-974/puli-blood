# puli-blood notes

Blood host + Metal 4 kernels for Loyal Puli 30B. Greedy output matches `puli_mlx.py` on the short (195 tokens) and 1k (246 tokens) prompts. On the 4k prompt it
picks another token once in 246 steps (step 124, logit gap 0.015 against a median gap of 1.5), then the text differs (`bench/diverge.py`).

## Tried
| Change | Result |
|---|---|
| matmul2d prefill, weights decoded into registers | kept, 1.22x over the first tern_gemm (bench/gemm 512) |
| 4-token dot kernel (`tern_dot_small`) | kept, 5.6x over tern_gemm at 4 tokens (bench/gemm 4) |
| matmul2d attention and k/v projections | kept, 1k prefill: attention 838 -> 118 ms, k/v 1286 -> 98 ms |
| Segmented decode attention, concurrent dispatch, 1024-wide norms | kept |
| 81-entry lookup tables in threadgroup memory (bench/lut) | rejected, 1.5-4x slower |
| matmul2d tiles with 64 tokens or 64 rows | rejected, 0.66-0.86x |

## Against puli_mlx.py, both with the drafter (bench/race.sh, 2 alternating runs each, 96 new tokens, same tokens on all three)
| Prompt | Prefill tok/s: MLX / ours | Decode tok/s: MLX / ours |
|---|---|---|
| short (77) | 49.7-52.2 / 81.9-82.2 | 29.3-29.6 / 34.8-34.9 |
| 1k (1019) | 104.6-105.4 / 105.8-105.9 | 23.7-23.8 / 30.0-30.2 |
| 4k (3969) | 100.6-101.8 / 99.8-103.2 | 15.8-17.6 / 27.6-27.8 |

Without the drafter MLX decodes faster: 27.1 / 25.7 / 24.6 against about 24 for us. Long-context recall passes at 2.6k, 5k and 7.5k tokens. Memory with the drafter: 10.15 GB.

The table is from the 8k-context build, before the changes below. They were tested with random weights only (`bench/random_weights.py`), so
speed with the real weights and the drafter has not been measured again.

## Server
`puli-blood serve` (server.blood, chat.blood, tokenizer.blood): one loop, and the engine as a child process (`puli-blood MODEL KERNELS -`).
Engine input, one line each: `MAX_NEW:MARK:TOKENS`, or an empty line to cancel. Output: `REUSED:TOKENS`. End of input: save and exit.
- MARK is the end of the system block. The state there is saved to disk, so every new chat with the same system text and tools starts from it.
- The conversation in memory is saved when another one starts and when the engine stops. Files: `~/Library/Caches/puli-blood`, 12 GB, oldest dropped first.
- Functions that a chat gains later (T3 Code does this) are listed where they appeared. In the system block they would force a full read. The model's
  template has no such form, and how well Puli uses functions listed this way is untested.
- Sliding layers keep 16,384 positions, so a chat can go back about 14,000 tokens without reading again.

## Loading
8.1 s -> about 1 s with the files in the system's cache. The unpack kernel did sixteen 64-bit divisions per word: now four table lookups. One GPU command per layer,
while the next layer is read.

## Checks
- `bench/server_check.py`: prompts against transformers, then the server with a stand-in engine. No GPU or weights.
- `bench/cache_check.py`, `bench/long_check.py`: cached, saved and rewound replies against fresh ones. `bench/latency.py`: first token through the server.
- `PULI_DRAFTER=PATH` turns the drafter on (`convert_drafter.py` writes it).
- `PULI_PROFILE=1`: GPU time per kernel.
