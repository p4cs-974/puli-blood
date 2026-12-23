# puli-blood

An engine and local chat server for [Loyal Puli 30B](https://loyal.ai/puli), written in [Blood](https://blood-lang.org) and Metal.

**Powered by Loyal Puli 30B by [Loyal](https://loyal.ai).** This is an independent project. Loyal did not make or endorse it.

- 128k context, thinking and tool calls
- OpenAI-compatible server on `127.0.0.1:8789`
- Read prompts are saved on disk: a new chat with the same system prompt and tools does not read them again
- The model leaves memory after 20 idle minutes

## Run it

You need an Apple silicon Mac with about 13 GB of free memory. It has only been tested on an M4 Pro (24 GB) with macOS 27.2.

```sh
curl -LO https://github.com/p4cs-974/puli-blood/releases/latest/download/puli-blood-macos-arm64.tar.gz
tar xzf puli-blood-macos-arm64.tar.gz && cd puli-blood
hf download p4cs-974/puli-blood --local-dir models/Puli
mv models/Puli/drafter.safetensors .
./puli-blood serve
```

[p4cs-974/puli-blood](https://huggingface.co/p4cs-974/puli-blood) bundles Loyal's unchanged weights from [LoyalAI/Loyal-Puli-30B](https://huggingface.co/LoyalAI/Loyal-Puli-30B) together with the optional 4-bit drafter (1.5 GB), which makes replies faster. You can also download the weights from Loyal directly and grab `drafter.safetensors` from the [GitHub release](https://github.com/p4cs-974/puli-blood/releases/latest). `hf` is the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). The first request loads the model.

```sh
curl 127.0.0.1:8789/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

Point any OpenAI-compatible client at `http://127.0.0.1:8789/v1`, model `loyal-puli-30b`. Good to know:

- Replies always take the most likely token. `temperature` and other sampling settings are ignored.
- Images are not read.
- `chat_template_kwargs.reasoning_strength` or `reasoning_effort`: `low` (default), `medium`, `high`, `xhigh`.
- `POST /models/unload` frees the memory. `GET /v1/models` says whether the model is loaded and busy.
- Options: `--port`, `--model FOLDER`, `--idle-unload SECONDS`. Saved prompts go to `~/Library/Caches/puli-blood` (12 GB at most), or to `PULI_CACHE`.
- Tools that a chat gains later are listed at that point of the chat, not at its start, so nothing is read again. This differs from the model's own template.

## Build it

Install [Blood](https://github.com/anomalyco/blood), then `blood build puli_blood.main -o puli-blood`. `convert_drafter.py` (needs `mlx`) makes `drafter.safetensors`
from [z-lab/Muse-Glimmer-30B-DFlash2](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2).

Measurements and checks are in [NOTES.md](NOTES.md).

## Licences

- This code: MIT.
- The Puli weights are not in this repository. They are under Loyal's
  [No Anthropic License v1.0](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/main/LICENSE-NAL.txt). Read it before you use them: among other things it
  forbids connecting the model to Anthropic products, and asks you to show the credit above.
- `drafter.safetensors` is a modified copy of z-lab's DFlash2 drafter, reduced to 4 bits, under Apache 2.0. See [NOTICE](NOTICE).
