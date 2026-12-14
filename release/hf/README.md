---
license: mit
library_name: nanochat
tags:
  - nanochat
  - gpt
  - base-model
  - pretrained
  - text-generation
datasets:
  - karpathy/climbmix-400b-shuffle
language:
  - en
---

# nanochat-1.4b-d24 (1.38B base model)

A 1.38B-parameter GPT-style language model trained **from scratch** on 8.76B tokens
of ClimbMix-400B, as the third training round of a nanochat study. It is a *base*
model: it continues text, it does not follow instructions or hold a conversation.

This is a small, fully reproducible research checkpoint. On the CORE benchmark it
scores 0.2586, slightly above GPT-2 (0.2565), while seeing ~360x less training
data (8.8B vs ~3T tokens) at a comparable parameter count (1.38B vs 1.56B).

## Model family

This repo is the first of three stages. Each stage keeps its own repo so the
weights, metrics and `generate.py` interface stay unambiguous:

| Stage | Repo | What it adds |
| --- | --- | --- |
| Base | **this repo** | text continuation, CORE 0.2586 |
| SFT | [`dengfuping/nanochat-1.4b-d24-sft`](https://huggingface.co/dengfuping/nanochat-1.4b-d24-sft) | chat format, ChatCORE 0.2225 |
| RL | [`dengfuping/nanochat-1.4b-d24-rl`](https://huggingface.co/dengfuping/nanochat-1.4b-d24-rl) | GRPO on GSM8K, GSM8K 16.83%, ChatCORE 0.2375 |

All three are grouped in the [nanochat 1.4B d24 collection](https://huggingface.co/collections/dengfuping/nanochat-14b-d24-6b1f8fcd1be747ba0b37cbfe).

## Results

| Metric | Value |
| --- | --- |
| Parameters | 1,384,122,122 (1.38B; 679M non-embedding) |
| Validation bits-per-byte (ClimbMix held-out) | **0.6974** |
| CORE score (centered, GPT-2 = 0.2565) | **0.2586** |
| Training tokens | 8,757,706,752 |
| Training compute | 4.18e19 FLOPs |
| Training wall clock | 48.6 h on 2x NVIDIA L20 (46 GB, bf16) |
| Final checkpoint | step 8352 |

## Architecture

| Field | Value |
| --- | --- |
| Layers | 24 |
| Attention heads / KV heads | 12 / 12 |
| Embedding dim | 1536 (head dim 128) |
| Context length | 2048 |
| Vocabulary | 32768 (custom BPE) |
| Sliding-window pattern | `SSSL` (768 / 768 / 768 / 2048, tiled; last layer full) |
| Positional encoding | RoPE, base 100000 |
| MLP | relu^2, no biases |

Design details that differ from a plain GPT-2 style transformer, all implemented
in `model.py`:

- **Untied embeddings.** `transformer.wte.weight` and `lm_head.weight` are separate.
- **Per-layer residual scalars** (`resid_lambdas`, `x0_lambdas`): each layer scales
  the residual stream and blends the initial embedding back in.
- **Smear.** The previous token's embedding is gated into the current position,
  giving the model cheap bigram information.
- **Backout.** The mid-layer residual (layer 12) is subtracted before the final
  projection, removing low-level features from the logit computation.
- **Value embeddings (ResFormer).** Alternating layers add a gated value-embedding
  table to the value vectors.
- **QK norm + 1.2x q/k scale** and a **logit softcap of 15**.

## Files

| File | What it is |
| --- | --- |
| `model.safetensors` | bf16 weights (2.77 GB); per-layer scalars stay fp32 |
| `config.json` | architecture + training metadata |
| `model.py` | standalone `torch`-only implementation of the architecture |
| `generate.py` | CLI for text continuation |
| `tokenizer_config.json` | BPE tables as JSON (rebuild with `tiktoken`) |
| `tokenizer.pkl` | the same encoding as a pickled `tiktoken.Encoding` |
| `token_bytes.pt` | token id -> raw bytes, used for bits-per-byte evaluation |

## Usage

```bash
pip install torch safetensors tiktoken
python generate.py --prompt "The capital of France is" --max-tokens 80
```

Or from Python:

```python
import torch
from model import NanochatGPT
from generate import load_tokenizer, generate

model = NanochatGPT.from_pretrained(".", device="cuda")
tokenizer = load_tokenizer(".")
print(generate(model, tokenizer, "Water boils at a temperature of", max_tokens=60))
```

Prefix every prompt with `<|bos|>` (as `generate.py` does). Documents in the
training data all start with it, and omitting it measurably degrades output.

The weights were verified to reproduce the training checkpoint's logits: loading
`model.safetensors` into `model.py` gives bit-identical logits to the original
fp32-master checkpoint on the prompts used in the release check.

## Limitations

- Base model: not instruction-tuned, not safety-tuned. Treat all output as raw
  text continuation; do not deploy it as an assistant.
- Training data is English web text (ClimbMix), so other languages are weak.
- 8.76B tokens is far below Chinchilla-optimal for 1.38B parameters (~28B tokens);
  further training would likely improve the metrics above.
- Context is 2048 tokens; only the final layer attends to the full context.
