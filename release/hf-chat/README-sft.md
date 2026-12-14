---
license: mit
library_name: nanochat
base_model: dengfuping/nanochat-1.4b-d24
pipeline_tag: text-generation
tags:
  - nanochat
  - gpt
  - sft
  - chat
  - instruction-tuned
  - text-generation
datasets:
  - HuggingFaceTB/smol-smoltalk
  - cais/mmlu
  - openai/gsm8k
language:
  - en
---

# nanochat-1.4b-d24-sft

The SFT (supervised fine-tuning) stage on top of
[nanochat-1.4b-d24](https://huggingface.co/dengfuping/nanochat-1.4b-d24): 467 steps
(about one epoch) on 490M tokens of chat and multiple-choice data, starting from the
pretrained step 8352. It turns the base model into something that answers questions
instead of continuing text.

On the five-task chat evaluation used in this study, ChatCORE goes from **-0.0113**
(base) to **0.2225**.

## Model family

| Stage | Repo | What it adds |
| --- | --- | --- |
| Base | [`dengfuping/nanochat-1.4b-d24`](https://huggingface.co/dengfuping/nanochat-1.4b-d24) | text continuation, CORE 0.2586 |
| SFT | **this repo** | chat format, ChatCORE 0.2225 |
| RL | [`dengfuping/nanochat-1.4b-d24-rl`](https://huggingface.co/dengfuping/nanochat-1.4b-d24-rl) | GRPO on GSM8K, GSM8K 16.83%, ChatCORE 0.2375 |

All three are grouped in the [nanochat 1.4B d24 collection](https://huggingface.co/collections/dengfuping/nanochat-14b-d24-6b1f8fcd1be747ba0b37cbfe).

## Results

Deterministic sampling (`temperature 0`, `top_k 50`), same script for both models:

| Task | Base | SFT |
| --- | --- | --- |
| ARC-Easy | 25.08% | **62.92%** |
| ARC-Challenge | 22.70% | **48.72%** |
| MMLU | 23.00% | **36.63%** |
| GSM8K | 0.00% | **3.18%** |
| HumanEval | 0.00% | **10.37%** |
| ChatCORE | -0.0113 | **0.2225** |

ChatCORE centers each task at its random baseline (0.25 for the multiple-choice
tasks, 0 for the two generative ones) and averages the five equally.

ARC-Easy, ARC-Challenge and HumanEval are **not** in the training mixture, so those
gains are instruction-following rather than memorisation. MMLU and GSM8K are repeated
in the mixture (3x and 4x) and should be read with that in mind.

## Training

| Field | Value |
| --- | --- |
| Start checkpoint | base `d24a64r12`, step 8352; inherits the Muon momentum, resets the learning rate |
| Data | SmolTalk train 460K + MMLU `auxiliary_train` x3 + GSM8K train x4 = 789,759 rows |
| Steps / tokens | 467 steps (~1 epoch), 489.7M tokens |
| Validation bits-per-byte | 0.4384 -> **0.2753** (2M held-out tokens) |
| Training time | 3 h 35 m of training, 3 h 43 m wall clock |
| Hardware | 2x NVIDIA L20 (46 GB), bf16, 36.6 GB peak per card |

## Files

| File | What it is |
| --- | --- |
| `model.safetensors` | bf16 weights (2.77 GB); per-layer scalars stay fp32 |
| `config.json` | architecture + training metadata |
| `model.py` | standalone `torch`-only implementation of the architecture |
| `generate.py` | CLI for one conversation turn |
| `tokenizer_config.json` | BPE tables as JSON (rebuild with `tiktoken`) |
| `tokenizer.pkl` | the same encoding as a pickled `tiktoken.Encoding` |
| `token_bytes.pt` | token id -> raw bytes, used for bits-per-byte evaluation |

## Usage

This is a chat model, so the prompt must be wrapped in the conversation tokens it was
trained on. `generate.py` does that for you:

```bash
pip install torch safetensors tiktoken
python generate.py --prompt "What is 2 + 2?" --max-tokens 128
```

The format it builds is:

```
<|bos|> <|user_start|> ... <|user_end|> <|assistant_start|> ... <|assistant_end|>
```

Generation stops at `<|assistant_end|>`. A bare question without these tokens makes
the model continue the text, like the base model.

## Limitations

- **English only.** The training mixture has no Chinese, and a Chinese prompt decodes
  to replacement characters. This is a data gap, not a training bug.
- **GSM8K is weak** (3.18%): the SFT mixture only sees GSM8K as examples, no reward.
- Not safety-tuned and not RLHF-aligned. Treat output as a research artifact.
- Context is 2048 tokens; only the final layer attends to the full context.
- The underlying 8.76B-token pretraining run is well below Chinchilla-optimal for
  this parameter count, so the ceiling is the base model's, not this fine-tune's.
