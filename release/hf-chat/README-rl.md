---
license: mit
library_name: nanochat
base_model: dengfuping/nanochat-1.4b-d24-sft
pipeline_tag: text-generation
tags:
  - nanochat
  - gpt
  - reinforcement-learning
  - grpo
  - gsm8k
  - chat
  - text-generation
datasets:
  - openai/gsm8k
language:
  - en
---

# nanochat-1.4b-d24-rl

The GRPO stage on top of
[nanochat-1.4b-d24-sft](https://huggingface.co/dengfuping/nanochat-1.4b-d24-sft): one
epoch (467 steps) of reinforcement learning on the GSM8K training split, rewarded only
by answer correctness. It raises GSM8K from 3.18% to **16.83%** and leaves the other
four evaluation tasks where they were.

This is the checkpoint that closes the pipeline base -> SFT -> RL for this study.

## Model family

| Stage | Repo | What it adds |
| --- | --- | --- |
| Base | [`dengfuping/nanochat-1.4b-d24`](https://huggingface.co/dengfuping/nanochat-1.4b-d24) | text continuation, CORE 0.2586 |
| SFT | [`dengfuping/nanochat-1.4b-d24-sft`](https://huggingface.co/dengfuping/nanochat-1.4b-d24-sft) | chat format, ChatCORE 0.2225 |
| RL | **this repo** | GRPO on GSM8K, GSM8K 16.83%, ChatCORE 0.2375 |

All three are grouped in the [nanochat 1.4B d24 collection](https://huggingface.co/collections/dengfuping/nanochat-14b-d24-6b1f8fcd1be747ba0b37cbfe).

## Results

Deterministic sampling (`temperature 0`, `top_k 50`), same script for all three models:

| Task | Base | SFT | RL | Change vs SFT |
| --- | --- | --- | --- | --- |
| ARC-Easy | 25.08% | 62.92% | 62.21% | -0.71 |
| ARC-Challenge | 22.70% | 48.72% | 48.81% | +0.09 |
| MMLU | 23.00% | 36.63% | 36.31% | -0.32 |
| GSM8K | 0.00% | 3.18% | **16.83%** | **+13.65** |
| HumanEval | 0.00% | 10.37% | 5.49% | -4.88 |
| ChatCORE | -0.0113 | 0.2225 | **0.2375** | +0.0150 |

GSM8K is 5.3x the SFT score. HumanEval drops from 17/164 to 9/164; those two Wilson
95% intervals overlap (6.6-16.0% vs 2.9-10.1%), so the sample is too small to claim
code ability broke, but the direction is negative and worth flagging.

Held-out pass@k during training (100 GSM8K test problems, 8 samples each, temperature
1.0): pass@1 1% -> **16%**, pass@8 13% -> **36%**. Mean reward 0.06 -> 0.23, mean
completion length 245 -> 127 tokens.

## Training

| Field | Value |
| --- | --- |
| Start checkpoint | SFT `d24a64r12`, step 467 |
| Data | GSM8K `main`/`train`, 7,473 problems, 1 epoch |
| Steps | 467 (7,473 / 16) |
| Batch | 16 problems per step (8 per card) x 16 samples = 256 rollouts |
| Sampling | temperature 1.0, top-k 50, at most 256 new tokens |
| Learning rates | embedding 0.2, unembedding 0.004, matrix 0.02, scaled by 0.05, linear to 0 |
| Intermediate eval | every 60 steps: pass@k on 100 problems x 8 samples |
| Training time | 3 h 17 m on 2x NVIDIA L20 |
| Evaluation time | 12 m 27 s for the five-task chat eval |

Reward is binary: the final answer after the calculator tool call either matches the
GSM8K label or it does not. There is no KL term against the SFT model in this run.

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

```bash
pip install torch safetensors tiktoken
python generate.py --prompt "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
```

The prompt is wrapped as
`<|bos|> <|user_start|> ... <|user_end|> <|assistant_start|> ... <|assistant_end|>`,
and generation stops at `<|assistant_end|>`.

## Limitations

- **Only correct-answer tasks are rewarded.** Math word problems get better; nothing
  else does. ARC, MMLU and HumanEval are flat or down, which is what the reward
  function asks for.
- **No KL constraint**, so the HumanEval regression is unguarded by design.
- **English only**, same as the SFT stage: the mixture has no Chinese and a Chinese
  prompt decodes to replacement characters.
- One epoch is not enough to say this has converged; a second epoch may still move
  pass@k.
- Not safety-tuned. Research artifact, not a product.
