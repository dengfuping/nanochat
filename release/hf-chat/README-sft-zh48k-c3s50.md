---
license: mit
library_name: nanochat
pipeline_tag: text-generation
tags:
  - nanochat
  - gpt
  - sft
  - chat
  - instruction-tuned
  - bilingual
  - chinese
  - experimental
datasets:
  - HuggingFaceTB/smol-smoltalk
  - cais/mmlu
  - openai/gsm8k
  - m-a-p/COIG-CQIA
  - BelleGroup/train_0.5M_CN
  - YeungNLP/firefly-train-1.1M
  - m-a-p/CodeFeedback-Filtered-Instruction
language:
  - zh
  - en
---

# nanochat-1.4b-d24-zh48k-sft-c3s50

Experimental bilingual (Chinese/English) instruction-tuned checkpoint built on the
`d24a64r12zh48k` bilingual base (24 layers, 1.736B parameters, 49,152-vocab
`tokenizer_zh48k`). This is a model-soup checkpoint:
`0.5 × d24a64r12zh48k-code3 (step 48) + 0.5 × d24a64r12zh48k-soup05 (step 1)`.

**Status: research candidate, not fully target-passing.** It is the best balanced
checkpoint from the bilingual SFT study; HumanEval is still below the 10% goal and
the bilingual base CORE is below the GPT-2 line.

## Results (greedy chat evaluation)

| Task | Score |
| --- | --- |
| C-Eval | 30.24% |
| CMMLU | 30.82% |
| CMATH | 20.77% |
| ARC-Easy | 56.61% |
| ARC-Challenge | 44.80% |
| MMLU | 35.13% |
| GSM8K | 11.30% |
| HumanEval | **9.15%** (15/164) |
| ChatCORE | **0.2050** |

## Training lineage

| Stage | Checkpoint | Notes |
| --- | --- | --- |
| Base pretraining | `d24a64r12zh48k` | 8,640 steps / 9.06B tokens, ClimbMix 70% + Fineweb-Edu-Chinese 30%, 49,152 vocab; CORE 0.2433 |
| Stage-1 SFT | `d24a64r12zh48k` step 455 | 455 steps bilingual instruction mix |
| Stage-2 MCQ | `d24a64r12zh48k-mcq` step 42 | decontaminated Chinese multiple-choice SFT |
| Stage-3 code | `d24a64r12zh48k-code` step 56 | English code recovery SFT |
| Stage-5 soup | `d24a64r12zh48k-soup05` step 1 | 0.5 stage-2 + 0.5 stage-3 |
| Stage-6 rebalance | `d24a64r12zh48k-code2` step 40 | low-LR English/code rebalance |
| Stage-7 code3 | `d24a64r12zh48k-code3` step 48 | added CodeFeedback Python data, 48 steps |
| **This model (c3s50)** | `d24a64r12zh48k-soup-c3s50` step 1 | 0.5 code3 + 0.5 soup05 |

## Files

| File | What it is |
| --- | --- |
| `model.safetensors` | bf16 weights (per-layer scalars stay fp32) |
| `config.json` | architecture + training/soup metadata |
| `model.py` | standalone torch-only architecture |
| `generate.py` | CLI for one conversation turn |
| `tokenizer_config.json` | 49,152-vocab BPE tables as JSON |
| `tokenizer.pkl` | the same encoding as a pickled tiktoken Encoding |
| `token_bytes.pt` | token id -> raw bytes for bits-per-byte evaluation |

## Usage

```bash
pip install torch safetensors tiktoken
python generate.py --prompt "请用三句话介绍一下北京。" --max-tokens 128
```

The chat format is `<|bos|> <|user_start|> ... <|user_end|> <|assistant_start|> ... <|assistant_end|>`.

## Limitations

- **Not target-passing:** HumanEval 9.15% < 10% target; bilingual base CORE 0.2433 <
  GPT-2 line 0.256525; C-Eval/CMMLU only ~30% (barely above 25% random), so Chinese
  knowledge is still weak.
- Chinese instruction following/translation/code work on simple cases, but factual
  and multi-step math answers often fail; knowledge tasks remain unreliable.
- `soup05` alone is stronger on CMATH/CMMLU/GSM8K/MMLU/ARC-Easy; `code2` has slightly
  higher ChatCORE (0.2058); c3s50 trades a little of each for higher HumanEval.
- Not safety-tuned or RLHF-aligned; treat as a research artifact.
- Trained with a 2,048-token context; only the final layer attends to the full context.
