# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat is the simplest experimental harness for training LLMs. It is designed to run on a single GPU node, the code is minimal/hackable, and it covers all major LLM stages including tokenization, pretraining, finetuning, evaluation, and inference. For example, you can train your own GPT-2 capability LLM (which cost ~$43,000 to train in 2019) for only $48 (~2 hours of 8XH100 GPU node) and then talk to it over a simple CLI. On a spot instance, the total cost can be closer to ~$15. More generally, nanochat is configured out of the box to train an entire miniseries of compute-optimal models by setting one single complexity dial: `--depth`, the number of layers in the GPT transformer model (GPT-2 capability happens to be approximately depth 26). All other hyperparameters (the width of the transformer, number of heads, learning rate adjustments, training horizons, weight decays, ...) are calculated automatically in an optimal way.

For questions about the repo, I recommend either using [DeepWiki](https://deepwiki.com/karpathy/nanochat) from Devin/Cognition to ask questions about the repo, or use the [Discussions tab](https://github.com/karpathy/nanochat/discussions), or come by the [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) channel on Discord.

---

## Training on 2x L20

Upstream's reference node is an 8xH100 box, with A100 called out as a slower fallback. This fork
takes the opposite trade-off: run the same recipe on **two 46 GB sm89 cards**, which is how the
released [`nanochat-1.4b-d24`](https://huggingface.co/dengfuping/nanochat-1.4b-d24) checkpoint was
trained. It is not a leaderboard entry, because the leaderboard is defined on an 8xH100 node, but the
recipe and the CORE evaluation are the same.

| | Value |
| --- | --- |
| GPUs | 2x NVIDIA L20, 46,068 MiB each (44.4 GiB usable), sm89, driver 570.86.10 / CUDA 12.8 |
| Model | `--depth 24 --aspect-ratio 64`: 1,384,122,122 params (679M non-embedding), seq 2048, vocab 32768 |
| Precision | bf16 compute, fp8 linear layers (tensorwise; 144 of 158 converted), FA3 attention |
| Batch | 1,048,576 tokens: 2 ranks x 8 x 2048, gradient accumulation 32 |
| Steps / tokens | 8,352 steps / 8,757,706,752 tokens (target param:data ratio 12) |
| Compute | 4.182e19 FLOPs |
| Throughput | 20.95 s/step, 50,030 tok/s for both cards (~25,000 per card) |
| Peak VRAM | 29,239 MiB per card, with no activation checkpointing and no momentum offload |
| Wall clock | 48.55 h of training, 49 h 27 m including the final CORE and the periodic evals |
| Validation bpb | 0.6974 on 2M tokens (training log), 0.7144 on 20M tokens (separate eval pass) |
| CORE | 0.2586 over 22 tasks; GPT-2 is 0.256525 |

![Validation loss and CORE score for the 1.38B run on 2x L20](dev/l20_training_curve.png)

Read the CORE number as a tie, not a win: the margin over GPT-2 is 0.0021, while a single CORE
evaluation at this model size moves by about ±0.008. The 20M-token validation bpb, 0.7144, is also
below the 0.718-0.719 the ClimbMix leaderboard entries report, but those use the default 40M-token
eval budget, so treat it as corroboration rather than a like-for-like number. One run is not enough
to claim a stable pass.

The log prints `bf16_mfu` at ~100%. That figure is relative to the bf16 peak (119.5 TFLOPS per L20,
now in the `common.py` table) while 144 linear layers actually run in fp8, so the honest number is
the aggregate 2.39e14 FLOP/s - about half of what the two cards can do in fp8.

Compared with the upstream reference node, the same recipe (d24, param:data ratio 12) takes ~3.0 h on
8xH100 and scores 0.25851. Here it takes 48.6 h and scores 0.2586: 16x the wall clock, of which 4x is
having 2 cards instead of 8 and ~4x is lower per-card throughput (4.9e14 vs 1.2e14 FLOP/s). In
GPU-hours that is ~24 vs ~97. Only CORE and wall clock are comparable; that leaderboard run predates
ClimbMix, so its bits-per-byte is not comparable.

To reproduce:

```bash
CUDA_VISIBLE_DEVICES=0,2 NANOCHAT_MOMENTUM_DTYPE=float32 \
torchrun --standalone --nproc_per_node=2 -m scripts.base_train -- \
    --depth 24 --aspect-ratio 64 --fp8 \
    --target-param-data-ratio 12 \
    --device-batch-size 8 \
    --model-tag d24a64r12 \
    --eval-every 500 --eval-tokens 2097152 \
    --core-metric-every 999999 --core-metric-max-per-task -1 \
    --sample-every -1 --save-every 2000
```

Notes for cards in this memory class:

- `--fp8` works on sm89, not just H100+. Without the `fp8_cast` custom op and the `lm_head` exclusion
  from this fork, fp8 plus activation checkpointing produces NaNs on this architecture.
- Depth 24 fits at `--device-batch-size 8` with nothing else enabled. Lower it further (4, 2, 1) before
  reaching for checkpointing; the total batch is held constant by gradient accumulation, so the only
  cost is a little throughput.
- Depth 40 and up: add `--activation-checkpointing`. Depth 42 on 46 GB additionally needs
  `--muon-momentum-offload`; that combination peaks at 41.2 GiB.
- `NANOCHAT_MOMENTUM_DTYPE=float32` in the command above matches upstream's optimizer behaviour. The
  fork defaults to bf16 to halve that buffer; earlier bf16 runs looked ~0.02 CORE worse locally, but
  that was not a controlled A/B, so the released configuration stays on fp32.

### SFT and chat evaluation

The released checkpoint is the base model. A first SFT stage on top of it (from step 8352) is also
done, to check the rest of the pipeline end to end:

| | Value |
| --- | --- |
| Data | SmolTalk train 460K + MMLU `auxiliary_train` x3 + GSM8K train x4 = 789,759 rows |
| Steps / tokens | 467 steps (~1 epoch), 489.7M tokens |
| Time | 3h35m of training, 3h43m wall clock, same two cards |
| Validation bpb | 0.4384 -> 0.2753 (2M tokens) |
| Checkpoint | 4.23 GB model + 2 x 2.87 GB optimizer shards |

`python -m scripts.chat_eval`, same five tasks for the base model and for SFT:

| Task | Base | SFT |
| --- | --- | --- |
| ARC-Easy | 25.08% | 62.92% |
| ARC-Challenge | 22.70% | 48.72% |
| MMLU | 23.00% | 36.63% |
| GSM8K | 0.00% | 3.18% |
| HumanEval | 0.00% | 10.37% |
| ChatCORE | -0.0113 | 0.2225 |

The base model sits at or below the 25% random line on the multiple-choice tasks (it keeps writing
prose instead of emitting a single letter) and passes nothing on GSM8K or HumanEval. ARC-Easy,
ARC-Challenge and HumanEval are *not* in the SFT mixture, so those gains are instruction-following
rather than memorisation; MMLU and GSM8K are repeated in the mixture (x3, x4) and should be read with
that in mind. The SFT model answers in English only - a Chinese prompt decodes to replacement
characters, because the mixture has no Chinese.

This SFT stage is a pipeline check rather than part of the released artifact; its full training and
evaluation logs are kept in the local round-3 write-up, which is not tracked in this repository.

### Bilingual (English + Chinese) pretraining

A second base model, `d24a64r12zh48k`, keeps the depth 24 / aspect 64 / ratio 12 recipe and
swaps in a 49,152-token English+Chinese tokenizer (`scripts/tok_train.py --extra-dir` with
35% of training characters from Chinese) plus a 70/30 token mixture of ClimbMix and
Fineweb-Edu-Chinese-V2.1 `4_5`:

| | Value |
| --- | --- |
| Tokenizer | 49,152 tokens, ClimbMix + 35% Chinese characters (`tokenizer_zh48k`); Chinese 2.461 -> 0.519 tokens/char, English 0.213 -> 0.221 |
| Model | `--depth 24 --aspect-ratio 64`: 1,736,443,658 params (754.98M scaling), seq 2048, vocab 49152 |
| Data | ClimbMix 70% + Fineweb-Edu-Chinese-V2.1 `4_5` 30% by token share; 1,000 train shards (the loader trains on the first 999 and keeps `shard_00999` reserved) |
| Steps / tokens | 8,640 steps / 9,059,696,640 tokens (1,048,576/step) |
| Hardware | 1x L20 (only one card was free; a 2x layout has the same tokens per step), `--device-batch-size 8 --muon-momentum-offload`, 104.12 h of training, 32,071 MiB peak |
| Validation bpb | English 0.7232 on 2M tokens (training log), 0.7360 on 20M tokens; Chinese 0.7477 on the held-out val shard (source shard 1000, 1,048,576 tokens) |
| CORE | 0.2433 over 22 tasks, vs 0.2586 for the 32k English-only baseline |
| Chinese eval | C-Eval 26.82% (1,346 questions, log-likelihood), CMMLU 25.16% (11,582), replacement-char rate 0.0 (0/20 samples) |

The 49k tokenizer and Chinese data bring Chinese bpb down from 2.1931 (English base, on the
same held-out val shard) and remove the raw-byte `\ufffd` output; the cost is 352M extra
parameters and 30% of the token budget, visible as CORE 0.2586 -> 0.2433 and 20M English
val bpb 0.7144 -> 0.7360. Chinese knowledge benchmarks stay near the 25% random line
(C-Eval 22.73% -> 26.82%, CMMLU 25.37% -> 25.16%): the model saw ~2.7B Chinese tokens of
web corpus and no Chinese instruction data.

Chinese validation must be a held-out source shard. `scripts/zh_data.py --split val`
defaults to source shard 1000, outside the default `0..999` train download, records the
provenance in `sources.json`, and `scripts/zh_eval.py` / `--extra-val-dir` raise if a val
directory shares a trained shard with the training corpus. The first val shard in this run
was built from source shard 0 and duplicated train shard 00000, which made the training-log
Chinese extra bpb optimistic (0.7189) and produced an artificial drop at step 6500 when the
second epoch revisited shard 0; the clean held-out numbers are 0.7477 (current val dir,
source shard 1000) and 0.7550 (reserved `shard_00999`).

To reproduce:

```bash
source /data/fuping.dfp/probe/hf_env.sh
export NANOCHAT_BASE_DIR=/data/fuping.dfp/.cache/nanochat
export NANOCHAT_TOKENIZER_DIR=$NANOCHAT_BASE_DIR/tokenizer_zh48k

python -m scripts.zh_data --split train --start-shard 0 --num-shards 1000
python -m scripts.zh_data --split val   # defaults to held-out source shard 1000
python -m scripts.tok_train --vocab-size 49152 \
    --extra-dir $NANOCHAT_BASE_DIR/base_data_zh_train --extra-chars-fraction 0.35 \
    --output-dir $NANOCHAT_BASE_DIR/tokenizer_zh48k

torchrun --standalone --nproc_per_node=2 -m scripts.base_train -- \
    --depth 24 --aspect-ratio 64 --fp8 \
    --target-param-data-ratio 12 \
    --device-batch-size 8 \
    --data-mixture en=$NANOCHAT_BASE_DIR/base_data_climbmix,0.7 \
    --data-mixture zh=$NANOCHAT_BASE_DIR/base_data_zh_train,0.3 \
    --extra-val-dir $NANOCHAT_BASE_DIR/base_data_zh \
    --eval-every 500 --eval-tokens 2097152 \
    --core-metric-every 999999 --core-metric-max-per-task -1 \
    --sample-every -1 --save-every 2000 \
    --model-tag d24a64r12zh48k

python -m scripts.zh_eval --source base --model-tag d24a64r12zh48k \
    --eval bpb,ceval,cmmu,sample
```

Any SFT, RL or evaluation of this model must keep `NANOCHAT_TOKENIZER_DIR` pointing at
`tokenizer_zh48k`; the default `$NANOCHAT_BASE_DIR/tokenizer` is still the English 32k
tokenizer used by the previously released checkpoints.

### Bilingual SFT

`chat_sft_checkpoints/d24a64r12zh48k` is a one-epoch SFT on top of base step 8640, with the
English SFT mixture kept (SmolTalk trimmed to 250K rows) plus a Chinese instruction mixture
behind `--zh-sft`:

| | Value |
| --- | --- |
| Base / tokenizer | `base_checkpoints/d24a64r12zh48k` step 8640, `tokenizer_zh48k` |
| English rows | SmolTalk 250K + MMLU `auxiliary_train` x3 (299,526) + GSM8K train x4 (29,892) = 579,418 |
| Chinese rows | COIG-CQIA 44,693 + AlpacaGPT4Zh 42,677 + Belle 300K + SchoolMath 248,480 + Firefly 300K + GSM8K_zh 7,471 = 943,321 |
| Mixture | 1,522,739 rows; ~327M English + ~150M Chinese tokens (~31% Chinese by token) |
| Steps / compute | 455 steps (~1 epoch, 477M tokens); 2x L20, `--device-batch-size 8`, 216.62 min training (3h36m; wall ~3h44m), peak 39,349 MiB per card, 35.9k tok/s, MFU 74% |
| Optimizer | fresh (`--load-optimizer 0`): the base was trained on one card, so its optimizer state is unsharded and cannot warm-start a two-card SFT run; `chat_sft.py` now checks sharding compatibility and warns/skips incompatible state instead of failing |
| Validation bpb | English SmolTalk val (2M tokens): 0.4586 -> 0.3031 |

Chat evaluation (`scripts.chat_eval -i sft`, greedy, chat template):

| Task | Base chat | Bilingual SFT chat |
| --- | --- | --- |
| C-Eval (1,346) | 23.11% | 25.71% |
| CMMLU (11,582) | 25.24% | 27.65% |
| CMATH (1,098) | 0/100 on grade-1 subset | 17.67% (194/1,098; 47/100 on the same grade-1 subset) |
| ARC-Easy | - | 58.96% |
| ARC-Challenge | - | 46.67% |
| MMLU | - | 35.57% |

The Chinese gains are real but small: C-Eval/CMMLU move +2.4 to +2.6 points and remain
near the 25% random line, while CMATH shows the model learned to follow the Chinese answer
format and produce the `#### answer` marker that GSM8K_zh/SchoolMath teach. English
categorical chat accuracy stays close to the earlier English-only SFT run (ARC/MMLU within
about 1-4 points on a different base). `scripts.zh_eval.py` without the chat template is
not the right SFT comparison: on the same held-out val its Chinese bpb rises 0.7477 ->
0.8600 and its letter log-likelihood C-Eval/CMMLU falls 26.82% -> 23.92% / 25.16% -> 24.68%,
because SFT shifts the model to chat-formatted answers. Replacement-char rate remains 0.0
(0/20 samples), and Chinese samples still repeat and make factual errors. BELLE/Firefly were
not decontaminated against C-Eval/CMMLU, so read the small multiple-choice gains with that
caveat in mind.

To reproduce:

```bash
export NANOCHAT_TOKENIZER_DIR=$NANOCHAT_BASE_DIR/tokenizer_zh48k
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m scripts.chat_sft -- \
    --model-tag d24a64r12zh48k --model-step 8640 \
    --device-batch-size 8 --zh-sft --smoltalk-rows 250000 \
    --load-optimizer 0 \
    --eval-every 100 --eval-tokens 2097152 --chatcore-every -1

python -m scripts.chat_eval -i sft -g d24a64r12zh48k -a C-Eval -b 8
python -m scripts.zh_eval --source sft --model-tag d24a64r12zh48k \
    --eval bpb,ceval,cmmu,sample
```

### Chinese multiple-choice follow-up (`d24a64r12zh48k-mcq`)

Stage 1 still sat near the 25% random line on C-Eval/CMMLU because its mixture had no
multiple-choice format supervision. Stage 2 continues from the stage-1 SFT checkpoint (step 455)
and adds decontaminated Chinese multiple-choice rows in the exact `render_mc_zh` format
`chat_eval` uses, with a compact refresher of the English and Chinese instruction mixture:

| | Value |
| --- | --- |
| Initialization | `chatsft_checkpoints/d24a64r12zh48k` step 455 (`--init-source sft --init-model-tag d24a64r12zh48k --init-lr-frac 0.5`); stage-1 two-rank optimizer state warm-starts cleanly |
| Output | `chatsft_checkpoints/d24a64r12zh48k-mcq`, step 42 |
| Chinese MCQ (`tasks/zh_mcq.py`) | COIG-CQIA exam 1,878 + RainPPR/gaokao-dataset 1,366 + Chinese-Logic-Multiple-Choice 482 + TCM sample 1,000 = **4,726 rows** after dropping 612 rows that share a 13-char shingle with C-Eval val or CMMLU test questions+choices |
| Refresher mixture | SmolTalk 8K + MMLU 10K + GSM8K 7.5K (English) + COIG-CQIA 8K + AlpacaGPT4Zh 8K + Belle 30K + SchoolMath 20K + Firefly 20K + GSM8K_zh 7.5K (Chinese) |
| Mixture | 237,094 rows including `ChineseMCQ x25` oversampling; ~42 steps (~1 epoch), 2x L20, 15.57 min training (wall ~22.5 min), 35.9k tok/s, MFU 74%, peak 39,349 MiB |
| Validation bpb | English SmolTalk val (2M tokens): 0.3031 -> 0.3172 |

Chat evaluation (`scripts.chat_eval -i sft`, greedy, chat template):

| Task | Base chat | Stage-1 SFT chat | Stage-2 MCQ SFT chat |
| --- | --- | --- | --- |
| C-Eval (1,346) | 23.11% | 25.71% | **30.09%** |
| CMMLU (11,582) | 25.24% | 27.65% | **31.32%** |
| CMATH (1,098) | 0/1,098 (m=64 full) | 17.67% (194) | **21.22%** (233) |

Full English ChatCORE (2-GPU DDP evaluation):

| Task | English-only SFT (`d24a64r12`, 32k) | Stage-1 bilingual SFT | Stage-2 MCQ SFT |
| --- | --- | --- | --- |
| ARC-Easy | 62.92% | 58.96% | 56.99% |
| ARC-Challenge | 48.72% | 46.67% | 45.39% |
| MMLU | 36.63% | 35.57% | 34.92% |
| GSM8K | 3.18% | 10.31% | 12.21% |
| HumanEval | 10.37% | 6.10% | 0.61% |
| ChatCORE | 0.2225 | 0.2093 | 0.1918 |

The decontaminated MCQ stage moves C-Eval/CMMLU/CMATH up by +4.4 / +3.7 / +3.5 points over
stage 1, confirming the format supervision is what was missing, while still staying below 32%.
English GSM8K rises to 12.21% (vs 3.18% for the English-only SFT baseline) but HumanEval drops
to 0.61% and ChatCORE falls from 0.2093 to 0.1918: the stage-2 refresher has no code data, the
bilingual base has ~2.7B Chinese tokens, and HumanEval has only 164 problems so its swing is
noisy, but code ability is clearly the weak spot when cutting English general rows. The 4,726
MCQ rows are oversampled 25x; they are filtered against C-Eval/CMMLU by 13-char shingles, so
the gain is not verbatim question leakage, though near-duplicate exam items remain a caveat.

To reproduce:

```bash
export NANOCHAT_TOKENIZER_DIR=$NANOCHAT_BASE_DIR/tokenizer_zh48k
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m scripts.chat_sft -- \
    --model-tag d24a64r12zh48k-mcq --init-source sft \
    --init-model-tag d24a64r12zh48k --model-step 455 \
    --max-seq-len 2048 --device-batch-size 8 --total-batch-size 1048576 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
    --init-lr-frac 0.5 --load-optimizer 1 \
    --zh-sft --smoltalk-rows 8000 --mmlu-epochs 1 --mmlu-rows 10000 --gsm8k-epochs 1 \
    --coig-rows 8000 --alpaca-rows 8000 --zh-belle-rows 30000 \
    --school-math-rows 20000 --zh-firefly-rows 20000 --gsm8k-zh-rows -1 \
    --zh-mcq --zh-mcq-repeats 25 \
    --eval-every 20 --eval-tokens 2097152 --chatcore-every -1

torchrun --standalone --nproc_per_node=2 -m scripts.chat_eval -- \
    -i sft -g d24a64r12zh48k-mcq \
    -a "C-Eval|CMMLU|CMATH" -b 8 -m 512
```

### English code recovery (`d24a64r12zh48k-code`)

Stage 2 cut SmolTalk from 250K to 8K and had no code data, which dropped HumanEval
from 6.10% to 0.61% and ChatCORE from 0.2093 to 0.1918. Stage 3 continues from the
stage-2 checkpoint (step 42) and adds English code instructions + more English
general rows while keeping the Chinese MCQ and refresh mixture:

| | Value |
| --- | --- |
| Initialization | `chatsft_checkpoints/d24a64r12zh48k-mcq` step 42; fresh optimizer (`--load-optimizer 0`, single-GPU run cannot reuse the two-rank stage-2 optimizer shards); output `chatsft_checkpoints/d24a64r12zh48k-code` step 56 |
| English code (`tasks/code_sft.py`) | CodeAlpaca-20k 19,767 + PythonCode18k 18,364 rows (dropped 249 + 248 prompts sharing an 8-word shingle with a HumanEval prompt), repeated x3 |
| Refresher | SmolTalk 20K + MMLU 10K + GSM8K 7.5K (English); COIG-CQIA 6K + AlpacaGPT4Zh 6K + Belle 20K + SchoolMath 20K + Firefly 20K + GSM8K_zh 7.5K (Chinese); ChineseMCQ (4,726 rows) x10 |
| Mixture / compute | 278,597 rows; 56 steps; 1x L20 (GPU 6; other cards were busy), `--device-batch-size 4 --activation-checkpointing --muon-momentum-offload`, 58.52 min training (wall ~75.5 min), 13.7k tok/s, MFU 56.6%, peak 27,915 MiB |
| Validation bpb | English SmolTalk val (2M tokens): 0.3171 -> 0.3265 |

Chat evaluation (`scripts.chat_eval -i sft`, greedy):

| Task | Stage-2 MCQ SFT | Stage-3 code SFT |
| --- | --- | --- |
| C-Eval | 30.09% | **30.91%** |
| CMMLU | 31.32% | 30.82% |
| CMATH | 21.22% | 18.31% |
| ARC-Easy | 56.99% | 56.19% |
| ARC-Challenge | 45.39% | 45.22% |
| MMLU | 34.92% | **35.38%** |
| GSM8K | 12.21% | 11.14% |
| HumanEval | 0.61% | **7.32%** |
| ChatCORE | 0.1918 | **0.2017** |

HumanEval recovered from 0.61% to 7.32% (above stage-1's 6.10%, below the
English-only SFT baseline 10.37%) and ChatCORE recovered to 0.2017, while Chinese
C-Eval hovered at 30.91%; CMMLU is roughly flat and CMATH gives back 2.9 points
because the code refresher diluted the math/MCQ share. The small code mix still
leaves HumanEval below the English-only baseline, so code + English share is a
real trade-off; the 8-word decontamination is conservative and dropped some
generic-phrase collisions rather than exact benchmark duplicates.

To reproduce:

```bash
export NANOCHAT_TOKENIZER_DIR=$NANOCHAT_BASE_DIR/tokenizer_zh48k
CUDA_VISIBLE_DEVICES=6 torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --model-tag d24a64r12zh48k-code --init-source sft \
    --init-model-tag d24a64r12zh48k-mcq --model-step 42 \
    --max-seq-len 2048 --device-batch-size 4 --total-batch-size 1048576 \
    --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
    --init-lr-frac 0.5 --load-optimizer 0 \
    --activation-checkpointing --muon-momentum-offload \
    --zh-sft --smoltalk-rows 20000 --mmlu-epochs 1 --mmlu-rows 10000 --gsm8k-epochs 1 \
    --coig-rows 6000 --alpaca-rows 6000 --zh-belle-rows 20000 \
    --school-math-rows 20000 --zh-firefly-rows 20000 --gsm8k-zh-rows -1 \
    --zh-mcq --zh-mcq-repeats 10 --en-code --en-code-repeats 3 \
    --eval-every 20 --eval-tokens 2097152 --chatcore-every -1

python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
```

### Rebalance attempt (`d24a64r12zh48k-bal`)

Stage 4 continues from the stage-3 checkpoint (step 56) with a Chinese-heavy refresh
intended to bring CMATH back toward >=21% while keeping the HumanEval recovery:
SchoolMath 30K + ChineseMCQ x15 (70,890 rows) + COIG 5K + Alpaca 5K + Belle 10K +
Firefly 10K + GSM8K_zh 7.5K, vs lighter English rows (SmolTalk 8K, MMLU 5K, GSM8K 7.5K,
CodeAlpaca/PythonCode x2). The single-GPU optimizer state from stage 3 warm-starts
cleanly (`--load-optimizer 1`).

| | Value |
| --- | --- |
| Output | `chatsft_checkpoints/d24a64r12zh48k-bal` step 40; 235,096 rows; 1x L20 GPU 6, `--device-batch-size 4 --activation-checkpointing --muon-momentum-offload` |
| Training | 40 steps, 38.20 min training (wall ~54 min), 13.7k tok/s, MFU 56.6%, peak 29,580 MiB; val bpb 0.3265 -> 0.4107 |

Chat evaluation (all four stages for reference):

| Task | Stage-2 MCQ SFT | Stage-3 code SFT | Stage-4 rebalance |
| --- | --- | --- | --- |
| C-Eval | 30.09% | 30.91% | 30.83% |
| CMMLU | 31.32% | 30.82% | 30.72% |
| CMATH | **21.22%** | 18.31% | 19.49% |
| ARC-Easy | 56.99% | 56.19% | 55.22% |
| ARC-Challenge | 45.39% | 45.22% | 45.14% |
| MMLU | 34.92% | 35.38% | 34.38% |
| GSM8K | 12.21% | 11.14% | 10.46% |
| HumanEval | 0.61% | **7.32%** | 5.49% |
| ChatCORE | 0.1918 | **0.2017** | 0.1912 |

The rebalance did not hit the target: CMATH recovered +1.18 points over stage 3 but
HumanEval fell 7.32% -> 5.49% and ChatCORE 0.2017 -> 0.1912, while C-Eval/CMMLU were
flat and English validation bpb worsened to 0.4107. Stage 2 still has the best Chinese
math/multiple-choice numbers, stage 3 the best overall ChatCORE/HumanEval. Next options
are weight interpolation between stage-2 and stage-3 checkpoints, a gentler Chinese-share
refresh with restored SmolTalk/MMLU and lower LR, or moving to the longer pretraining
token-budget work.

### Model soup (`d24a64r12zh48k-soup05`)

Following up on the failed stage-4 rebalance, `scripts/soup_checkpoints.py` linearly
interpolates the two complementary checkpoints (stage-2 Chinese MCQ step 42 at 0.5 and
stage-3 code step 56 at 0.5, cast back to each tensor's original dtype) into
`chatsft_checkpoints/d24a64r12zh48k-soup05` (step 1, no optimizer state needed for eval).

Chat evaluation (`scripts.chat_eval -i sft`, greedy):

| Task | Stage-2 MCQ | Stage-3 code | Stage-4 rebalance | Stage-5 soup |
| --- | --- | --- | --- | --- |
| C-Eval | 30.09% | 30.91% | 30.83% | 30.01% |
| CMMLU | 31.32% | 30.82% | 30.72% | 31.20% |
| CMATH | 21.22% | 18.31% | 19.49% | **22.22%** |
| ARC-Easy | 56.99% | 56.19% | 55.22% | **57.24%** |
| ARC-Challenge | 45.39% | 45.22% | 45.14% | 44.88% |
| MMLU | 34.92% | 35.38% | 34.38% | **35.51%** |
| GSM8K | 12.21% | 11.14% | 10.46% | **12.59%** |
| HumanEval | 0.61% | 7.32% | 5.49% | 6.10% |
| ChatCORE | 0.1918 | 0.2017 | 0.1912 | **0.2044** |

The soup is the best balance so far: it sets a new CMATH high of 22.22% while keeping
CMMLU at 31.20%, GSM8K at 12.59% and ChatCORE at 0.2044 (beating every trained stage;
stage-1 still has ChatCORE 0.2093 but much weaker Chinese C-Eval/CMMLU/CMATH), at zero
extra training cost. HumanEval is 6.10%, still short of the >=10% goal. The 0.25/0.75
and 0.75/0.25 alpha sweep below confirms 0.5/0.5 is the best balance; remaining options
are a soup including the stage-1 checkpoint, a low-LR rebalance with restored
SmolTalk/MMLU, or HF export/serving with `soup05`.

Note: the CMATH scores in this stage table were measured before the CMATH
answer-extraction hardening (commit `651a417`). The alpha-sweep section below uses
the hardened parser for all three soups and re-measures `soup05` CMATH at 22.68%.

To reproduce:

```bash
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup05 \
    --source d24a64r12zh48k-mcq:42:0.5 --source d24a64r12zh48k-code:56:0.5

python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup05 -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup05 \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
```

### Soup alpha sweep (`d24a64r12zh48k-soup-m25` / `-m75`)

Following the 50/50 soup, we swept the stage-2 MCQ share around it while keeping the
two source checkpoints fixed (stage-2 step 42 and stage-3 step 56):

- `d24a64r12zh48k-soup-m25`: stage-2 0.25 + stage-3 0.75;
- `d24a64r12zh48k-soup-m75`: stage-2 0.75 + stage-3 0.25.

Chat evaluation (`scripts.chat_eval -i sft`, greedy, full tasks):

| Task | m25 (MCQ 0.25 / code 0.75) | soup05 (MCQ 0.5 / code 0.5) | m75 (MCQ 0.75 / code 0.25) |
| --- | --- | --- | --- |
| C-Eval | 30.24% | 30.01% | **30.31%** |
| CMMLU | 31.00% | 31.20% | **31.23%** |
| CMATH | 19.95% | **22.68%** | 21.95% |
| ARC-Easy | 56.86% | 57.24% | **57.58%** |
| ARC-Challenge | 45.05% | 44.88% | **45.48%** |
| MMLU | 35.34% | **35.51%** | 35.21% |
| GSM8K | 11.68% | **12.59%** | 11.37% |
| HumanEval | **6.10%** | **6.10%** | 5.49% |
| ChatCORE | 0.2015 | **0.2044** | 0.2024 |

The sweep confirms that 0.5/0.5 is the best overall balance. All three CMATH values use
the hardened answer extractor from commit `651a417`; `soup05` CMATH was re-run for this
comparison (249/1098 = 22.68%, up from 22.22% under the old parser). Moving toward stage 3
(`m25`) keeps HumanEval at 6.10% but gives back 2.27 CMATH points and 0.0029 ChatCORE;
moving toward stage 2 (`m75`) only edges C-Eval/CMMLU/ARC-Easy/ARC-Challenge while
HumanEval drops to 5.49%, CMATH falls to 21.95% and ChatCORE is 0.2024. Interpolation
alone does not push HumanEval toward the >=10% goal; remaining options are a soup
including stage-1, a low-LR rebalance with restored SmolTalk/MMLU, or HF export and
local chat serving with `soup05`.

To reproduce:

```bash
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup-m25 \
    --source d24a64r12zh48k-mcq:42:0.25 --source d24a64r12zh48k-code:56:0.75
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup-m75 \
    --source d24a64r12zh48k-mcq:42:0.75 --source d24a64r12zh48k-code:56:0.25

python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup-m25 -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup-m25 \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
# replace -g with d24a64r12zh48k-soup-m75 for the other endpoint
```

### Low-LR English/code rebalance (stage 6, `d24a64r12zh48k-code2`)

Starting from the stage-5 `soup05` checkpoint, a gentle 40-step SFT pass tried to lift
HumanEval and English ChatCORE while keeping Chinese ability. Mixture: SmolTalk 40K +
MMLU 20K + GSM8K x1 + COIG 5K / Alpaca 5K / Belle 10K / SchoolMath 30K / Firefly 10K /
GSM8K_zh all + ChineseMCQ x5 + English code x6 (387,360 rows). Single L20 GPU 6,
`--device-batch-size 4`, activation checkpointing + Muon offload, fresh optimizer,
`--init-lr-frac 0.15`, `--num-iterations 5120` (5120 micro-batches = 40 optimizer steps at
128 grad accum), 38.11 min training (wall ~53 min), peak 27,915 MiB; val bpb
0.3179 -> 0.3337 (minimum 0.3179).

Chat evaluation (`scripts.chat_eval -i sft`, greedy):

| Task | soup05 | stage-6 code2 |
| --- | --- | --- |
| C-Eval | 30.01% | 29.64% |
| CMMLU | 31.20% | 29.83% |
| CMATH | 22.68% | 19.40% |
| ARC-Easy | 57.24% | 56.86% |
| ARC-Challenge | 44.88% | 45.48% |
| MMLU | 35.51% | 35.01% |
| GSM8K | 12.59% | 12.43% |
| HumanEval | 6.10% | 7.32% |
| ChatCORE | 0.2044 | 0.2058 |

The rebalance recovered HumanEval to the stage-3 level (7.32%) and lifted ChatCORE to
0.2058 (best among the late stages, still below stage-1's 0.2093), but it gave back
Chinese ability: CMATH -3.28 points, CMMLU -1.37 and C-Eval -0.37. Repeating the same
38K code rows did not push HumanEval past 7.32%; reaching >=10% needs more diverse code
data or a stronger English/code base, while `soup05` remains the best Chinese balance.

To reproduce:

```bash
/data/fuping.dfp/probe/run_sft_zh48k_code2.sh
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code2 -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code2 \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
```

### Diverse code SFT with CodeFeedback (stage 7, `d24a64r12zh48k-code3`)

To get past the stage-6 plateau, added `CodeFeedbackPython`
(`m-a-p/CodeFeedback-Filtered-Instruction`): filtered to 51,008/156,526 unique ASCII
Python instruction/answer pairs (dropped 51,678 non-python, 34,577 too long for the
2,048 context, 8,138 non-ASCII, 8,049 duplicates, 3,075 HumanEval 8-word overlaps, 1
empty; max kept row 1,899 tokens). New `--en-code-feedback` / `--en-code-feedback-rows`
/ `--en-code-feedback-repeats` flags wire it into `chat_sft.py`.

Stage 7 starts from stage-6 `code2` step 40 and continues with 387,860 rows: SmolTalk
40K + MMLU 20K + GSM8K x1 + Chinese mix (COIG 5K / Alpaca 5K / Belle 10K / SchoolMath
30K / Firefly 10K / GSM8K_zh all + ChineseMCQ x5) + CodeAlpaca/PythonCode x2 +
CodeFeedback Python x3. Single L20 GPU 6, device batch 4, activation checkpointing +
Muon offload, fresh optimizer, `--init-lr-frac 0.15`, `--num-iterations 6144` (6144
micro-batches = 48 optimizer steps at 128 grad accum), 48.32 min training, peak 27,915
MiB; val bpb 0.3337 -> 0.3391.

Chat evaluation (`scripts.chat_eval -i sft`, greedy):

| Task | stage-6 code2 | stage-7 code3 |
| --- | --- | --- |
| C-Eval | 29.64% | **30.09%** |
| CMMLU | 29.83% | **30.06%** |
| CMATH | 19.40% | 18.49% |
| ARC-Easy | 56.86% | 56.10% |
| ARC-Challenge | 45.48% | 44.88% |
| MMLU | 35.01% | 34.77% |
| GSM8K | 12.43% | 10.99% |
| HumanEval | 7.32% | **7.93%** |
| ChatCORE | **0.2058** | 0.1998 |

The new data lifted HumanEval to 7.93% (13/164, a new high; 10% needs 17/164) and nudged
C-Eval/CMMLU up, but English ChatCORE fell to 0.1998 and CMATH stayed weak at 18.49%.
So diverse code data helps HumanEval but pooling same code data is not enough for >=10%;
next is more/different code sources or English-heavy base pretraining, and `soup05`
remains the best Chinese balance while `code2` remains the best late-stage ChatCORE.

To reproduce:

```bash
/data/fuping.dfp/probe/run_sft_zh48k_code3.sh
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code3 -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code3 \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
```

### Soup with stage-7 code3 (`d24a64r12zh48k-soup-c3s50` / `-c3s75`)

Blended stage-7 `code3` with stage-5 `soup05` to try to keep code3's HumanEval gain while
recovering soup05's CMATH/ChatCORE:

- `d24a64r12zh48k-soup-c3s50`: code3 0.5 + soup05 0.5;
- `d24a64r12zh48k-soup-c3s75`: code3 0.75 + soup05 0.25.

Chat evaluation (`scripts.chat_eval -i sft`, greedy, full tasks):

| Task | soup05 | stage-7 code3 | c3s50 | c3s75 |
| --- | --- | --- | --- | --- |
| C-Eval | 30.01% | 30.09% | 30.24% | **30.83%** |
| CMMLU | **31.20%** | 30.06% | 30.82% | 30.19% |
| CMATH | **22.68%** | 18.49% | 20.77% | 19.22% |
| ARC-Easy | **57.24%** | 56.10% | 56.61% | 56.61% |
| ARC-Challenge | 44.88% | 44.88% | 44.80% | **45.22%** |
| MMLU | **35.51%** | 34.77% | 35.13% | 35.17% |
| GSM8K | **12.59%** | 10.99% | 11.30% | 10.77% |
| HumanEval | 6.10% | 7.93% | **9.15%** | 7.32% |
| ChatCORE | 0.2044 | 0.1998 | **0.2050** | 0.2015 |

`c3s50` is the new best balanced candidate: HumanEval 9.15% (15/164, a new high and only
two problems short of 10%), ChatCORE 0.2050 (second best late-stage after code2's 0.2058),
CMATH 20.77% (close to the >=21% goal), C-Eval 30.24% and CMMLU 30.82%. `c3s75` is worse
on nearly every task; `soup05` still wins CMATH/CMMLU/GSM8K/MMLU/ARC-Easy. Next options are
a fine alpha scan around c3s50 (code3 0.4-0.6) or a short low-LR rebalance for the last two
HumanEval problems; `c3s50` is also a good candidate to serve/export.

To reproduce:

```bash
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup-c3s50 \
    --source d24a64r12zh48k-code3:48:0.5 --source d24a64r12zh48k-soup05:1:0.5
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup-c3s75 \
    --source d24a64r12zh48k-code3:48:0.75 --source d24a64r12zh48k-soup05:1:0.25

python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup-c3s50 -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup-c3s50 \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
# replace -g with d24a64r12zh48k-soup-c3s75 for the other soup
```

### Fine alpha scan around c3s50 (`c3s40` / `c3s60`)

Checked code3 weights just below and above the c3s50 point:

- `d24a64r12zh48k-soup-c3s40`: code3 0.4 + soup05 0.6;
- `d24a64r12zh48k-soup-c3s60`: code3 0.6 + soup05 0.4.

Chat evaluation (`scripts.chat_eval -i sft`, greedy, full tasks):

| Task | c3s40 | c3s50 | c3s60 |
| --- | --- | --- | --- |
| C-Eval | 30.09% | 30.24% | **30.31%** |
| CMMLU | **30.96%** | 30.82% | 30.50% |
| CMATH | **20.77%** | **20.77%** | 20.22% |
| ARC-Easy | 56.73% | 56.61% | **56.78%** |
| ARC-Challenge | **45.14%** | 44.80% | 44.97% |
| MMLU | **35.20%** | 35.13% | 35.09% |
| GSM8K | **12.43%** | 11.30% | 10.61% |
| HumanEval | 6.71% | **9.15%** | 7.93% |
| ChatCORE | 0.2038 | **0.2050** | 0.2020 |

The fine scan confirms c3s50 is a sharp local optimum: c3s40 improves CMMLU/ARC/GSM8K slightly
but drops HumanEval to 6.71%; c3s60 drops HumanEval to 7.93% and ChatCORE to 0.2020.
`c3s50` remains the best balanced candidate (HumanEval 9.15%, two problems short of 10%).
Further interpolation is unlikely to help; the remaining options are a short low-LR
rebalance targeting the last two HumanEval problems, or exporting/serving `c3s50`.

To reproduce:

```bash
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup-c3s40 \
    --source d24a64r12zh48k-code3:48:0.4 --source d24a64r12zh48k-soup05:1:0.6
python -m scripts.soup_checkpoints --tag d24a64r12zh48k-soup-c3s60 \
    --source d24a64r12zh48k-code3:48:0.6 --source d24a64r12zh48k-soup05:1:0.4

python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup-c3s40 -a "C-Eval|CMMLU|CMATH" -b 4 -m 512
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-soup-c3s40 \
    -a "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval" -b 4
# replace -g with d24a64r12zh48k-soup-c3s60 for the other soup
```

### Short low-LR probe from c3s50 (stage 8, `code4`, failed)

Tried to recover the last two HumanEval problems with a short low-LR pass from
`c3s50`: 24 optimizer steps (3072 micro-batches), `--init-lr-frac 0.06`, fresh
optimizer, same 387,860-row mixture as stage 7, single L20 GPU 6, 17.81 min
training, peak 27,915 MiB; val bpb 0.3246 -> 0.3580.

HumanEval-only evaluation dropped from 9.15% (15/164) to 6.71% (11/164), so the
probe was stopped without a full Chinese/English evaluation. Low-LR rebalancing
from `c3s50` is not promising; `c3s50` remains the recommended checkpoint
(HumanEval 9.15%, ChatCORE 0.2050, CMATH 20.77%).

To reproduce:

```bash
/data/fuping.dfp/probe/run_sft_zh48k_code4.sh
python -m scripts.chat_eval -i sft -g d24a64r12zh48k-code4 -a HumanEval -b 4
```

### Exported `c3s50` Hugging Face release

Fixed `scripts/export_hf.py` so bilingual checkpoints use `NANOCHAT_TOKENIZER_DIR`
(`tokenizer_zh48k`) instead of the hard-coded default 32k tokenizer, and added a
`vocab_size` check between the exported tokenizer tables and model config. Exported
`d24a64r12zh48k-soup-c3s50` step 1 to:

`/data/fuping.dfp/probe/hf_release/nanochat-1.4b-d24-zh48k-sft-c3s50` (3.47 GB)

with a dedicated model card (`release/hf-chat/README-sft-zh48k-c3s50.md`) that marks
it as an experimental, not-target-passing checkpoint. Verified: `config.json` vocab
49,152; `tokenizer_config.json` 49,143 merges + 9 special tokens = 49,152; standalone
`generate.py` answers Chinese prompts correctly; logits from the exported `model.py`
match the training checkpoint exactly (max |diff| 0.0, top-1 agree 100%). Not uploaded
to the Hub; keep it as the internal research release while optimization continues.

To reproduce:

```bash
export NANOCHAT_BASE_DIR=/data/fuping.dfp/.cache/nanochat
export NANOCHAT_TOKENIZER_DIR=$NANOCHAT_BASE_DIR/tokenizer_zh48k
python -m scripts.export_hf --source sft --model-tag d24a64r12zh48k-soup-c3s50 \
    --step 1 --out /data/fuping.dfp/probe/hf_release/nanochat-1.4b-d24-zh48k-sft-c3s50 \
    --readme release/hf-chat/README-sft-zh48k-c3s50.md
```

## Changes in this fork

This fork ([dengfuping/nanochat](https://github.com/dengfuping/nanochat)) is based on upstream
`92d63d4` and adds the changes listed below. They exist to make that run fit and stay numerically
stable on L20; the run itself is above. None of this changes upstream behaviour while the new flags
are off.

### Memory: depth 40+ fits on a 46 GB card

| File | Change |
| --- | --- |
| `nanochat/common.py` | Sets `expandable_segments:True` before the caching allocator exists (overridable through `PYTORCH_CUDA_ALLOC_CONF`); raises the `torch._dynamo` recompile limits to 8192 / 32768, because the fused optimizer kernels are compiled with `fullgraph=True`, where hitting the limit is a hard failure rather than a silent fallback; adds L20 to the peak-FLOPs (119.5 TFLOPS bf16) and peak-bandwidth (864 GB/s) tables so MFU is reported correctly. |
| `nanochat/optim.py` | Stores Muon's first moment in bf16 by default (`NANOCHAT_MOMENTUM_DTYPE=float32` to A/B it), halving the largest single optimizer allocation; adds an optional `momentum_offload` that keeps it in pinned host memory and streams it through a staging buffer each step; reuses persistent scratch buffers for Muon communication instead of allocating per group per step; chunks the fused update to 16M elements; and runs Muon groups serially so only one group's stacked buffers are resident at a time. |
| `nanochat/gpt.py` | Adds a `gradient_checkpointing` flag that recomputes each block in backward; `num_scaling_params()` now counts `nn.Linear` subclasses so FLOP estimates stay correct once fp8 conversion swaps `Linear` for `Float8Linear`; `setup_optimizer()` forwards `momentum_offload`. |
| `tests/test_optim.py` | Two new tests: host-offloaded momentum must reproduce the resident trajectory bit for bit, and one step after a resume must restore the bf16/offload layout that `load_state_dict()` clobbers. |

Measured at depth 42 with fp8 + activation checkpointing on 2xL20 (44.4 GiB usable per card): fp32
momentum in VRAM OOMs; bf16 in VRAM still OOMs while the compiled backward recomputes; bf16 + offload
completes with a 41.2 GiB peak. Without `torch.compile` both bf16 variants fit easily (34.2 / 32.3
GiB), so the binding constraint is inductor's backward workspace, not the optimizer state.

### FP8 correctness on sm89

| File | Change |
| --- | --- |
| `nanochat/fp8.py` | Adds an `fp8_cast` custom op and `enable_opaque_cast()`. Inductor normally fuses scale -> clamp -> cast-to-fp8 into one pointwise kernel, and on sm89 that fused kernel produces NaNs when the surrounding region is recomputed by activation checkpointing (`aot_eager` is bit-exact, so it is a codegen bug and not a math bug). Routing the cast through a custom op emits the eager aten kernel instead, at the cost of one extra launch per quantized operand (~3% step time at depth 40). |
| `scripts/base_train.py` | `lm_head` is no longer converted to fp8: its `grad_output` is the fp32 logit gradient, and on sm89 an fp8 GEMM with an fp32 operand is mis-compiled into NaNs. It is also not a win, since quantizing a `[B*T, vocab]` gradient every step costs more than the cheaper GEMM saves. The opaque cast is enabled only together with `--activation-checkpointing`. |

### Data fetching

`nanochat/dataset.py` honours `NANOCHAT_DATA_BASE_URL` for the shard base URL, which is needed to
download ClimbMix through a proxy.

### Bilingual data mixture, tokenizer and Chinese evaluation

| File | Change |
| --- | --- |
| `nanochat/dataloader.py` | Adds a multi-corpus token-share mixture: `_corpus_tokens_per_doc` estimates tokens per document (clamped to the tokens packed from one document), `_mixture_batch_pattern` converts token shares into an interleaved batch pattern with smooth weighted round-robin, and `_mixture_document_batches` keeps a resumable `(pq_idx, rg_idx, epoch)` cursor per corpus inside a composite state. `data_dir` selects a non-default corpus for validation bpb. |
| `nanochat/dataset.py` | `parquets_iter_batched` accepts `data_dir`; `sources.json` provenance plus `check_val_dir_disjoint` / `val_train_overlap` reject a val directory that shares a source shard with the shards training reads. |
| `nanochat/tokenizer.py` | `NANOCHAT_TOKENIZER_DIR` selects the tokenizer directory (`get_tokenizer_dir`), so a retrained vocabulary lives next to the old one and existing checkpoints keep the tokenizer they were trained with. |
| `scripts/tok_train.py` | `--extra-dir` / `--extra-chars-fraction` mix a second corpus into tokenizer training by characters; `--output-dir` writes the tokenizer elsewhere; prints en/zh compression after saving. |
| `scripts/base_train.py` | Repeatable `--data-mixture NAME=DIR,SHARE` selects the training mixture (shares must sum to 1); `--extra-val-dir` logs an extra val bpb at each eval; logs a compact per-corpus cursor for mixture runs; validates that the extra val dir is held out. |
| `scripts/zh_data.py` | Builds the Fineweb-Edu-Chinese-V2.1 `4_5` shards: `--split train` downloads source shards (the last file is reserved and skipped by the loader); `--split val` merges held-out source shard(s), defaulting to source shard 1000, into one packed val file with 32 row groups. Writes `sources.json`. |
| `scripts/zh_eval.py` | Chinese evaluation for base/SFT/RL checkpoints: `bpb`, `ceval`, `cmmu`, `cmath`, `sample` (replacement-char rate). Never uses the chat template, so the numbers stay comparable across stages. |
| `tasks/ceval.py`, `tasks/cmmu.py`, `tasks/cmath.py` | C-Eval/CMMLU multiple choice (0-shot letter loss, same protocol as CORE) and CMATH generative task. |
| `tasks/zh_sft.py` | Chinese SFT datasets: COIG-CQIA (jsonl), AlpacaGPT4Zh, Belle, SchoolMath, Firefly and GSM8K_zh (Chinese GSM8K train split with `####` answers), all filtered/shuffled deterministically into SmolTalk-style conversations. |
| `tasks/zh_mcq.py` | Decontaminated Chinese multiple-choice task: parses single-answer A-D rows from COIG-CQIA exam, RainPPR/gaokao-dataset (164 JSONL files), Chinese-Logic-Multiple-Choice and a TCM sample, renders them with `render_mc_zh`, and drops rows sharing a 13-char shingle with C-Eval val or CMMLU test question+choices. |
| `scripts/chat_sft.py` | Adds `--zh-sft`, `--zh-mcq`, `--zh-mcq-repeats`, `--en-code`, `--en-code-repeats`, `--en-code-feedback`, `--en-code-feedback-rows`, `--en-code-feedback-repeats`, `--init-source`, `--init-model-tag`, `--activation-checkpointing`, `--muon-momentum-offload` and per-task row caps (`--mmlu-rows`, `--gsm8k-rows`, `--coig-rows`, `--alpaca-rows`, `--school-math-rows`, `--gsm8k-zh-rows`, `--smoltalk-rows`, `--zh-belle-rows`, `--zh-firefly-rows`, `--en-code-alpaca-rows`, `--en-code-python-rows`) for the bilingual stages and stage-3/stage-7 code recovery; checks saved optimizer-state sharding against the current world size and warns/skips incompatible warm-starts instead of crashing when a single-card base is SFT'd on multiple cards. |
| `scripts/soup_checkpoints.py` | Weighted linear interpolation of SFT checkpoints into a new `chatsft_checkpoints/<tag>/model_000001.pt` (dtype-preserving), used for the `d24a64r12zh48k-soup05`, `soup-m25/m75`, and `soup-c3s40/c3s50/c3s60/c3s75` model soups. |
| `tasks/code_sft.py` | English code SFT tasks (CodeAlpaca-20k, PythonCode18k, and CodeFeedback-Filtered-Instruction Python) rendered as SmolTalk-style conversations; prompts sharing an 8-word shingle with any HumanEval test prompt are dropped; CodeFeedback rows are additionally filtered to unique ASCII Python pairs under the 2,048-token context (51,008/156,526 kept). |
| `scripts/chat_eval.py` | Registers `C-Eval`, `CMMLU`, `CMATH` as opt-in `-a` tasks, deliberately outside `all_tasks` so the reported ChatCORE stays the English-only metric. |
| `tasks/common.py` | `download_task_file` for repos without a parquet export (supports nested paths and URL encoding for the gaokao JSONL tree); `render_mc_zh` keeps the same no-whitespace letter binding as `render_mc`. |
| `tests/test_dataloader_mixture.py`, `tests/test_zh_data.py`, `tests/test_zh_mcq.py`, `tests/test_code_sft.py`, `tests/test_tasks.py` | Token-share pattern / interleaving / resume tests, val provenance guard tests, MCQ parser/decontamination tests, code task/decontamination tests, Chinese renderer and CMATH answer parsing tests. |

### Hugging Face export and local serving

| File | What it does |
| --- | --- |
| `scripts/export_hf.py` | Converts a training checkpoint into a self-contained release folder: one bf16 `model.safetensors` (per-layer scalars stay fp32), `config.json`, tokenizer tables as JSON, the standalone `model.py` / `generate.py`, and the model card. Respects `NANOCHAT_TOKENIZER_DIR` (via `get_tokenizer_dir()`) and validates the exported tokenizer vocab against `config["vocab_size"]`, so bilingual 49,152-vocab checkpoints export the right tokenizer; supports `--readme` for a custom card and records `soup_sources` in `config.json`. |
| `scripts/verify_hf_export.py` | Loads the original fp32-master checkpoint through `nanochat` and the published safetensors through `release/hf/model.py`, then compares logits on fixed token sequences. |
| `scripts/publish_hf.sh` | Creates the repo, sets its visibility explicitly, and uploads the folder through the local proxy. |
| `scripts/serve_base.py` | Minimal standard-library + torch inference server (`/health`, `/generate`, and a tiny HTML page), so a checkpoint can be exercised without installing a web framework. |
| `scripts/slice_train_log.py` | Splits a training log into a colour-stripped `clean.log` plus a markdown index of milestone line numbers. |
| `release/hf/model.py` | Standalone port of the forward pass that depends only on `torch` and is driven entirely by `config.json`. |
| `release/hf/generate.py` | Text-continuation CLI for the published base model. |
| `release/hf/README.md` | The model card that ships with the weights. |

### New flags and environment variables

| Name | Default | Effect |
| --- | --- | --- |
| `--activation-checkpointing` | off | Recompute each block in backward: ~35% more compute for much lower activation memory. |
| `--muon-momentum-offload` | off | Keep Muon's momentum in pinned host memory instead of VRAM. |
| `--data-mixture` | none | Repeatable `NAME=DIR,SHARE` training mixture by token share (e.g. `en=...,0.7 zh=...,0.3`). |
| `--extra-val-dir` | none | Also report validation bpb on this corpus directory at each base-train eval. |
| `NANOCHAT_MOMENTUM_DTYPE` | `bfloat16` on bf16 hardware | Momentum storage dtype; set `float32` to compare against upstream behaviour. |
| `NANOCHAT_DATA_BASE_URL` | upstream ClimbMix URL | Override the dataset shard base URL. |
| `NANOCHAT_TOKENIZER_DIR` | `$NANOCHAT_BASE_DIR/tokenizer` | Tokenizer directory holding `tokenizer.pkl` and `token_bytes.pt`. |
| `NANOCHAT_RECOMPILE_LIMIT` | `8192` | `torch._dynamo` per-function recompile limit. |

---

## Time-to-GPT-2 Leaderboard

Presently, the main focus of development is on tuning the pretraining stage, which takes the most amount of compute. Inspired by the modded-nanogpt repo and to incentivise progress and community collaboration, nanochat maintains a leaderboard for a "GPT-2 speedrun", which is the wall-clock time required to train a nanochat model to GPT-2 grade capability, as measured by the DCLM CORE score. The [runs/speedrun.sh](runs/speedrun.sh) script always reflects the reference way to train GPT-2 grade model and talk to it. The current leaderboard looks as follows:

| # | time | val_bpb | CORE | Description | Date | Commit | Contributors |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | Original OpenAI GPT-2 checkpoint | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 baseline, slightly overtrained | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 slightly undertrained **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | bump total batch size to 1M tokens | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | change dataset to NVIDIA ClimbMix | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | Mar 14 2026 | a825e63 | @karpathy |

The primary metric we care about is "time to GPT-2" - the wall clock time needed to outperform the GPT-2 (1.6B) CORE metric on an 8XH100 GPU node. The GPT-2 CORE score is 0.256525. In 2019, the training of GPT-2 cost approximately $43,000 so it is incredible that due to many advances over 7 years across the stack, we can now do so much faster and for well below $100 (e.g. at the current ~$3/GPU/hr, an 8XH100 node is ~$24/hr, so 2 hours is ~$48).

See [dev/LEADERBOARD.md](dev/LEADERBOARD.md) for more docs on how to interpret and contribute to the leaderboard.

## Getting started

### Setup

nanochat uses [uv](https://docs.astral.sh/uv/) for dependency management. To install:

```bash
uv sync --extra gpu    # Use for CUDA (A100/H100/L20/etc.)
uv sync --extra cpu    # (or) Use for CPU-only / MPS
source .venv/bin/activate
```

For development (adds pytest, matplotlib, ipykernel, transformers, etc.):

```bash
uv sync --extra gpu --group dev
```

### Reproduce and talk to GPT-2

The most fun you can have is to train your own GPT-2 and talk to it. The entire pipeline to do so is contained in the single file [runs/speedrun.sh](runs/speedrun.sh), which is designed to be run on an 8XH100 GPU node. Boot up a new 8XH100 GPU box from your favorite provider (e.g. I use and like [Lambda](https://lambda.ai/service/gpu-cloud)), and kick off the training script:

```bash
bash runs/speedrun.sh
```

You may wish to do so in a screen session as this will take ~1.5 hours to run. Once it's done, you can talk to your model over the CLI. Make sure again that your local uv virtual environment is active (run `source .venv/bin/activate`), and chat:

```bash
python -m scripts.chat_cli
```

Get it to write stories or poems. Ask it to tell you who you are to see a hallucination. Ask it why the sky is blue. Or why it's green. The speedrun is a 4e19 FLOPs capability model so it's a bit like talking to a kindergartener :). An example conversation with a speedrun model:

> **User:** Hello whats up?
>
> **Assistant:** Hello! How can I help you today?
>
> **User:** Why is the sky blue?
>
> **Assistant:** The sky is blue due to an optical illusion called the Rayleigh Scattering of Light, which occurs when sunlight passes through tiny particles in the air. These particles are made up of tiny blue and violet particles that cause the light to bend in a particular way.
>
> **User:** That's cool. Write a poem about it.
>
> **Assistant:** In the twilight's glow, the sky is blue,<br>
> A canvas of shimmering blue, where skies unfold,<br>
> A world of blue, where blue and more blue,<br>
> Are woven together in a tapestry so fine,<br>
> Where every hue seems to sing a story.<br>
> ...

A few more notes:

- The code will run just fine on the Ampere 8XA100 GPU node as well, but a bit slower.
- All code will run just fine on even a single GPU by omitting `torchrun`, and will produce ~identical results (code will automatically switch to gradient accumulation), but you'll have to wait 8 times longer.
- If your GPU(s) have less than 80GB, you'll have to tune some of the hyperparameters or you will OOM / run out of VRAM. Look for `--device-batch-size` in the scripts and reduce it until things fit. E.g. from 32 (default) to 16, 8, 4, 2, or even 1. Less than that you'll have to know a bit more what you're doing and get more creative. [Training on 2x L20](#training-on-2x-l20) is a worked example on 46 GB cards.
- Most of the code is fairly vanilla PyTorch so it should run on anything that supports that - xpu, mps, or etc, but I haven't personally exercised all of these code paths so there might be sharp edges.

## Research

If you are a researcher and wish to help improve nanochat, two scripts of interest are [runs/scaling_laws.sh](runs/scaling_laws.sh) and [runs/miniseries.sh](runs/miniseries.sh). See [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) for related documentation. For quick experimentation (~5 min pretraining runs) my favorite scale is to train a 12-layer model (GPT-1 sized), e.g. like this:

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

This uses wandb (run name "d12"), only runs the CORE metric on last step, and it doesn't sample and save intermediate checkpoints. I like to change something in the code, re-run a d12 (or a d16 etc) and see if it helped, in an iteration loop. To see if a run helps, I like to monitor the wandb plots for:

1. `val_bpb` (validation loss in vocab-size-invariant units of bits per byte) as a function of `step`, `total_training_time` and `total_training_flops`.
2. `core_metric` (the DCLM CORE score)
3. VRAM utilization, `train/mfu` (Model FLOPS utilization), `train/tok_per_sec` (training throughput)

See an example [here](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044).

The important thing to note is that nanochat is written and configured around one single dial of complexity - the depth of the transformer. This single integer automatically determines all other hyperparameters (the width of the transformer, number of heads, learning rate adjustments, training horizons, weight decays, ...) so that the trained model comes out compute optimal. The idea is that the user doesn't have to think about or set any of this, they are simply asking for a smaller or bigger model using `--depth`, and everything "just works". By sweeping out the depth, you achieve the nanochat miniseries of compute optimal models at various sizes. GPT-2 capability model (which is of most interest at the moment) happens to be somewhere around d24-d26 range with the current code. But any candidate changes to the repo have to be principled enough that they work for all settings of depth.

## Running on CPU / MPS

The script [runs/runcpu.sh](runs/runcpu.sh) shows a very simple example of running on CPU or Apple Silicon. It dramatically shrinks the LLM that is being trained to make things fit into a reasonable time interval of a few ten minutes of training. You will not get strong results in this way.

## Precision / dtype

nanochat does not use `torch.amp.autocast`. Instead, precision is managed explicitly through a single global `COMPUTE_DTYPE` (defined in `nanochat/common.py`). By default this is auto-detected based on your hardware:

| Hardware | Default dtype | Why |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | Native bf16 tensor cores |
| CUDA SM < 80 (V100, T4, ...) | `float32` | No bf16; fp16 available via `NANOCHAT_DTYPE=float16` (uses GradScaler) |
| CPU / MPS | `float32` | Safe default. On recent macOS, MPS also runs `NANOCHAT_DTYPE=bfloat16` fine (~25% less memory, similar speed) |

You can override the default with the `NANOCHAT_DTYPE` environment variable:

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # force fp32
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # force bf16
```

How it works: model weights are stored in fp32 (for optimizer precision), but our custom `Linear` layer casts them to `COMPUTE_DTYPE` during the forward pass. Embeddings are stored directly in `COMPUTE_DTYPE` to save memory. This gives us the same mixed-precision benefit as autocast but with full explicit control over what runs in which precision.

Note: `float16` training automatically enables a `GradScaler` in `base_train.py` to prevent gradient underflow. SFT supports this too but RL currently does not. Inference in fp16 works fine everywhere.

## Guides

I've published a number of guides that might contain helpful information, most recent to least recent:

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) documents the first nanochat miniseries of models.
- To add new abilities to nanochat, see [Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164).
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) introducing nanochat, though now it contains some deprecated information and the model is a lot older (with worse results) than current master.

## File structure

```
.
├── LICENSE
├── README.md
├── dev
│   ├── l20_training_curve.png      # Validation loss and CORE for the 2x L20 run
│   ├── nanochat.png
│   └── repackage_data_reference.py # Pretraining data shard generation
├── nanochat
│   ├── __init__.py                 # empty
│   ├── checkpoint_manager.py       # Save/Load model checkpoints
│   ├── common.py                   # Misc small utilities, quality of life
│   ├── core_eval.py                # Evaluates base model CORE score (DCLM paper)
│   ├── dataloader.py               # Tokenizing Distributed Data Loader
│   ├── dataset.py                  # Download/read utils for pretraining data
│   ├── engine.py                   # Efficient model inference with KV Cache
│   ├── execution.py                # Allows the LLM to execute Python code as tool
│   ├── gpt.py                      # The GPT nn.Module Transformer
│   ├── loss_eval.py                # Evaluate bits per byte (instead of loss)
│   ├── optim.py                    # AdamW + Muon optimizer, 1GPU and distributed
│   └── tokenizer.py                # BPE Tokenizer wrapper in style of GPT-4
├── pyproject.toml
├── release
│   └── hf
│       ├── README.md               # Model card for the released checkpoint
│       ├── generate.py             # Text-continuation CLI
│       └── model.py                # Standalone torch-only forward pass
├── runs
│   ├── miniseries.sh               # Miniseries training script
│   ├── runcpu.sh                   # Small example of how to run on CPU/MPS
│   ├── scaling_laws.sh             # Scaling laws experiments
│   └── speedrun.sh                 # Train the ~$100 nanochat d20
├── scripts
│   ├── base_eval.py                # Base model: CORE score, bits per byte, samples
│   ├── base_train.py               # Base model: train
│   ├── chat_cli.py                 # Chat model: talk to over CLI
│   ├── chat_eval.py                # Chat model: eval tasks
│   ├── chat_rl.py                  # Chat model: reinforcement learning
│   ├── chat_sft.py                 # Chat model: train SFT
│   ├── export_hf.py                # Publish: export a checkpoint as a HF release
│   ├── infer_bench.py              # Inference: latency/throughput/VRAM bench
│   ├── publish_hf.sh               # Publish: upload the release folder to the Hub
│   ├── serve_base.py               # Inference: minimal local HTTP server
│   ├── slice_train_log.py          # Publish: split a training log for archiving
│   ├── soup_checkpoints.py         # Model soup: weight-average SFT checkpoints
│   ├── tok_eval.py                 # Tokenizer: evaluate compression rate
│   ├── tok_train.py                # Tokenizer: train it (optional bilingual extra corpus)
│   ├── verify_hf_export.py         # Publish: logits match the training checkpoint
│   ├── zh_data.py                  # Chinese corpus: download train/val shards
│   └── zh_eval.py                  # Chinese eval: bpb, C-Eval, CMMLU, CMATH, samples
├── tasks
│   ├── arc.py                      # Multiple choice science questions
│   ├── ceval.py                    # Chinese C-Eval multiple choice
│   ├── cmath.py                    # Chinese elementary math word problems
│   ├── cmmu.py                     # Chinese CMMLU multiple choice
│   ├── code_sft.py                 # English code SFT (CodeAlpaca / PythonCode18k)
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── gsm8k.py                    # 8K Grade School Math questions
│   ├── humaneval.py                # Misnomer; Simple Python coding task
│   ├── mmlu.py                     # Multiple choice questions, broad topics
│   ├── smoltalk.py                 # Conglomerate dataset of SmolTalk from HF
│   ├── zh_mcq.py                   # Chinese multiple-choice SFT data (decontaminated)
│   └── zh_sft.py                   # Chinese SFT instruction datasets
├── tests
│   ├── test_attention_fallback.py  # FA3/SDPA attention fallback
│   ├── test_code_sft.py            # English code SFT shingles / rendering
│   ├── test_dataloader_mixture.py  # Multi-corpus token-share mixture + resume
│   ├── test_engine.py              # Inference engine, KV cache
│   ├── test_execution.py           # Sandboxed code execution
│   ├── test_optim.py               # MuonAdamW optimizer (needs GPU)
│   ├── test_tasks.py               # Task slicing, mixtures, HubDataset
│   ├── test_tokenizer.py           # BPE round-trips, chat rendering
│   ├── test_zh_data.py             # Held-out Chinese val provenance guard
│   └── test_zh_mcq.py              # Chinese MCQ parsing / decontamination
└── uv.lock
```

## Contributing

The goal of nanochat is to improve the state of the art in micro models that are accessible to work with end to end on budgets of < $1000 dollars. Accessibility is about overall cost but also about cognitive complexity - nanochat is not an exhaustively configurable LLM "framework"; there are no giant configuration objects, model factories, or if-then-else monsters in the code base. It is a single, cohesive, minimal, readable, hackable, maximally-forkable "strong baseline" codebase designed to run start to end and produce a ChatGPT model you can talk to. Currently, the most interesting part personally is speeding up the latency to GPT-2 (i.e. getting a CORE score above 0.256525). Currently this takes ~1.5 hours (down from 3h), but by improving the pretraining stage we can improve this further.

Current AI policy: disclosure. When submitting a PR, please declare any parts that had substantial LLM contribution and that you have not written or that you do not fully understand.

## Acknowledgements

- The name (nanochat) derives from my earlier project [nanoGPT](https://github.com/karpathy/nanoGPT), which only covered pretraining.
- nanochat is also inspired by [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), which gamified the nanoGPT repo with clear metrics and a leaderboard, and borrows a lot of its ideas and some implementation for pretraining.
- Thank you to [HuggingFace](https://huggingface.co/) for fineweb and smoltalk.
- Thank you [Lambda](https://lambda.ai/service/gpu-cloud) for the compute used in developing this project.
- Thank you to chief LLM whisperer 🧙‍♂️ Alec Radford for advice/guidance.
- Thank you to the repo czar Sofie [@svlandeg](https://github.com/svlandeg) for help with managing issues, pull requests and discussions of nanochat.

## Cite

If you find nanochat helpful in your research cite simply as:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## License

MIT
