"""
Chinese evaluation for nanochat checkpoints.

The base and chat evaluation scripts measure English only: the val split of the
pretraining corpus is English, CORE is English, and ChatCORE is English. This
script measures the same checkpoint on Chinese, with metrics that stay comparable
across stages (base -> SFT -> RL) because none of them go through the chat template.

Modes (comma separated, default: bpb,ceval,cmmu,sample):
  --eval bpb    : bits per byte on the Chinese val shard built by scripts.zh_data
  --eval ceval  : C-Eval accuracy, scored like CORE (mean loss over each choice)
  --eval cmmu   : CMMLU accuracy, same scoring
  --eval cmath  : CMATH accuracy, generative, greedy decoding
  --eval sample : Chinese prompt samples + replacement-char rate (tokenizer damage)

Why log-likelihood instead of "generate the letter": the base model was never
trained on the chat format, and choosing among four options by their loss is the
same protocol CORE uses for English, so the number means the same thing at every
stage. The realistic "answer in Chinese after SFT" numbers come from
`scripts.chat_eval -a C-Eval|CMMLU|CMATH` instead.

Examples:
    source /data/fuping.dfp/probe/hf_env.sh
    python -m scripts.zh_eval --source base --model-tag d24a64r12 --eval bpb,ceval,cmmu,sample
    python -m scripts.zh_eval --source sft --model-tag d24a64r12 --eval ceval,cmmu --max-problems 200

Environment on this machine (hf_env.sh excludes *.hf.co from the proxy, but the task
dataset shards are served from that CDN, so the download fails with an SSL error):
    export HTTPS_PROXY=http://127.0.0.1:13678 HTTP_PROXY=http://127.0.0.1:13678
    export NO_PROXY=localhost,127.0.0.1          # let the CDN go through the proxy too
    export NANOCHAT_BASE_DIR=/data/fuping.dfp/.cache/nanochat
"""
import os
import time
import argparse
import random

from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, autodetect_device_type
from nanochat.dataset import check_val_dir_disjoint
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import load_model
from nanochat.core_eval import evaluate_task
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine

from tasks.ceval import load_items as load_ceval_items
from tasks.cmmu import load_items as load_cmmu_items
from tasks.cmath import CMATH
from scripts.chat_eval import run_generative_eval

LETTERS = ('A', 'B', 'C', 'D')

# same protocol as CORE multiple choice: no fewshot, and the choice text is the
# continuation right after the prompt, so the loss is computed on the letter alone
MC_TASK_META = {
    'task_type': 'multiple_choice',
    'num_fewshot': 0,
    'continuation_delimiter': '',
}

# 20 prompts that a Chinese-capable model should handle: facts, arithmetic,
# instruction following and open-ended continuation
SAMPLE_PROMPTS = [
    "中国的首都是",
    "水的化学式是",
    "如果昨天是星期五，那么明天是",
    "1+1=",
    "请用一句话解释什么是机器学习：",
    "太阳系中最大的行星是",
    "把下面这句话翻译成英文：今天天气很好。\n",
    "请列出三种水果：",
    "李白是哪个朝代的诗人？",
    "3 乘以 7 等于",
    "请写一句祝福语：",
    "地球绕太阳一周需要多长时间？",
    "什么是光合作用？",
    "请把「我喜欢读书」改写成疑问句：",
    "一周有几天？",
    "中国的四大发明包括",
    "请计算 25 的平方：",
    "长城位于哪个国家？",
    "用「因为……所以……」造一个句子：",
    "请简述水的三态变化：",
]


def render_mc_prompt(question, choices):
    """
    C-Eval / CMMLU style prompt: the options are listed with bare ASCII letters and
    the model is asked to score the letter that follows "答案：". Kept plain (no chat
    template) so base and chat checkpoints are measured the same way.
    """
    lines = [question]
    lines += [f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices)]
    return "\n".join(lines) + "\n答案："


def build_mc_items(items):
    """Convert (question, choices, answer index) rows into the CORE item format."""
    return [
        {
            "query": render_mc_prompt(item["question"], item["choices"]),
            "choices": list(LETTERS),
            "gold": item["answer"],
        }
        for item in items
    ]


def subsample(items, max_problems):
    """Deterministic sample spread over all subjects, so a quick run is not one subject."""
    if max_problems is None or max_problems >= len(items):
        return items
    return random.Random(1234).sample(items, max_problems)


def evaluate_mc(name, items, model, tokenizer, device, max_problems):
    items = subsample(build_mc_items(items), max_problems)
    start = time.time()
    accuracy = evaluate_task(model, tokenizer, items, device, MC_TASK_META)
    elapsed = time.time() - start
    print0(f"{name}: {accuracy:.4f} ({len(items)} problems, {elapsed:.1f}s)")
    return accuracy


def evaluate_bpb_zh(model, tokenizer, device, args, sequence_len, ddp_world_size):
    zh_data_dir = os.path.join(get_base_dir(), "base_data_zh")
    assert os.path.exists(zh_data_dir), f"missing {zh_data_dir}, run `python -m scripts.zh_data` first"
    # the val dir must be a held-out source shard, never one of the trained shards
    check_val_dir_disjoint(zh_data_dir, [os.path.join(get_base_dir(), "base_data_zh_train")])
    tokens_per_step = args.device_batch_size * sequence_len * ddp_world_size
    split_tokens = args.split_tokens
    if split_tokens % tokens_per_step != 0:
        split_tokens = (split_tokens // tokens_per_step) * tokens_per_step
        print0(f"Adjusted split_tokens to {split_tokens} (must be divisible by {tokens_per_step})")
    steps = split_tokens // tokens_per_step
    assert steps > 0, "split_tokens is smaller than a single step"
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, args.device_batch_size, sequence_len, "val",
        device=device, data_dir=zh_data_dir,
    )
    token_bytes = get_token_bytes(device=device)
    bpb = evaluate_bpb(model, loader, steps, token_bytes)
    print0(f"Chinese val bpb: {bpb:.6f} ({split_tokens:,} tokens)")
    return bpb


def evaluate_samples(model, tokenizer, max_new_tokens=64):
    """
    Generate from Chinese prompts and report how much of the output survives
    UTF-8 decoding. The tokenizer has one Chinese token, so a model that has never
    seen Chinese emits raw byte fragments and tiktoken replaces them with U+FFFD.
    The replacement-char rate is the cheapest honest signal of "Chinese is broken".
    """
    engine = Engine(model, tokenizer)
    total_chars, total_bad, samples_with_bad, samples_with_cjk = 0, 0, 0, 0
    for prompt in SAMPLE_PROMPTS:
        tokens = tokenizer(prompt, prepend="<|bos|>")
        results, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=max_new_tokens, temperature=0)
        completion = tokenizer.decode(results[0][len(tokens):])
        bad = completion.count("\ufffd")
        has_cjk = any('\u4e00' <= ch <= '\u9fff' for ch in completion)
        total_chars += max(len(completion), 1)
        total_bad += bad
        samples_with_bad += int(bad > 0)
        samples_with_cjk += int(has_cjk)
        print0("-" * 80)
        print0(f"prompt: {prompt}")
        print0(f"output: {completion!r}")
    num = len(SAMPLE_PROMPTS)
    stats = {
        "replacement_char_rate": total_bad / total_chars,
        "samples_with_replacement": samples_with_bad / num,
        "samples_with_cjk": samples_with_cjk / num,
    }
    print0("=" * 80)
    print0(f"replacement-char rate: {stats['replacement_char_rate']:.4f}")
    print0(f"samples with replacement chars: {samples_with_bad}/{num}")
    print0(f"samples containing CJK chars: {samples_with_cjk}/{num}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Chinese evaluation for nanochat checkpoints")
    parser.add_argument('--eval', type=str, default='bpb,ceval,cmmu,sample',
                        help='Comma-separated evaluations: bpb,ceval,cmmu,cmath,sample')
    parser.add_argument('--source', type=str, default='base', choices=['base', 'sft', 'rl'],
                        help='Which checkpoint family to load')
    parser.add_argument('--model-tag', type=str, default=None, help='nanochat model tag to identify the checkpoint directory')
    parser.add_argument('--step', type=int, default=None, help='Model step to load (default = last)')
    parser.add_argument('--max-problems', type=int, default=None, help='Max problems per multiple choice task (default = all)')
    parser.add_argument('--device-batch-size', type=int, default=8, help='Per-device batch size for BPB evaluation')
    parser.add_argument('--split-tokens', type=int, default=2*524288, help='Number of Chinese tokens to evaluate for BPB')
    parser.add_argument('--max-new-tokens', type=int, default=512, help='Max new tokens for CMATH generation')
    parser.add_argument('--device-type', type=str, default='', help='cuda|cpu|mps (empty = autodetect)')
    args = parser.parse_args()

    eval_modes = set(mode.strip() for mode in args.eval.split(','))
    valid_modes = {'bpb', 'ceval', 'cmmu', 'cmath', 'sample'}
    invalid = eval_modes - valid_modes
    if invalid:
        parser.error(f"Invalid eval modes: {invalid}. Valid: {valid_modes}")

    device_type = autodetect_device_type() if args.device_type == '' else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    sequence_len = meta["model_config"]["sequence_len"]
    # RL checkpoints are saved without a "step" in their metadata, so fall back to the requested one
    step = meta.get("step") or args.step
    step_label = f"step {step}" if step is not None else "last step"
    print0(f"Evaluating: {args.source} model ({step_label})")
    print0(f"Eval modes: {', '.join(sorted(eval_modes))}")

    results = {}

    if 'bpb' in eval_modes:
        print0("\n" + "=" * 80)
        print0("Chinese BPB")
        print0("=" * 80)
        results['bpb'] = evaluate_bpb_zh(model, tokenizer, device, args, sequence_len, ddp_world_size)

    if 'ceval' in eval_modes:
        print0("\n" + "=" * 80)
        print0("C-Eval")
        print0("=" * 80)
        results['ceval'] = evaluate_mc("C-Eval", load_ceval_items(), model, tokenizer, device, args.max_problems)

    if 'cmmu' in eval_modes:
        print0("\n" + "=" * 80)
        print0("CMMLU")
        print0("=" * 80)
        results['cmmu'] = evaluate_mc("CMMLU", load_cmmu_items(), model, tokenizer, device, args.max_problems)

    if 'cmath' in eval_modes:
        print0("\n" + "=" * 80)
        print0("CMATH")
        print0("=" * 80)
        task = CMATH()
        engine = Engine(model, tokenizer)
        results['cmath'] = run_generative_eval(
            task, tokenizer, model, engine, num_samples=1, max_new_tokens=args.max_new_tokens,
            temperature=0.0, top_k=50, max_problems=args.max_problems,
        )

    if 'sample' in eval_modes:
        print0("\n" + "=" * 80)
        print0("Chinese Samples")
        print0("=" * 80)
        results['sample'] = evaluate_samples(model, tokenizer)

    # compact summary so the numbers are easy to lift into a doc
    if ddp_rank == 0:
        print0("\n" + "=" * 80)
        print0("Summary")
        print0("=" * 80)
        for key, value in results.items():
            print0(f"{key}: {value}")

    compute_cleanup()


if __name__ == "__main__":
    main()
