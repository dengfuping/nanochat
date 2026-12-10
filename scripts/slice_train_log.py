#!/usr/bin/env python3
"""Slice a nanochat training/eval log into an archive-ready pair of files.

Produces two outputs next to (or at) the requested destination:

  <stem>.clean.log   the raw log with ANSI colour escapes removed, otherwise verbatim
  <stem>.index.md    a markdown line-number index of the milestones worth jumping to

The index is a convenience only; the clean log is the source of truth. This
replaces the manual "grep for the step number then paste 8,000 lines" workflow
that produced the first three round documents.

Usage:
    python scripts/slice_train_log.py /data/fuping.dfp/probe/d24a64r12.log \
        --out-dir docs/nanochat-round4

    # or write to explicit paths
    python scripts/slice_train_log.py train.log --clean train.clean.log --index train.index.md
"""

import argparse
import os
import re
import sys

ANSI_RE = re.compile(r"\x1B\[[0-9;]*[A-Za-z]")

# Patterns that are worth jumping to in a multi-thousand-line log.
INDEX_PATTERNS = [
    ("supervisor 启动/结束", re.compile(r"\[supervisor .*\] (supervisor start|run (exited|finished))")),
    ("FA3 / SDPA 后端", re.compile(r"(Using Flash Attention 3|SDPA|falling back)")),
    ("模型配置", re.compile(r"Building model with config|^Model config")),
    ("预算与步数", re.compile(r"(Estimated FLOPs per token|Calculated number of iterations|Total number of training tokens|Auto-computed optimal batch size)")),
    ("step 00000 / 00001", re.compile(r"^step 0000[01]/")),
    ("validation bpb", re.compile(r"^Step \d+ \| Validation bpb:")),
    ("checkpoint 保存", re.compile(r"Saved (model parameters|metadata|optimizer state)")),
    ("CORE 逐任务", re.compile(r"^Evaluating: \w+")),
    ("CORE 汇总", re.compile(r"^Step \d+ \| CORE metric:")),
    ("峰值显存/训练时长", re.compile(r"^(Peak memory usage|Total training time|Minimum validation bpb)")),
    ("错误/异常", re.compile(r"(Traceback|Error|ERROR|CUDA out of memory|No space left)")),
]


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def build_index(clean_lines):
    out = ["| 内容 | 行号 |", "| --- | --- |"]
    for label, pattern in INDEX_PATTERNS:
        hits = [str(i + 1) for i, line in enumerate(clean_lines) if pattern.search(line)]
        if not hits:
            continue
        if len(hits) <= 6:
            out.append(f"| {label} | {', '.join(hits)} |")
        else:
            out.append(f"| {label} | {hits[0]}–{hits[-1]}（共 {len(hits)} 处） |")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", help="path to the raw training/eval log")
    parser.add_argument("--out-dir", default=None, help="directory for <stem>.clean.log and <stem>.index.md")
    parser.add_argument("--clean", default=None, help="explicit path for the cleaned log")
    parser.add_argument("--index", default=None, help="explicit path for the markdown index")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.log):
        print(f"error: {args.log} not found", file=sys.stderr)
        return 1

    stem = os.path.splitext(os.path.basename(args.log))[0]
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        clean_path = args.clean or os.path.join(args.out_dir, f"{stem}.clean.log")
        index_path = args.index or os.path.join(args.out_dir, f"{stem}.index.md")
    else:
        clean_path = args.clean or f"{stem}.clean.log"
        index_path = args.index or f"{stem}.index.md"

    with open(args.log, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    clean = strip_ansi(raw)
    clean_lines = clean.splitlines()

    with open(clean_path, "w", encoding="utf-8") as f:
        f.write(clean)
        if not clean.endswith("\n"):
            f.write("\n")

    index_md = f"# {stem} 日志索引\n\n源文件 `{os.path.abspath(args.log)}`，{len(clean_lines)} 行、{len(clean.encode('utf-8'))} 字节（已去 ANSI）。\n\n{build_index(clean_lines)}\n"
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_md)

    print(f"clean -> {clean_path} ({len(clean_lines)} lines)")
    print(f"index -> {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
