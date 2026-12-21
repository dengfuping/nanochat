"""
English code instruction datasets for SFT.

Both datasets are instruction/input/output style and are rendered as SmolTalk-like
single-turn conversations. Rows whose prompt shares an 8-word shingle with any
HumanEval test prompt are dropped as a decontamination safeguard; HumanEval is
not used for training.
"""

import re
import random

from nanochat.common import print0
from tasks.common import Task, load_hub_dataset
from tasks.zh_sft import SHUFFLE_SEED, join_instruction, text_conversation

DECONTAM_WORDS = 8

_HUMAN_EVAL_SHINGLES = None


def word_shingles(text, n=DECONTAM_WORDS):
    """n-word shingles after lowercasing and splitting on non-alphanumerics."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def get_human_eval_shingles():
    global _HUMAN_EVAL_SHINGLES
    if _HUMAN_EVAL_SHINGLES is None:
        ds = load_hub_dataset("openai/openai_humaneval", subset="openai_humaneval", split="test")
        shingles = set()
        for i in range(len(ds)):
            shingles |= word_shingles(ds[i]["prompt"])
        _HUMAN_EVAL_SHINGLES = shingles
    return _HUMAN_EVAL_SHINGLES


class CodeInstructionTask(Task):
    """Base class for instruction/input/output English code SFT datasets."""

    repo_id = None
    name = "code"

    def __init__(self, split="train", **kwargs):
        super().__init__(**kwargs)
        self.ds = load_hub_dataset(self.repo_id, split=split)
        table = self.ds.table
        instructions = table["instruction"].to_pylist()
        inputs = table["input"].to_pylist()
        outputs = table["output"].to_pylist()
        eval_shingles = get_human_eval_shingles()
        valid = []
        dropped = 0
        for i, (instruction, extra, output) in enumerate(zip(instructions, inputs, outputs)):
            prompt = join_instruction(instruction, extra)
            answer = (output or "").strip()
            if not prompt or not answer:
                continue
            if word_shingles(prompt) & eval_shingles:
                dropped += 1
                continue
            valid.append(i)
        random.Random(SHUFFLE_SEED).shuffle(valid)
        self.indices = valid
        print0(f"{self.name}: kept {len(valid):,}/{len(self.ds):,} rows (dropped {dropped} HumanEval-overlap prompts)")

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        row = self.ds[self.indices[index]]
        user = join_instruction(row["instruction"], row.get("input"))
        assistant = (row["output"] or "").strip()
        return text_conversation(user, assistant)


class CodeAlpaca(CodeInstructionTask):
    """sahil2801/CodeAlpaca-20k: 20K English code instruction/output pairs."""
    repo_id = "sahil2801/CodeAlpaca-20k"
    name = "CodeAlpaca"


class PythonCode18k(CodeInstructionTask):
    """iamtarun/python_code_instructions_18k_alpaca: 18.6K Python coding tasks."""
    repo_id = "iamtarun/python_code_instructions_18k_alpaca"
    name = "PythonCode18k"
