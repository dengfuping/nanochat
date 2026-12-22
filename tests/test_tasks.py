"""
Test the Task container machinery: slicing views, mixtures, and the
HubDataset parquet wrapper (in-memory, no network).

python -m pytest tests/test_tasks.py -v
"""

import numpy as np
import pyarrow as pa
from tasks.common import Task, TaskMixture, HubDataset, render_mc, render_mc_zh
from tasks.cmath import extract_answer, normalize_answer
from tasks.zh_sft import format_gsm8k_zh, join_instruction, text_conversation


class ToyTask(Task):
    """A trivial task: example i is just {'i': i, 'tag': tag}."""

    def __init__(self, n=10, tag="a", **kwargs):
        super().__init__(**kwargs)
        self.n = n
        self.tag = tag

    def num_examples(self):
        return self.n

    def get_example(self, index):
        return {"i": index, "tag": self.tag}


def test_task_full():
    task = ToyTask(n=10)
    assert len(task) == 10
    assert task[0] == {"i": 0, "tag": "a"}
    assert task[9] == {"i": 9, "tag": "a"}


def test_task_slicing():
    # a view of [5, 10) has 5 examples and maps logical to physical indices
    task = ToyTask(n=10, start=5, stop=10)
    assert len(task) == 5
    assert task[0]["i"] == 5
    # step slicing uses ceil division for the length
    task = ToyTask(n=10, start=0, stop=10, step=3) # 0, 3, 6, 9
    assert len(task) == 4
    assert [task[i]["i"] for i in range(4)] == [0, 3, 6, 9]


def test_mixture_covers_all_examples_deterministically():
    mixture = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert len(mixture) == 8
    examples = [mixture[i] for i in range(8)]
    # every example appears exactly once
    keys = sorted((ex["tag"], ex["i"]) for ex in examples)
    assert keys == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2), ("b", 3), ("b", 4)]
    # the shuffle is deterministic: a second instance yields the same order
    mixture2 = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert examples == [mixture2[i] for i in range(8)]
    # and the tasks are actually interleaved, not concatenated
    assert [ex["tag"] for ex in examples] != ["a"] * 3 + ["b"] * 5


def test_mixture_oversampling():
    # passing a task twice doubles its examples
    mixture = TaskMixture([ToyTask(n=3), ToyTask(n=3)])
    assert len(mixture) == 6


def test_hub_dataset_rows():
    table = pa.table({"x": list(range(100)), "y": [str(i) for i in range(100)]})
    ds = HubDataset(table)
    assert len(ds) == 100
    assert ds[7] == {"x": 7, "y": "7"}


def test_hub_dataset_shuffle_matches_numpy():
    # the shuffle must reproduce datasets.Dataset.shuffle(seed) exactly,
    # which is a np.random.default_rng(seed) permutation
    table = pa.table({"x": list(range(100))})
    ds = HubDataset(table).shuffle(seed=42)
    perm = np.random.default_rng(42).permutation(100)
    assert [ds[i]["x"] for i in range(100)] == [int(p) for p in perm]
    # shuffling returns a view; the original order is untouched
    assert HubDataset(table)[0] == {"x": 0}


def test_render_mc_letter_binding():
    query = render_mc("What is 1+1?", ("A", "B"), ("1", "2"))
    # the letter must directly follow '=' with no whitespace, so that the
    # prompt token for "A" matches the assistant's bare "A" response token
    assert "=A\n" in query and "=B\n" in query


def test_render_mc_zh_letter_binding():
    # same binding rule as the English renderer, with a Chinese instruction line
    query = render_mc_zh("1+1 等于几？", ("A", "B"), ("1", "2"))
    assert query.startswith("单项选择题：1+1 等于几？\n")
    assert "=A\n" in query and "=B\n" in query
    assert query.endswith("只回答正确选项的字母。")


def test_cmath_answer_extraction():
    # the answer is whatever follows the #### marker
    assert extract_answer("先算 3*7\n#### 21") == 21
    assert extract_answer("#### 1,234") == 1234
    assert extract_answer("#### 2.50") == 2.5
    # chat models read 「#### 答案」 as a literal label before the number
    assert extract_answer("#### 答案：45") == 45
    assert extract_answer("#### 答案\n18") == 18
    # Markdown/LaTeX wrappers and fractions are common final-answer formats
    assert extract_answer("**#### 答案**\n\\boxed{39}") == 39
    assert extract_answer("#### 答案：**450年**") == 450
    assert extract_answer("#### 答案：$ \\frac{2}{5} $ 米。") == normalize_answer("4/10")
    assert extract_answer("#### 答案：$\\boxed{\\frac{3}{10}}$ 千米") == normalize_answer("3/10")
    # an explicit marker with no trailing value falls back to the final number before it
    assert extract_answer("所以，每份有3个圆卡片。\n\n#### 答案####") == 3
    # no marker means no answer, rather than a guess from stray digits
    assert extract_answer("21") is None


def test_cmath_answer_normalization():
    # integers, equivalent decimals and fractions must compare equal
    assert normalize_answer("18") == normalize_answer("18.0")
    assert normalize_answer(" 7 ") == 7
    assert normalize_answer("12,000") == 12000
    assert normalize_answer("4/10") == normalize_answer("2/5")
    assert normalize_answer("0.4") == normalize_answer("2/5")


def test_zh_sft_instruction_input_joining():
    # a separate input field becomes a second paragraph of the user turn
    assert join_instruction(" 题目：1+1", " 已知 a=1 ") == "题目：1+1\n已知 a=1"
    assert join_instruction("翻译：", "") == "翻译："
    assert join_instruction("", "只有输入") == "只有输入"


def test_zh_sft_gsm8k_conversation_format():
    conversation = format_gsm8k_zh(
        {"question_zh": "小明有 8 个苹果，吃了 3 个，还剩几个？",
         "answer_zh": "8 - 3 = 5", "answer_only": "5"}
    )
    messages = conversation["messages"]
    assert messages[0]["role"] == "user"
    assert "#### 答案" in messages[0]["content"]
    assert messages[0]["content"].endswith("小明有 8 个苹果，吃了 3 个，还剩几个？")
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "8 - 3 = 5\n#### 5"
    # rows without a Chinese translation are skipped rather than trained on blanks
    assert format_gsm8k_zh({"question_zh": "q", "answer_zh": None, "answer_only": "5"}) is None
    assert text_conversation("u", "a")["messages"][1] == {"role": "assistant", "content": "a"}
