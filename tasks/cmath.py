"""
The CMATH dataset.
https://huggingface.co/datasets/weitianwen/cmath

CMATH is 1.7k Chinese elementary school math word problems with a single numeric
answer each. It plays the same role for Chinese that GSM8K plays for English:
open-ended, so the model has to produce the reasoning and the final number.

The hub repo ships jsonl files, so we download the test file once and parse it.
Answers are compared after normalizing away commas and trailing zeros, which
keeps "18" and "18.0" equal.

Note: this task is for evaluation only. The assistant message holds just the final
`#### answer` line because the dataset carries no solution text, which makes it a
poor supervised training target.
"""

import re
import json

from tasks.common import Task, download_task_file

REPO_ID = "weitianwen/cmath"
FILENAME = "cmath_test.jsonl"

# Accept both the plain `#### 42` convention and literal readings of the Chinese
# prompt (`#### 答案：42`, `#### 答案\n42`) that chat models produce.
CMATH_RE = re.compile(r"####\s*(?:答案\s*[:：]?)?\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")


def normalize_answer(text):
    """Canonical form for comparison: digits only, no thousands separators, no trailing .0"""
    text = text.strip().replace(",", "")
    try:
        value = float(text)
    except ValueError:
        return text
    return int(value) if value.is_integer() else value


def extract_answer(completion):
    """Pull the number after the `####` marker, following the GSM8K convention."""
    match = CMATH_RE.search(completion)
    if match is None:
        return None
    return normalize_answer(match.group(1))


class CMATH(Task):

    def __init__(self, subset="test", split="test", **kwargs):
        super().__init__(**kwargs)
        assert subset == "test", f"subset {subset} must be test"
        assert split == "test", f"split {split} must be test"
        path = download_task_file(REPO_ID, FILENAME)
        with open(path, "r", encoding="utf-8") as f:
            self.items = [json.loads(line) for line in f if line.strip()]

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.items)

    def get_example(self, index):
        item = self.items[index]
        user_message = (
            "请一步一步解答下面的数学题，并在最后一行用「#### 答案」的格式给出最终答案。\n\n"
            + item["question"]
        )
        messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": f"#### {item['golden']}"},
        ]
        return {"messages": messages, "grade": item["grade"]}

    def evaluate(self, conversation, assistant_response):
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        assistant_message = conversation['messages'][-1]
        reference = normalize_answer(assistant_message['content'].split("####")[-1].strip())
        predicted = extract_answer(assistant_response)
        return int(predicted == reference)
