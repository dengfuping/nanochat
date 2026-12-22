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
from fractions import Fraction

from tasks.common import Task, download_task_file

REPO_ID = "weitianwen/cmath"
FILENAME = "cmath_test.jsonl"

_CMATH_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}")
_CMATH_NUMBER_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*/\s*([+-]?\d+))?")
_CMATH_MARKER_RE = re.compile(r"#{4,}")
_CMATH_BOXED_RE = re.compile(r"\\boxed")


def _parse_number(text):
    """Parse a leading number, fraction or \\boxed{...} expression as a Fraction."""
    text = text.strip().replace(",", "").replace("，", "").replace("−", "-").replace("－", "-")
    text = re.sub(r"^[\s$*_`~]+", "", text)
    if text.startswith("\\boxed"):
        start = text.find("{")
        if start >= 0:
            depth = 0
            for index in range(start, len(text)):
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                    if depth == 0:
                        return _parse_number(text[start + 1:index])
    match = _CMATH_FRAC_RE.search(text)
    if match is not None and int(match.group(2)) != 0:
        return Fraction(int(match.group(1)), int(match.group(2)))
    match = _CMATH_NUMBER_RE.match(text)
    if match is None:
        return None
    end = match.end()
    # avoid reading the 100 of an expression like 100\pi as a plain number
    if end < len(text) and text[end] in "\\π":
        return None
    numerator = match.group(1)
    denominator = match.group(2)
    if denominator is not None:
        if int(denominator) == 0:
            return None
        return Fraction(numerator) / Fraction(int(denominator))
    return Fraction(numerator)


def normalize_answer(text):
    """Canonical numeric form: commas stripped, ints/decimals/fractions as Fraction."""
    text = str(text).strip().replace(",", "").replace("，", "")
    value = _parse_number(text)
    return value if value is not None else text


def extract_answer(completion):
    """
    Pull the final answer from a CMATH completion.

    Tries `####` answer markers from last to first (accepting optional 答案
    labels and Markdown/LaTeX wrappers such as `**######**`, `$\\frac{2}{5}$`
    and `\\boxed{...}`), then any `\\boxed{...}` expression, and if an explicit
    answer marker was emitted with no value (`#### 答案####`) falls back to the
    last numeric expression before the marker.
    """
    text = str(completion)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    markers = list(_CMATH_MARKER_RE.finditer(text))
    empty_answer_marker = None
    for position in range(len(markers) - 1, -1, -1):
        marker = markers[position]
        tail_end = markers[position + 1].start() if position + 1 < len(markers) else len(text)
        tail = text[marker.end():tail_end]
        rest = re.sub(r"^[\s$*_`~]+", "", tail)
        rest = re.sub(r"^(?:最终)?答案\s*[:：]?\s*", "", rest)
        rest = re.sub(r"^[\s$*_`~]+", "", rest)
        if not rest.strip():
            if empty_answer_marker is None and "答案" in tail:
                empty_answer_marker = marker.start()
            continue
        value = _parse_number(rest)
        if value is not None:
            return value
    for match in reversed(list(_CMATH_BOXED_RE.finditer(text))):
        value = _parse_number(text[match.start():])
        if value is not None:
            return value
    if empty_answer_marker is not None:
        prefix = text[:empty_answer_marker]
        candidates = []
        patterns = (
            r"\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
            r"\\(?:d|t)?frac\s*\{[^{}]+\}\s*\{[^{}]+\}",
            r"[+-]?\d+(?:\.\d+)?\s*/\s*[+-]?\d+",
            r"[+-]?\d+(?:\.\d+)?",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, prefix):
                candidates.append((match.end(), match.group(0)))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            value = _parse_number(candidates[-1][1])
            if value is not None:
                return value
    return None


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
