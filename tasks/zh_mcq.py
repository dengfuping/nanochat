"""
Chinese multiple-choice instruction data for SFT.

Every row is rendered with the exact prompt C-Eval/CMMLU use in chat_eval
(`render_mc_zh`) and supervised to answer the bare letter, so this task teaches
the multiple-choice format that generic Chinese instruction datasets lack.

Sources (all filtered to single-answer A-D rows):
  COIG-CQIA exam subset         m-a-p/COIG-CQIA (instruction/output, parsed)
  Chinese logic MCQ             Juicesyo/Chinese-Logic-Multiple-Choice (501 rows)
  Traditional Chinese medicine  Liavan/... (4.5K rows, sampled to max_tcm_rows)
  Gaokao multiple choice        RainPPR/gaokao-dataset (164 jsonl files, ~1.7K rows)

Rows sharing a 13-character shingle with any C-Eval val or CMMLU test question
(plus choices) are dropped before training, so the benchmark numbers are not
measured on questions the model memorized verbatim.
"""

import os
import re
import json
import random
import urllib.parse
import urllib.request
from collections import Counter

from nanochat.common import get_base_dir, print0
from tasks.common import Task, download_task_file, load_hub_dataset, render_mc_zh
from tasks.ceval import load_items as load_ceval_items
from tasks.cmmu import load_items as load_cmmu_items
from tasks.zh_sft import text_conversation

LETTERS = ("A", "B", "C", "D")
SHUFFLE_SEED = 42
DECONTAM_NGRAM = 13

COIG_REPO = "m-a-p/COIG-CQIA"
COIG_FILENAME = "COIG-CQIA-full.jsonl"
LOGIC_REPO = "Juicesyo/Chinese-Logic-Multiple-Choice"
TCM_REPO = "Liavan/Traditional-Chinese-Medicine-Multiple_choice_question"
GAOKAO_REPO = "RainPPR/gaokao-dataset"
GAOKAO_SUBJECTS = ("化学", "历史", "地理", "政治", "数学", "物理", "生物", "英语", "语文")

# A-D option markers: ASCII or fullwidth letter followed by . ． 、 : ： ) ）
OPTION_PAT = re.compile(r"(?<![A-Za-z0-9])([A-DＡ-Ｄ])\s*[\.．、:：\)）]\s*")
FULLWIDTH_LETTERS = str.maketrans("ＡＢＣＤ", "ABCD")
COIG_ANSWER_PAT = re.compile(
    r"(?:本题选|故选|故选择|答案(?:为|是|[:：])?\s*|正确答案(?:为|是|[:：])?\s*|因此答案为[:：]?\s*)\s*([A-D])"
)
MULTI_ANSWER_PAT = re.compile(
    r"(?:选|答案(?:为|是|[:：])?)\s*[A-D]\s*(?:和|、|,|，)\s*[A-D]|(?:选|答案(?:为|是|[:：])?)\s*[A-D]{2,}"
)
GAOKAO_PREFIX_PAT = re.compile(
    r"^\s*\d+\s*[\.．、]\s*(?:（\s*\d+\s*分\s*）|\(\s*\d+\s*分\s*\))?\s*"
)

_EVAL_SHINGLES = None


def parse_options(text):
    """
    Split a Chinese multiple-choice text into (question stem, [A, B, C, D]).
    Returns None when A-D markers are missing, out of order, or a choice is empty.
    """
    text = (text or "").strip()
    positions = {}
    for match in OPTION_PAT.finditer(text):
        letter = match.group(1).translate(FULLWIDTH_LETTERS)
        positions.setdefault(letter, []).append(match)
    if not all(letter in positions for letter in LETTERS):
        return None
    chosen = []
    cursor = -1
    for letter in LETTERS:
        candidates = [match for match in positions[letter] if match.start() > cursor]
        if not candidates:
            return None
        match = candidates[0]
        chosen.append(match)
        cursor = match.start()
    stem = text[:chosen[0].start()].strip()
    choices = []
    for i, match in enumerate(chosen):
        end = chosen[i + 1].start() if i < 3 else len(text)
        choices.append(text[match.end():end].strip())
    if len(stem) < 4 or any(not choice for choice in choices):
        return None
    return stem, choices


def parse_coig_answer(output):
    """Extract the single answer letter from a COIG exam explanation, or None."""
    output = (output or "").strip()
    tail = output[-100:]
    if MULTI_ANSWER_PAT.search(tail):
        return None
    matches = COIG_ANSWER_PAT.findall(output)
    if not matches or len(set(matches)) != 1:
        return None
    return matches[-1]


def _normalize_text(text):
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "").lower()


def char_shingles(text, n=DECONTAM_NGRAM):
    normalized = _normalize_text(text)
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i:i + n] for i in range(len(normalized) - n + 1)}


def get_eval_shingles():
    """13-character shingles of all C-Eval val and CMMLU test questions+choices."""
    global _EVAL_SHINGLES
    if _EVAL_SHINGLES is None:
        shingles = set()
        for items in (load_ceval_items("all", "val"), load_cmmu_items("all", "test")):
            for item in items:
                shingles |= char_shingles(item["question"] + "".join(item["choices"]))
        _EVAL_SHINGLES = shingles
    return _EVAL_SHINGLES


def decontaminate_rows(rows, eval_shingles=None):
    """
    Drop rows whose question+choices shares any 13-char shingle with the eval sets.
    Returns (kept_rows, Counter of dropped rows per source).
    """
    if eval_shingles is None:
        eval_shingles = get_eval_shingles()
    kept, dropped = [], Counter()
    for source, question, choices, answer in rows:
        if char_shingles(question + "".join(choices)) & eval_shingles:
            dropped[source] += 1
        else:
            kept.append((source, question, choices, answer))
    return kept, dropped


def _load_coig_rows():
    path = download_task_file(COIG_REPO, COIG_FILENAME)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if "试题" not in record.get("task_type", {}).get("major", []):
                continue
            text = (record.get("instruction") or "").strip()
            extra = (record.get("input") or "").strip()
            if extra:
                text += "\n" + extra
            parsed = parse_options(text)
            if parsed is None:
                continue
            answer = parse_coig_answer(record.get("output"))
            if answer is None:
                continue
            rows.append(("coig", parsed[0], parsed[1], answer))
    return rows


def _load_logic_rows():
    ds = load_hub_dataset(LOGIC_REPO, split="train")
    rows = []
    for i in range(len(ds)):
        record = ds[i]
        parsed = parse_options(record["question"])
        answer = (record["answer"] or "").strip()
        if parsed is None or len(answer) != 1 or answer not in LETTERS:
            continue
        rows.append(("logic", parsed[0], parsed[1], answer))
    return rows


def _load_tcm_rows(max_rows=1000):
    ds = load_hub_dataset(TCM_REPO, split="train")
    rows = []
    for i in range(len(ds)):
        record = ds[i]
        answer = str(record["答案"]).strip()
        if answer not in LETTERS:
            continue
        question = str(record["題目"]).strip()
        choices = [str(record[f"選項{letter}"]).strip() for letter in LETTERS]
        if not question or any(not choice for choice in choices):
            continue
        rows.append((question, choices, answer))
    random.Random(SHUFFLE_SEED).shuffle(rows)
    if max_rows > 0:
        rows = rows[:max_rows]
    return [("tcm", question, choices, answer) for question, choices, answer in rows]


def _gaokao_manifest():
    base_dir = get_base_dir()
    manifest_path = os.path.join(base_dir, "task_data", "RainPPR--gaokao-dataset", "mcq_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    paths = []
    for subject in GAOKAO_SUBJECTS:
        url = (f"https://huggingface.co/api/datasets/{GAOKAO_REPO}/tree/main/"
               f"{urllib.parse.quote(subject)}?recursive=true&limit=1000")
        with urllib.request.urlopen(url) as response:
            listing = json.load(response)
        paths += [entry["path"] for entry in listing
                  if entry.get("type") == "file" and "选择题" in entry["path"]]
    paths = sorted(paths)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    temp_path = manifest_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(paths, f, ensure_ascii=False, indent=2)
    os.rename(temp_path, manifest_path)
    return paths


def _load_gaokao_rows():
    rows = []
    for path in _gaokao_manifest():
        local_path = download_task_file(GAOKAO_REPO, path, subset="mcq")
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                answer_raw = record.get("answer")
                try:
                    answer_list = json.loads(answer_raw) if isinstance(answer_raw, str) else answer_raw
                except json.JSONDecodeError:
                    continue
                if not isinstance(answer_list, list) or len(answer_list) != 1:
                    continue
                answer = answer_list[0]
                if answer not in LETTERS:
                    continue
                question = GAOKAO_PREFIX_PAT.sub("", (record.get("question") or "").strip())
                parsed = parse_options(question)
                if parsed is None:
                    continue
                rows.append(("gaokao", parsed[0], parsed[1], answer))
    return rows


class ChineseMCQ(Task):
    """Decontaminated Chinese multiple-choice rows mixed from four public datasets."""

    def __init__(self, max_tcm_rows=1000, **kwargs):
        super().__init__(**kwargs)
        rows = []
        rows += _load_coig_rows()
        rows += _load_gaokao_rows()
        rows += _load_logic_rows()
        rows += _load_tcm_rows(max_rows=max_tcm_rows)
        kept, dropped = decontaminate_rows(rows)
        random.Random(SHUFFLE_SEED).shuffle(kept)
        self.rows = kept
        total = Counter(source for source, *_ in kept)
        print0(f"ChineseMCQ: kept {len(kept):,}/{len(rows):,} rows after {DECONTAM_NGRAM}-gram decontamination | "
               f"kept={dict(total)} dropped={dict(dropped)}")

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        _, question, choices, answer = self.rows[index]
        user_message = render_mc_zh(question, LETTERS, choices)
        return text_conversation(user_message, answer)
