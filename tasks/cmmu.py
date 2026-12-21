"""
The CMMLU dataset.
https://huggingface.co/datasets/haonan-li/CMMLU

CMMLU is a Chinese multiple choice benchmark covering 67 subjects, from
elementary school to professional exams. The hub repo ships a single zip with
one csv per subject instead of a parquet export, so we download the zip once and
read the csvs straight out of it.

Both splits carry the labels (`dev` is meant for few-shot examples), so `test`
is the split we score against.
"""

import os
import io
import csv
import zipfile

from tasks.common import Task, download_task_file, render_mc_zh

REPO_ID = "lmlmcat/cmmlu" # haonan-li/CMMLU redirects here
ARCHIVE = "cmmlu_v1_0_1.zip"

_ITEMS = {}


def list_subjects(split="test"):
    """Subject names, read from the csv filenames inside the archive."""
    path = download_task_file(REPO_ID, ARCHIVE)
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    prefix = f"{split}/"
    subjects = sorted(
        os.path.basename(name)[:-len(".csv")]
        for name in names
        if name.startswith(prefix) and name.endswith(".csv")
    )
    assert len(subjects) > 0, f"no csv files found under {prefix} in {ARCHIVE}"
    return subjects


def load_items(subset="all", split="test"):
    """
    Return the whole benchmark as a list of
    {"subject": str, "question": str, "choices": [str, str, str, str], "answer": int}.
    Deterministic order: subjects alphabetically, then row order within a subject.
    """
    assert split in ["dev", "test"], f"split {split} must be dev|test"
    key = (subset, split)
    if key in _ITEMS:
        return _ITEMS[key]
    subjects = list_subjects(split)
    if subset != "all":
        assert subset in subjects, f"unknown CMMLU subject: {subset}"
        subjects = [subset]
    path = download_task_file(REPO_ID, ARCHIVE)
    items = []
    with zipfile.ZipFile(path) as zf:
        for subject in subjects:
            with zf.open(f"{split}/{subject}.csv") as f:
                reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
                for row in reader:
                    choices = [row['A'], row['B'], row['C'], row['D']]
                    answer = row['Answer'].strip()
                    assert answer in "ABCD", f"CMMLU answer {answer} is expected to be one of A/B/C/D"
                    items.append({
                        "subject": subject,
                        "question": row['Question'],
                        "choices": choices,
                        "answer": "ABCD".index(answer),
                    })
    _ITEMS[key] = items
    return items


class CMMLU(Task):

    letters = ('A', 'B', 'C', 'D')

    def __init__(self, subset, split, **kwargs):
        super().__init__(**kwargs)
        self.subset = subset
        self.split = split
        self.items = load_items(subset, split)

    @property
    def eval_type(self):
        return 'categorical'

    def num_examples(self):
        return len(self.items)

    def get_example(self, index):
        item = self.items[index]
        user_message = render_mc_zh(item["question"], self.letters, item["choices"])
        messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": self.letters[item["answer"]]}
        ]
        conversation = {
            "messages": messages,
            "subject": item["subject"],
            "letters": self.letters,
        }
        return conversation

    def evaluate(self, conversation, assistant_response):
        assert assistant_response in self.letters, f"CMMLU answer {assistant_response} is expected to be one of {self.letters}"
        assistant_message = conversation['messages'][-1]['content'] # e.g. "A"
        return assistant_response == assistant_message
