"""
Test the English code SFT helpers: word shingles for HumanEval decontamination
and the conversation rendering.

python -m pytest tests/test_code_sft.py -v
"""

from tasks.code_sft import CodeFeedbackPython, CodeInstructionTask, filter_code_feedback_rows, word_shingles


class FakeCodeDataset:
    def __getitem__(self, index):
        return {
            "instruction": "Write a function that adds two numbers.",
            "input": "a=1, b=2",
            "output": "def add(a, b):\n    return a + b",
        }


def test_word_shingles_are_case_and_punctuation_insensitive():
    text = "Write a function that adds two numbers."
    assert tuple("write a function that adds two numbers".split()) in word_shingles(text)
    shingles = word_shingles("Write a function that adds two numbers", n=3)
    assert ("write", "a", "function") in shingles
    assert word_shingles("") == set()
    assert word_shingles("short text", n=5) == {("short", "text")}


def test_code_task_renders_instruction_input_conversation():
    task = object.__new__(CodeInstructionTask)
    task.ds = FakeCodeDataset()
    task.indices = [0]
    conversation = task.get_example(0)
    messages = conversation["messages"]
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Write a function that adds two numbers.\na=1, b=2"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"].startswith("def add(a, b):")
    assert task.num_examples() == 1

def test_code_feedback_filtering_drops_bad_rows_and_dedups():
    long_answer = "word " * 700
    indices, stats = filter_code_feedback_rows(
        queries=[
            "Write a function that reverses a string.",
            "Write a function that reverses a string.",
            "Write a function that sorts a list.",
            "Écrire une fonction.",
            "Write a function that adds numbers.",
            "Write a function that opens files.",
        ],
        answers=[
            "def rev(s): return s[::-1]",
            "def rev(s): return s[::-1]",
            "def sort_list(xs): return sorted(xs)",
            "def tri(): pass",
            "def add(a,b): return a+b",
            long_answer,
        ],
        langs=["python", "python", "python", "python", "javascript", "python"],
        eval_shingles={("write", "a", "function", "that", "sorts", "a", "list")},
        max_total_chars=1000,
    )
    # row 0 is kept, row 1 duplicates it, row 2 overlaps HumanEval, row 3 is non-ASCII,
    # row 4 is non-python, row 5 is too long
    assert indices == [0]
    assert stats["duplicate"] == 1
    assert stats["eval_overlap"] == 1
    assert stats["non_ascii"] == 1
    assert stats["non_python"] == 1
    assert stats["too_long"] == 1


def test_code_feedback_task_renders_query_and_answer():
    class FakeFeedbackDataset:
        def __getitem__(self, index):
            return {
                "query": "Write a function that adds two numbers.",
                "answer": "def add(a, b):\n    return a + b",
            }

    # Use the same rendering path as CodeFeedbackPython without touching the hub.
    task = object.__new__(CodeFeedbackPython)
    task.ds = FakeFeedbackDataset()
    task.indices = [0]
    conversation = task.get_example(0)
    messages = conversation["messages"]
    assert messages[0]["content"] == "Write a function that adds two numbers."
    assert messages[1]["content"].startswith("def add(a, b):")
    assert task.num_examples() == 1

