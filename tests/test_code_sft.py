"""
Test the English code SFT helpers: word shingles for HumanEval decontamination
and the conversation rendering.

python -m pytest tests/test_code_sft.py -v
"""

from tasks.code_sft import CodeInstructionTask, word_shingles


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
