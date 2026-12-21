"""
Chinese instruction datasets for SFT.

Every task returns the same Conversation object SmolTalk does: user/assistant
messages alternating, string content, no system message. Instruction datasets
with a separate `input` field join it to the instruction as one user turn.

The mixture used for the bilingual SFT run is built by scripts.chat_sft behind
--zh-sft:
  COIGCQIA      m-a-p/COIG-CQIA             44.7K human/community instructions
  AlpacaGPT4Zh  llamafactory/alpaca_gpt4_zh 42.7K GPT-4 translated Alpaca
  Belle         BelleGroup/train_0.5M_CN    519K instruction/output
  SchoolMath    BelleGroup/school_math_0.25M 248K Chinese math with reasoning
  Firefly       YeungNLP/firefly-train-1.1M 1.65M rows across 24 task kinds
  GSM8KZh       meta-math/GSM8K_zh          7.5K Chinese GSM8K train rows
"""

import json
import random

from tasks.common import Task, download_task_file, load_hub_dataset

SHUFFLE_SEED = 42 # same deterministic mixing seed the other SFT tasks use


def join_instruction(instruction, input_text):
    """Collapse an instruction/input pair into the single user message SFT renders."""
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    if instruction and input_text:
        return f"{instruction}\n{input_text}"
    return instruction or input_text


def text_conversation(user, assistant):
    """Wrap one user/assistant turn pair in the conversation dict used by SFT."""
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def format_gsm8k_zh(row):
    """
    meta-math/GSM8K_zh has `question_zh`, `answer_zh` and `answer_only`.
    The English GSM8K SFT format ends with `#### answer`, so append the number
    the same way and skip rows where the Chinese translation is missing.
    """
    question = (row.get("question_zh") or "").strip()
    answer = (row.get("answer_zh") or "").strip()
    answer_only = str(row.get("answer_only") or "").strip()
    if not question or not answer or not answer_only:
        return None
    user = "请一步一步解答下面的数学题，并在最后一行用「#### 答案」的格式给出最终答案。\n\n" + question
    return text_conversation(user, f"{answer}\n#### {answer_only}")


class _ParquetInstructionTask(Task):
    """Instruction/input/output parquet dataset, filtered and deterministically shuffled."""

    repo_id = None
    instruction_column = "instruction"
    input_column = "input"
    output_column = "output"

    def __init__(self, split="train", **kwargs):
        super().__init__(**kwargs)
        self.ds = load_hub_dataset(self.repo_id, split=split)
        table = self.ds.table
        instructions = table[self.instruction_column].to_pylist()
        inputs = table[self.input_column].to_pylist() if self.input_column else None
        outputs = table[self.output_column].to_pylist()
        valid = []
        for i, (instruction, output) in enumerate(zip(instructions, outputs)):
            user = join_instruction(instruction, inputs[i] if inputs else "")
            assistant = (output or "").strip()
            if user and assistant:
                valid.append(i)
        random.Random(SHUFFLE_SEED).shuffle(valid)
        self.indices = valid

    def num_examples(self):
        return len(self.indices)

    def get_example(self, index):
        row = self.ds[self.indices[index]]
        user = join_instruction(row[self.instruction_column], row[self.input_column] if self.input_column else "")
        assistant = (row[self.output_column] or "").strip()
        return text_conversation(user, assistant)


class Belle(_ParquetInstructionTask):
    """BelleGroup/train_0.5M_CN: general Chinese instruction/output (519K rows)."""
    repo_id = "BelleGroup/train_0.5M_CN"


class AlpacaGPT4Zh(_ParquetInstructionTask):
    """llamafactory/alpaca_gpt4_zh: GPT-4 translated Alpaca (42.7K rows)."""
    repo_id = "llamafactory/alpaca_gpt4_zh"


class SchoolMath(_ParquetInstructionTask):
    """BelleGroup/school_math_0.25M: Chinese elementary math with chain-of-thought (248K rows)."""
    repo_id = "BelleGroup/school_math_0.25M"


class Firefly(_ParquetInstructionTask):
    """YeungNLP/firefly-train-1.1M: 24 Chinese task kinds, input -> target (1.65M rows)."""
    repo_id = "YeungNLP/firefly-train-1.1M"
    instruction_column = "input"
    input_column = None
    output_column = "target"


class COIGCQIA(Task):
    """m-a-p/COIG-CQIA: 44.7K human/community-written Chinese instructions (jsonl)."""

    repo_id = "m-a-p/COIG-CQIA"
    filename = "COIG-CQIA-full.jsonl"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        path = download_task_file(self.repo_id, self.filename)
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                user = join_instruction(row.get("instruction"), row.get("input"))
                assistant = (row.get("output") or "").strip()
                if user and assistant:
                    rows.append((user, assistant))
        random.Random(SHUFFLE_SEED).shuffle(rows)
        self.rows = rows

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        user, assistant = self.rows[index]
        return text_conversation(user, assistant)


class GSM8KZh(Task):
    """meta-math/GSM8K_zh: Chinese GSM8K training split with the #### answer format."""

    repo_id = "meta-math/GSM8K_zh"

    def __init__(self, split="train", **kwargs):
        super().__init__(**kwargs)
        self.ds = load_hub_dataset(self.repo_id, split=split)
        table = self.ds.table
        splits = table["split"].to_pylist()
        rows = []
        for i in range(len(self.ds)):
            if splits[i] != "train":
                continue
            conversation = format_gsm8k_zh(self.ds[i])
            if conversation is not None:
                rows.append(conversation)
        random.Random(SHUFFLE_SEED).shuffle(rows)
        self.rows = rows

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        return self.rows[index]
