"""
Test the Chinese multiple-choice parser, decontamination, and prompt rendering.

python -m pytest tests/test_zh_mcq.py -v
"""

from tasks.zh_mcq import ChineseMCQ, char_shingles, decontaminate_rows, parse_coig_answer, parse_options


def test_parse_options_handles_fullwidth_and_inline_markers():
    text = "下列说法正确的是（ ）\nA．甲 B．乙 C．丙 D．丁"
    parsed = parse_options(text)
    assert parsed is not None
    stem, choices = parsed
    assert stem == "下列说法正确的是（ ）"
    assert choices == ["甲", "乙", "丙", "丁"]
    # no whitespace required between stem and first marker
    parsed = parse_options("选正确的？A. 一 B. 二 C. 三 D. 四")
    assert parsed == ("选正确的？", ["一", "二", "三", "四"])
    assert parse_options("只有 A. 一个选项") is None


def test_parse_coig_answer_rejects_multi_choice():
    assert parse_coig_answer("先排除B、C，故选A。") == "A"
    assert parse_coig_answer("因此答案为：D") == "D"
    assert parse_coig_answer("本题选A和B") is None
    assert parse_coig_answer("故选C，本题选C") == "C"
    assert parse_coig_answer("没有明确答案") is None


def test_char_shingles_and_decontamination():
    assert "abcdefghijklm" in char_shingles("abcdefghijklm")
    assert char_shingles("abc") == {"abc"}
    eval_shingles = char_shingles("下列哪一句诗描写的场景最适合采用水墨画来表现？")
    rows = [
        ("coig", "下列哪一句诗描写的场景最适合采用水墨画来表现？", ["甲", "乙", "丙", "丁"], "C"),
        ("coig", "一道完全无关的题目内容足够长", ["甲", "乙", "丙", "丁"], "A"),
    ]
    kept, dropped = decontaminate_rows(rows, eval_shingles)
    assert len(kept) == 1 and kept[0][1].startswith("一道完全无关")
    assert dropped == {"coig": 1}


def test_chinese_mcq_renders_the_eval_prompt_format():
    task = object.__new__(ChineseMCQ)
    task.rows = [("coig", "1+1等于几？", ["1", "2", "3", "4"], "B")]
    conversation = task.get_example(0)
    user = conversation["messages"][0]["content"]
    assistant = conversation["messages"][1]["content"]
    assert user.startswith("单项选择题：1+1等于几？\n")
    assert "- 2=B\n" in user
    assert user.endswith("只回答正确选项的字母。")
    assert assistant == "B"
