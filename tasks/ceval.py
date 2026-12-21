"""
The C-Eval dataset.
https://huggingface.co/datasets/ceval/ceval-exam

C-Eval is a Chinese multiple choice benchmark: 52 subjects spanning school
exams, college courses and professional certification tests. Every question has
four options, so it plugs into the same categorical evaluation as MMLU and ARC.

The `val` split carries the labels and is the one we score against. The `test`
split has no labels on the hub; scoring it requires the official submission
server, which is out of scope for a local baseline.
"""

from tasks.common import Task, load_hub_dataset, render_mc_zh

SUBJECTS = (
    'accountant', 'advanced_mathematics', 'art_studies', 'basic_medicine',
    'business_administration', 'chinese_language_and_literature', 'civil_servant',
    'clinical_medicine', 'college_chemistry', 'college_economics', 'college_physics',
    'college_programming', 'computer_architecture', 'computer_network',
    'discrete_mathematics', 'education_science', 'electrical_engineer',
    'environmental_impact_assessment_engineer', 'fire_engineer', 'high_school_biology',
    'high_school_chemistry', 'high_school_chinese', 'high_school_geography',
    'high_school_history', 'high_school_mathematics', 'high_school_physics',
    'high_school_politics', 'ideological_and_moral_cultivation', 'law',
    'legal_professional', 'logic', 'mao_zedong_thought', 'marxism',
    'metrology_engineer', 'middle_school_biology', 'middle_school_chemistry',
    'middle_school_geography', 'middle_school_history', 'middle_school_mathematics',
    'middle_school_physics', 'middle_school_politics', 'modern_chinese_history',
    'operating_system', 'physician', 'plant_protection',
    'probability_and_statistics', 'professional_tour_guide', 'sports_science',
    'tax_accountant', 'teacher_qualification', 'urban_and_rural_planner',
    'veterinary_medicine',
)

# loading all 52 subject files takes a while, keep the parsed rows around
_ITEMS = {}


def load_items(subset="all", split="val"):
    """
    Return the whole benchmark as a list of
    {"subject": str, "question": str, "choices": [str, str, str, str], "answer": int}.
    Deterministic order: subjects alphabetically, then row order within a subject.
    """
    assert subset == "all" or subset in SUBJECTS, f"unknown C-Eval subject: {subset}"
    assert split in ["val", "dev", "test"], f"split {split} must be val|dev|test"
    key = (subset, split)
    if key in _ITEMS:
        return _ITEMS[key]
    subjects = SUBJECTS if subset == "all" else (subset,)
    items = []
    for subject in subjects:
        ds = load_hub_dataset("ceval/ceval-exam", subject, split=split)
        for i in range(len(ds)):
            row = ds[i]
            choices = [row['A'], row['B'], row['C'], row['D']]
            answer = row['answer'].strip()
            assert answer in "ABCD", f"C-Eval answer {answer} is expected to be one of A/B/C/D"
            items.append({
                "subject": subject,
                "question": row['question'],
                "choices": choices,
                "answer": "ABCD".index(answer),
            })
    _ITEMS[key] = items
    return items


class CEval(Task):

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
            "subject": item["subject"], # useful for grouping metrics by subject
            "letters": self.letters, # narrow the prediction down to the available letters
        }
        return conversation

    def evaluate(self, conversation, assistant_response):
        assert assistant_response in self.letters, f"C-Eval answer {assistant_response} is expected to be one of {self.letters}"
        assistant_message = conversation['messages'][-1]['content'] # e.g. "A"
        return assistant_response == assistant_message
