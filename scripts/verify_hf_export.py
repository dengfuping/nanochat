"""
Numerical equivalence check: the published bf16 package must reproduce the
training checkpoint's logits.

Loads the original fp32-master checkpoint through nanochat's own GPT, loads the
published safetensors through the standalone model.py, and compares logits on
fixed token sequences.
"""

import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from nanochat.checkpoint_manager import build_model  # noqa: E402

sys.path.insert(0, os.environ["RELEASE_DIR"])  # so `import model` picks up the published copy
import model as published  # noqa: E402


def main():
    release_dir = os.environ["RELEASE_DIR"]
    base_dir = os.environ["NANOCHAT_BASE_DIR"]
    ckpt_dir = os.path.join(base_dir, "base_checkpoints", os.environ["MODEL_TAG"])
    step = int(os.environ["MODEL_STEP"])
    device = torch.device("cuda")

    reference, tokenizer, meta = build_model(ckpt_dir, step, device, "eval")
    reference = reference.to(device).eval()

    candidate = published.NanochatGPT.from_pretrained(release_dir, device="cuda")

    prompts = [
        "The capital of France is",
        "Water boils at a temperature of",
        "def fibonacci(n):\n    if n < 2:\n        return n\n",
    ]
    ids = [tokenizer.encode(prompt) for prompt in prompts]
    max_len = max(len(x) for x in ids)
    ids = [x + [tokenizer.get_bos_token_id()] * (max_len - len(x)) for x in ids]
    idx = torch.tensor(ids, dtype=torch.long, device=device)

    with torch.inference_mode():
        ref_logits = reference(idx)
        got_logits = candidate(idx)

    diff = (ref_logits.float() - got_logits.float()).abs()
    print(f"shapes        : ref={tuple(ref_logits.shape)} got={tuple(got_logits.shape)}")
    print(f"max |diff|    : {diff.max().item():.5f}")
    print(f"mean |diff|   : {diff.mean().item():.6f}")
    agree = (ref_logits.argmax(-1) == got_logits.argmax(-1)).float().mean().item()
    print(f"top-1 agree   : {agree * 100:.2f}%")
    ref_last = ref_logits[:, -1, :].softmax(-1)
    got_last = got_logits[:, -1, :].softmax(-1)
    print(f"last-token KL : {(ref_last * (ref_last.log() - got_last.log())).sum(-1).tolist()}")

    # A bf16 round-trip is expected to move logits slightly; anything above 0.05
    # on |diff| means the port is not faithful and we should not publish it.
    assert diff.max().item() < 0.05, "published package diverges from the training checkpoint"


if __name__ == "__main__":
    main()
