"""
Generate text with the nanochat d24 base model.

The model is a *base* (pretrained, not instruction-tuned) language model: give it
the beginning of a document and it writes a continuation. It does not answer
questions in a conversational way, although it will happily continue a prompt
that looks like the start of an FAQ answer.

    pip install torch safetensors tiktoken
    python generate.py --prompt "The capital of France is" --max-tokens 80

Prompt tokens are prefixed with the <|bos|> token, matching how documents were
fed to the model during pretraining. Without it the model is noticeably worse.
"""

import argparse
import base64
import json
import os

import torch

import model as nanochat_model

BOS_TOKEN = "<|bos|>"


def load_tokenizer(model_dir):
    """Rebuild the BPE encoding from tokenizer_config.json (no pickle needed).

    Returns (encoding, special_tokens) where special_tokens maps token text to id.
    """
    import tiktoken

    path = os.path.join(model_dir, "tokenizer_config.json")
    with open(path) as f:
        config = json.load(f)
    ranks = {base64.b64decode(token): rank for token, rank in config["mergeable_ranks"].items()}
    encoding = tiktoken.Encoding(
        name=config["name"],
        pat_str=config["pat_str"],
        mergeable_ranks=ranks,
        special_tokens=config["special_tokens"],
    )
    return encoding, dict(config["special_tokens"])


def sample_next_token(logits, temperature, top_k, generator):
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k)
        logits = logits.masked_fill(logits < values[-1], float("-inf"))
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator))


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_tokens=80, temperature=0.7, top_k=50, seed=None, device="cuda"):
    encoding, special_tokens = tokenizer
    bos_id = special_tokens[BOS_TOKEN]
    ids = [bos_id] + encoding.encode_ordinary(prompt)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed if seed is not None else torch.seed())

    out = list(ids)
    for _ in range(max_tokens):
        window = out[-model.config.sequence_len:]
        idx = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(idx)[0, -1]
        if out[-1] == bos_id:
            logits[bos_id] = float("-inf")
        out.append(sample_next_token(logits, temperature, top_k, generator))
        if out[-1] == bos_id:
            break
    return encoding.decode(out[len(ids):])


PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
]


def main():
    parser = argparse.ArgumentParser(description="Generate text with the nanochat d24 base model")
    parser.add_argument("--model-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--prompt", type=str, default=None, help="start of the text to continue")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = nanochat_model.NanochatGPT.from_pretrained(args.model_dir, device=args.device)
    tokenizer = load_tokenizer(args.model_dir)

    prompts = [args.prompt] if args.prompt else PROMPTS
    for prompt in prompts:
        text = generate(model, tokenizer, prompt, args.max_tokens, args.temperature, args.top_k, args.seed, args.device)
        print(f"prompt: {prompt!r}")
        print(f"output: {text}")
        print("-" * 60)


if __name__ == "__main__":
    main()
