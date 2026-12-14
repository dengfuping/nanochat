"""
Chat with the nanochat d24 SFT / RL model.

Unlike the base model, these checkpoints were trained on a conversation format:

    <|bos|> <|user_start|> ... <|user_end|> <|assistant_start|> ... <|assistant_end|>

so the prompt has to be wrapped in those special tokens; a bare question makes the
model continue the text instead of answering it. This script builds that prefix,
generates until the assistant turn ends, and prints only the reply.

Both stages were also trained to call a calculator instead of doing arithmetic in
its head, so the loop below implements the same tool protocol as the training-time
engine: when the model emits `<|python_start|> expr <|python_end|>`, the expression
is evaluated and the result is fed back as `<|output_start|> result <|output_end|>`,
then generation continues. Without this the model stops dead at the tool call.

    pip install torch safetensors tiktoken
    python generate.py --prompt "What is 2 + 2?" --max-tokens 256
"""

import argparse
import base64
import json
import os

import torch

import model as nanochat_model

BOS_TOKEN = "<|bos|>"
USER_START_TOKEN = "<|user_start|>"
USER_END_TOKEN = "<|user_end|>"
ASSISTANT_START_TOKEN = "<|assistant_start|>"
ASSISTANT_END_TOKEN = "<|assistant_end|>"
PYTHON_START_TOKEN = "<|python_start|>"
PYTHON_END_TOKEN = "<|python_end|>"
OUTPUT_START_TOKEN = "<|output_start|>"
OUTPUT_END_TOKEN = "<|output_end|>"

# Characters a calculator expression may contain. Mirrors nanochat/engine.py, which
# is where the training-time engine evaluates the model's tool calls.
MATH_CHARS = set("0123456789*+-/.() ")
STRING_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ ")
DANGEROUS = ("__", "import", "exec", "eval", "compile", "open", "file", "input",
             "raw_input", "globals", "locals", "vars", "dir", "getattr", "setattr",
             "delattr", "hasattr")


def use_calculator(expr):
    """Evaluate the model's tool call: pure arithmetic, or a str.count() expression."""
    expr = expr.replace(",", "")
    try:
        if set(expr) <= MATH_CHARS:
            if "**" in expr:
                return None
            return eval(expr, {"__builtins__": {}}, {})
        if not set(expr) <= STRING_CHARS:
            return None
        if any(pattern in expr.lower() for pattern in DANGEROUS):
            return None
        if ".count(" not in expr:
            return None
        return eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return None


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


def render(reply):
    """Make the tool tokens readable instead of printing raw special tokens."""
    reply = reply.replace(PYTHON_START_TOKEN, "\n[python] ")
    reply = reply.replace(PYTHON_END_TOKEN, "")
    reply = reply.replace(OUTPUT_START_TOKEN, "[output] ")
    reply = reply.replace(OUTPUT_END_TOKEN, "\n")
    reply = reply.replace(ASSISTANT_END_TOKEN, "")
    return reply.strip()


@torch.inference_mode()
def chat(model, tokenizer, prompt, max_tokens=256, temperature=0.6, top_k=50, seed=None, device="cuda"):
    encoding, special = tokenizer
    ids = [special[BOS_TOKEN], special[USER_START_TOKEN]]
    ids += encoding.encode_ordinary(prompt)
    ids += [special[USER_END_TOKEN], special[ASSISTANT_START_TOKEN]]

    generator = torch.Generator(device=device)
    generator.manual_seed(seed if seed is not None else torch.seed())

    end_id = special[ASSISTANT_END_TOKEN]
    python_start, python_end = special[PYTHON_START_TOKEN], special[PYTHON_END_TOKEN]
    output_start, output_end = special[OUTPUT_START_TOKEN], special[OUTPUT_END_TOKEN]
    out = list(ids)
    forced = []           # tokens the tool protocol inserts without sampling
    python_tokens = []    # tokens inside the current <|python_start|> block
    in_python = False
    for _ in range(max_tokens):
        if forced:
            token = forced.pop(0)
        else:
            window = out[-model.config.sequence_len:]
            idx = torch.tensor([window], dtype=torch.long, device=device)
            logits = model(idx)[0, -1]
            token = sample_next_token(logits, temperature, top_k, generator)
        out.append(token)
        if token == end_id:
            break
        if token == python_start:
            in_python, python_tokens = True, []
        elif token == python_end and in_python:
            in_python = False
            result = use_calculator(encoding.decode(python_tokens))
            if result is not None:
                forced = [output_start] + encoding.encode_ordinary(str(result)) + [output_end]
            python_tokens = []
        elif in_python:
            python_tokens.append(token)
    return render(encoding.decode(out[len(ids):]))


PROMPTS = [
    "What is 2 + 2?",
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?",
]


def main():
    parser = argparse.ArgumentParser(description="Chat with the nanochat d24 SFT / RL model")
    parser.add_argument("--model-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--prompt", type=str, default=None, help="user message; omit to run the built-in examples")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = nanochat_model.NanochatGPT.from_pretrained(args.model_dir, device=args.device)
    tokenizer = load_tokenizer(args.model_dir)

    prompts = [args.prompt] if args.prompt else PROMPTS
    for prompt in prompts:
        reply = chat(model, tokenizer, prompt, args.max_tokens, args.temperature, args.top_k, args.seed, args.device)
        print(f"user: {prompt}")
        print(f"bot : {reply}")
        print("-" * 60)


if __name__ == "__main__":
    main()
