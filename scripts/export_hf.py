#!/usr/bin/env python3
"""
Export a nanochat base checkpoint into a self-contained Hugging Face release folder.

The trained checkpoint is a plain ``state_dict`` pickled with torch.save, holding
fp32 master weights for the matrices and bf16 copies of the embedding tables. For
distribution we cast every tensor to bf16 (except the handful of per-layer
scalars, which stay fp32 because they are tiny and precision-sensitive), write a
single ``model.safetensors``, and copy the tokenizer files next to it.

Usage:
    python -m scripts.export_hf --model-tag d24a64r12 --step 8352 \
        --out /data/fuping.dfp/probe/hf_release/nanochat-1.4b-d24
"""

import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

from nanochat.common import get_base_dir

# Per-layer scalars: 24 + 24 + 1 + 1 + 24 values in total. Keeping them in fp32
# costs 300 bytes and avoids re-quantising values that were trained at fp32.
FP32_KEYS = ("resid_lambdas", "x0_lambdas", "smear_lambda", "backout_lambda", "smear_gate.weight")


def write_tokenizer_config(pickle_path, out_path):
    """Dump the BPE tables as JSON so the tokenizer does not need pickle compat."""
    import base64
    import pickle

    with open(pickle_path, "rb") as f:
        enc = pickle.load(f)
    config = {
        "name": enc.name,
        "pat_str": enc._pat_str,
        "mergeable_ranks": {base64.b64encode(token).decode("ascii"): rank for token, rank in enc._mergeable_ranks.items()},
        "special_tokens": dict(enc._special_tokens),
    }
    with open(out_path, "w") as f:
        json.dump(config, f)
        f.write("\n")
    print(f"wrote      : {out_path} ({len(config['mergeable_ranks'])} merges, {len(config['special_tokens'])} special tokens)")


def parse_args():
    parser = argparse.ArgumentParser(description="Export a nanochat checkpoint for Hugging Face")
    parser.add_argument("--model-tag", type=str, required=True, help="checkpoint directory name, e.g. d24a64r12")
    parser.add_argument("--step", type=int, required=True, help="training step, e.g. 8352")
    parser.add_argument("--out", type=str, required=True, help="output directory for the release files")
    parser.add_argument("--base-dir", type=str, default=None, help="nanochat cache root (default: NANOCHAT_BASE_DIR or ~/.cache/nanochat)")
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = args.base_dir or get_base_dir()
    ckpt_dir = os.path.join(base_dir, "base_checkpoints", args.model_tag)
    model_path = os.path.join(ckpt_dir, f"model_{args.step:06d}.pt")
    meta_path = os.path.join(ckpt_dir, f"meta_{args.step:06d}.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    with open(meta_path) as f:
        meta = json.load(f)
    config = meta["model_config"]
    print(f"checkpoint : {model_path} ({os.path.getsize(model_path) / 1e9:.2f} GB)")
    print(f"config     : {config}")

    state_dict = torch.load(model_path, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(state_dict, dict) or "transformer.wte.weight" not in state_dict:
        raise ValueError("expected the checkpoint to be a flat state_dict with 'transformer.wte.weight'")

    tensors = {}
    n_params = 0
    for name, tensor in state_dict.items():
        n_params += tensor.numel()
        keep_fp32 = name in FP32_KEYS
        tensors[name] = tensor.to(torch.float32 if keep_fp32 else torch.bfloat16).contiguous().clone()
    n_fp32 = sum(1 for name in tensors if name in FP32_KEYS)
    print(f"tensors    : {len(tensors)} ({n_fp32} fp32 scalars, rest bf16)")
    print(f"parameters : {n_params:,}")

    os.makedirs(args.out, exist_ok=True)
    weights_path = os.path.join(args.out, "model.safetensors")
    save_file(tensors, weights_path, metadata={"format": "pt"})
    print(f"wrote      : {weights_path} ({os.path.getsize(weights_path) / 1e9:.2f} GB)")

    # config.json: the architecture fields the standalone loader in this folder reads.
    model_config = {
        "architectures": ["NanochatGPT"],
        "model_type": "nanochat",
        "sequence_len": config["sequence_len"],
        "vocab_size": config["vocab_size"],
        "n_layer": config["n_layer"],
        "n_head": config["n_head"],
        "n_kv_head": config["n_kv_head"],
        "n_embd": config["n_embd"],
        "head_dim": config["n_embd"] // config["n_head"],
        "window_pattern": config["window_pattern"],
        "softcap": 15.0,
        "qk_scale": 1.2,
        "rotary_base": 100000,
        "torch_dtype": "bfloat16",
        "num_parameters": n_params,
        "training": {
            "model_tag": args.model_tag,
            "step": args.step,
            "tokens": meta.get("total_batch_size", 0) * args.step,
            "total_batch_size": meta.get("total_batch_size", 0),
            "max_seq_len": meta.get("max_seq_len", config["sequence_len"]),
            "device_batch_size": meta.get("device_batch_size"),
            "val_bpb": meta.get("val_bpb"),
            "total_training_time_seconds": meta.get("loop_state", {}).get("total_training_time"),
        },
    }
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(model_config, f, indent=2)
        f.write("\n")

    # Tokenizer: tokenizer.pkl is the tiktoken-style encoding, token_bytes.pt maps
    # every token id to its raw bytes (used for bits-per-byte evaluation).
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    for name in ("tokenizer.pkl", "token_bytes.pt"):
        src = os.path.join(tokenizer_dir, name)
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        shutil.copy2(src, os.path.join(args.out, name))
    # tokenizer.pkl pickles a tiktoken Encoding object, which only unpickles
    # against a compatible tiktoken build. Also dump the raw tables so the
    # tokenizer can be rebuilt with plain json + tiktoken of any recent version.
    write_tokenizer_config(os.path.join(tokenizer_dir, "tokenizer.pkl"), os.path.join(args.out, "tokenizer_config.json"))
    print(f"copied     : tokenizer.pkl, token_bytes.pt, tokenizer_config.json -> {args.out}")

    # The loader, CLI and model card are static templates kept in release/hf/, so
    # the published folder is reproducible from a fresh checkout.
    template_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "release", "hf")
    for name in ("model.py", "generate.py", "README.md"):
        src = os.path.join(template_dir, name)
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        shutil.copy2(src, os.path.join(args.out, name))
    print(f"copied     : model.py, generate.py, README.md -> {args.out}")

    total = sum(os.path.getsize(os.path.join(args.out, name)) for name in os.listdir(args.out))
    print(f"release dir: {args.out} ({total / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
