"""
Create a linearly interpolated checkpoint ("model soup") from fine-tuned checkpoints.

Example:
    python -m scripts.soup_checkpoints \
        --tag d24a64r12zh48k-soup05 \
        --source d24a64r12zh48k-mcq:42:0.5 \
        --source d24a64r12zh48k-code:56:0.5
"""

import os
import json
import argparse

import torch

from nanochat.common import get_base_dir


def parse_source(spec):
    """Parse NAME:STEP:WEIGHT (STEP may be omitted when the tag has only one checkpoint)."""
    tag, step, weight = spec.split(":")
    return tag, int(step), float(weight)


def main():
    parser = argparse.ArgumentParser(description="Average SFT checkpoints by weight")
    parser.add_argument("--source", action="append", required=True, metavar="TAG:STEP:WEIGHT",
                        help="checkpoint in chairsft_checkpoints/TAG at STEP with WEIGHT; repeatable, weights must sum to 1")
    parser.add_argument("--tag", required=True, help="output model tag under chatsft_checkpoints/")
    args = parser.parse_args()
    sources = [parse_source(spec) for spec in args.source]
    total = sum(weight for _, _, weight in sources)
    assert abs(total - 1.0) < 1e-6, f"weights must sum to 1, got {total}"

    base_dir = get_base_dir()
    root = os.path.join(base_dir, "chatsft_checkpoints")
    merged, keys, meta_source = {}, None, None
    dtypes = None
    for tag, step, weight in sources:
        ckpt_dir = os.path.join(root, tag)
        model_path = os.path.join(ckpt_dir, f"model_{step:06d}.pt")
        with open(os.path.join(ckpt_dir, f"meta_{step:06d}.json")) as f:
            meta = json.load(f)
        if meta_source is None:
            meta_source = meta
        state = torch.load(model_path, map_location="cpu")
        if keys is None:
            keys = list(state.keys())
            dtypes = {k: state[k].dtype for k in keys}
            for k in keys:
                value = state[k]
                merged[k] = value.float() * weight if value.is_floating_point() else value.clone()
        else:
            assert list(state.keys()) == keys, f"state keys mismatch in {model_path}"
            for k in keys:
                value = state[k]
                if value.is_floating_point():
                    merged[k].add_(value.float(), alpha=weight)
                else:
                    assert torch.equal(merged[k], value), f"non-float tensor changed: {k}"
        del state

    for k in keys:
        if merged[k].is_floating_point():
            merged[k] = merged[k].to(dtypes[k])
    out_dir = os.path.join(root, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(merged, os.path.join(out_dir, "model_000001.pt"))
    meta = dict(meta_source)
    meta["step"] = 1
    meta["soup_sources"] = [{"tag": tag, "step": step, "weight": weight} for tag, step, weight in sources]
    with open(os.path.join(out_dir, "meta_000001.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote soup {args.tag} to {out_dir} ({len(keys)} tensors)")


if __name__ == "__main__":
    main()
