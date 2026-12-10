"""
Standalone inference implementation for the nanochat d24 base model.

This file is a self-contained port of the training code's forward pass
(``nanochat/gpt.py`` in the training repo), rewritten to depend only on
``torch`` so the checkpoint in this repository can be loaded without cloning
anything. Every architectural detail is driven by ``config.json``:

    - RMSNorm with no learnable parameters
    - rotary position embeddings (base 100,000), no positional embedding table
    - QK norm, then a 1.2x scale on both q and k
    - relu^2 MLP, no biases anywhere
    - per-layer residual scalars (resid_lambdas / x0_lambdas)
    - "smear": mix the previous token's embedding into the current one
    - "backout": subtract the mid-layer residual before the final projection
    - value embeddings (ResFormer) on alternating layers, gated per head
    - sliding-window attention described by window_pattern (S = 768 tokens,
      L = 2048 tokens; the last layer is always L)
    - logit softcap of 15

Attention uses ``torch.nn.functional.scaled_dot_product_attention``, whose
results match FlashAttention to within bf16 rounding.
"""

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 24
    n_head: int = 12
    n_kv_head: int = 12
    n_embd: int = 1536
    window_pattern: str = "SSSL"
    softcap: float = 15.0
    qk_scale: float = 1.2
    rotary_base: int = 100000

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            raw = json.load(f)
        fields = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**fields)


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Value embeddings live on alternating layers; the last layer always has one."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class Linear(torch.nn.Linear):
    """nn.Linear that casts its weight to the activation dtype in forward."""

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def window_sizes(config):
    """Per-layer (left, right) attention windows, tiled from config.window_pattern."""
    pattern = config.window_pattern.upper()
    long_window = config.sequence_len
    short_window = -(-long_window // 4 // 128) * 128  # 2048 -> 768, ceil to a tile size
    char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
    sizes = [char_to_window[pattern[i % len(pattern)]] for i in range(config.n_layer)]
    sizes[-1] = (long_window, 0)
    return sizes


class CausalSelfAttention(torch.nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.ve_gate_channels = 12
        self.qk_scale = config.qk_scale
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size):
        B, T, _ = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = norm(q) * self.qk_scale
        k = norm(k) * self.qk_scale

        # (B, T, H, D) -> (B, H, T, D) for SDPA
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        left = window_size[0]
        if left == -1 or left >= T:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Banded causal mask: token i may attend to j when 0 <= i - j < left.
            idx = torch.arange(T, device=x.device)
            allowed = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - left)
            mask = torch.zeros(T, T, dtype=q.dtype, device=x.device).masked_fill(~allowed, float("-inf"))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.c_proj(y)


class MLP(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(torch.nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class NanochatGPT(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = window_sizes(config)
        self.transformer = torch.nn.ModuleDict({
            "wte": torch.nn.Embedding(config.vocab_size, config.n_embd),
            "h": torch.nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = torch.nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = torch.nn.Parameter(torch.zeros(config.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = torch.nn.Parameter(torch.zeros(1))
        self.backout_lambda = torch.nn.Parameter(0.2 * torch.ones(1))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = torch.nn.ModuleDict({
            str(i): torch.nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        cos, sin = self._precompute_rotary_embeddings(config.sequence_len, head_dim, config.rotary_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base):
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        # cos/sin follow the activation dtype; casting happens at load time
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def forward(self, idx):
        B, T = idx.size()
        assert T <= self.cos.size(1), f"sequence length {T} exceeds the rotary cache ({self.cos.size(1)})"
        dtype = self.transformer.wte.weight.dtype
        cos_sin = (self.cos[:, :T].to(dtype), self.sin[:, :T].to(dtype))

        x = norm(self.transformer.wte(idx).to(dtype))
        # smear: fold the previous token's embedding into the current position
        if T > 1:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)

        x0 = x
        backout_layer = self.config.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
            if i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        logits = self.lm_head(x)[..., :self.config.vocab_size]
        logits = logits.float()
        return self.config.softcap * torch.tanh(logits / self.config.softcap)

    @classmethod
    def from_pretrained(cls, model_dir, device="cuda"):
        """Load config.json + model.safetensors from a local directory."""
        from safetensors.torch import load_file

        config = GPTConfig.from_json(os.path.join(model_dir, "config.json"))
        model = cls(config)
        state_dict = load_file(os.path.join(model_dir, "model.safetensors"), device="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        # Rotary buffers are persistent=False, so they are expected to be missing.
        missing = [k for k in missing if not (k.endswith(".cos") or k.endswith(".sin"))]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        return model.to(device=device, dtype=torch.bfloat16).eval()
