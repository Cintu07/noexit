"""Load a Hugging Face checkpoint and repack it into the layout the kernel reads."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import torch
from safetensors import safe_open

SUPPORTED = ("qwen3", "granitemoe", "llama")


@dataclass
class ModelConfig:
    arch: str
    H: int  # hidden size
    NQ: int  # query heads
    NKV: int  # kv heads
    HD: int  # head dim
    I: int  # dense MLP width (0 for MoE)
    V: int  # vocab
    L: int  # layers
    E: int  # experts (0 for dense)
    TOPK: int
    IE: int  # expert MLP width
    eps: float
    rope_theta: float
    attn_scale: float
    emb_mult: float
    resid_mult: float
    logit_scale: float
    qk_norm: bool
    eos: list[int]

    @property
    def moe(self) -> bool:
        return self.E > 0

    @property
    def qkv_rows(self) -> int:
        return (self.NQ + 2 * self.NKV) * self.HD


def resolve(model: str) -> str:
    """Accept a local directory or a Hugging Face repo id already in the cache."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


def load_config(path: str) -> ModelConfig:
    with open(os.path.join(path, "config.json")) as f:
        j = json.load(f)
    arch = j["model_type"]
    if arch not in SUPPORTED:
        raise ValueError(f"unsupported model_type {arch!r}; noexit handles {SUPPORTED}")
    if j.get("rope_scaling"):
        raise ValueError("rope_scaling is not supported")
    if j.get("attention_bias") or j.get("mlp_bias"):
        raise ValueError("projection biases are not supported")
    H, NQ = j["hidden_size"], j["num_attention_heads"]
    HD = j.get("head_dim") or H // NQ
    eos = j.get("eos_token_id", [])
    moe = arch == "granitemoe"
    return ModelConfig(
        arch=arch,
        H=H,
        NQ=NQ,
        NKV=j.get("num_key_value_heads", NQ),
        HD=HD,
        I=0 if moe else j["intermediate_size"],
        V=j["vocab_size"],
        L=j["num_hidden_layers"],
        E=j["num_local_experts"] if moe else 0,
        TOPK=j["num_experts_per_tok"] if moe else 0,
        IE=j["intermediate_size"] if moe else 0,
        eps=j["rms_norm_eps"],
        rope_theta=float(j.get("rope_theta", 10000.0)),
        attn_scale=j.get("attention_multiplier", 1.0 / math.sqrt(HD)),
        emb_mult=j.get("embedding_multiplier", 1.0),
        resid_mult=j.get("residual_multiplier", 1.0),
        logit_scale=j.get("logits_scaling", 1.0),
        qk_norm=arch == "qwen3",
        eos=eos if isinstance(eos, list) else [eos],
    )


class _Tensors:
    def __init__(self, path: str):
        self.files = {}
        for name in sorted(os.listdir(path)):
            if name.endswith(".safetensors"):
                f = safe_open(os.path.join(path, name), framework="pt")
                for k in f.keys():
                    self.files[k] = f

    def __contains__(self, k):
        return k in self.files

    def get(self, k: str) -> torch.Tensor:
        return self.files[k].get_tensor(k)


def interleave_rows(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """[n, K] and [n, K] -> [2n, K] with rows gate0 up0 gate1 up1 ...

    Any page with an even row count then holds whole (gate, up) pairs, so the
    SiLU-and-multiply happens in the same epilogue that finishes the dot products.
    """
    return torch.stack([gate, up], dim=-2).reshape(*gate.shape[:-2], 2 * gate.shape[-2], gate.shape[-1])


def load_weights(path: str, cfg: ModelConfig, device="cuda") -> dict:
    t = _Tensors(path)
    bf = dict(dtype=torch.bfloat16, device=device)
    f32 = dict(dtype=torch.float32, device=device)

    def g(name, **kw):
        return t.get(name).to(**kw).contiguous()

    w = {"embed": g("model.embed_tokens.weight", **bf), "final_norm": g("model.norm.weight", **f32)}
    w["lm_head"] = g("lm_head.weight", **bf) if "lm_head.weight" in t else w["embed"]
    layers = []
    for i in range(cfg.L):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        lw = {
            "qkv": torch.cat([g(a + "q_proj.weight", **bf), g(a + "k_proj.weight", **bf), g(a + "v_proj.weight", **bf)]),
            "o": g(a + "o_proj.weight", **bf),
            "ln1": g(p + "input_layernorm.weight", **f32),
            "ln2": g(p + "post_attention_layernorm.weight", **f32),
        }
        if cfg.qk_norm:
            lw["qn"] = g(a + "q_norm.weight", **f32)
            lw["kn"] = g(a + "k_norm.weight", **f32)
        if cfg.moe:
            m = p + "block_sparse_moe."
            inp = g(m + "input_linear.weight", **bf)  # [E, 2 IE, H], first half gate
            lw["router"] = g(m + "router.layer.weight", **bf)
            lw["exp_gu"] = interleave_rows(inp[:, : cfg.IE], inp[:, cfg.IE :]).contiguous()
            lw["exp_down"] = g(m + "output_linear.weight", **bf)  # [E, H, IE]
        else:
            m = p + "mlp."
            lw["gu"] = interleave_rows(g(m + "gate_proj.weight", **bf), g(m + "up_proj.weight", **bf)).contiguous()
            lw["down"] = g(m + "down_proj.weight", **bf)
        layers.append(lw)
    w["layers"] = layers
    return w


def rope_tables(cfg: ModelConfig, max_pos: int, device="cuda"):
    """cos and sin as [max_pos, HD / 2], computed the way Hugging Face does in fp32."""
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.HD, 2, dtype=torch.int64, device=device).float() / cfg.HD))
    ang = torch.arange(max_pos, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def weight_bytes_per_token(cfg: ModelConfig) -> int:
    """Bytes of weights a batch-1 decode step has to read from memory."""
    per_layer = cfg.qkv_rows * cfg.H + cfg.H * cfg.NQ * cfg.HD
    if cfg.moe:
        per_layer += cfg.E * cfg.H + cfg.TOPK * 3 * cfg.IE * cfg.H
    else:
        per_layer += 3 * cfg.I * cfg.H
    return 2 * (cfg.L * per_layer + cfg.V * cfg.H)
