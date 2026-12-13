"""A plain PyTorch decoder that computes what the megakernel computes.

Same numerics as the kernel: bf16 weights, fp32 activations and accumulation,
bf16 KV cache. It only differs in summation order, so its logits should match
the kernel to fp32 rounding and its greedy tokens should match exactly.
"""

from __future__ import annotations

import torch

from .model import ModelConfig, rope_tables


def _rms(x, gamma, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


def _rope(v, cos, sin):
    half = v.shape[-1] // 2
    a, b = v[..., :half], v[..., half:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


class Reference:
    def __init__(self, cfg: ModelConfig, w: dict, max_pos: int = 2048, device="cuda"):
        self.cfg, self.w, self.max_pos = cfg, w, max_pos
        self.cos, self.sin = rope_tables(cfg, max_pos, device)
        shape = (cfg.L, cfg.NKV, max_pos, cfg.HD)
        self.k = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.v = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.routes = []

    @torch.no_grad()
    def step(self, tok: int, pos: int) -> torch.Tensor:
        c, w = self.cfg, self.w
        mv = lambda W, x: W.float() @ x  # noqa: E731
        G = c.NQ // c.NKV
        x = w["embed"][tok].float() * c.emb_mult
        self.routes = []
        for l, lw in enumerate(w["layers"]):
            qkv = mv(lw["qkv"], _rms(x, lw["ln1"], c.eps))
            q = qkv[: c.NQ * c.HD].view(c.NQ, c.HD)
            k = qkv[c.NQ * c.HD: (c.NQ + c.NKV) * c.HD].view(c.NKV, c.HD)
            v = qkv[(c.NQ + c.NKV) * c.HD:].view(c.NKV, c.HD)
            if c.qk_norm:
                q, k = _rms(q, lw["qn"], c.eps), _rms(k, lw["kn"], c.eps)
            q = _rope(q, self.cos[pos], self.sin[pos]) * c.attn_scale
            k = _rope(k, self.cos[pos], self.sin[pos])
            self.k[l, :, pos] = k.bfloat16()
            self.v[l, :, pos] = v.bfloat16()
            K = self.k[l, :, : pos + 1].float()  # [NKV, T, HD]
            Vv = self.v[l, :, : pos + 1].float()
            qg = q.view(c.NKV, G, c.HD)
            att = torch.softmax(qg @ K.transpose(1, 2), -1)  # [NKV, G, T]
            o = (att @ Vv).reshape(-1)
            x = x + c.resid_mult * mv(lw["o"], o)
            xn = _rms(x, lw["ln2"], c.eps)
            if c.moe:
                logits = mv(lw["router"], xn)
                vals, idx = logits.topk(c.TOPK + 1)
                margin = (vals[c.TOPK - 1] - vals[c.TOPK]).item()  # how close the last pick was to losing
                vals, idx = vals[: c.TOPK], idx[: c.TOPK]
                gates = torch.softmax(vals, -1)
                self.routes.append((idx.tolist(), gates, margin))
                out = torch.zeros_like(x)
                for e, gt in zip(idx.tolist(), gates):
                    gu = mv(lw["exp_gu"][e], xn).view(-1, 2)
                    hh = torch.nn.functional.silu(gu[:, 0]) * gu[:, 1]
                    out += gt * mv(lw["exp_down"][e], hh)
                x = x + c.resid_mult * out
            else:
                gu = mv(lw["gu"], xn).view(-1, 2)
                hh = torch.nn.functional.silu(gu[:, 0]) * gu[:, 1]
                x = x + c.resid_mult * mv(lw["down"], hh)
        return mv(w["lm_head"], _rms(x, w["final_norm"], c.eps)) / c.logit_scale

    def generate(self, ids: list[int], n_new: int) -> tuple[list[int], torch.Tensor]:
        out, logits = [], None
        tok = ids[0]
        for pos in range(len(ids) - 1 + n_new):
            logits = self.step(tok, pos)
            tok = ids[pos + 1] if pos + 1 < len(ids) else int(logits.argmax())
            if pos + 1 >= len(ids):
                out.append(tok)
        return out, logits
