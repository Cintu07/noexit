"""Turn a model config into per-SM instruction lists for the megakernel.

Every op of one decode step becomes instructions. Matrix ops are cut into
pages of whole rows (one page fills one shared-memory slot) and each SM gets an
even, contiguous run of pages, so every SM streams about the same number of
bytes per op. Attention is cut into (kv head, sequence split) units.

Each SM's list is in dataflow order, and every instruction only waits on ops
earlier in that order, so the minimum unfinished instruction can always run:
the schedule cannot deadlock no matter how many SMs it is spread over.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import ModelConfig

QKV, ATTN, OPROJ, GATEUP, DOWN, EXPERT_UP, EXPERT_DOWN, LMHEAD = range(8)
OP_NAMES = ["qkv", "attn", "oproj", "gateup", "down", "expert_up", "expert_down", "lmhead"]
OPS_PER_LAYER = 5
CTR_TOKEN = 0


@dataclass
class Schedule:
    instrs: torch.Tensor  # int32 [N, 8]
    offsets: torch.Tensor  # int32 [n_sms + 1]
    n_counters: int
    head_ctr_base: int
    n_sms: int
    nsplit: int

    def describe(self) -> str:
        per_sm = (self.offsets[1:] - self.offsets[:-1]).tolist()
        return f"{self.instrs.shape[0]} instructions over {self.n_sms} SMs ({min(per_sm)}-{max(per_sm)} each)"


def matrix_shape(cfg: ModelConfig, op: int) -> tuple[int, int]:
    """(rows, K) of the matrix an op streams. Expert ops are virtual matrices."""
    return {
        QKV: (cfg.qkv_rows, cfg.H),
        OPROJ: (cfg.H, cfg.NQ * cfg.HD),
        GATEUP: (2 * cfg.I, cfg.H),
        DOWN: (cfg.H, cfg.I),
        EXPERT_UP: (cfg.TOPK * 2 * cfg.IE, cfg.H),
        EXPERT_DOWN: (cfg.H, cfg.TOPK * cfg.IE),
        LMHEAD: (cfg.V, cfg.H),
    }[op]


def pages_of(cfg: ModelConfig, op: int, page_elems: int) -> int:
    rows, K = matrix_shape(cfg, op)
    rpp = min(page_elems // K, rows)
    return (rows + rpp - 1) // rpp


def check(cfg: ModelConfig, consts: dict) -> None:
    """Refuse shapes the kernel was not built for, before launching anything."""
    pe = consts["page_elems"]
    G = cfg.NQ // cfg.NKV
    ops = [QKV, OPROJ, LMHEAD] + ([EXPERT_UP, EXPERT_DOWN] if cfg.moe else [GATEUP, DOWN])
    for op in ops:
        rows, K = matrix_shape(cfg, op)
        name = OP_NAMES[op]
        if K % 256 or K > pe:
            raise ValueError(f"{name}: K={K} must be a multiple of 256 and at most {pe}")
        if K > consts["xs_floats"]:
            raise ValueError(f"{name}: input of {K} floats does not fit in shared memory")
        rpp = min(pe // K, rows)
        if rpp * K // min(K, 1024) > consts["max_pieces"]:
            raise ValueError(f"{name}: too many pieces per page")
        if op in (GATEUP, EXPERT_UP) and rpp % 2:
            raise ValueError(f"{name}: pages must hold whole gate/up pairs")
    if cfg.moe:
        rpp = pe // cfg.H
        if (2 * cfg.IE) % rpp:
            raise ValueError("expert gate/up pages would straddle two experts")
        if cfg.E > consts["max_e"] or cfg.TOPK > consts["max_topk"]:
            raise ValueError("too many experts for the kernel's router buffers")
        if (cfg.IE * 2) % 16:
            raise ValueError("expert rows must be 16-byte multiples for TMA")
    if cfg.NQ % cfg.NKV or G > consts["max_g"]:
        raise ValueError(f"GQA group {G} not supported")
    if cfg.HD % 32 or cfg.HD // 32 > 4 or cfg.HD // 32 == 3:
        raise ValueError(f"head_dim {cfg.HD} not supported (need 32, 64 or 128)")
    if G + 2 > consts["ncons"]:
        raise ValueError("not enough consumer warps for q, k and v prep")
    if G * cfg.HD + 2 * cfg.HD + consts["ncons"] * G * (cfg.HD + 2) > consts["xs_floats"]:
        raise ValueError("attention scratch does not fit in shared memory")


def build(cfg: ModelConfig, n_sms: int, nsplit: int, page_elems: int) -> Schedule:
    lists: list[list[list[int]]] = [[] for _ in range(n_sms)]

    def ctr(layer: int, k: int) -> int:
        return 1 + layer * OPS_PER_LAYER + k

    lm_ctr = 1 + cfg.L * OPS_PER_LAYER
    head_base = lm_ctr + 1
    n_counters = head_base + cfg.L * cfg.NKV

    def matrix_op(op, layer, wait, wait_n, sig, aux=0):
        n = pages_of(cfg, op, page_elems)
        for sm in range(n_sms):
            a, b = sm * n // n_sms, (sm + 1) * n // n_sms
            lists[sm].append([op, layer, a, b, wait, wait_n, sig, aux])

    prev, prev_n = CTR_TOKEN, 1
    mlp = (EXPERT_UP, EXPERT_DOWN) if cfg.moe else (GATEUP, DOWN)
    for l in range(cfg.L):
        matrix_op(QKV, l, prev, prev_n, ctr(l, 0))
        for g in range(cfg.NKV):
            for s in range(nsplit):
                u = g * nsplit + s
                lists[u % n_sms].append([ATTN, l, g, s, ctr(l, 0), n_sms, ctr(l, 1), head_base + l * cfg.NKV + g])
        # only the last split of each head signals the attention counter
        matrix_op(OPROJ, l, ctr(l, 1), cfg.NKV, ctr(l, 2))
        matrix_op(mlp[0], l, ctr(l, 2), n_sms, ctr(l, 3))
        matrix_op(mlp[1], l, ctr(l, 3), n_sms, ctr(l, 4))
        prev, prev_n = ctr(l, 4), n_sms
    matrix_op(LMHEAD, -1, prev, prev_n, lm_ctr, aux=n_sms)

    flat = [ins for sm in lists for ins in sm]
    offsets = [0]
    for sm in lists:
        offsets.append(offsets[-1] + len(sm))
    return Schedule(
        instrs=torch.tensor(flat, dtype=torch.int32),
        offsets=torch.tensor(offsets, dtype=torch.int32),
        n_counters=n_counters,
        head_ctr_base=head_base,
        n_sms=n_sms,
        nsplit=nsplit,
    )
