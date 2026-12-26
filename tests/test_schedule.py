"""CPU-only checks on the instruction schedule: coverage, ordering and deadlock freedom."""

import dataclasses

import pytest

from noexit.model import ModelConfig
from noexit.schedule import ATTN, LMHEAD, OPS_PER_LAYER, build, check, pages_of

CONSTS = {"page_elems": 8192, "npages": 5, "xs_floats": 4096, "max_e": 64, "max_topk": 8,
          "max_g": 4, "ncons": 8}

QWEN3_06B = ModelConfig(arch="qwen3", H=1024, NQ=16, NKV=8, HD=128, I=3072, V=151936, L=28, E=0, TOPK=0, IE=0,
                        eps=1e-6, rope_theta=1e6, attn_scale=128 ** -0.5, emb_mult=1.0, resid_mult=1.0,
                        logit_scale=1.0, qk_norm=True, eos=[151645])
GRANITE_1B = ModelConfig(arch="granitemoe", H=1024, NQ=16, NKV=8, HD=64, I=0, V=49155, L=24, E=32, TOPK=8, IE=512,
                         eps=1e-6, rope_theta=1.5e6, attn_scale=0.015625, emb_mult=12.0, resid_mult=0.22,
                         logit_scale=6.0, qk_norm=False, eos=[0])


def simulate(s, steps=2):
    """Run every SM's list in order against shared counters; fail if no SM can make progress."""
    ins = s.instrs.tolist()
    off = s.offsets.tolist()
    ctr = [0] * s.n_counters
    pc = [off[i] for i in range(s.n_sms)]
    step = [0] * s.n_sms
    head_done = {}
    ctr[0] = 1
    remaining = s.n_sms
    while remaining:
        progressed = False
        for sm in range(s.n_sms):
            if step[sm] == steps:
                continue
            op, layer, a, b, wait, wait_n, sig, aux = ins[pc[sm]]
            if ctr[wait] < (step[sm] + 1) * wait_n:
                continue
            progressed = True
            if op == ATTN:
                ctr[aux] += 1
                if ctr[aux] == (step[sm] + 1) * s.nsplit:
                    ctr[sig] += 1
                    head_done[(step[sm], layer, a)] = True
            elif op == LMHEAD:
                ctr[sig] += 1
                if ctr[sig] == (step[sm] + 1) * aux:
                    ctr[0] += 1
            else:
                ctr[sig] += 1
            pc[sm] += 1
            if pc[sm] == off[sm + 1]:
                pc[sm] = off[sm]
                step[sm] += 1
                remaining -= step[sm] == steps
        assert progressed, f"deadlock: pcs {pc}, steps {step}"
    return ctr


@pytest.mark.parametrize("cfg", [QWEN3_06B, GRANITE_1B], ids=["qwen3-0.6b", "granite-1b-a400m"])
def test_shapes_accepted(cfg):
    check(cfg, CONSTS)


def test_unsupported_gqa_group_rejected():
    # the kernel only has attention for 1, 2 or 4 query heads per kv head; a
    # group of 3 used to pass the check and then hang on device
    with pytest.raises(ValueError, match="GQA group 3"):
        check(dataclasses.replace(QWEN3_06B, NQ=24, NKV=8), CONSTS)


@pytest.mark.parametrize("cfg", [QWEN3_06B, GRANITE_1B], ids=["qwen3-0.6b", "granite-1b-a400m"])
@pytest.mark.parametrize("n_sms", [1, 7, 26, 40])
def test_pages_covered_once(cfg, n_sms):
    s = build(cfg, n_sms, nsplit=3, page_elems=8192)
    seen = {}
    for op, layer, a, b, *_ in s.instrs.tolist():
        if op == ATTN:
            key = (op, layer, a, b)
            assert key not in seen
            seen[key] = 1
            continue
        for pg in range(a, b):
            key = (op, layer, pg)
            assert key not in seen, f"page {key} scheduled twice"
            seen[key] = 1
    for op, layer, *_ in s.instrs.tolist():
        if op != ATTN:
            n = pages_of(cfg, op, 8192)
            assert all((op, layer, pg) in seen for pg in range(n))


@pytest.mark.parametrize("cfg", [QWEN3_06B, GRANITE_1B], ids=["qwen3-0.6b", "granite-1b-a400m"])
@pytest.mark.parametrize("n_sms", [1, 2, 5, 26, 40])
def test_no_deadlock(cfg, n_sms):
    s = build(cfg, n_sms, nsplit=3, page_elems=8192)
    ctr = simulate(s, steps=3)
    assert ctr[0] == 4  # the initial token plus one per step
    assert ctr[1 + cfg.L * OPS_PER_LAYER] == 3 * n_sms


def test_pages_balanced():
    s = build(QWEN3_06B, 26, nsplit=3, page_elems=8192)
    per_sm = {}
    for op, layer, a, b, *_ in s.instrs.tolist():
        if op != ATTN:
            per_sm.setdefault((op, layer), []).append(b - a)
    for counts in per_sm.values():
        assert max(counts) - min(counts) <= 1
