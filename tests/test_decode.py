"""The megakernel against the PyTorch reference (noexit/reference.py).

The kernel stores k and v in bf16, as the reference does, but the fp32 values
it rounds come from a different summation order, so now and then one element
lands on the neighbouring bf16 value. That moves the next layers by about
2^-8 of one element. In a dense model this is harmless. In an MoE it can flip
an expert whose router logit is within ~1e-3 of the next one, and from there
two correct implementations drift apart. So the strict test replays: the
reference reads the kernel's k/v cache and uses its experts, and then every
number has to agree to fp32 rounding."""

import os

import pytest
import torch

from noexit import Engine, Reference, load_config, load_weights, resolve

MODELS = os.environ.get("NOEXIT_TEST_MODELS", "Qwen/Qwen3-0.6B,ibm-granite/granite-3.1-1b-a400m-instruct").split(",")
PROMPT_TEXT = "The three laws of thermodynamics are"
N_NEW = int(os.environ.get("NOEXIT_TEST_TOKENS", "48"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture(scope="module", params=MODELS)
def setup(request):
    from transformers import AutoTokenizer

    path = resolve(request.param)
    cfg = load_config(path)
    w = load_weights(path, cfg)
    ids = AutoTokenizer.from_pretrained(path)(PROMPT_TEXT)["input_ids"]
    ref = Reference(cfg, w, max_pos=256)
    ref_tokens, ref_logits = ref.generate(ids, N_NEW)
    yield path, cfg, w, ids, ref, ref_tokens, ref_logits
    del w
    torch.cuda.empty_cache()


def test_replay(setup):
    """Step the reference through the kernel's run and compare at every position."""
    path, cfg, w, ids, _, _, _ = setup
    eng = Engine(path, max_pos=256, weights=w)
    toks = ids + eng.generate(ids, N_NEW)
    n = len(toks) - 1
    ref = Reference(cfg, w, max_pos=256)
    ref.k.copy_(eng.kcache.view_as(ref.k))
    ref.v.copy_(eng.vcache.view_as(ref.v))
    if cfg.moe:
        sel, rlog = eng.routes(n)
    flips = 0
    for pos in range(n):
        logits = ref.step(toks[pos], pos, force_routes=sel[pos].tolist() if cfg.moe else None, frozen_kv=True)
        for l, (k, v) in enumerate(ref.new_kv):
            for name, mine, cached in (("k", k, ref.k[l, :, pos]), ("v", v, ref.v[l, :, pos])):
                # the cache holds the kernel's value rounded to bf16, at most 2^-9 away
                tol = 2.0**-8 * mine.abs() + 1e-4 * mine.abs().amax(-1, keepdim=True)
                assert ((cached.float() - mine).abs() <= tol).all(), f"{name} cache at pos {pos} layer {l}"
        if cfg.moe:
            for l, (own, _, margin, ref_logits) in enumerate(ref.routes):
                err = (rlog[pos, l] - ref_logits).abs().max().item()
                assert err <= 1e-4 * ref_logits.abs().max().item(), f"router logits at pos {pos} layer {l}"
                picked = rlog[pos, l].topk(cfg.TOPK).indices.sort().values
                assert torch.equal(picked.cpu(), sel[pos, l].sort().values.cpu()), f"top-k at pos {pos} layer {l}"
                flips += sorted(own) != sorted(sel[pos, l].tolist())
        if pos + 1 >= len(ids):
            assert int(logits.argmax()) == toks[pos + 1], f"token {pos + 1} is not the argmax"
    err = (eng.logits - logits).abs().max().item()
    assert err <= 1e-4 * logits.abs().max().item(), f"final logits differ by {err}"
    # flips only happen at near ties, which are rare
    assert flips <= 0.01 * n * cfg.L


def test_matches_reference(setup):
    """Run freely, the dense model gives the reference's exact tokens. An MoE need not; see above."""
    path, cfg, w, ids, ref, ref_tokens, ref_logits = setup
    if cfg.moe:
        pytest.skip("MoE runs can part at router near ties; test_replay covers them")
    eng = Engine(path, max_pos=256, weights=w)
    assert eng.generate(ids, N_NEW) == ref_tokens
    err = (eng.logits - ref_logits).abs().max().item()
    assert err < 2e-2 * ref_logits.abs().max().item(), f"final logits differ by {err}"


def test_serial_mode_agrees(setup):
    """One block running the whole stream cannot race. Every reduction sums in a
    fixed order, so it must give exactly the parallel run's tokens and logits."""
    path, cfg, w, ids, _, _, _ = setup
    par = Engine(path, max_pos=256, weights=w)
    a = par.generate(ids, 24)
    ser = Engine(path, max_pos=256, weights=w, n_sms=1)
    assert ser.generate(ids, 24) == a
    assert torch.equal(ser.logits, par.logits)


def test_chunked_launches_resume(setup):
    """Splitting the steps over several launches must not change the result."""
    path, cfg, w, ids, _, _, _ = setup
    one = Engine(path, max_pos=256, weights=w)
    a = one.generate(ids, N_NEW)
    many = Engine(path, max_pos=256, weights=w)
    assert many.generate(ids, N_NEW, chunk=7) == a
