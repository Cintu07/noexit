"""The megakernel must produce the reference's greedy tokens, in parallel and in serial mode."""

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


def test_matches_reference(setup):
    path, cfg, w, ids, ref, ref_tokens, ref_logits = setup
    eng = Engine(path, max_pos=256, weights=w)
    tokens = eng.generate(ids, N_NEW)
    assert tokens == ref_tokens
    err = (eng.logits - ref_logits).abs().max().item()
    assert err < 2e-2 * ref_logits.abs().max().item(), f"final logits differ by {err}"


def test_kv_cache_matches_reference(setup):
    path, cfg, w, ids, ref, ref_tokens, _ = setup
    eng = Engine(path, max_pos=256, weights=w)
    eng.generate(ids, N_NEW)
    n = len(ids) + N_NEW - 1
    a, b = eng.kcache[:, :, :n].float(), ref.k[:, :, :n].float()
    # fp32 sums in a different order may round to a neighbouring bf16 value; measure
    # errors against the largest element of each head vector so tiny entries do not dominate
    scale = torch.maximum(a.abs(), b.abs()).amax(-1, keepdim=True) + 1e-6
    worst = ((a - b).abs() / scale).max().item()
    # A dense model only differs by rounding. In an MoE, a router whose 8th and 9th
    # logits sit within ~3e-4 (seen on Granite at two positions of this prompt) can
    # pick a different last expert under a different summation order, and that
    # shifts the later layers by a few percent while the tokens still agree.
    tol = 2.0**-4 if cfg.moe else 2.0**-6
    assert worst <= tol, f"k cache differs by {worst:.2e} of the head's largest element"


def test_serial_mode_agrees(setup):
    """One block running the whole stream cannot race, so it must agree with the parallel run."""
    path, cfg, w, ids, _, ref_tokens, _ = setup
    eng = Engine(path, max_pos=256, weights=w, n_sms=1)
    assert eng.generate(ids, 16) == ref_tokens[:16]


def test_chunked_launches_resume(setup):
    """Splitting the steps over several launches must not change the result."""
    path, cfg, w, ids, _, ref_tokens, _ = setup
    eng = Engine(path, max_pos=256, weights=w)
    assert eng.generate(ids, N_NEW, chunk=7) == ref_tokens


def test_routing_matches_reference(setup):
    path, cfg, w, ids, ref, _, _ = setup
    if not cfg.moe:
        pytest.skip("dense model")
    eng = Engine(path, max_pos=256, weights=w)
    eng.generate(ids, N_NEW)
    got = eng.route_dbg.view(cfg.L, 2, cfg.TOPK)
    for l, (idx, gates, _) in enumerate(ref.routes):
        assert sorted(got[l, 0].long().tolist()) == sorted(idx), f"layer {l} picked different experts"
