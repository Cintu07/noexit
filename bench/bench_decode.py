"""Batch-1 greedy decode speed: noexit against Hugging Face eager and compiled.

    python bench/bench_decode.py --model Qwen/Qwen3-0.6B --new 256
    python bench/bench_decode.py --model ibm-granite/granite-3.1-1b-a400m-instruct --only noexit

Every engine decodes the same prompt; times exclude the prompt. Bandwidth is
weight bytes read per token over time per token, against the peak measured
by a streaming-read kernel in the same process, right before the runs
(laptop GPUs move between power states, so a number from another run is
not comparable).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noexit import Engine, load_config, resolve, weight_bytes_per_token  # noqa: E402
from noexit.engine import peak_bandwidth  # noqa: E402

PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."


def bench_noexit(path, ids, n_new, reps):
    eng = Engine(path, max_pos=len(ids) + n_new + 8)
    r = eng.time_decode(ids, n_new, reps=reps)
    r["text_tokens"] = eng.tokens[len(ids): len(ids) + n_new].tolist()
    return r


def _hf_timed(model, ids, n_new, reps, **gen):
    inp = torch.tensor([ids], device="cuda")
    kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=0, **gen)

    def run(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(inp, max_new_tokens=n, min_new_tokens=n, **kw)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, out

    for _ in range(2):  # warm up, and let torch.compile capture its graphs
        run(n_new)
    one = sorted(run(1)[0] for _ in range(reps))[reps // 2]
    full = []
    for _ in range(reps):
        t, out = run(n_new)
        full.append(t)
    full = sorted(full)[reps // 2]
    dt = full - one  # drop the prefill and the first token
    return {"tokens": n_new - 1, "seconds": dt, "ms_per_token": 1e3 * dt / (n_new - 1),
            "tok_per_s": (n_new - 1) / dt, "text_tokens": out[0, len(ids):].tolist()}


def bench_hf(path, ids, n_new, reps, compiled):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    try:
        if compiled:
            # with a static cache, generate() wraps the forward in torch.compile
            # (mode "reduce-overhead", so CUDA graphs) on its own
            return _hf_timed(model, ids, n_new, reps, cache_implementation="static")
        return _hf_timed(model, ids, n_new, reps)
    finally:
        del model
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--peak-gbs", type=float, default=None, help="skip measuring and use this roof")
    ap.add_argument("--only", default="noexit,hf-eager,hf-compile")
    ap.add_argument("--out", default=None, help="write results as JSON here")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    path = resolve(a.model)
    cfg = load_config(path)
    ids = AutoTokenizer.from_pretrained(path)(PROMPT)["input_ids"]
    gb = weight_bytes_per_token(cfg) / 1e9
    if a.peak_gbs is None:
        a.peak_gbs = peak_bandwidth()
    print(f"{a.model}: {gb:.3f} GB of weights per token, roof {a.peak_gbs / gb:.0f} tok/s at {a.peak_gbs:.0f} GB/s")

    runners = {
        "noexit": lambda: bench_noexit(path, ids, a.new, a.reps),
        "hf-eager": lambda: bench_hf(path, ids, a.new, a.reps, compiled=False),
        "hf-compile": lambda: bench_hf(path, ids, a.new, a.reps, compiled=True),
    }
    results = {}
    for name in a.only.split(","):
        r = runners[name]()
        r["bandwidth_frac"] = gb / (r["ms_per_token"] * 1e-3) / a.peak_gbs
        results[name] = r
        print(f"  {name:11s} {r['ms_per_token']:7.3f} ms/token  {r['tok_per_s']:7.1f} tok/s  "
              f"{100 * r['bandwidth_frac']:5.1f}% of peak bandwidth")
    if "noexit" in results:
        base = results["noexit"]["text_tokens"]
        for name, r in results.items():
            if name != "noexit":
                n = min(len(base), len(r["text_tokens"]))
                same = next((i for i in range(n) if base[i] != r["text_tokens"][i]), n)
                print(f"  {name} agrees with noexit on the first {same} tokens; "
                      f"noexit is {r['ms_per_token'] / results['noexit']['ms_per_token']:.2f}x faster")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"model": a.model, "gpu": torch.cuda.get_device_name(), "new_tokens": a.new,
                       "gb_per_token": gb, "peak_gbs": a.peak_gbs,
                       "results": {k: {kk: vv for kk, vv in v.items() if kk != "text_tokens"}
                                   for k, v in results.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
