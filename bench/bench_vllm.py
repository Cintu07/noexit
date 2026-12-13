"""Batch-1 greedy decode speed of vLLM, timed the same way as bench_decode.py.

    python bench/bench_vllm.py --model Qwen/Qwen3-0.6B --new 256

vLLM pins its own torch, so run this from an environment with vLLM installed
rather than the one noexit builds in. CUDA graphs are on (vLLM's default). The
time per token is the time for `--new` tokens minus the time for one token,
over `--new` - 1, so the prompt and the first token are left out.
"""

from __future__ import annotations

import argparse
import json
import time

PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--moe-backend", default=None,
                    help="vLLM's MoE kernel, e.g. triton; its sm_120 default (FlashInfer CUTLASS) compiles on "
                         "first use and needs more than the 7 GB a WSL install on a laptop gets")
    ap.add_argument("--out", default=None, help="write results as JSON here")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams, TokensPrompt
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(a.model)(PROMPT)["input_ids"]
    extra = {"moe_backend": a.moe_backend} if a.moe_backend else {}
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.6,
              enable_prefix_caching=False, max_num_seqs=1, **extra)
    prompt = TokensPrompt(prompt_token_ids=ids)

    def run(n):
        sp = SamplingParams(temperature=0.0, max_tokens=n, min_tokens=n, ignore_eos=True)
        t0 = time.perf_counter()
        out = llm.generate([prompt], sp, use_tqdm=False)
        return time.perf_counter() - t0, out[0].outputs[0].token_ids

    for _ in range(3):
        run(a.new)
    one = sorted(run(1)[0] for _ in range(a.reps))[a.reps // 2]
    full = sorted(run(a.new)[0] for _ in range(a.reps))[a.reps // 2]
    dt = full - one
    ms = 1e3 * dt / (a.new - 1)
    tokens = list(run(a.new)[1])
    print(f"{a.model}: vllm {ms:.3f} ms/token  {1e3 / ms:.1f} tok/s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"model": a.model, "engine": "vllm", "moe_backend": a.moe_backend, "new_tokens": a.new,
                       "ms_per_token": ms,
                       "tokens": tokens}, f, indent=2)


if __name__ == "__main__":
    main()
