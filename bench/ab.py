"""Compare build variants of the kernel in one process, interleaved.

    python bench/ab.py --model Qwen/Qwen3-0.6B base NOEXIT_NPAGES=3 NOEXIT_NPAGES=4

Laptop GPUs drift by several percent between runs, so variants measured in
separate processes cannot be compared. Here every variant shares the weights
and runs once per round, in rotation, and the median over rounds is reported.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noexit import Engine, load_config, load_weights, resolve, weight_bytes_per_token  # noqa: E402

PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("variants", nargs="+", help="KEY=VALUE[,KEY=VALUE]; 'base' for no defines")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    path = resolve(a.model)
    cfg = load_config(path)
    w = load_weights(path, cfg)
    ids = AutoTokenizer.from_pretrained(path)(PROMPT)["input_ids"]
    engines = {}
    for v in a.variants:
        d = {} if v == "base" else dict(kv.split("=") for kv in v.split(","))
        e = Engine(path, max_pos=len(ids) + a.new + 8, weights=w, defines=d)
        e.set_prompt(ids)
        e.launch(0, len(ids) - 1)
        engines[v] = e
    start = len(ids) - 1
    t_end = time.perf_counter() + 2.0
    while time.perf_counter() < t_end:  # warm the clocks
        for e in engines.values():
            e.launch(start, a.new)
        torch.cuda.synchronize()
    times = {v: [] for v in engines}
    for _ in range(a.rounds):
        for v, e in engines.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            e.launch(start, a.new)
            torch.cuda.synchronize()
            times[v].append((time.perf_counter() - t0) / a.new)
    gb = weight_bytes_per_token(cfg) / 1e9
    base = None
    for v, ts in times.items():
        med = statistics.median(ts)
        base = base or med
        print(f"{v:40s} {1e3 * med:7.3f} ms/token  {gb / med:6.1f} GB/s  {base / med:5.3f}x")


if __name__ == "__main__":
    main()
