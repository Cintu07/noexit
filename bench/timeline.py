"""Record one decode step inside the megakernel and draw what every SM did.

    python bench/timeline.py --model Qwen/Qwen3-0.6B --out docs/timeline-qwen3.png

Each row is one SM. Gray is time spent waiting on a dependency counter;
colors are instructions doing work. A trace from nsight would show one long
kernel; this shows the inside of it.

The step is recorded several times and the run with the median step time is
drawn. On a GPU that also drives a display, the OS now and then stalls every
SM at once for a few hundred microseconds, and one trace can catch that.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noexit import Engine  # noqa: E402
from noexit.schedule import ATTN, DOWN, EXPERT_DOWN, EXPERT_UP, GATEUP, LMHEAD, OPROJ, QKV  # noqa: E402

PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."
# categorical slots 1-6 of the reference palette, validated for adjacent pairs on white
GROUPS = [
    ("qkv", (QKV,), "#257de0"),
    ("attention", (ATTN,), "#f47230"),
    ("o proj", (OPROJ,), "#00b894"),
    ("mlp up / experts up", (GATEUP, EXPERT_UP), "#f2a600"),
    ("mlp down / experts down", (DOWN, EXPERT_DOWN), "#ee7fac"),
    ("lm head", (LMHEAD,), "#008a17"),
]
WAIT = "#d4d4d4"


def summarize(trace: torch.Tensor, instrs: torch.Tensor, offsets: torch.Tensor) -> dict:
    t = trace.double()
    t0 = t[t[:, 0] > 0, 0].min()
    span = (t[:, 2].max() - t0).item()
    wait = (t[:, 1] - t[:, 0]).clamp(min=0)
    work = (t[:, 2] - t[:, 1]).clamp(min=0)
    by_group = {}
    for name, ops, _ in GROUPS:
        m = torch.isin(instrs[:, 0], torch.tensor(ops))
        by_group[name] = work[m].sum().item()
    n_sms = len(offsets) - 1
    return {"step_us": span / 1e3, "wait_frac": wait.sum().item() / (span * n_sms),
            "work_us_by_group": {k: v / 1e3 / n_sms for k, v in by_group.items()}}


def draw(trace, instrs, offsets, out, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    t = trace.double()
    t0 = t[t[:, 0] > 0, 0].min()
    t = (t - t0) / 1e3  # microseconds
    color = {}
    for _, ops, c in GROUPS:
        for o in ops:
            color[o] = c
    n_sms = len(offsets) - 1
    fig, ax = plt.subplots(figsize=(14, 0.22 * n_sms + 1.6), dpi=160)
    for sm in range(n_sms):
        a, b = offsets[sm].item(), offsets[sm + 1].item()
        waits = [(t[i, 0].item(), (t[i, 1] - t[i, 0]).item()) for i in range(a, b)]
        works = [(t[i, 1].item(), (t[i, 2] - t[i, 1]).item()) for i in range(a, b)]
        ax.broken_barh(waits, (sm - 0.4, 0.8), facecolors=WAIT, linewidth=0)
        ax.broken_barh(works, (sm - 0.4, 0.8), facecolors=[color[instrs[i, 0].item()] for i in range(a, b)],
                       edgecolor="white", linewidth=0.3)
    ax.set_ylim(n_sms - 0.5, -0.5)
    ax.set_xlim(0, t[:, 2].max().item())
    ax.set_xlabel("microseconds into the decode step", color="#444444")
    ax.set_ylabel("SM", color="#444444")
    ax.set_yticks(range(0, n_sms, 5))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666", length=0)
    ax.set_title(title, loc="left", fontsize=11, color="#191919", pad=24)
    handles = [Patch(facecolor=c, label=n) for n, _, c in GROUPS] + [Patch(facecolor=WAIT, label="waiting on a counter")]
    ax.legend(handles=handles, ncol=7, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8,
              handlelength=1.2, borderaxespad=0.2, labelcolor="#444444")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--step", type=int, default=32, help="which decode step to record")
    ap.add_argument("--reps", type=int, default=7, help="record this many and draw the median")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    eng = Engine(a.model, max_pos=512)
    ids = AutoTokenizer.from_pretrained(eng.path)(PROMPT)["input_ids"]
    instrs, offsets = eng.schedule.instrs, eng.schedule.offsets
    runs = [eng.trace_step(ids, a.new, a.step) for _ in range(a.reps)]
    runs.sort(key=lambda tr: summarize(tr, instrs, offsets)["step_us"])
    tr = runs[len(runs) // 2]
    s = summarize(tr, instrs, offsets)
    print(f"step {s['step_us']:.1f} us, SMs waiting {100 * s['wait_frac']:.1f}% of the time")
    for k, v in s["work_us_by_group"].items():
        print(f"  {k:24s} {v:8.1f} us per SM")
    if a.out:
        name = os.path.basename(eng.path.rstrip("/").split("/snapshots/")[0]).replace("models--", "").replace("--", "/")
        draw(tr, instrs, offsets, a.out, f"{name}: one decode step inside the megakernel ({s['step_us']:.0f} us)")


if __name__ == "__main__":
    main()
