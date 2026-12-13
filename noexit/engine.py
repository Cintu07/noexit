"""Run batch-1 greedy decoding with the persistent megakernel."""

from __future__ import annotations

import os
import time

import torch

from . import schedule as sched
from .model import ModelConfig, load_config, load_weights, resolve, rope_tables

_EXTS: dict = {}
_CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")


def extension(debug: bool = False, defines: dict | None = None):
    """Compile the CUDA extension on first use (cached by torch under ~/.cache/torch_extensions).

    `defines` sets build-time macros such as NOEXIT_NPAGES; each distinct
    set builds its own module, so variants can be compared in one process.
    """
    defines = dict(defines or {})
    key = (debug, tuple(sorted(defines.items())))
    if key not in _EXTS:
        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        flags = ["-O3", "-std=c++20", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}", "-lineinfo"]
        name = "noexit_C"
        for k, v in sorted(defines.items()):
            flags.append(f"-D{k}={v}")
            name += f"_{k.lower().removeprefix('noexit_')}{v}"
        if debug:
            flags.append("-DNOEXIT_TIMEOUT_CYCLES=200000000ll")
            name += "_debug"
        _EXTS[key] = load(
            name=name,
            sources=[os.path.join(_CSRC, "noexit.cu")],
            extra_cuda_cflags=flags,
            extra_include_paths=[_CSRC],
            verbose=bool(os.environ.get("NOEXIT_VERBOSE_BUILD")),
        )
    return _EXTS[key]


def peak_bandwidth(gib: float = 1.0, reps: int = 20) -> float:
    """Measured DRAM read bandwidth in GB/s, after a warm-up long enough for clocks to settle."""
    ext = extension()
    buf = torch.ones(int(gib * 2**30) // 2, dtype=torch.bfloat16, device="cuda")
    sink = torch.zeros(4, dtype=torch.int32, device="cuda")
    t_end = time.perf_counter() + 1.0
    while time.perf_counter() < t_end:
        ext.stream_read(buf, sink)
        torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ms = []
    for _ in range(reps):
        a.record()
        ext.stream_read(buf, sink)
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b))
    del buf
    return buf_bytes(gib) / (sorted(ms)[len(ms) // 2] * 1e-3) / 1e9


def buf_bytes(gib: float) -> int:
    return int(gib * 2**30) // 2 * 2


def _layer_table(cfg: ModelConfig, w: dict, device) -> torch.Tensor:
    """Pack per-layer weight pointers in the field order of struct LayerW."""
    rows = []
    for lw in w["layers"]:
        ptr = lambda k: lw[k].data_ptr() if k in lw else 0  # noqa: E731
        rows.append([ptr(k) for k in ("qkv", "o", "gu", "down", "router", "exp_gu", "exp_down", "ln1", "ln2", "qn", "kn")])
    return torch.tensor(rows, dtype=torch.int64, device=device)


class Engine:
    """Owns the packed weights, the KV cache and every scratch buffer the kernel touches.

    `n_sms` defaults to every SM on the device. `n_sms=1` runs the same
    instruction stream serially on a single block, which is the debug mode: no
    cross-SM races are possible, so any difference from the parallel run is a
    synchronization bug.
    """

    def __init__(self, model: str, max_pos: int = 2048, nsplit: int = 3, n_sms: int | None = None,
                 device: str = "cuda", weights: dict | None = None, debug: bool = False,
                 defines: dict | None = None):
        self.path = resolve(model)
        self.cfg = cfg = load_config(self.path)
        self.device = torch.device(device)
        self.ext = extension(debug, defines)
        consts = self.ext.constants()
        sched.check(cfg, consts)
        props = torch.cuda.get_device_properties(self.device)
        self.n_sms = n_sms or props.multi_processor_count
        self.max_pos = max_pos
        self.w = weights if weights is not None else load_weights(self.path, cfg, device)
        self.schedule = sched.build(cfg, self.n_sms, nsplit, consts["page_elems"])

        dev = dict(device=self.device)
        f32 = dict(dtype=torch.float32, **dev)
        G = cfg.NQ // cfg.NKV
        self.layer_table = _layer_table(cfg, self.w, self.device)
        self.rope_cos, self.rope_sin = rope_tables(cfg, max_pos, self.device)
        kv_shape = (cfg.L, cfg.NKV, max_pos, cfg.HD)
        self.kcache = torch.zeros(kv_shape, dtype=torch.bfloat16, **dev)
        self.vcache = torch.zeros(kv_shape, dtype=torch.bfloat16, **dev)
        self.x = torch.zeros(cfg.H, **f32)
        self.qkv = torch.zeros(cfg.qkv_rows, **f32)
        self.attn_part = torch.zeros(cfg.NKV * nsplit * G * (cfg.HD + 2), **f32)
        self.attn_o = torch.zeros(cfg.NQ * cfg.HD, **f32)
        self.h = torch.zeros(2 * max(cfg.I, cfg.TOPK * cfg.IE), **f32)  # raw (gate, up) pairs
        self.y = torch.zeros(max(cfg.TOPK * cfg.H, 1), **f32)
        self.logits = torch.zeros(cfg.V, **f32)
        self.route_dbg = torch.zeros(max(max_pos * cfg.L * (2 * cfg.TOPK + cfg.E), 1), **f32)
        self.argmax = torch.zeros(max_pos, dtype=torch.int64, **dev)
        self.tokens = torch.zeros(max_pos + 1, dtype=torch.int32, **dev)
        self.prompt = torch.zeros(max_pos, dtype=torch.int32, **dev)
        self.ctr = torch.zeros(self.schedule.n_counters, dtype=torch.int32, **dev)
        self.instrs = self.schedule.instrs.to(self.device)
        self.instr_off = self.schedule.offsets.to(self.device)
        self.prompt_len = 0

        self._ci_static = [cfg.H, cfg.NQ, cfg.NKV, cfg.HD, cfg.I, cfg.V, cfg.L, cfg.E, cfg.TOPK, cfg.IE,
                           max_pos, nsplit, int(cfg.qk_norm), int(cfg.moe), self.schedule.head_ctr_base]
        self._cf = [cfg.eps, cfg.attn_scale, cfg.emb_mult, cfg.resid_mult, cfg.logit_scale]
        self._ptrs = [t.data_ptr() for t in (
            self.layer_table, self.w["embed"], self.w["lm_head"], self.w["final_norm"], self.rope_cos,
            self.rope_sin, self.kcache, self.vcache, self.x, self.qkv, self.attn_part, self.attn_o, self.h,
            self.y, self.logits, self.route_dbg, self.argmax, self.tokens, self.prompt, self.ctr, self.instrs,
            self.instr_off)] + [0]

    def routes(self, n_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """What the routers did on device in steps 0 .. n_steps - 1: the chosen experts
        as int64 [n_steps, L, TOPK] and the router logits as [n_steps, L, E]."""
        c = self.cfg
        d = self.route_dbg[: n_steps * c.L * (2 * c.TOPK + c.E)].view(n_steps, c.L, -1)
        return d[..., : c.TOPK].long(), d[..., 2 * c.TOPK :]

    def set_prompt(self, ids: list[int]) -> None:
        if not 1 <= len(ids) < self.max_pos:
            raise ValueError("prompt must be non-empty and shorter than max_pos")
        self.prompt_len = len(ids)
        self.prompt[: len(ids)] = torch.tensor(ids, dtype=torch.int32)
        self.tokens[0] = ids[0]

    def launch(self, start: int, n: int, trace: torch.Tensor | None = None, trace_step: int = 0) -> None:
        """Run steps [start, start + n): step s reads tokens[s] and writes tokens[s + 1].

        With `trace` (int64 [n_instrs, 3]) the kernel records, for relative step
        `trace_step`, when each instruction started waiting, when its inputs were
        ready and when it finished, in globaltimer nanoseconds.
        """
        self.ctr.zero_()
        self.argmax[:n].zero_()
        ptrs = self._ptrs[:-1] + [trace.data_ptr() if trace is not None else 0]
        self.ext.launch(self._ci_static + [self.prompt_len, self.max_pos, trace_step], self._cf, ptrs,
                        start, n, self.n_sms)

    def trace_step(self, ids: list[int], n_new: int, step: int) -> torch.Tensor:
        """Decode like time_decode and return the timeline of one decode step."""
        self.set_prompt(ids)
        if len(ids) > 1:
            self.launch(0, len(ids) - 1)
        tr = torch.zeros(self.instrs.shape[0], 3, dtype=torch.int64, device=self.device)
        self.launch(len(ids) - 1, n_new, trace=tr, trace_step=step)
        torch.cuda.synchronize()
        return tr.cpu()

    def generate(self, ids: list[int], n_new: int, chunk: int = 256, stop_at_eos: bool = False) -> list[int]:
        """Greedy decode. The prompt is fed one token per step inside the same kernel.

        Steps are launched in chunks so no single launch runs long enough to
        hit the Windows display driver's 2 s watchdog.
        """
        self.set_prompt(ids)
        total = len(ids) - 1 + n_new
        if total + 1 >= self.max_pos:
            raise ValueError("prompt plus new tokens exceed max_pos")
        s = 0
        while s < total:
            n = min(chunk, total - s)
            self.launch(s, n)
            s += n
            if stop_at_eos and s >= len(ids):
                new = self.tokens[len(ids): s + 1].tolist()
                if any(t in self.cfg.eos for t in new):
                    out = []
                    for t in new:
                        out.append(t)
                        if t in self.cfg.eos:
                            break
                    return out
        return self.tokens[len(ids): total + 1].tolist()

    def time_decode(self, ids: list[int], n_new: int, reps: int = 5) -> dict:
        """Median wall time of decoding n_new tokens in a single launch, prompt excluded."""
        self.set_prompt(ids)
        if len(ids) > 1:
            self.launch(0, len(ids) - 1)
        start = len(ids) - 1
        t_end = time.perf_counter() + 1.0  # let clocks settle
        while time.perf_counter() < t_end:
            self.launch(start, n_new)
            torch.cuda.synchronize()
        times = []
        for _ in range(reps + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.launch(start, n_new)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times = sorted(times[1:])
        med = times[len(times) // 2]
        return {"tokens": n_new, "seconds": med, "ms_per_token": 1e3 * med / n_new, "tok_per_s": n_new / med}
