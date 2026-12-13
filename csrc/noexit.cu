// noexit: a whole decode loop as one persistent kernel.
//
// One block per SM. Warp NCONS is the producer: its lane 0 walks the block's
// instruction list and streams every weight page the list will need into a
// ring of shared-memory pages with TMA bulk copies. Weight addresses never
// depend on activations, so the producer runs ahead across op boundaries and
// fills the ring while the consumers are still waiting for the previous op to
// finish on other SMs. The one exception is MoE: which expert pages to load is
// only known once the router has run, so the producer waits for the consumers
// to publish the routing decision.
//
// Warps 0..NCONS-1 are consumers. For every instruction they wait on a
// counter in global memory, build the input vector in shared memory, then
// reduce pages against it. Ops signal completion by bumping their counter.
// The LM head's last unit picks the next token on device and writes its
// embedding, so the kernel runs any number of decode steps without returning
// to the host.

#include <cuda_runtime.h>
#ifndef NOEXIT_NO_TORCH
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#include <cstdio>

#include "noexit.cuh"
#include "ptx.cuh"

namespace noexit {

constexpr int NCONS = 8;
constexpr int CONS_THREADS = 32 * NCONS;
constexpr int NTHREADS = CONS_THREADS + 32;
constexpr int PAGE_ELEMS = 8192;  // bf16 elements per page
constexpr int PAGE_BYTES = PAGE_ELEMS * 2;
constexpr int NPAGES = 5;
constexpr int XS_FLOATS = 4096;
constexpr int MAX_PIECES = 32;
constexpr int MAX_E = 64;
constexpr int MAX_TOPK = 8;
constexpr int MAX_EPL = 4;  // head_dim / 32
constexpr int MAX_G = 4;    // query heads per kv head

#ifndef NOEXIT_TIMEOUT_CYCLES
#define NOEXIT_TIMEOUT_CYCLES 3000000000ll
#endif

struct __align__(128) Smem {
    uint8_t pages[NPAGES][PAGE_BYTES];
    float xs[XS_FLOATS];
    float part[2][MAX_PIECES];
    float rlogit[MAX_E];
    int sel[2][MAX_TOPK];
    float gate[2][MAX_TOPK];
    uint64_t full[NPAGES];
    uint64_t empty[NPAGES];
    float red[NCONS];
    int bcast;
    volatile int route_seq;
};

struct MV {
    const bf16 *W;
    int K, rows, rpp, kind;
};
enum { MV_PLAIN = 0, MV_EXP_UP = 1, MV_EXP_DOWN = 2 };

__device__ __forceinline__ MV mv_for(const Params &p, int op, int layer) {
    const Cfg &c = p.c;
    MV m{nullptr, 0, 0, 0, MV_PLAIN};
    if (op == OP_LMHEAD) {
        m = {p.lm_head, c.H, c.V, 0, MV_PLAIN};
    } else {
        const LayerW &L = p.layers[layer];
        switch (op) {
        case OP_QKV: m = {L.qkv, c.H, (c.NQ + 2 * c.NKV) * c.HD, 0, MV_PLAIN}; break;
        case OP_OPROJ: m = {L.o, c.NQ * c.HD, c.H, 0, MV_PLAIN}; break;
        case OP_GATEUP: m = {L.gu, c.H, 2 * c.I, 0, MV_PLAIN}; break;
        case OP_DOWN: m = {L.down, c.I, c.H, 0, MV_PLAIN}; break;
        case OP_ROUTER: m = {L.router, c.H, c.E, 0, MV_PLAIN}; break;
        case OP_EXPERT_UP: m = {L.exp_gu, c.H, c.TOPK * 2 * c.IE, 0, MV_EXP_UP}; break;
        case OP_EXPERT_DOWN: m = {L.exp_down, c.TOPK * c.IE, c.H, 0, MV_EXP_DOWN}; break;
        }
    }
    m.rpp = min(PAGE_ELEMS / m.K, m.rows);
    return m;
}

__device__ __noinline__ void hang(const Params &p, const char *who, int ctr, unsigned target) {
    printf("noexit: block %d %s stuck on counter %d (have %u, want %u)\n", blockIdx.x, who, ctr,
           ctr >= 0 ? p.ctr[ctr] : 0u, target);
    __trap();
}

__device__ __forceinline__ void wait_counter(const Params &p, int ctr, unsigned target) {
    const unsigned *c = p.ctr + ctr;
    if (ld_acquire(c) >= target) return;
    long long t0 = clock64();
    while (ld_acquire(c) < target) {
        if (clock64() - t0 > NOEXIT_TIMEOUT_CYCLES) hang(p, "consumer", ctr, target);
    }
}

__device__ __forceinline__ void mbar_wait(const Params &p, uint64_t *b, uint32_t parity) {
    if (mbar_try(b, parity)) return;
    long long t0 = clock64();
    while (!mbar_try(b, parity)) {
        if (clock64() - t0 > NOEXIT_TIMEOUT_CYCLES) hang(p, "page", -1, parity);
    }
}

// --------------------------------------------------------------------------
// producer

__device__ void produce_page(const Params &p, Smem &s, const MV &m, int pg, const volatile int *sel,
                             uint32_t seq, uint64_t pol) {
    int slot = seq % NPAGES;
    if (seq >= NPAGES) mbar_wait(p, &s.empty[slot], ((seq / NPAGES) - 1) & 1);
    uint8_t *dst = s.pages[slot];
    int r0 = pg * m.rpp, nr = min(m.rpp, m.rows - r0);
    if (m.kind == MV_PLAIN) {
        uint32_t bytes = nr * m.K * 2;
        mbar_expect(&s.full[slot], bytes);
        tma_load(dst, m.W + (size_t)r0 * m.K, bytes, &s.full[slot], pol);
    } else if (m.kind == MV_EXP_UP) {
        // all rows of a page sit inside one expert (host checks 2 IE % rpp == 0)
        int per = 2 * p.c.IE, e = r0 / per, lr = r0 % per;
        uint32_t bytes = nr * m.K * 2;
        mbar_expect(&s.full[slot], bytes);
        tma_load(dst, m.W + ((size_t)sel[e] * per + lr) * m.K, bytes, &s.full[slot], pol);
    } else {
        // a down page holds nr output rows, each the concatenation of that row
        // from every chosen expert, so the consumer sees one plain row of TOPK IE
        int IE = p.c.IE, T = p.c.TOPK;
        uint32_t seg = IE * 2;
        mbar_expect(&s.full[slot], nr * T * seg);
        for (int r = 0; r < nr; r++)
            for (int e = 0; e < T; e++)
                tma_load(dst + (r * T + e) * seg, m.W + ((size_t)sel[e] * p.c.H + r0 + r) * IE, seg,
                         &s.full[slot], pol);
    }
}

__device__ void producer(const Params &p, Smem &s, int ib, int ie) {
    uint64_t pol = evict_first_policy();
    uint32_t seq = 0;
    int routes = 0;
    for (int step = 0; step < p.n_steps; step++) {
        for (int i = ib; i < ie; i++) {
            Instr in = p.instrs[i];
            if (in.op == OP_ATTN) continue;
            if (in.op == OP_EXPERT_UP) {
                MV r = mv_for(p, OP_ROUTER, in.layer);
                int np = (r.rows + r.rpp - 1) / r.rpp;
                for (int pg = 0; pg < np; pg++) produce_page(p, s, r, pg, nullptr, seq++, pol);
                long long t0 = clock64();
                while (s.route_seq <= routes) {
                    __nanosleep(32);
                    if (clock64() - t0 > NOEXIT_TIMEOUT_CYCLES) hang(p, "producer route", -1, routes);
                }
                routes++;
            }
            MV m = mv_for(p, in.op, in.layer);
            const volatile int *sel = s.sel[(routes - 1) & 1];
            for (int pg = in.a; pg < in.b; pg++) produce_page(p, s, m, pg, sel, seq++, pol);
        }
    }
}

// --------------------------------------------------------------------------
// consumers

__device__ __forceinline__ float block_sum(Smem &s, float v, int warp, int lane) {
    v = warp_sum(v);
    if (lane == 0) s.red[warp] = v;
    consumer_sync<CONS_THREADS>();
    float t = 0;
#pragma unroll
    for (int w = 0; w < NCONS; w++) t += s.red[w];
    return t;
}

// xs = rmsnorm(x) * gamma
__device__ void load_normed(const Params &p, Smem &s, const float *gamma, int tid, int warp, int lane) {
    int H = p.c.H;
    float ss = 0;
    for (int i = tid; i < H; i += CONS_THREADS) {
        float v = __ldcg(p.x + i);
        s.xs[i] = v;
        ss += v * v;
    }
    float r = rsqrtf(block_sum(s, ss, warp, lane) / H + p.c.eps);
    for (int i = tid; i < H; i += CONS_THREADS) s.xs[i] = s.xs[i] * r * gamma[i];
    consumer_sync<CONS_THREADS>();
}

__device__ void load_vec(Smem &s, const float *src, int n, int tid) {
    for (int i = tid; i < n; i += CONS_THREADS) s.xs[i] = __ldcg(src + i);
    consumer_sync<CONS_THREADS>();
}

template <int G8>
__device__ __forceinline__ float piece_dot(const uint4 *w, const float *xv, int lane) {
    float acc = 0;
#pragma unroll
    for (int j = 0; j < G8; j++) acc += dot8(w[lane + 32 * j], xv + (lane + 32 * j) * 8);
    return acc;
}

struct LmBest {
    unsigned long long key = 0;
};

// Reduce pages [a, b) of matrix op `op` against s.xs and run its epilogue.
__device__ void consume_pages(const Params &p, Smem &s, int op, int layer, int a, int b, uint32_t &seq,
                              int tid, int warp, int lane, LmBest &best) {
    const Cfg &c = p.c;
    MV m = mv_for(p, op, layer);
    const int P = min(m.K, 1024), ppr = m.K / P, G8 = P / 256;
    for (int pg = a; pg < b; pg++, seq++) {
        int slot = seq % NPAGES, buf = seq & 1;
        mbar_wait(p, &s.full[slot], (seq / NPAGES) & 1);
        int r0 = pg * m.rpp, nr = min(m.rpp, m.rows - r0), npieces = nr * ppr;
        const uint8_t *page = s.pages[slot];
        for (int pc = warp; pc < npieces; pc += NCONS) {
            const uint4 *w = (const uint4 *)(page + (size_t)pc * P * 2);
            const float *xv = s.xs + (pc % ppr) * P;
            float acc = G8 == 4 ? piece_dot<4>(w, xv, lane) : G8 == 2 ? piece_dot<2>(w, xv, lane)
                                                                     : piece_dot<1>(w, xv, lane);
            acc = warp_sum(acc);
            if (lane == 0) s.part[buf][pc] = acc;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&s.empty[slot]);
        consumer_sync<CONS_THREADS>();

        const float *pt = s.part[buf];
        if (op == OP_GATEUP || op == OP_EXPERT_UP) {
            if (tid < nr / 2) {
                float g = 0, u = 0;
                for (int j = 0; j < ppr; j++) g += pt[(2 * tid) * ppr + j], u += pt[(2 * tid + 1) * ppr + j];
                p.h[(r0 >> 1) + tid] = g / (1.f + expf(-g)) * u;
            }
        } else if (tid < nr) {
            float v = 0;
            for (int j = 0; j < ppr; j++) v += pt[tid * ppr + j];
            int row = r0 + tid;
            switch (op) {
            case OP_QKV: p.qkv[row] = v; break;
            case OP_OPROJ:
            case OP_DOWN:
            case OP_EXPERT_DOWN: p.x[row] = __ldcg(p.x + row) + c.resid_mult * v; break;
            case OP_ROUTER: s.rlogit[row] = v; break;
            case OP_LMHEAD: {
                v *= 1.f / c.logit_scale;
                p.logits[row] = v;
                unsigned long long k = ((unsigned long long)float_key(v) << 32) | (0xffffffffu - (unsigned)row);
                if (k > best.key) best.key = k;
                break;
            }
            }
        }
    }
}

// Pick the top-k experts from s.rlogit and softmax their logits (Granite/Mixtral style).
__device__ void route(const Params &p, Smem &s, int layer, int step, int rb) {
    const Cfg &c = p.c;
    // block 0 keeps every step's logits, choices and gates so tests can replay them
    float *dbg = p.route_dbg + ((size_t)(p.start_step + step) * c.L + layer) * (2 * c.TOPK + c.E);
    if (blockIdx.x == 0)
        for (int e = 0; e < c.E; e++) dbg[2 * c.TOPK + e] = s.rlogit[e];
    float vals[MAX_TOPK];
    unsigned long long used = 0;
    for (int k = 0; k < c.TOPK; k++) {
        int bi = -1;
        float bv = 0;
        for (int e = 0; e < c.E; e++)
            if (!((used >> e) & 1) && (bi < 0 || s.rlogit[e] > bv)) bi = e, bv = s.rlogit[e];
        used |= 1ull << bi;
        s.sel[rb][k] = bi;
        vals[k] = bv;
    }
    float mx = vals[0], den = 0;
    for (int k = 0; k < c.TOPK; k++) den += expf(vals[k] - mx);
    for (int k = 0; k < c.TOPK; k++) s.gate[rb][k] = expf(vals[k] - mx) / den;
    if (blockIdx.x == 0)
        for (int k = 0; k < c.TOPK; k++) dbg[k] = (float)s.sel[rb][k], dbg[c.TOPK + k] = s.gate[rb][k];
}

__device__ __forceinline__ void signal(const Params &p, int ctr, int tid) {
    consumer_sync<CONS_THREADS>();
    if (tid == 0) {
        __threadfence();
        atomicAdd(p.ctr + ctr, 1u);
    }
}

// Returns true in every consumer thread of the unit whose increment completed the count.
__device__ __forceinline__ bool signal_last(const Params &p, Smem &s, int ctr, unsigned target, int tid) {
    consumer_sync<CONS_THREADS>();
    if (tid == 0) {
        __threadfence();
        unsigned old = atomicAdd(p.ctr + ctr, 1u);
        __threadfence();
        s.bcast = (old + 1 == target);
    }
    consumer_sync<CONS_THREADS>();
    return s.bcast;
}

__device__ __forceinline__ void load_bf16(const bf16 *src, int n, float *out) {
    if (n == 4) {
        uint2 u = __ldcg((const uint2 *)src);
        float2 a = __bfloat1622float2(*(__nv_bfloat162 *)&u.x), b = __bfloat1622float2(*(__nv_bfloat162 *)&u.y);
        out[0] = a.x, out[1] = a.y, out[2] = b.x, out[3] = b.y;
    } else if (n == 2) {
        unsigned u = __ldcg((const unsigned *)src);
        float2 a = __bfloat1622float2(*(__nv_bfloat162 *)&u);
        out[0] = a.x, out[1] = a.y;
    } else {
        for (int e = 0; e < n; e++) out[e] = __bfloat162float(src[e]);
    }
}

// rmsnorm (optional) + rope + scale on one head held in shared memory, by one warp.
__device__ void prep_head(const Params &p, float *v, const float *gamma, int pos, float scale, int lane) {
    const int HD = p.c.HD, half = HD / 2;
    if (gamma) {
        float ss = 0;
        for (int i = lane; i < HD; i += 32) ss += v[i] * v[i];
        float r = rsqrtf(warp_sum(ss) / HD + p.c.eps);
        for (int i = lane; i < HD; i += 32) v[i] = v[i] * r * gamma[i];
        __syncwarp();
    }
    const float *cs = p.rope_cos + (size_t)pos * half, *sn = p.rope_sin + (size_t)pos * half;
    for (int i = lane; i < half; i += 32) {
        float a = v[i], b = v[i + half], co = cs[i], si = sn[i];
        v[i] = (a * co - b * si) * scale;
        v[i + half] = (b * co + a * si) * scale;
    }
    __syncwarp();
}

template <int G, int EPL>
__device__ __noinline__ void attention(const Params &p, Smem &s, const Instr &in, int step_rel, int tid, int warp, int lane) {
    const Cfg &c = p.c;
    constexpr int HD = EPL * 32, UNROLL = 16 / EPL;  // 16 k/v values per lane in flight
    const int NS = c.nsplit, l = in.layer, g = in.a, sp = in.b;
    const int pos = p.start_step + step_rel, Lc = pos + 1;
    const int chunk = (Lc + NS - 1) / NS, j0 = min(Lc, sp * chunk), j1 = min(Lc, j0 + chunk);
    const bool has_new = j0 <= pos && pos < j1;
    const size_t kvbase = ((size_t)l * c.NKV + g) * c.max_pos * HD;
    const LayerW &LW = p.layers[l];

    float *qs = s.xs, *kn = qs + G * HD, *vn = kn + HD, *wp = vn + HD;  // wp: [NCONS][G][HD + 2]
    for (int i = tid; i < G * HD; i += CONS_THREADS) qs[i] = __ldcg(p.qkv + g * G * HD + i);
    if (has_new)
        for (int i = tid; i < HD; i += CONS_THREADS) {
            kn[i] = __ldcg(p.qkv + (c.NQ + g) * HD + i);
            vn[i] = __ldcg(p.qkv + (c.NQ + c.NKV + g) * HD + i);
        }
    consumer_sync<CONS_THREADS>();
    if (warp < G) prep_head(p, qs + warp * HD, c.qk_norm ? LW.qn : nullptr, pos, c.attn_scale, lane);
    if (has_new && warp == G) {
        prep_head(p, kn, c.qk_norm ? LW.kn : nullptr, pos, 1.f, lane);
        for (int i = lane; i < HD; i += 32) {
            bf16 b = __float2bfloat16(kn[i]);
            p.kcache[kvbase + (size_t)pos * HD + i] = b;
            kn[i] = __bfloat162float(b);
        }
    }
    if (has_new && warp == G + 1)
        for (int i = lane; i < HD; i += 32) {
            bf16 b = __float2bfloat16(vn[i]);
            p.vcache[kvbase + (size_t)pos * HD + i] = b;
            vn[i] = __bfloat162float(b);
        }
    consumer_sync<CONS_THREADS>();

    float m[G], lsum[G], acc[G][EPL], q[G][EPL];
#pragma unroll
    for (int h = 0; h < G; h++) {
        m[h] = -INFINITY, lsum[h] = 0;
#pragma unroll
        for (int e = 0; e < EPL; e++) acc[h][e] = 0, q[h][e] = qs[h * HD + lane * EPL + e];
    }
    for (int jb = j0 + warp; jb < j1; jb += NCONS * UNROLL) {
        float kr[UNROLL][EPL], vr[UNROLL][EPL];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            int j = jb + u * NCONS;
            if (j >= j1) break;
            if (j == pos) {
#pragma unroll
                for (int e = 0; e < EPL; e++) kr[u][e] = kn[lane * EPL + e], vr[u][e] = vn[lane * EPL + e];
            } else {
                load_bf16(p.kcache + kvbase + (size_t)j * HD + lane * EPL, EPL, kr[u]);
                load_bf16(p.vcache + kvbase + (size_t)j * HD + lane * EPL, EPL, vr[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            if (jb + u * NCONS >= j1) break;
#pragma unroll
            for (int h = 0; h < G; h++) {
                float sc = 0;
#pragma unroll
                for (int e = 0; e < EPL; e++) sc = fmaf(q[h][e], kr[u][e], sc);
                sc = warp_sum(sc);
                float mn = fmaxf(m[h], sc), co = expf(m[h] - mn), pr = expf(sc - mn);
                lsum[h] = lsum[h] * co + pr;
#pragma unroll
                for (int e = 0; e < EPL; e++) acc[h][e] = fmaf(pr, vr[u][e], acc[h][e] * co);
                m[h] = mn;
            }
        }
    }
    const int W = HD + 2;
#pragma unroll
    for (int h = 0; h < G; h++) {
        float *o = wp + (warp * G + h) * W;
#pragma unroll
        for (int e = 0; e < EPL; e++) o[lane * EPL + e] = acc[h][e];
        if (lane == 0) o[HD] = m[h], o[HD + 1] = lsum[h];
    }
    consumer_sync<CONS_THREADS>();

    // merge the warps, write this split's partial
    float *part = p.attn_part + ((size_t)(g * NS + sp) * G) * W;
    for (int idx = tid; idx < G * HD; idx += CONS_THREADS) {
        int h = idx / HD, d = idx % HD;
        float M = -INFINITY;
        for (int w = 0; w < NCONS; w++) M = fmaxf(M, wp[(w * G + h) * W + HD]);
        float Ls = 0, O = 0;
        if (M != -INFINITY)
            for (int w = 0; w < NCONS; w++) {
                const float *o = wp + (w * G + h) * W;
                float f = o[HD] == -INFINITY ? 0.f : expf(o[HD] - M);
                Ls += o[HD + 1] * f, O += o[d] * f;
            }
        part[h * W + d] = O;
        if (d == 0) part[h * W + HD] = M, part[h * W + HD + 1] = Ls;
    }

    // the last split of this head to finish merges all splits
    if (!signal_last(p, s, in.aux, (unsigned)((step_rel + 1) * NS), tid)) return;
    for (int idx = tid; idx < G * HD; idx += CONS_THREADS) {
        int h = idx / HD, d = idx % HD;
        float M = -INFINITY;
        for (int t = 0; t < NS; t++) M = fmaxf(M, __ldcg(p.attn_part + ((size_t)(g * NS + t) * G + h) * W + HD));
        float Ls = 0, O = 0;
        for (int t = 0; t < NS; t++) {
            const float *pt = p.attn_part + ((size_t)(g * NS + t) * G + h) * W;
            float mt = __ldcg(pt + HD);
            float f = mt == -INFINITY ? 0.f : expf(mt - M);
            Ls += __ldcg(pt + HD + 1) * f, O += __ldcg(pt + d) * f;
        }
        p.attn_o[(g * G + h) * HD + d] = O / Ls;
    }
    signal(p, in.sig_ctr, tid);
}

__device__ void attention_dispatch(const Params &p, Smem &s, const Instr &in, int step, int tid, int warp, int lane) {
    const int G = p.c.NQ / p.c.NKV, EPL = p.c.HD / 32;
#define NOEXIT_ATTN(g_, e_) if (G == g_ && EPL == e_) return attention<g_, e_>(p, s, in, step, tid, warp, lane);
    NOEXIT_ATTN(1, 4) NOEXIT_ATTN(2, 4) NOEXIT_ATTN(4, 4)
    NOEXIT_ATTN(1, 2) NOEXIT_ATTN(2, 2) NOEXIT_ATTN(4, 2)
    NOEXIT_ATTN(1, 1) NOEXIT_ATTN(2, 1) NOEXIT_ATTN(4, 1)
#undef NOEXIT_ATTN
}

// After the last LM head unit: choose the next token and stage its embedding.
__device__ void next_token(const Params &p, Smem &s, int step_rel, int tid) {
    const int next = p.start_step + step_rel + 1;
    if (tid == 0) {
        int tok;
        if (next < p.prompt_len) {
            tok = p.prompt[next];
        } else {
            unsigned long long k = atomicAdd(p.argmax + step_rel, 0ull);
            tok = (int)(0xffffffffu - (unsigned)(k & 0xffffffffu));
        }
        p.tokens[next] = tok;
        s.bcast = tok;
    }
    consumer_sync<CONS_THREADS>();
    const bf16 *e = p.embed + (size_t)s.bcast * p.c.H;
    for (int i = tid; i < p.c.H; i += CONS_THREADS) p.x[i] = __bfloat162float(e[i]) * p.c.emb_mult;
    signal(p, CTR_TOKEN, tid);
}

__device__ __forceinline__ void run_instr(const Params &p, Smem &s, const Instr &in, int step, uint32_t &seq,
                                          int &routes, int tid, int warp, int lane) {
    const Cfg &c = p.c;
    const LayerW *LW = in.op == OP_LMHEAD ? nullptr : &p.layers[in.layer];
    LmBest best;
    switch (in.op) {
    case OP_ATTN: attention_dispatch(p, s, in, step, tid, warp, lane); return;
    case OP_QKV:
        if (in.a < in.b) load_normed(p, s, LW->ln1, tid, warp, lane);
        break;
    case OP_GATEUP:
        if (in.a < in.b) load_normed(p, s, LW->ln2, tid, warp, lane);
        break;
    case OP_OPROJ:
        if (in.a < in.b) load_vec(s, p.attn_o, c.NQ * c.HD, tid);
        break;
    case OP_DOWN:
        if (in.a < in.b) load_vec(s, p.h, c.I, tid);
        break;
    case OP_LMHEAD:
        if (in.a < in.b) load_normed(p, s, p.final_norm, tid, warp, lane);
        break;
    case OP_EXPERT_UP: {
        load_normed(p, s, LW->ln2, tid, warp, lane);
        MV r = mv_for(p, OP_ROUTER, in.layer);
        consume_pages(p, s, OP_ROUTER, in.layer, 0, (r.rows + r.rpp - 1) / r.rpp, seq, tid, warp, lane, best);
        consumer_sync<CONS_THREADS>();
        int rb = routes & 1;
        if (tid == 0) {
            route(p, s, in.layer, step, rb);
            __threadfence_block();
            s.route_seq = routes + 1;
        }
        routes++;
        consumer_sync<CONS_THREADS>();
        break;
    }
    case OP_EXPERT_DOWN:
        if (in.a < in.b) {
            const int rb = (routes - 1) & 1, n = c.TOPK * c.IE;
            for (int k = tid; k < n; k += CONS_THREADS) s.xs[k] = s.gate[rb][k / c.IE] * __ldcg(p.h + k);
            consumer_sync<CONS_THREADS>();
        }
        break;
    }
    consume_pages(p, s, in.op, in.layer, in.a, in.b, seq, tid, warp, lane, best);
    if (in.op == OP_LMHEAD) {
        // only threads < rpp ever hold a key, and rpp <= 32
        if (warp == 0) {
            unsigned long long k = best.key;
            for (int o = 16; o; o >>= 1) {
                unsigned long long t = __shfl_xor_sync(0xffffffffu, k, o);
                k = t > k ? t : k;
            }
            if (lane == 0 && k) atomicMax(p.argmax + step, k);
        }
        // aux holds how many LM head units there are
        if (signal_last(p, s, in.sig_ctr, (unsigned)((step + 1) * in.aux), tid)) next_token(p, s, step, tid);
        return;
    }
    signal(p, in.sig_ctr, tid);
}

__device__ void consumer(const Params &p, Smem &s, int ib, int ie, int tid, int warp, int lane) {
    const Cfg &c = p.c;
    uint32_t seq = 0;
    int routes = 0;
    if (blockIdx.x == 0) {
        const bf16 *e = p.embed + (size_t)p.tokens[p.start_step] * c.H;
        for (int i = tid; i < c.H; i += CONS_THREADS) p.x[i] = __bfloat162float(e[i]) * c.emb_mult;
        signal(p, CTR_TOKEN, tid);
    }
    for (int step = 0; step < p.n_steps; step++) {
        const bool tr = p.trace && step == p.trace_step && tid == 0;
        for (int i = ib; i < ie; i++) {
            const Instr in = p.instrs[i];
            if (tr) p.trace[3 * i] = globaltimer();
            if (tid == 0 && in.wait_ctr >= 0) wait_counter(p, in.wait_ctr, (unsigned)((step + 1) * in.wait_n));
            if (tr) p.trace[3 * i + 1] = globaltimer();
            consumer_sync<CONS_THREADS>();
            run_instr(p, s, in, step, seq, routes, tid, warp, lane);
            if (tr) p.trace[3 * i + 2] = globaltimer();
        }
    }
}

__global__ void __launch_bounds__(NTHREADS, 1) megakernel(const Params p) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    Smem &s = *reinterpret_cast<Smem *>(smem_raw);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int ib = p.instr_off[blockIdx.x], ie = p.instr_off[blockIdx.x + 1];
    if (tid == 0) {
        for (int i = 0; i < NPAGES; i++) mbar_init(&s.full[i], 1), mbar_init(&s.empty[i], NCONS);
        s.route_seq = 0;
        mbar_fence_init();
    }
    __syncthreads();
    if (warp == NCONS) {
        if (lane == 0) producer(p, s, ib, ie);
        return;
    }
    consumer(p, s, ib, ie, tid, warp, lane);
}

// Plain streaming read, used to measure the bandwidth roof in the same
// process and power state as a benchmark.
__global__ void stream_read(const uint4 *__restrict__ p, size_t n, unsigned *out) {
    unsigned acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) v[u] = __ldcs(p + i + u * stride);
#pragma unroll
        for (int u = 0; u < 4; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n; i += stride) acc ^= p[i].x;
    if (acc == 0x9e3779b9u) out[0] = acc;
}

}  // namespace noexit

// --------------------------------------------------------------------------
// host side

#ifndef NOEXIT_NO_TORCH
namespace {

using noexit::Params;

void launch(const std::vector<int64_t> &ci, const std::vector<double> &cf, const std::vector<int64_t> &ptrs,
            int64_t start_step, int64_t n_steps, int64_t grid) {
    Params p{};
    auto &c = p.c;
    size_t k = 0;
    TORCH_CHECK(ci.size() == 18 && cf.size() == 5 && ptrs.size() == 22, "noexit.launch: bad argument count");
    c.H = ci[k++], c.NQ = ci[k++], c.NKV = ci[k++], c.HD = ci[k++], c.I = ci[k++], c.V = ci[k++];
    c.L = ci[k++], c.E = ci[k++], c.TOPK = ci[k++], c.IE = ci[k++], c.max_pos = ci[k++];
    c.nsplit = ci[k++], c.qk_norm = ci[k++], c.moe = ci[k++], c.head_ctr_base = ci[k++];
    p.prompt_len = ci[k++];
    int64_t max_steps = ci[k++];
    p.trace_step = ci[k++];
    k = 0;
    c.eps = cf[k++], c.attn_scale = cf[k++], c.emb_mult = cf[k++], c.resid_mult = cf[k++], c.logit_scale = cf[k++];
    k = 0;
    auto P = [&](auto &dst) { dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(ptrs[k++]); };
    P(p.layers), P(p.embed), P(p.lm_head), P(p.final_norm), P(p.rope_cos), P(p.rope_sin);
    P(p.kcache), P(p.vcache), P(p.x), P(p.qkv), P(p.attn_part), P(p.attn_o), P(p.h), P(p.logits);
    P(p.route_dbg), P(p.argmax), P(p.tokens), P(p.prompt), P(p.ctr), P(p.instrs), P(p.instr_off);
    P(p.trace);
    TORCH_CHECK(n_steps >= 1 && n_steps <= max_steps, "noexit.launch: n_steps out of range");
    TORCH_CHECK(start_step + n_steps < c.max_pos, "noexit.launch: past max_pos");
    p.start_step = (int)start_step, p.n_steps = (int)n_steps;

    size_t smem = sizeof(noexit::Smem);
    C10_CUDA_CHECK(cudaFuncSetAttribute(noexit::megakernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    void *args[] = {&p};
    auto stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((void *)noexit::megakernel, dim3((unsigned)grid),
                                               dim3(noexit::NTHREADS), args, smem, stream));
}

void stream_read(const torch::Tensor &buf, const torch::Tensor &sink) {
    TORCH_CHECK(buf.is_cuda() && buf.is_contiguous() && buf.nbytes() % 16 == 0);
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    noexit::stream_read<<<sms * 4, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4 *)buf.data_ptr(), buf.nbytes() / 16, (unsigned *)sink.data_ptr());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::dict constants() {
    pybind11::dict d;
    d["page_elems"] = noexit::PAGE_ELEMS;
    d["npages"] = noexit::NPAGES;
    d["xs_floats"] = noexit::XS_FLOATS;
    d["max_pieces"] = noexit::MAX_PIECES;
    d["max_e"] = noexit::MAX_E;
    d["max_topk"] = noexit::MAX_TOPK;
    d["max_g"] = noexit::MAX_G;
    d["ncons"] = noexit::NCONS;
    d["smem_bytes"] = (int)sizeof(noexit::Smem);
    return d;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch", &launch, "run decode steps [start_step, start_step + n_steps) in one persistent kernel");
    m.def("constants", &constants);
    m.def("stream_read", &stream_read, "read a buffer once, for measuring peak DRAM bandwidth");
}

#endif  // NOEXIT_NO_TORCH
