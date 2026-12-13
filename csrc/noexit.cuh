// Types shared by the kernel and the host launcher.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>

namespace noexit {

using bf16 = __nv_bfloat16;

// One instruction is one op, or one SM's share of one op, for one layer.
enum Op : int {
    OP_QKV = 0,          // rmsnorm(x) -> fused q, k, v projections
    OP_ATTN = 1,         // one (kv head, sequence split) unit of decode attention
    OP_OPROJ = 2,        // x += Wo . attn
    OP_GATEUP = 3,       // rmsnorm(x) -> h = silu(gate) * up            (dense MLP)
    OP_DOWN = 4,         // x += Wdown . h                               (dense MLP)
    OP_EXPERT_UP = 5,    // router + top-k on device, then gate/up of the chosen experts
    OP_EXPERT_DOWN = 6,  // y_e = g_e * Wdown_e . h_e, folded into x by the next reader
    OP_LMHEAD = 7,       // rmsnorm(x) -> logits, argmax, pick the next token
    OP_ROUTER = 8,       // not scheduled; the router pages inside OP_EXPERT_UP
};

struct Instr {
    int op;
    int layer;
    int a, b;      // page range [a, b) for matrix ops; kv head and split for OP_ATTN
    int wait_ctr;  // counter that must reach (step + 1) * wait_n first
    int wait_n;
    int sig_ctr;   // counter bumped when done
    int aux;       // OP_ATTN: per-head counter used to elect the combining unit
};

struct LayerW {
    const bf16 *qkv;       // [(NQ + 2 NKV) HD, H]
    const bf16 *o;         // [H, NQ HD]
    const bf16 *gu;        // [2 I, H], rows interleaved gate0 up0 gate1 up1 ...
    const bf16 *down;      // [H, I]
    const bf16 *router;    // [E, H]
    const bf16 *exp_gu;    // [E, 2 IE, H], interleaved per expert like gu
    const bf16 *exp_down;  // [E, H, IE]
    const float *ln1, *ln2, *qn, *kn;
};

struct Cfg {
    int H, NQ, NKV, HD, I, V, L;
    int E, TOPK, IE;
    int max_pos, nsplit, qk_norm, moe;
    int head_ctr_base;
    float eps, attn_scale, emb_mult, resid_mult, logit_scale;
};

struct Params {
    Cfg c;
    const LayerW *layers;
    const bf16 *embed, *lm_head;
    const float *final_norm, *rope_cos, *rope_sin;  // rope tables are [max_pos, HD / 2]
    bf16 *kcache, *vcache;                          // [L, NKV, max_pos, HD]
    float *x;                                       // residual stream [H]
    float *qkv;                                     // [(NQ + 2 NKV) HD]
    float *attn_part;                               // [NKV, nsplit, G, HD + 2]
    float *attn_o;                                  // [NQ HD]
    float *h;                                       // [2 max(I, TOPK IE)], raw gate/up pairs
    float *y;                                       // [TOPK, H] outputs of the chosen experts
    float *logits;                                  // [V], last step only
    float *route_dbg;                               // [max_pos, L, 2 TOPK + E]: expert ids, gates, router logits
    unsigned long long *argmax;                     // [n_steps], packed (logit key, ~index)
    int *tokens;                                    // tokens[s] is the input of step s
    const int *prompt;
    int prompt_len;
    unsigned *ctr;
    const Instr *instrs;
    const int *instr_off;  // instructions of block b are [instr_off[b], instr_off[b + 1])
    int start_step, n_steps;
    unsigned long long *trace;  // optional [n_instrs, 3]: wait start, ready, done (ns)
    int trace_step;             // relative step to record
};

// Counter 0 is the token counter: bumped once x holds the next input embedding.
constexpr int CTR_TOKEN = 0;

}  // namespace noexit
