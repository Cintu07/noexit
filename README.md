# noexit

noexit runs batch-1 greedy decoding of a transformer as a single CUDA kernel launch. Every layer, attention, the MoE router and its experts, the LM head and the argmax that picks the next token run inside one persistent kernel with one block per SM, and the kernel keeps decoding for as many tokens as it is asked for. It handles Qwen3-style dense models and Granite-MoE-style mixture-of-experts models with bf16 weights.

All numbers below come from an RTX 5060 Laptop GPU (Blackwell, sm_120, 26 SMs, 8 GB GDDR7) with [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [granite-3.1-1b-a400m-instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct), which has 32 experts and picks 8 per token.

## Results

**Qwen3-0.6B**, 1.19 GB of weights per token, peak 346 GB/s

| engine | ms/token | tokens/s | share of peak bandwidth | noexit is faster by |
|---|---:|---:|---:|---:|
| noexit | 4.00 | 250 | 86% |  |
| vLLM 0.35.0, CUDA graphs | 4.57 | 219 | 75% | 1.14x |
| llama.cpp, bf16 GGUF | 5.47 | 183 | 63% | 1.37x |
| transformers, static cache + torch.compile | 6.94 | 144 | 50% | 1.73x |
| transformers, eager | 36.12 | 28 | 10% | 9.03x |

**granite-3.1-1b-a400m-instruct**, 0.86 GB per token, peak 348 GB/s

| engine | ms/token | tokens/s | share of peak bandwidth | noexit is faster by |
|---|---:|---:|---:|---:|
| noexit | 3.25 | 308 | 76% |  |
| vLLM 0.35.0, CUDA graphs, Triton MoE | 3.69 | 271 | 67% | 1.14x |
| llama.cpp, bf16 GGUF | 4.08 | 245 | 60% | 1.26x |
| transformers, static cache + torch.compile | 6.60 | 152 | 37% | 2.03x |
| transformers, eager | 31.92 | 31 | 8% | 9.83x |

Decode at batch 1 reads every weight once per token and does almost nothing else, so the useful measure is the share of peak DRAM bandwidth a token uses. Peak is measured by a streaming-read kernel in the same process right before each run. On this laptop it moves between about 270 and 350 GB/s with the power state, so numbers from different sessions are not comparable. All of the numbers above come from one session.

noexit, vLLM and transformers get the same prompt and make 256 greedy tokens, and the time per token leaves out the prompt ([bench/bench_decode.py](bench/bench_decode.py), [bench/bench_vllm.py](bench/bench_vllm.py)). llama.cpp is llama-bench's `tg256`, 256 tokens from an empty context, with every layer on the GPU and flash attention on. vLLM's default MoE kernel on sm_120 is FlashInfer's CUTLASS one, which compiles on first use and ran WSL out of its 7 GB twice, so the Granite run uses vLLM's Triton MoE kernel.

vLLM is the strongest baseline. It already reads Qwen3-0.6B's weights at 75% of peak, so on this GPU no engine could beat it by more than about 1.33x at batch 1 on that model, and noexit is at 1.14x. Granite gets less of peak than Qwen3-0.6B, 76% against 86%, and most of the difference is routing. Every SM computes the router itself, and expert pages cannot start loading until it has. A test build with the router taken out (fixed experts) ran 6% faster.

## How it works

The host turns the model into one instruction list per SM ([noexit/schedule.py](noexit/schedule.py)). A matrix op is cut into pages of whole rows and the pages are split evenly over the SMs. Attention is split by KV head and by a range of the sequence. Instructions are listed in dataflow order, so no SM can wait on work that sits later in another SM's list, and a CPU test simulates the schedules of both test models on 1 to 40 SMs to check that.

Instructions wait on counters in global memory. A finished unit of work does a fence and an atomic add on its counter, and a waiting SM spins on an acquire load until the counter reaches `(step + 1) * n`. Counters are never reset inside a launch, so no grid-wide barrier exists anywhere in the kernel.

Each block has 8 consumer warps and 1 producer warp. Lane 0 of the producer streams weight pages into a ring of five 16 KB shared-memory pages with `cp.async.bulk` (TMA). Weight addresses do not depend on activations, so the producer runs ahead across op and layer boundaries while the consumers are still waiting on counters. Consumers multiply bf16 weights against an fp32 input in shared memory, and a row split across warps is summed by whichever warp finishes last, always in the same order, so results do not depend on timing.

For an MoE layer every SM computes the router itself and takes the top 8 on one warp, then tells its producer, which starts loading pages of the chosen experts. Expert pages cannot load before routing, so while it waits the producer pulls its next dense pages (the next layer's qkv and o proj) into L2. Each chosen expert writes its output to its own slot, and the next reader of the residual stream adds the slots in a fixed order, so no two SMs add into the same row.

The LM head ends with an argmax over packed `(logit, index)` keys. The last SM to finish its share of the vocabulary, found through its counter, writes the next token and its embedding, and the next step begins. The prompt goes through the same path one token per step.

`Engine(model, n_sms=1)` runs the same instruction stream on a single block. No race is possible there, and the tests require it to give bit-identical logits to the parallel run.

![One Qwen3-0.6B decode step inside the kernel](docs/timeline-qwen3.png)

Each row is one SM during one decode step, recorded with `%globaltimer` inside the kernel ([bench/timeline.py](bench/timeline.py)). Gray is time spent waiting on a counter, 3.6% of all SM time in this step and 3.3% on Granite. The long green block at the end is the LM head, a quarter of the step on Qwen3-0.6B because its vocabulary has 151,936 tokens. [The Granite trace](docs/timeline-granite.png) looks the same, with the routers spread through it.

## Correctness

[noexit/reference.py](noexit/reference.py) is a plain PyTorch decoder with the same numerics (bf16 weights and KV cache, fp32 everything else). Qwen3-0.6B gives the reference's greedy tokens exactly.

Granite can part from the reference after a few dozen tokens, and that is expected. The kernel rounds k and v to bf16 from fp32 sums taken in a different order, so now and then one element lands on the neighbouring bf16 value. That moves later router logits by about 1e-3, and Granite has routers whose 8th and 9th experts are closer than that, so one expert flips and the runs drift apart. The test for MoE models therefore replays the kernel's run in the reference. The reference loads the kernel's KV cache, uses the experts the kernel chose, and checks each step's router logits to 1e-4, the top-k, the k and v values, and every generated token against the argmax. On 55 Granite positions the router logits agree to 2e-6 and the final logits to 9e-6.

## Use

It needs an NVIDIA GPU with TMA (sm_90 or newer), the CUDA toolkit and PyTorch, and builds its CUDA extension the first time an `Engine` is created.

```sh
pip install -e ".[test]"
```

```python
from transformers import AutoTokenizer
from noexit import Engine

eng = Engine("Qwen/Qwen3-0.6B", max_pos=1024)
tok = AutoTokenizer.from_pretrained(eng.path)
ids = tok("The three laws of thermodynamics are")["input_ids"]
print(tok.decode(eng.generate(ids, 64)))
```

```sh
python -m pytest tests                       # schedule tests on CPU, decode tests on the GPU
python bench/bench_decode.py --model Qwen/Qwen3-0.6B       # noexit, HF eager, HF compiled
python bench/bench_vllm.py --model Qwen/Qwen3-0.6B         # from an environment with vLLM
python bench/timeline.py --model Qwen/Qwen3-0.6B --out t.png
python bench/ab.py --model Qwen/Qwen3-0.6B base NOEXIT_NPAGES=3   # build variants, interleaved
```

## Limitations

- Batch 1, greedy, bf16 weights only. No sampling and no quantized weights.
- Tested on Qwen3 and Granite-MoE. The loader also takes Llama-style configs, which have not been tested. RoPE scaling and projection biases are rejected. Every matrix's inner dimension has to be 512 or a multiple of 1024 and at most 4096, because a page holds whole rows and the input vector sits in shared memory. Wider models need a different split.
- Expert weights for the whole model have to fit in GPU memory. Nothing is offloaded.
- Windows kills a kernel that keeps a display GPU busy for 2 s, so `generate` launches at most 256 steps at a time. The kernel picks up from its state in memory.
- It has only run on one GPU. CI compiles it for sm_90 as well, but it has not run on Hopper.
