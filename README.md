<p align="center">
  <img src="assets/glimmer-banner.png" alt="Genesis vLLM for Muse Glimmer 1.5 30B: 332+ tok/s single-stream decode on 2x RTX 3090" width="100%">
</p>

# Genesis vLLM for Muse Glimmer 1.5 30B on two RTX 3090s

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![vLLM](https://img.shields.io/badge/vLLM-0.29.0-orange.svg)](https://github.com/vllm-project/vllm)
[![Genesis](https://img.shields.io/badge/Genesis-ead9d6c-informational.svg)](https://github.com/blairq/genesis-vllm-patches)
[![status](https://img.shields.io/badge/status-working-brightgreen.svg)](#known-issues)
[![GPU](https://img.shields.io/badge/GPU-2%C3%97%20RTX%203090%20(sm__86)-purple.svg)](#test-machine)
[![decode](https://img.shields.io/badge/decode-332%2B%20tok%2Fs-ff9a1a.svg)](#results)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/SM-dev123/Muse-Glimmer-1.5-30B-Uncensored-Genesis-W4A8)

**Weights on Hugging Face:**
[Muse-Glimmer-1.5-30B-Uncensored-Genesis-W4A8](https://huggingface.co/SM-dev123/Muse-Glimmer-1.5-30B-Uncensored-Genesis-W4A8)
(target, 22 GB) and
[Muse-Glimmer-1.5-30B-Uncensored-Genesis-DFlash2](https://huggingface.co/SM-dev123/Muse-Glimmer-1.5-30B-Uncensored-Genesis-DFlash2)
(draft, 1.75 GB). They only work with the engine in this repository.

A port of the [Genesis vLLM patches](https://github.com/blairq/genesis-vllm-patches) (an INT8-everywhere
runtime for Ampere, built for Qwen3.8 27B) to **Meta's Muse Glimmer 1.5 30B**, served with tensor parallelism
on two RTX 3090 24 GB cards.

On the same machine and with the same benchmark, it decodes **1.6x to 2.25x faster** than the
[vLLM recipe](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090) I ran before. It keeps the
full 1,048,576-token context per request and supports reasoning, tool calls and images.

Unofficial community work, not affiliated with Meta, the vLLM project or the Genesis authors.

## Thanks to Genesis

None of this would exist without blairq's [genesis-vllm-patches](https://github.com/blairq/genesis-vllm-patches).
It is not widely known, but it is by far the most optimized open-source engine for Qwen 3.8 27B: INT8 through
every stage of the pipeline, its own Marlin and attention kernels, rotated W4A8 weights, a DFlash2 draft tree and
P2P all-reduce, all measured on two RTX 3090s. This port reuses that pipeline nearly whole and only adds what
Glimmer's different shape needs. Thank you.

## Results

### Same machine, same benchmark

Both builds ran on the machine described [below](#test-machine) and were measured with the same script (`glimmer/bench_decode.py`): one stream, 700 output tokens, temperature 0,
`reasoning_effort: low`. Decode speed counts only the time after the first token.

| Workload | [Previous recipe](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090) (tok/s) | This port (tok/s) | Speedup |
|---|---:|---:|---:|
| Code | 208 | 332 | 1.60x |
| Prose | 99 | 156 | 1.57x |
| Agent | 79 | 177 | 2.25x |

A second test ran nine longer prompts (3 code, 3 prose, 3 agentic, `glimmer/results/openuncensored-comparison/run.py`).
Each build got the same prompts, one request each, with `reasoning_effort: medium`, temperature 1.0, top-p 0.95,
top-k 64 and a 4,096-token cap. The figures are means of the per-request decode speeds.

| Workload | [Previous recipe](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090) (tok/s) | This port (tok/s) | Speedup |
|---|---:|---:|---:|
| Code | 109.0 | 241.6 | 2.22x |
| Prose | 113.9 | 233.9 | 2.05x |
| Agentic | 59.4 | 139.3 | 2.35x |
| **All nine** | **94.1** | **205.0** | **2.18x** |

All 18 responses streamed their reasoning. Answer quality was not graded. The two builds use different
weights and different inference stacks, so the speedup is for the complete build, not for one component.

### Other measurements

These were measured on an earlier conversion of a different abliterated Glimmer variant, with the same code
and settings. They were not repeated after the switch to the OpenUncensored weights.

| | Result |
|---|---|
| Fidelity against BF16, assistant response positions, 8 held-out 4K windows | KL 0.0054, top-1 agreement 98.4%, perplexity 1.488 vs 1.483 |
| Same, all positions (prompt and tool text included) | KL 0.19, perplexity 3.633 vs 3.615 |
| Decode, 4 streams aggregate, code / prose / agent | 476 / 242 / 344 tok/s |
| Prefill | about 1.9K tok/s at 2-14K tokens, 1.63K at 111K, 1.38K at 222K, 0.97K at 512K |
| Needle retrieval | correct at 28K, 111K, 222K and 512K tokens |
| Draft acceptance, untuned assistant, synthetic benchmark | 3.12 tokens per step (5.2 to 6.5 seen on real agent requests) |

With the current weights, the conversion's layer-local error is 0.026 to 0.114 (mean 0.073).

## Test machine

- Fedora Linux
- 2x RTX 3090 24 GB
- **GPU 0 on PCIe 3.0 x16, GPU 1 on PCIe 3.0 x4.** The motherboard can't do better.
- 32 GB RAM

Every all-reduce between the two cards, on every layer, goes over the PCIe 3.0 x4 link. That link carries about
4 GB/s, an eighth of a PCIe 4.0 x16 slot. Genesis itself was developed on PCIe 4.0 x8. On a board with two
PCIe 4.0 x16 slots, every number on this page should be far better, prefill and multi-stream most of all.

## Using it

### Requirements

- 2x RTX 3090 (sm_86) with working PCIe peer-to-peer between them (Genesis's P2P all-reduce, PN152).
- Docker with the NVIDIA container toolkit and the image `vllm/vllm-openai:v0.29.0`.
- About 32 GB of RAM. The 12 GiB KV tier can be reduced with `L2_BYTES` or turned off with `L2_BYTES=0`.
- 24 GB of disk for the ready weights. Building them yourself needs about 90 GB more.

### 1. Get the weights

**Ready-made** (the build measured above):

```bash
hf download SM-dev123/Muse-Glimmer-1.5-30B-Uncensored-Genesis-W4A8 --local-dir $WEIGHTS/target
hf download SM-dev123/Muse-Glimmer-1.5-30B-Uncensored-Genesis-DFlash2 --local-dir $WEIGHTS/draft
```

**Or build them** from any Muse Glimmer 1.5 30B BF16 release: Meta's original, OpenUncensored's or another
fine-tune with the same architecture. Run everything from `glimmer/`. Conversion takes about 45 minutes on two
3090s.

```bash
cd glimmer
export BF16=/path/to/glimmer-bf16 ASSISTANT=/path/to/glimmer-assistant
hf download OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored --revision c3dfca9ffb812d77a89ea5976565de8da79242dc --local-dir $BF16
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c1 --local-dir $ASSISTANT

# pin the BF16 shards (SHA-256 + size) and copy its tokenizer and chat template to work/
python3 make_target_json.py $BF16 --repo OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored --revision c3dfca9ffb812d77a89ea5976565de8da79242dc

# calibration set: 256 x 4,096 tokens of public coding-agent trajectories (CC-BY-4.0), rendered with Glimmer's template
hf download nebius/SWE-rebench-openhands-trajectories trajectories.parquet --repo-type dataset \
  --revision 35455389ab51bf5e2306bfd436ef72d0f98bf882 --local-dir work
pip install pyarrow tokenizers jinja2 numpy      # calibration runs on the host
python3 calibration.py

# rotate and quantize all 52 layers on both GPUs
./sandbox.sh --gpu python3 convert_dp.py --layers 52 --name target
# write target/ and draft/, switch to the native output head, build the PN159 token order
./sandbox.sh python3 package_weights.py /work/target target
./sandbox.sh python3 package_weights.py /work/draft draft
./sandbox.sh python3 rehead.py /work/target /work/draft
./sandbox.sh python3 make_pn159.py
export WEIGHTS=$PWD/work
```

The `target.json` in this repository pins OpenUncensored @ `c3dfca9`. `make_target_json.py` replaces it for
whatever BF16 folder you give it, and the conversion refuses any shard that doesn't match. `sandbox.sh` runs each
step offline in the vLLM image as your own user, with `$BF16` and `$ASSISTANT` mounted read-only.

### 2. Serve

```bash
cd glimmer
./build.sh                       # pinned Genesis + genesis_glimmer -> glimmer/deploy/_genesis
MODELS=$WEIGHTS ./serve.sh       # MODELS holds target/ and draft/
```

The server is a plain vLLM OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1` with the model name
`muse-glimmer-1.5-30b`. Set `API_KEY` to require a key. `serve.sh` lists every Genesis switch and its other options
(`HOST`, `PORT`, `SPEC_K`, `MAX_SEQS`, `MAXLEN`, `L2_BYTES`, ...). The first start compiles kernels and graphs and
takes several minutes.

### 3. Check

```bash
python3 api_checks.py http://127.0.0.1:8000     # text, streaming reasoning, tool call, image
./bench.sh 8000                                  # decode at 1 and 4 streams, draft acceptance
```

## Behavior

- Thinking is always on. `reasoning_effort` accepts `low`, `medium`, `high` and `xhigh`, and `none` returns
  400.
- Tool calls use vLLM's `muse_glimmer` tool parser with fixes for headers these weights write in a bare form
  (`genesis_glimmer/parser.py`).
- Images: up to 32 per conversation. Only the last 4 images of each message are read (Genesis PN176).
- With `CHECKPOINT=1`, `genesis_glimmer/snapshot.py` and `checkpoint_api.py` add `/checkpoint/prepare` and
  `/checkpoint/restore` routes. They free the KV cache, the NCCL and P2P buffers and the RAM tier before a CRIU +
  cuda-checkpoint capture and rebuild them afterwards. On the test machine a restore reached a ready engine in
  19.5 s. The CRIU tooling itself is not included because it depends on the host.

## How the port works

Glimmer is not shaped like Qwen, so most of the Genesis pipeline needed new math or new kernels.

- **Rotation.** The residual width 6,656 does not divide into Qwen's 1,024-wide Hadamard blocks. The port uses
  signed H512 over 13 blocks, H128 per head before `o_proj` and H256 before `down_proj` (39 blocks per rank).
- **Post-norms.** Glimmer normalizes each branch output before adding it to the residual. A learned gain does
  not commute with a rotation, so the port applies post-norm and gain in the native basis, inside a fused
  post/rotate/residual/INT8 kernel (`cuda/fusions.cu`).
- **Attention.** SK-30 rewritten for head dimension 128, 16 query heads per KV head, 13 global layers without
  RoPE and 39 local layers with 2,048-token windows, plus draft-tree masks (`cuda/sk30_glimmer.cu`,
  `cuda/glimmer_attn.cu`). Prefill uses dequantized FlashInfer.
- **Output head.** Folding Glimmer's final gain into a rotated head (as Genesis does for Qwen) breaks the draft
  model. Some gain entries are as small as 1.9e-5, so the draft's division overflows fp16 and no draft token
  was ever accepted. The port keeps the native head and gain and un-rotates only the rows that need logits.
- **Draft tree.** Genesis's tree builder and acceptance, with KV compaction across all 52 Glimmer layers
  instead of Qwen's GDN state.
- **Calibration.** GPTQ Hessians from a layer-by-layer BF16 teacher over 256 x 4,096 tokens of
  `nebius/SWE-rebench-openhands-trajectories`, rendered with Glimmer's chat template.

Genesis features in use: PN115, PN120, PN124, PN125, PN126, PN130, PN139, PN142, PN144, PN145, PN146, PN147,
PN149, PN150, PN152, PN153, PN157, PN158, PN159, PN173, B3, B5, P66 and the draft tree. Qwen-only patches (GDN,
SK-18 for 256-wide heads, the qwen3 parsers) are off.

## Known issues

- **One crash under heavy load.** The engine hit a CUDA illegal memory access once, after about 110 minutes of
  8-way concurrent agent generations with long prompts. The step mixed decodes with a prefill while the RAM tier
  was serving hits. Not reproduced or diagnosed yet.
- **The draft model is untuned.** It is Meta's official assistant with its input layer rotated. Retraining it
  on this model's outputs would raise acceptance.
- **RAM tier metric.** `kv_tier_capacity_bytes` reports about 0.8 GB instead of the real 12.9 GB, so its usage
  percentage can be negative. The allocation itself is correct.
- **First start.** The first start after a fresh build once failed while setting up the RAM tier (an mmap
  error). The second start worked with the same settings.
- The two-GPU conversion is not bit-identical to the one-GPU path (float32 summation order). Quality matched.

## Repository layout

This repository is a fork of Genesis at `ead9d6c`. The upstream files are unchanged, except that its README
moved to `README.genesis.md`. The port lives in `glimmer/`.

| Path | Contents |
|---|---|
| `glimmer/genesis_glimmer/` | Model, attention backend, draft tree, output head, parsers, snapshot hooks. `build.sh` installs it as `vllm._genesis.glimmer`. |
| `glimmer/cuda/` | Attention and fused kernels |
| `glimmer/` conversion | `make_target_json.py`, `pn159_orden_glimmer.npy` (PN159 token order of the build above), `weights.py`, `calibration.py`, `convert.py`, `convert_dp.py`, `package_weights.py`, `rehead.py`, `make_pn159.py`, `target.json` |
| `glimmer/` scripts | `build.sh`, `serve.sh`, `sandbox.sh`, `bench.sh` |
| `glimmer/` tests and tools | Kernel, block, prefill, tree, head, parser and API tests, fidelity, needle and decode benchmarks |
| `glimmer/results/` | The nine-prompt comparison runner |
| `README.genesis.md` | The original Genesis README |

## License and credits

Apache 2.0, like Genesis. Genesis is by blairq, forked from Sandermage's
[genesis-vllm-patches](https://github.com/Sandermage/genesis-vllm-patches). Muse Glimmer 1.5 is by Meta and is
subject to its own license and usage policy. The weights used here are OpenUncensored's release of it. The
comparison baseline is tonyd2wild's
[Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090).
