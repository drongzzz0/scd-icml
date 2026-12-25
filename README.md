# SCD-ICML: Semantic Cache Distillation & High-Performance vLLM V1 Connector

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](./pyproject.toml)
[![vLLM V1](https://img.shields.io/badge/vLLM-V1%20KVConnector-green.svg)](./upstream_pr/README_SUBMISSION.md)

Official open-source repository for **Semantic Cache Distillation (`scd-icml`)** — unified cross-model prefix KV cache transfer integrated directly into **vLLM V1** (`KVConnectorBase_V1`), supporting two first-class converter backends:

1. **`icml_reuse_patch` (SCD v2)**: Same-scale / cross-RoPE-`theta` / base-to-instruct KV transfer (Mistral, Qwen2.5, Qwen3, Llama-3.1) via Split-Half pre-RoPE **Layerwise Reuse** (`float64` moment centering) + **Learned Shared-Residual Patch**, with `icml-v4-split-half-rope` (FP32) and `icml-v5-split-half-bf16` (BF16 Tensor-Core fused) execution.
2. **`scale_kv_v1` (SCALE-KV, ICLR)**: Heterogeneous small-to-large cross-size KV transfer (e.g., `Qwen3-4B (36L) -> Qwen3-14B (40L)`) via ridge affine K + rank-`r` SiLU K residual + frozen QR V basis + affine decoder/readout + optional V residual (`k`/`v`/`h`), with `scale-kv-v1-exact` (bitwise parity) and `scale-kv-v1-bf16` (pre-fused `R + W_ro` BF16 Tensor-Core mode) plus optional native vLLM LoRA reader (`reader.kind="vllm_lora"`).

> **Branch Note**: The historical full research workspace snapshot and the Qwen2.5-32B `A1` profile remain archived under the [`archive/workspace-snapshot-20260702`](https://github.com/drongzzz0/scd-icml/tree/archive/workspace-snapshot-20260702) and [`A1`](https://github.com/drongzzz0/scd-icml/tree/A1) branches.

---

## Key Capabilities

1. **Complete Offline Reproduction & Route Construction (`src/scd_repro/`)**
   - Paired activation capture (`capture-pair`), pre-RoPE low-rank Reuse training (`train-reuse`), shared-trunk SwiGLU residual Patch training (`train-patch`), quality-gated route selection (`profile-layers`, `build-route`), and strict evaluation (`eval-text-strict`).
   - Ships the three canonical 32-layer Mistral routes in [`configs/routes/`](./configs/routes/):
     - `scd_icml_mistrallite_to_mistral7_patch20_reuse12_cmrc200.json` (Primary quality-speed Pareto route)
     - `scd_icml_mistrallite_to_mistral7_patch26_reuse6_cmrc200.json` (High-capacity Patch26 ablation)
     - `scd_icml_mistrallite_to_mistral7_reuse19_patch13_cmrc200.json` (Lightweight Reuse19 ablation)

2. **Deeply Optimized vLLM V1 Serving Runtime (`src/scd_runtime/` & `src/scd_vllm/`)**
   - **Unified Multi-Method Backend Registry (`scd_runtime.methods.get_backend`)**: Dispatches seamlessly across `icml_reuse_patch` (`ICMLBackend`) and `scale_kv_v1` (`ScaleKVBackend`, including cross-layer / cross-head geometry and `legacy_format="scale_kv_v1"` checkpoint import).
   - **Pre-Compiled BF16 Tensor-Core Execution (`icml-v5-split-half-bf16` & `scale-kv-v1-bf16`)**: Pre-stages stacked Reuse/Patch or SCALE-KV weights, fused SwiGLU `gate_up` projections, batched target `k_proj`/`v_proj` `torch.bmm` projections, pre-fused `R_fused = R + W_ro` value decoders, and precomputed source/target RoPE tables up to `max_model_len` on GPU once at engine initialization.
   - **Full vLLM V1 KV Layout, Dtype & TP Support (`write_packed_layers_fast`)**: Supports 4D `[blocks, H, B, 2D]`, 5D FA2/FA3 `[2, blocks, B, H, D]`, and 5D FlashInfer `[blocks, 2, B, H, D]` paged KV caches, BF16 and FP16 dtypes, `TP > 1` KV head slicing, zero-clone shared-prefix batch scatter with `step_paged_cache`, and Linux 6.11 `FOLL_PIN` `<= 256 MiB` pinned-buffer guardrails.
   - **CUDA Graphs Enabled (`enforce_eager=False`)**: Installs zero target model hooks (`reader.kind == "none"`), allowing vLLM V1 to replay full/piecewise CUDA graphs for both the 1-token suffix prefill step (`import_policy="fullprefix"`) and all decode steps.
   - **Fused 2-RPC Serial & Batch Lifecycle (`scd_gpu_prepare_and_admit[_batch]` / `scd_gpu_finalize[_batch]`)**: Collapses per-request and per-batch IPC round-trips down to 2 RPCs total, with zero-clone within-batch shared-prefix deduplication, optional bounded LRU GPU prefix memoization (`memoize_prefix_entries`), and automatic FlashInfer JIT sampler fallback when `ninja`/`nvcc` are absent (`ensure_sampler_jit_safe`).

3. **Zero-Fork vLLM Plugin + Companion Upstream vLLM PR (`upstream_pr/`)**
   - **Out-of-the-box on unmodified vLLM**: Installing `scd-icml` registers `[project.entry-points."vllm.general_plugins"]` (`scd_icml = "scd_vllm.plugin:register"`), automatically registering `SCDConnectorV1`, `SCDGPUConnectorV1`, and `SCDPreloadedConnector` across frontend, `EngineCore`, and GPU `Worker` processes.
   - **Ready-to-submit upstream vLLM PR**: [`upstream_pr/`](./upstream_pr/README_SUBMISSION.md) provides the thin `vllm/distributed/kv_transfer/kv_connector/v1/scd_connector.py` wrapper (following `LMCacheConnectorV1` and `FlexKVConnectorV1`), factory registration, docs, example, unit test, and verified git patch (`scd_connector_v1.patch`).

---

## Verified Performance (`NVIDIA A800-SXM4-80GB`, vLLM V1 + FlashAttention-2)

Measured on `MistralLite -> Mistral-7B-v0.1` (`mistral_patch20_reuse12`, BF16, `block_size=16`, CUDA Graphs) with vLLM `2b1f75c80`.

- **Conversion parity.** In the earlier microbenchmark, all 64 converted BF16 K/V tensors per case matched the uncompiled ICML reference on four CMRC inputs. The largest standalone conversion speedup was **1.64x** (`4.28 ms -> 2.61 ms`).

### Single-Request Prefix Scaling (`import_policy="fullprefix"`, 16-token greedy generation)

H-mode starts with source KV already available. E-mode includes source prefill. The native single-request baseline has automatic prefix caching (APC) disabled.

| Prefix Tokens | Native TTFT (ms) | SCD H-mode TTFT (ms) | SCD E-mode TTFT (ms) | H-mode TTFT Speedup | Native 16-tok (ms) | SCD H-mode 16-tok (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 52.99 | 29.35 | 89.58 | 1.81x | 249.57 | 225.31 |
| 1024 | 80.79 | 30.27 | 116.53 | 2.67x | 283.92 | 228.28 |
| 2048 | 149.24 | 34.74 | 202.82 | 4.30x | 363.74 | 242.50 |
| 3584 | 253.79 | 49.45 | 347.40 | 5.13x | 488.57 | 271.85 |

### Shared-Prefix Continuous Batch Throughput (`2048` prefix tokens, `32` new tokens/req)

Each cell reports mean request TTFT and total batch wall time in milliseconds, using the median of three trials. Both measurements start at the outer batch call, so SCD TTFT includes prefix preparation and admission. Before each cold trial, native APC and SCD memoization are cleared for the respective arm. The same prefix is reused in the following warm trial.

| Batch Size | Native APC Off | Native APC Cold | Native APC Warm | SCD Cold | SCD Warm |
|---:|---:|---:|---:|---:|---:|
| 1 | 149.7 / 588.4 | 153.6 / 595.1 | 38.9 / 485.2 | 200.9 / 637.0 | 50.2 / 486.0 |
| 4 | 531.4 / 956.4 | 178.6 / 629.7 | 62.6 / 515.5 | 225.4 / 689.3 | 109.4 / 578.4 |
| 8 | 1074.4 / 1511.5 | 213.3 / 706.8 | 95.3 / 587.7 | 289.2 / 778.4 | 201.5 / 703.7 |
| 16 | 2117.0 / 2669.3 | 280.6 / 834.4 | 154.2 / 712.4 | 387.3 / 945.6 | 326.1 / 884.4 |

At batch size 16, target APC reused all 2,048 prefix tokens for 15 of 16 requests in each cold trial and for every request in each warm trial. Reproduce the comparison with `scripts/benchmark_a800_vllm_open.py --cudagraph-and-batch --batch-reps 3` and the local profile, assets, target model and case inputs.

The paired CMRC experiments report official F1 and exact match alongside the per-request latency breakdown. [A800 experiment records](docs/experiment-log.md)

### v2 Kernel & Multi-Family Generalization (`NVIDIA A800-SXM4-80GB`, Split-Half RoPE + `v5 BF16` + `float64` Moments)

#### 1. Conversion Kernel & Shared-Prefix Scatter Speedup (`Mistral-7B` 32L geometry)

`v5 BF16` matches `v4 FP32` with `cosine = 0.999998` (`rel_l2 = 0.0038`) while eliminating FP32 GEMM bottlenecks and reducing active Patch layer requirements (`k=20 -> k=0..6`):

| Prefix Tokens (`N`) | Legacy `v3 FP32` (`k=20`) | `v5 BF16` (`k=20`) | `v5 BF16` (`k=6`) | `v5 BF16` (`k=0` pure Reuse) |
|---:|---:|---:|---:|---:|
| 700 | 102.78 ms | 15.01 ms (**6.85x**) | 6.70 ms (**15.35x**) | 2.69 ms (**38.22x**) |
| 1024 | 148.59 ms | 21.09 ms (**7.05x**) | 9.29 ms (**16.00x**) | 3.72 ms (**39.98x**) |
| 2048 | 293.07 ms | 41.39 ms (**7.08x**) | 17.75 ms (**16.51x**) | 6.92 ms (**42.33x**) |
| 3584 | 514.25 ms | 72.21 ms (**7.12x**) | 30.15 ms (**17.06x**) | 11.83 ms (**43.48x**) |

- **Zero-Clone Shared-Prefix Batch Scatter (`B=16, N=2048, block_size=16`)**:
  - 4D `[blocks, H, B, 2D]`: `28.63 ms (4,352 MB)` -> **`14.55 ms (256 MB)`** (**1.97x faster, 4,096 MB / 17x less peak extra VRAM**).
  - 5D FA2 `[2, blocks, B, H, D]`: `29.24 ms (4,352 MB)` -> **`22.69 ms (256 MB)`** (**1.29x faster, 4,096 MB saved**).

#### 2. Strict Zero-Fallback 4-Family Generalization (Trained Only on 200 Chinese CMRC2018 Prompts at `N<=1024`)

| Model Pair (`source -> target`) | Key Rel-L2 (Old -> v2) | CMRC F1 (`k=0` v2 / Oracle) | Zero-Shot EN HotpotQA F1 (`k=0` v2 / Oracle) | WikiText-2 Length Extrap PPL (`N=2048` or `3584`, v2 / Oracle) |
|---|---:|---:|---:|---:|
| `MistralLite -> Mistral-7B-v0.1` (`1e6 -> 1e4`) | `0.7812 -> 0.2046` (**14.6x MSE**) | **79.69%** / 66.51% (`k=4`: **80.56%**) | **38.65%** / 33.54% (`old`: 1.49%) | `3.5K`: **6.88** / 6.03 (`old`: 259.06) |
| `Mistral-7B-v0.1 -> MistralLite` (`1e4 -> 1e6`) | `0.7085 -> 0.2024` (**12.3x MSE**) | **70.58%** / 73.15% (**96.5% ret.**) | **40.88%** / 43.40% (**94.2% ret.**) | `3.5K`: **7.15** / 7.49 (`old`: 2,929.79) |
| `Qwen2.5-7B -> Qwen2.5-7B-Instruct` (`float64` fix) | `0.2417 -> 0.1027` (`L0`: **672x**) | **38.50%** / 38.81% (**99.2% ret.**) | **38.95%** / 41.33% (**94.2% ret.**) | `2K`: **5.69** / 5.75 |
| `Llama-3.1-8B -> Llama-3.1-8B-Instruct` (`llama3` RoPE) | **0.1551** (#1 vs 0.1635) | **75.81%** / 50.54% | **35.84%** / 26.25% (`+2.90` vs raw KV) | `2K`: **10.99** / 9.85 (#1 vs 11.54 raw) |
| `Qwen3-1.7B-Base -> Qwen3-1.7B-gray` (QK-Norm) | **0.1701** (#1 vs 0.1856) | 55.95% / 69.16% (needs Patch) | — | `2K`: **10.57** / 11.71 (#1, beats Oracle) |

### Paper Alignment & Engineering Notes

- **Strict No-Fallback Runtime**: The released runtime enforces `fallback_layers=[]` and `selected_recompute_layers=[]` (no consumer-side KV fallback). Historical ICML camera-ready runs that used earlier implicit fallback rules therefore differ in absolute route budgets from the strict zero-fallback routes documented in [`REPRODUCING_SCD_ICML.md`](./REPRODUCING_SCD_ICML.md) and [`docs/experiment-log.md`](./docs/experiment-log.md).
- **Split-Half RoPE, Transformers 5.x, Llama-3 RoPE & `float64` Moments (`icml-v4` / `icml-v5`)**: `scd_repro.rope` defaults to HuggingFace-standard **split-half** RoPE (`layout="split_half"`, `k_space="pre_rope"`), reads Transformers 5.x nested `rope_parameters`, implements exact `llama3` piecewise wavelength scaling, and accumulates Reuse second-order moments in `float64` to prevent catastrophic cancellation on high-bias layers (e.g., Qwen2.5 `k_proj.bias`). Pre-existing frozen checkpoints remain replayable under `icml-pinned-v1`/`v2`/`v3`.
- **Small-to-Large Cross-Size Reuse (`scale_kv_v1`)**: Integrates the public ICLR `SCALE-KV` converter (`profiles/scale_kv_qwen3_4b_to_14b.example.json`, `legacy_format="scale_kv_v1"`) into the same `scd_runtime` + `SCDConnectorV1` vLLM V1 stack, verified bitwise-identical to `fast_convert.py` in `scale-kv-v1-exact` and accelerated with pre-fused `R + W_ro` BF16 Tensor-Core GEMMs in `scale-kv-v1-bf16`.
- **Zero-Fork vLLM V1 Compatibility**: `SCDConnectorV1` works on unmodified vLLM V1 either via automatic `vllm.general_plugins` discovery after `pip install` or via explicit `"kv_connector_module_path": "scd_vllm.vllm_v1_adapter"`, in addition to the thin upstream PR wrapper in [`upstream_pr/`](./upstream_pr/README_SUBMISSION.md).

---

## Repository Structure

```text
scd-icml-vllm-open/
├── configs/
│   └── routes/                 # Canonical Mistral Patch/Reuse layer routes
├── profiles/
│   ├── icml_mistral.example.json
│   └── scale_kv_qwen3_4b_to_14b.example.json
├── src/
│   ├── scd_repro/              # Offline pair capture, Reuse/Patch training & strict eval
│   ├── scd_runtime/            # Verified contracts, ICMLBackend, ScaleKVBackend & GPUResidentConsumer
│   ├── scd_vllm/               # vLLM V1 KVConnectors, 4D/5D/TP paged layout & plugin entry point
│   └── scd_vllm_plugin/        # scd-vllm CLI facade, doctor & launch-spec builder
├── scripts/                    # Offline reproduction, A800 generalization & paper scripts
├── examples/                   # Quickstart scripts for official vLLM launch
├── tests/                      # 350+ offline, contract, bitwise-parity, SCALE-KV & plugin unit tests
└── upstream_pr/                # Ready-to-submit PR package for vllm-project/vllm
```

---

## Installation

```bash
# Install directly from GitHub (automatically registers vLLM V1 general_plugins)
pip install "git+https://github.com/drongzzz0/scd-icml.git"

# Or clone for local development & reproduction
git clone https://github.com/drongzzz0/scd-icml.git
cd scd-icml
pip install -e ".[vllm,test]"
```

Run the local CPU verification suite (no GPU required):

```bash
pytest tests -q
```

---

## Serving Quickstart with vLLM V1

### 1. Import Trained SCD-ICML Banks into Verified `safetensors` Assets

```bash
scd-runtime import-assets \
  --profile profiles/icml_mistral.json \
  --input reuse_bank=/path/to/reuse_bank.pt \
  --input patch_ckpt=/path/to/shared_patch.pt \
  --input source_model=/path/to/MistralLite \
  --input source_manifest=/path/to/source_manifest.json \
  --input target_model=/path/to/Mistral-7B-v0.1 \
  --input target_manifest=/path/to/target_manifest.json \
  --trusted-legacy \
  --out ./imported_assets
```

### 2. Same-Worker GPU-Resident Serving (CUDA Graphs Enabled by Default)

```python
import json
from pathlib import Path
from scd_runtime.contracts.types import PrefixContract, profile_from_dict
from scd_runtime.resident_runner import GPUResidentConsumer

profile = profile_from_dict(json.loads(Path("profiles/icml_mistral.json").read_text()))
consumer = GPUResidentConsumer(
    profile,
    "./imported_assets",
    engine_config={
        "model": "/path/to/Mistral-7B-v0.1",
        "model_manifest": "/path/to/target_manifest.json",
        "block_size": 16,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.45,
        "enforce_eager": False,          # CUDA Graphs enabled!
        "memoize_prefix_entries": 64,    # Optional LRU GPU prefix cache for repeated contexts
        "attention_config": {"backend": "FLASH_ATTN"},
    },
)

prefix = PrefixContract(
    tuple(prefix_token_ids),
    0,
    profile.source.tokenizer_sha256,
    profile.source.chat_template_sha256,
)
receipt = consumer.run(
    prefix,
    prompt_token_ids,
    {"max_new_tokens": 32, "temperature": 0.0},
    mode="E",
    import_policy="fullprefix",
    full_prompt_ids=prompt_token_ids,
)
print("Generated tokens:", receipt.generation.token_ids)
print("TTFT (ms):", receipt.metrics["pipeline_first_token_ms"])
consumer.close()
```

### 3. Direct Official `vllm.LLM` / CLI Usage via `SCDConnectorV1`

Once `scd-icml` is installed (`pip install -e .`), `SCDConnectorV1` is automatically registered in `KVConnectorFactory` via `vllm.general_plugins`:

```bash
vllm serve /path/to/Mistral-7B-v0.1 \
  --dtype bfloat16 \
  --block-size 16 \
  --no-enable-chunked-prefill \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"SCDConnectorV1","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"mode":"preloaded","shared_storage_path":"/path/to/scd_storage","cache_device":"cuda"}}'
```

---

## Submitting Upstream PR to `vllm-project/vllm`

See [`upstream_pr/README_SUBMISSION.md`](./upstream_pr/README_SUBMISSION.md) for the verified patch (`scd_connector_v1.patch`), checklist, and DCO sign-off (`git commit -s`) workflow.

---

## License

Released under the [MIT License](./LICENSE). Files inside [`upstream_pr/files/`](./upstream_pr/files/) intended for contribution to `vllm-project/vllm` carry the `Apache-2.0` SPDX license header matching upstream vLLM.
