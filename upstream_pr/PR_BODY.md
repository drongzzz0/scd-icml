## Purpose

Add **`SCDConnectorV1`**, a thin V1 `KVConnectorBase_V1` wrapper for **[Semantic Cache Distillation (`scd-icml`)](https://github.com/drongzzz0/scd-icml)** cross-model KV cache transfer, following the same lazy third-party adapter delegation pattern as `LMCacheConnectorV1` and `FlexKVConnectorV1`.

Unlike homogeneous KV connectors that require identical producer and consumer model architectures, `SCDConnectorV1` supports both:
- **Same-scale / cross-RoPE-`theta` / base-to-instruct transfer (`icml_reuse_patch`)**: Transfers prefixes across models such as `MistralLite <-> Mistral-7B-v0.1`, `Qwen2.5-7B -> Qwen2.5-7B-Instruct`, `Llama-3.1-8B -> Llama-3.1-8B-Instruct`, and `Qwen3-1.7B -> GrayLine-Qwen3-1.7B-BETA` via Split-Half pre-RoPE **Layerwise Reuse** + **Learned Shared-Residual Patch** (`icml-v4-split-half-rope` FP32 and `icml-v5-split-half-bf16` BF16 Tensor-Core fused).
- **Heterogeneous small-to-large cross-size transfer (`scale_kv_v1`, SCALE-KV)**: Transfers prefixes from a smaller prefill model into a larger target decode model (e.g., `Qwen3-4B (36L) -> Qwen3-14B (40L)`) via ridge affine K + rank-`r` SiLU residual + frozen QR V basis/decoder/readout (`scale-kv-v1-exact` bitwise parity and `scale-kv-v1-bf16` pre-fused `R + W_ro` BF16 Tensor-Core mode, with optional native vLLM LoRA reader).

### Design Highlights

- **Zero core / hot-path intrusion**: No changes to `ModelRunner`, `Attention`, `Scheduler`, or `ForwardContext`. When `SCDConnectorV1` is unused, zero modules are imported (`KVConnectorFactory.register_connector` is lazy).
- **Thin delegator (`vllm/distributed/kv_transfer/kv_connector/v1/scd_connector.py`)**: Lazily imports `scd_vllm.vllm_v1_adapter.SCDConnectorV1Impl` from the external `scd-icml` package and delegates all V1 scheduler and worker lifecycle hooks (including `unregister_kv_caches`, `get_transfer_results`, `get_block_ids_with_load_errors`, `update_connector_output`, `take_events`, and `shutdown`).
- **CUDA-Graph compatible (`enforce_eager=False`)**: Installs zero target model forward hooks (`reader.kind="none"`); KV blocks are written via stream-ordered paged scatter across **4D**, **5D FA2/FA3 (`[2, blocks, B, H, D]`)**, and **5D FlashInfer (`[blocks, 2, B, H, D]`)** KV cache layouts, BF16/FP16 dtypes, and `TP > 1` KV head slicing inside `start_load_kv` prior to target CUDA-graph replay.
- **Supports three transport modes via `kv_connector_extra_config["mode"]`**:
  - `"resident"`: Zero-copy same-worker GPU conversion + stream-ordered paged KV scatter + zero-clone shared-prefix batch deduplication.
  - `"file"`: Lease-bound `safetensors` artifact store for disaggregated producer/consumer processes.
  - `"preloaded"`: Bounded LRU GPU-memoized static prefix serving (with Linux 6.11 `FOLL_PIN` `<= 256 MiB` pinned-buffer guardrail).

## Test Plan

1. **Upstream unit tests (no `scd-icml` dependency required in CI)**:
   ```bash
   pytest tests/v1/kv_connector/unit/test_scd_connector_v1.py -q
   ```
   Verifies `KVConnectorFactory` registration, clear `ImportError` guidance when `scd-icml` is absent, and full V1 scheduler/worker method delegation (including `unregister_kv_caches`, `get_transfer_results`, `get_block_ids_with_load_errors`, `update_connector_output`, `take_events`, and `shutdown`).
2. **External `scd-icml` suite (350+ unit tests)**: Covers `icml_reuse_patch` (`v1..v5`), `scale_kv_v1` (bitwise `fast_convert.py` parity + BF16 fused mode + `legacy_format="scale_kv_v1"` import), 4D/5D/FP16/`TP>1` paged scatter, zero-clone batch dedup, and `vllm.general_plugins` registration.
3. **End-to-end GPU verification (`NVIDIA A800-SXM4-80GB`, FlashAttention-2, `enforce_eager=False` with CUDA Graphs)**:
   - **v2 Kernel & Scatter Speedup (`Mistral-7B` 32L geometry)**: `icml-v5-split-half-bf16` matches `v4 FP32` (`cosine = 0.999998`, `rel_l2 = 0.0038`) with **`6.85x–7.12x`** faster `k=20` conversion (`514.25 ms -> 72.21 ms` at `N=3584`) and **`38.2x–43.5x`** faster `k=0` pure Reuse (`514.25 ms -> 11.83 ms` at `N=3584`); zero-clone `B=16, N=2048` batch scatter cuts peak extra VRAM from `4,352 MB -> 256 MB` (`1.97x` faster on 4D, `1.29x` faster on 5D FA2).
   - **4-Family Zero-Fallback Generalization**: Split-Half pre-RoPE + `float64` moment centering + `llama3` piecewise RoPE verified across Mistral forward/reverse, Qwen2.5-7B, Llama-3.1-8B, and Qwen3-1.7B (`14.6x` lower Key MSE on MistralLite->Mistral-7B, `99.2%` Oracle retention on Qwen2.5-7B-Instruct, `410x` lower `N=3584` PPL on reverse Mistral-7B->MistralLite).
   - **Single-request prefix scaling (`512 -> 3584` tokens, `import_policy="fullprefix"`, 16-token greedy generation)**: Up to **`5.13x` H-mode TTFT speedup** (`253.79 ms -> 49.45 ms` at 3584 tokens) and **`1.80x`** 16-token completion speedup (`488.57 ms -> 271.85 ms`) over native APC-off prefill.
   - **Shared-prefix continuous batching (`2048` prefix tokens, `32` generated tokens, `B=16`, median of 3 trials)**: **`2.82x` end-to-end batch wall-time speedup cold** (`2669.3 ms -> 945.6 ms` vs native APC-off, including producer prefill + cross-model KV conversion) and **`3.02x` warm** (`2669.3 ms -> 884.4 ms`, **`6.49x`** lower mean TTFT: `2117.0 ms -> 326.1 ms` vs native APC-off; same-model native APC warm/cold baselines are reported side-by-side in the `scd-icml` README).

## Checklist

- [x] SPDX-License-Identifier headers included on all new files
- [x] Lazy registration in `KVConnectorFactory` (zero import cost when unused)
- [x] Unit tests pass without third-party package installed
- [x] Documentation added to `docs/features/disagg_prefill.md` and `examples/disaggregated/scd_connector/`
