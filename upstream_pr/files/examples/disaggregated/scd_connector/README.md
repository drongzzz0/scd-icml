# SCDConnectorV1: Cross-Model Semantic Cache Distillation KV Transfer

`SCDConnectorV1` connects [Semantic Cache Distillation (`scd-icml`)](https://github.com/drongzzz0/scd-icml) to vLLM's V1 `KVConnectorBase_V1` interface.

Unlike homogeneous KV cache connectors that require identical producer and consumer model architectures, `SCDConnectorV1` transfers prefix context across models in two supported converter modes:

- **`icml_reuse_patch` (SCD v2)**: Same-scale / cross-RoPE-`theta` / base-to-instruct transfer (e.g., `MistralLite <-> Mistral-7B-v0.1`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Qwen3-1.7B`) via Split-Half pre-RoPE **Layerwise Reuse** + **Learned Shared-Residual Patch**.
- **`scale_kv_v1` (SCALE-KV)**: Heterogeneous small-to-large cross-size prefill-to-decode transfer (e.g., `Qwen3-4B -> Qwen3-14B`) via ridge affine K + rank-`r` SiLU residual + frozen QR V basis/decoder/readout.

## Installation

```bash
pip install "git+https://github.com/drongzzz0/scd-icml.git"
```

## Supported Transport Modes

`SCDConnectorV1` delegates to `scd_vllm.vllm_v1_adapter.SCDConnectorV1Impl` and supports three transport modes via `kv_connector_extra_config`:

1. **`resident` (`mode: "resident"`)**: Zero-copy same-worker GPU conversion + stream-ordered paged KV scatter (`enforce_eager=False` CUDA graphs supported).
2. **`file` (`mode: "file"`)**: Lease-verified `safetensors` artifact store for disaggregated producer/consumer processes.
3. **`preloaded` (`mode: "preloaded"`)**: Bounded LRU GPU-memoized static prefix serving compatible with `ExampleConnector` storage.

## Quick Example

```bash
python examples/disaggregated/scd_connector/cross_model_kv_handoff.py \
  --profile /path/to/profile.json \
  --assets /path/to/imported_assets \
  --target-model /path/to/Mistral-7B-v0.1 \
  --target-manifest /path/to/model_manifest.json \
  --prefix-ids /path/to/prefix_ids.json \
  --prompt-ids /path/to/prompt_ids.json
```
