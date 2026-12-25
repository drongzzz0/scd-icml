"""Worker-memoized preloaded safetensors KV connector for repeated-prefix vLLM serving."""

from __future__ import annotations

import atexit
from collections import OrderedDict
import importlib
import json
import os
import time
import weakref
from pathlib import Path
from typing import Any

_IMPORT_ERROR: Exception | None = None
_CONNECTOR_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
# Linux 6.11 FOLL_PIN guardrail: never single-shot pin host buffers larger than 256 MiB.
_MAX_PIN_MEMORY_BYTES = 256 * 1024 * 1024

try:
    safetensors_torch = importlib.import_module("safetensors.torch")
    base_mod = importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1.base")
    example_mod = importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1.example_connector")
    mla_mod = importlib.import_module("vllm.model_executor.layers.attention.mla_attention")
    attn_mod = importlib.import_module("vllm.v1.attention.backend")
    triton_attn_mod = importlib.import_module("vllm.v1.attention.backends.triton_attn")
    KVConnectorMetadata = base_mod.KVConnectorMetadata
    ExampleConnector = example_mod.ExampleConnector
    ExampleConnectorMetadata = example_mod.ExampleConnectorMetadata
    MLACommonMetadata = mla_mod.MLACommonMetadata
    AttentionMetadata = attn_mod.AttentionMetadata
    TritonAttentionMetadata = triton_attn_mod.TritonAttentionMetadata
except Exception as exc:  # pragma: no cover - exercised only without vLLM.
    _IMPORT_ERROR = exc
    safetensors_torch = None  # type: ignore[assignment]
    KVConnectorMetadata = object  # type: ignore[assignment,misc]
    ExampleConnectorMetadata = object  # type: ignore[assignment,misc]

    class ExampleConnector:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("vLLM is required for SCDPreloadedConnector") from _IMPORT_ERROR

    class MLACommonMetadata:  # type: ignore[no-redef]
        pass

    class TritonAttentionMetadata:  # type: ignore[no-redef]
        pass

    class AttentionMetadata:  # type: ignore[no-redef]
        pass


class SCDPreloadedConnector(ExampleConnector):
    """External vLLM V1 connector that memoizes loaded SCD KV tensors per worker.

    Uses bounded LRU GPU/CPU caching so repeated-prefix batches avoid per-request
    safetensors disk I/O without unbounded VRAM growth.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if _IMPORT_ERROR is not None:  # pragma: no cover
            raise RuntimeError("vLLM is required for SCDPreloadedConnector") from _IMPORT_ERROR
        super().__init__(*args, **kwargs)
        self._scd_cache_device = str(
            self._kv_transfer_config.get_from_extra_config("cache_device", "cuda")
        ).lower()
        self._scd_max_cache_bytes = int(
            self._kv_transfer_config.get_from_extra_config("max_cache_bytes", 2 * 1024**3)
        )
        self._scd_tensor_cache: OrderedDict[str, Any] = OrderedDict()
        self._scd_filename_cache: OrderedDict[tuple[Any, ...], str] = OrderedDict()
        self._scd_max_filename_cache = 4096
        self._scd_cached_bytes = 0
        self._scd_cache_hits = 0
        self._scd_cache_misses = 0
        self._scd_stats_dir = os.environ.get("SCD_PRELOADED_STATS_DIR", "")
        _CONNECTOR_INSTANCES.add(self)
        if self._scd_stats_dir:
            atexit.register(self._write_scd_stats, True)

    def shutdown(self) -> None:
        if self._scd_stats_dir:
            self._write_scd_stats(True)
        self._scd_tensor_cache.clear()
        self._scd_filename_cache.clear()
        self._scd_cached_bytes = 0

    def _resolve_cached_filename(self, layer_name: str, token_ids: Any, mm_hashes: Any) -> str:
        tok_key = token_ids.tobytes() if hasattr(token_ids, "tobytes") else tuple(token_ids)
        mm_key = tuple(mm_hashes) if mm_hashes else ()
        key = (layer_name, tok_key, mm_key)
        cached = self._scd_filename_cache.get(key)
        if cached is not None:
            self._scd_filename_cache.move_to_end(key)
            return cached
        filename = self._generate_filename_debug(layer_name, token_ids, mm_hashes)
        if len(self._scd_filename_cache) >= self._scd_max_filename_cache:
            self._scd_filename_cache.popitem(last=False)
        self._scd_filename_cache[key] = filename
        return filename

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        """Load cached KV tensors into vLLM's paged KV buffer."""
        import torch

        def _cpu_block_ids_if_full_sequential(slot_mapping: Any, block_size: int) -> list[int] | None:
            if not isinstance(slot_mapping, torch.Tensor) or slot_mapping.device.type != "cpu" or slot_mapping.ndim != 1:
                return None
            n = int(slot_mapping.numel())
            if n == 0 or n % block_size != 0:
                return None
            vals = slot_mapping.tolist()
            block_ids: list[int] = []
            for base in range(0, n, block_size):
                first = vals[base]
                if first < 0 or first % block_size != 0:
                    return None
                for off in range(1, block_size):
                    if vals[base + off] != first + off:
                        return None
                block_ids.append(first // block_size)
            return block_ids

        def inject_kv_into_layer(
            dst_kv_cache_layer: Any,
            src_kv_cache: Any,
            slot_mapping: Any,
            attn_metadata: AttentionMetadata,
        ) -> None:
            dst_kv_cache_layer_shape = dst_kv_cache_layer.shape
            if isinstance(attn_metadata, MLACommonMetadata):
                num_pages = dst_kv_cache_layer_shape[0]
                page_size = dst_kv_cache_layer_shape[1]
                dst_kv_cache_layer = dst_kv_cache_layer.reshape(num_pages * page_size, -1)
                dst_kv_cache_layer[slot_mapping, ...] = src_kv_cache
            elif isinstance(attn_metadata, TritonAttentionMetadata):
                blk_ids = _cpu_block_ids_if_full_sequential(slot_mapping, self._block_size)
                if (
                    blk_ids is not None
                    and src_kv_cache.ndim == 3
                    and dst_kv_cache_layer.ndim == 4
                    and src_kv_cache.shape[1] == dst_kv_cache_layer.shape[1]
                    and src_kv_cache.shape[2] == dst_kv_cache_layer.shape[3]
                ):
                    idx = torch.tensor(blk_ids, dtype=torch.int64, device=dst_kv_cache_layer.device)
                    paged = src_kv_cache.reshape(len(blk_ids), self._block_size, src_kv_cache.shape[1], -1).transpose(1, 2).contiguous()
                    dst_kv_cache_layer.index_copy_(0, idx, paged)
                else:
                    block_idxs = slot_mapping // self._block_size
                    offsets = slot_mapping % self._block_size
                    dst_kv_cache_layer[block_idxs, :, offsets] = src_kv_cache
            else:
                num_pages = dst_kv_cache_layer_shape[1]
                page_size = dst_kv_cache_layer_shape[2]
                blk_ids = _cpu_block_ids_if_full_sequential(slot_mapping, page_size)
                tail_elems = 1
                for dim in dst_kv_cache_layer_shape[3:]:
                    tail_elems *= int(dim)
                if (
                    blk_ids is not None
                    and dst_kv_cache_layer_shape[0] == 2
                    and src_kv_cache.shape[0] == 2
                    and src_kv_cache.numel() == 2 * len(blk_ids) * page_size * tail_elems
                ):
                    idx = torch.tensor(blk_ids, dtype=torch.int64, device=dst_kv_cache_layer.device)
                    paged = src_kv_cache.reshape(2, len(blk_ids), page_size, *dst_kv_cache_layer_shape[3:])
                    dst_kv_cache_layer.index_copy_(1, idx, paged)
                else:
                    dst_flat = dst_kv_cache_layer.reshape(2, num_pages * page_size, -1)
                    dst_flat[:, slot_mapping, ...] = src_kv_cache

        metadata: KVConnectorMetadata = self._get_connector_metadata()
        assert isinstance(metadata, ExampleConnectorMetadata)

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        for request in metadata.requests:
            if request.is_store:
                continue
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]
                kv_cache_attr = getattr(layer, "kv_cache", None)
                if kv_cache_attr is None:
                    continue

                kv_cache_layer = kv_cache_attr[forward_context.virtual_engine]
                filename = self._resolve_cached_filename(
                    layer_name, request.token_ids, request.mm_hashes
                )
                kv_cache = self._load_scd_kv(filename, kv_cache_layer.device)
                if isinstance(attn_metadata, dict):
                    inject_kv_into_layer(
                        kv_cache_layer,
                        kv_cache,
                        request.slot_mapping,
                        attn_metadata[layer_name],
                    )

    def _load_scd_kv(self, filename: str, target_device: Any) -> Any:
        cached = self._scd_tensor_cache.get(filename)
        if cached is None:
            tensor = safetensors_torch.load_file(filename)["kv_cache"]  # type: ignore[union-attr]
            if self._scd_cache_device in {"cuda", "gpu"}:
                tensor = tensor.to(device=target_device, non_blocking=True)
            elif (
                getattr(target_device, "type", None) == "cuda"
                and getattr(tensor, "device", None) is not None
                and tensor.device.type == "cpu"
                and hasattr(tensor, "pin_memory")
                and 0 < _tensor_nbytes(tensor) <= _MAX_PIN_MEMORY_BYTES
            ):
                tensor = tensor.pin_memory()
            nbytes = _tensor_nbytes(tensor)
            if self._scd_max_cache_bytes > 0 and nbytes <= self._scd_max_cache_bytes:
                while (
                    self._scd_tensor_cache
                    and self._scd_cached_bytes + nbytes > self._scd_max_cache_bytes
                ):
                    _, evicted = self._scd_tensor_cache.popitem(last=False)
                    self._scd_cached_bytes -= _tensor_nbytes(evicted)
                self._scd_tensor_cache[filename] = tensor
                self._scd_cached_bytes += nbytes
            self._scd_cache_misses += 1
            cached = tensor
        else:
            self._scd_tensor_cache.move_to_end(filename)
            self._scd_cache_hits += 1
        if self._scd_stats_dir:
            self._maybe_write_scd_stats()

        if getattr(cached, "device", None) != target_device:
            return cached.to(device=target_device, non_blocking=True)
        return cached

    def _maybe_write_scd_stats(self) -> None:
        if not self._scd_stats_dir:
            return
        total = self._scd_cache_hits + self._scd_cache_misses
        if total <= 1 or total % 1024 == 0:
            self._write_scd_stats(False)

    def _write_scd_stats(self, final: bool = False) -> None:
        if not self._scd_stats_dir:
            return
        stats_dir = Path(self._scd_stats_dir)
        stats_dir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        payload = {
            "connector": "SCDPreloadedConnector",
            "pid": pid,
            "cache_device": self._scd_cache_device,
            "cache_hits": int(self._scd_cache_hits),
            "cache_misses": int(self._scd_cache_misses),
            "cached_files": int(len(self._scd_tensor_cache)),
            "cached_bytes": int(self._scd_cached_bytes),
            "final": bool(final),
            "timestamp_unix": time.time(),
        }
        target = stats_dir / f"scd_preloaded_connector_{pid}.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)


def _tensor_nbytes(tensor: Any) -> int:
    try:
        return int(tensor.numel()) * int(tensor.element_size())
    except Exception:
        return 0


def flush_scd_preloaded_connector_stats(final: bool = False) -> int:
    """Flush stats for live connector instances in this process."""
    flushed = 0
    for instance in list(_CONNECTOR_INSTANCES):
        instance._write_scd_stats(final)
        flushed += 1
    return flushed
