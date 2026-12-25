from __future__ import annotations

from typing import Any
import torch
from scd_runtime.errors import UnsupportedProfile

LAYOUT_4D_BHBD = '4d_bhbd'      # [num_blocks, H_local, block_size, 2*D]
LAYOUT_5D_2NBHD = '5d_2nbhd'    # [2, num_blocks, block_size, H_local, D] (vLLM FA2/FA3 default)
LAYOUT_5D_N2BHD = '5d_n2bhd'    # [num_blocks, 2, block_size, H_local, D] (vLLM FlashInfer)
SUPPORTED_KV_DTYPES = (torch.bfloat16, torch.float16)


def detect_kv_layout(
    tensor: torch.Tensor,
    *,
    num_kv_heads: int,
    block_size: int,
    head_dim: int,
    tp_size: int = 1,
    allow_fp16: bool = False,
) -> tuple[str, int, int]:
    """Identify supported 4D/5D vLLM V1 paged KV cache layouts.

    Returns ``(layout_kind, num_blocks, local_kv_heads)``.
    """
    if not isinstance(tensor, torch.Tensor):
        raise UnsupportedProfile('registered KV cache must be a torch.Tensor')
    allowed_dtypes = SUPPORTED_KV_DTYPES if allow_fp16 else (torch.bfloat16,)
    if tensor.dtype not in allowed_dtypes:
        raise UnsupportedProfile(f'unsupported KV cache dtype: {tensor.dtype}')
    if tensor.device.type not in ('cpu', 'cuda'):
        raise UnsupportedProfile(f'unsupported KV cache device: {tensor.device}')
    if tp_size < 1 or num_kv_heads % tp_size != 0:
        raise UnsupportedProfile(f'num_kv_heads={num_kv_heads} not divisible by tp_size={tp_size}')
    h_local = num_kv_heads // tp_size
    if tensor.ndim == 4 and tensor.shape[0] >= 1 and tuple(tensor.shape[1:]) == (h_local, block_size, 2 * head_dim):
        return LAYOUT_4D_BHBD, int(tensor.shape[0]), h_local
    if (
        tensor.ndim == 5
        and tensor.shape[0] == 2
        and tensor.shape[1] >= 1
        and tuple(tensor.shape[2:]) == (block_size, h_local, head_dim)
    ):
        return LAYOUT_5D_2NBHD, int(tensor.shape[1]), h_local
    if (
        tensor.ndim == 5
        and tensor.shape[0] >= 1
        and tensor.shape[1] == 2
        and tuple(tensor.shape[2:]) == (block_size, h_local, head_dim)
    ):
        return LAYOUT_5D_N2BHD, int(tensor.shape[0]), h_local
    raise UnsupportedProfile('registered KV layout/dtype/device differs from manager blocks')


def _resolve_tp_head_slice(total_heads: int, local_heads: int, tp_rank: int, tp_size: int) -> slice:
    if tp_size < 1 or not 0 <= tp_rank < tp_size or total_heads != local_heads * tp_size:
        raise UnsupportedProfile(f'invalid TP head slice: total={total_heads} local={local_heads} rank={tp_rank}/{tp_size}')
    if tp_size == 1:
        return slice(None)
    start = tp_rank * local_heads
    return slice(start, start + local_heads)


def write_layer(dst, kv, slots, capability, *, tp_rank: int = 0, tp_size: int = 1, allow_fp16: bool = False):
    k, v = kv
    n = slots.numel()
    h_total = k.shape[1]
    d = k.shape[-1]
    B = capability.block_size
    if k.shape != v.shape or k.ndim != 4 or k.shape[0] != 1 or k.shape[2] < n:
        raise UnsupportedProfile('invalid logical KV')
    layout_kind, num_blocks, h_local = detect_kv_layout(
        dst,
        num_kv_heads=h_total,
        block_size=B,
        head_dim=d,
        tp_size=tp_size,
        allow_fp16=allow_fp16,
    )
    if (slots.ndim != 1 or slots.dtype != torch.int64 or n == 0
            or bool((slots < 0).any()) or bool((slots >= num_blocks * B).any())
            or slots.unique().numel() != n):
        raise UnsupportedProfile('invalid or repeated cache slots')
    h_slice = _resolve_tp_head_slice(h_total, h_local, tp_rank, tp_size)
    indices = slots.to(dst.device)
    blocks = indices // B
    offsets = indices % B
    k_src = k[0, h_slice, :n].transpose(0, 1).to(dst.device, dtype=dst.dtype)  # [n, H_local, D]
    v_src = v[0, h_slice, :n].transpose(0, 1).to(dst.device, dtype=dst.dtype)
    if layout_kind == LAYOUT_4D_BHBD:
        dst[blocks, :, offsets] = torch.cat((k_src, v_src), dim=-1)
    elif layout_kind == LAYOUT_5D_2NBHD:
        dst[0, blocks, offsets] = k_src
        dst[1, blocks, offsets] = v_src
    else:
        dst[blocks, 0, offsets] = k_src
        dst[blocks, 1, offsets] = v_src


def prepare_layer_writer(destinations, slots, capability):
    """Private synchronous resident writer; validate/upload one CPU slot map."""
    B = capability.block_size
    if (not isinstance(destinations, dict) or not destinations or type(B) is not int or B < 1
            or not isinstance(slots, torch.Tensor) or slots.device.type != 'cpu'
            or slots.ndim != 1 or slots.dtype != torch.int64 or slots.numel() == 0):
        raise UnsupportedProfile('requires private CPU int64 resident slots and destinations')
    first = next(iter(destinations.values()))
    if (not isinstance(first, torch.Tensor) or first.ndim != 4 or first.shape[0] < 1
            or first.shape[1] < 1 or first.shape[2] != B or first.shape[3] < 2
            or first.shape[3] % 2 or first.dtype != torch.bfloat16):
        raise UnsupportedProfile('invalid resident destination geometry')

    def layout(t):
        return (id(t), t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)

    if any(not isinstance(t, torch.Tensor) or t.shape != first.shape or t.dtype != first.dtype
           or t.device != first.device for t in destinations.values()):
        raise UnsupportedProfile('resident destinations must share geometry/device/dtype')
    approved = {id(t): layout(t) for t in destinations.values()}
    values = tuple(slots.tolist())
    n = len(values)
    if len(set(values)) != n or min(values) < 0 or max(values) >= first.shape[0] * B:
        raise UnsupportedProfile('invalid or repeated cache slots')
    try:
        version = slots._version
    except RuntimeError as exc:
        raise UnsupportedProfile('normal versioned CPU slots required') from exc
    with torch.inference_mode(False), torch.no_grad():
        indices = slots.to(first.device)
        blocks = indices // B
        offsets = indices % B

    def write(dst, kv, actual_slots, actual_capability):
        if (actual_slots is not slots or actual_capability is not capability or slots._version != version
                or not isinstance(dst, torch.Tensor) or approved.get(id(dst)) != layout(dst)):
            raise UnsupportedProfile('prepared resident slots or destination changed')
        k, v = kv
        h = dst.shape[1]
        d = dst.shape[-1] // 2
        if (k.shape != v.shape or k.ndim != 4 or k.shape[0] != 1 or k.shape[1] != h
                or k.shape[2] < n or k.shape[3] != d or k.dtype != torch.bfloat16
                or v.dtype != k.dtype or k.device != dst.device or v.device != dst.device):
            raise UnsupportedProfile('invalid prepared resident logical KV')
        payload = torch.cat((k[0, :, :n].transpose(0, 1), v[0, :, :n].transpose(0, 1)), dim=-1)
        dst[blocks, :, offsets] = payload

    return write


def _extract_block_schedule(slots_seq: list[int] | tuple[int, ...], block_size: int, max_blocks: int):
    """Detect standard vLLM block-sequential slot maps for page-level index_copy_.

    Returns (is_block_sequential, full_block_ids, tail_block_id, rem).
    Validates bounds and uniqueness on CPU in O(n) without GPU syncs.
    """
    n = len(slots_seq)
    if n == 0:
        raise UnsupportedProfile('empty slot sequence')
    max_slot = max_blocks * block_size
    if len(set(slots_seq)) != n or min(slots_seq) < 0 or max(slots_seq) >= max_slot:
        raise UnsupportedProfile('invalid or repeated cache slots')

    full_blocks = n // block_size
    rem = n % block_size
    full_block_ids = []
    for b_idx in range(full_blocks):
        base_pos = b_idx * block_size
        first_slot = slots_seq[base_pos]
        if first_slot % block_size != 0:
            return False, (), None, 0
        blk_id = first_slot // block_size
        for off in range(1, block_size):
            if slots_seq[base_pos + off] != first_slot + off:
                return False, (), None, 0
        full_block_ids.append(blk_id)

    tail_blk_id = None
    if rem > 0:
        base_pos = full_blocks * block_size
        first_slot = slots_seq[base_pos]
        if first_slot % block_size != 0:
            return False, (), None, 0
        tail_blk_id = first_slot // block_size
        for off in range(1, rem):
            if slots_seq[base_pos + off] != first_slot + off:
                return False, (), None, 0

    return True, tuple(full_block_ids), tail_blk_id, rem


def write_packed_layers_fast(
    destinations: dict[int, torch.Tensor],
    packed_kv: torch.Tensor,
    slots_seq,
    capability,
    *,
    paged_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    allow_fp16: bool = False,
) -> None:
    """Scatter [L, N_cap, H_total, 2*D] packed KV directly into vLLM paged cache.

    Supports standardized 4D ``[blocks, H, B, 2D]`` as well as upstream vLLM V1
    5D FlashAttention ``[2, blocks, B, H, D]`` and FlashInfer ``[blocks, 2, B, H, D]``
    layouts, BF16/FP16 destination dtypes, and rank-local ``TP > 1`` KV head slicing.

    Uses page-aligned ``index_copy_`` for complete blocks and direct slice copy for
    a partial tail block (zero per-layer ``torch.cat``, zero 2D advanced indexing
    when block-sequential, and zero host-blocking synchronize).
    """
    B = capability.block_size
    if not isinstance(destinations, dict) or not destinations or type(B) is not int or B < 1:
        raise UnsupportedProfile('invalid destinations or block_size')
    L = len(destinations)
    first = destinations[0]
    if not isinstance(packed_kv, torch.Tensor) or packed_kv.ndim != 4 or packed_kv.shape[0] != L:
        raise UnsupportedProfile('packed KV geometry/dtype/device differs from destination cache')
    H_total = int(packed_kv.shape[2])
    two_d = int(packed_kv.shape[3])
    if two_d % 2 != 0:
        raise UnsupportedProfile('packed KV last dim must be 2*head_dim')
    D = two_d // 2
    layout_kind, num_blocks, H_local = detect_kv_layout(
        first,
        num_kv_heads=H_total,
        block_size=B,
        head_dim=D,
        tp_size=tp_size,
        allow_fp16=allow_fp16,
    )
    slots_list = list(slots_seq)
    n = len(slots_list)
    if (packed_kv.shape[1] < n or packed_kv.dtype not in SUPPORTED_KV_DTYPES
            or packed_kv.device != first.device):
        raise UnsupportedProfile('packed KV geometry/dtype/device differs from destination cache')

    h_slice = _resolve_tp_head_slice(H_total, H_local, tp_rank, tp_size)
    is_seq, full_blk_ids, tail_blk_id, rem = _extract_block_schedule(slots_list, B, num_blocks)
    dev = first.device
    dst_dtype = first.dtype

    def _slice_cast(tensor: torch.Tensor) -> torch.Tensor:
        out = tensor if tp_size == 1 else tensor[:, :, h_slice, :]
        return out if out.dtype == dst_dtype else out.to(dtype=dst_dtype)

    with torch.no_grad():
        if is_seq:
            full_tokens = len(full_blk_ids) * B
            if full_blk_ids:
                blk_idx_t = torch.tensor(full_blk_ids, dtype=torch.int64, device=dev)
                cache_key = None
                paged_src = None
                if paged_cache is not None:
                    try:
                        cache_key = (id(packed_kv), packed_kv._version, full_tokens, B, layout_kind, tp_rank, tp_size, dst_dtype)
                        paged_src = paged_cache.get(cache_key)
                    except RuntimeError:
                        cache_key = None
                if paged_src is None:
                    src_full = _slice_cast(packed_kv[:, :full_tokens, :, :])
                    if layout_kind == LAYOUT_4D_BHBD:
                        # [L, full_blocks, B, H_local, 2D] -> [L, full_blocks, H_local, B, 2D]
                        paged_src = src_full.reshape(L, len(full_blk_ids), B, H_local, two_d).transpose(2, 3).contiguous()
                    elif layout_kind == LAYOUT_5D_2NBHD:
                        # [L, full_blocks, B, H_local, 2, D] -> [L, 2, full_blocks, B, H_local, D]
                        paged_src = src_full.reshape(L, len(full_blk_ids), B, H_local, 2, D).permute(0, 4, 1, 2, 3, 5).contiguous()
                    else:
                        # [L, full_blocks, B, H_local, 2, D] -> [L, full_blocks, 2, B, H_local, D]
                        paged_src = src_full.reshape(L, len(full_blk_ids), B, H_local, 2, D).permute(0, 1, 4, 2, 3, 5).contiguous()
                    if paged_cache is not None and cache_key is not None:
                        paged_cache[cache_key] = paged_src
                if layout_kind == LAYOUT_4D_BHBD:
                    for layer in range(L):
                        destinations[layer].index_copy_(0, blk_idx_t, paged_src[layer])
                elif layout_kind == LAYOUT_5D_2NBHD:
                    for layer in range(L):
                        destinations[layer].index_copy_(1, blk_idx_t, paged_src[layer])
                else:
                    for layer in range(L):
                        destinations[layer].index_copy_(0, blk_idx_t, paged_src[layer])
            if rem > 0 and tail_blk_id is not None:
                src_tail = _slice_cast(packed_kv[:, full_tokens:n, :, :])
                if layout_kind == LAYOUT_4D_BHBD:
                    tail_src = src_tail.transpose(1, 2)
                    for layer in range(L):
                        destinations[layer][tail_blk_id, :, :rem, :].copy_(tail_src[layer])
                elif layout_kind == LAYOUT_5D_2NBHD:
                    tail_src = src_tail.reshape(L, rem, H_local, 2, D).permute(0, 3, 1, 2, 4)
                    for layer in range(L):
                        destinations[layer][:, tail_blk_id, :rem, :, :].copy_(tail_src[layer])
                else:
                    tail_src = src_tail.reshape(L, rem, H_local, 2, D).permute(0, 3, 1, 2, 4)
                    for layer in range(L):
                        destinations[layer][tail_blk_id, :, :rem, :, :].copy_(tail_src[layer])
        else:
            indices = torch.tensor(slots_list, dtype=torch.int64, device=dev)
            blocks = indices // B
            offsets = indices % B
            src_all = _slice_cast(packed_kv[:, :n, :, :])
            if layout_kind == LAYOUT_4D_BHBD:
                for layer in range(L):
                    destinations[layer][blocks, :, offsets] = src_all[layer]
            elif layout_kind == LAYOUT_5D_2NBHD:
                src_kv = src_all.reshape(L, n, H_local, 2, D)
                for layer in range(L):
                    destinations[layer][0, blocks, offsets] = src_kv[layer, :, :, 0, :]
                    destinations[layer][1, blocks, offsets] = src_kv[layer, :, :, 1, :]
            else:
                src_kv = src_all.reshape(L, n, H_local, 2, D)
                for layer in range(L):
                    destinations[layer][blocks, 0, offsets] = src_kv[layer, :, :, 0, :]
                    destinations[layer][blocks, 1, offsets] = src_kv[layer, :, :, 1, :]
