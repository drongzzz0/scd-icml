"""Regression tests for Split-Half RoPE fix, v4 runtime/import contracts, and zero-clone batch sharing."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scd_repro.pipeline import load_reuse_weights, save_reuse_weights
from scd_repro.reuse import ReuseGroupWeights, ReuseWeights
from scd_repro.rope import (
    ROPE_LAYOUT_INTERLEAVED,
    ROPE_LAYOUT_SPLIT_HALF,
    RopeSpec,
    apply_rope,
    build_rope_cache,
    de_rope_k_torch,
    invert_rope,
    re_rope_k_torch,
    remap_rope_k_torch,
)
from scd_runtime.assets.formats import normalize_icml
from scd_runtime.contracts.identity import profile_fingerprint
from scd_runtime.contracts.types import EngineCapability, MethodAssets, SourceState
from scd_runtime.errors import ArtifactCorrupt, UnsupportedProfile
from scd_runtime.methods.icml.backend import ICMLBackend
from scd_runtime.methods.icml.reuse import (
    NATIVE_ROPE_NUMERIC_VERSION,
    SPLIT_HALF_ROPE_NUMERIC_VERSION,
)
from scd_runtime.providers.hf.projections import TargetProjectionProvider
from scd_runtime.transport.resident import ResidentRegistry
from scd_vllm.layout import write_layer
from test_compiled_icml_bitwise_parity import _build_mistral_like_fixture


def _hf_apply_key_rope(k_pre: torch.Tensor, theta: float) -> torch.Tensor:
    from transformers import MistralConfig
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding, apply_rotary_pos_emb

    seq_len = int(k_pre.shape[2])
    head_dim = int(k_pre.shape[3])
    cfg = MistralConfig(
        hidden_size=head_dim * 4,
        num_attention_heads=4,
        num_key_value_heads=int(k_pre.shape[1]),
        head_dim=head_dim,
        rope_theta=float(theta),
    )
    rotary = MistralRotaryEmbedding(cfg)
    cos, sin = rotary(k_pre, torch.arange(seq_len).unsqueeze(0))
    _, k_rot = apply_rotary_pos_emb(k_pre, k_pre, cos, sin)
    return k_rot


def test_scd_repro_rope_defaults_to_split_half_and_matches_hf_mistral_exact():
    torch.manual_seed(2026)
    H, T, D = 4, 64, 128
    k_pre = torch.randn(1, H, T, D, dtype=torch.float32)

    k_src = _hf_apply_key_rope(k_pre, theta=1_000_000.0)
    k_dst_true = _hf_apply_key_rope(k_pre, theta=10_000.0)

    spec_src = RopeSpec(rope_theta=1_000_000.0, head_dim=D, rotary_dim=D)
    spec_dst = RopeSpec(rope_theta=10_000.0, head_dim=D, rotary_dim=D)
    assert spec_src.layout == ROPE_LAYOUT_SPLIT_HALF

    # deRoPE recovers pre-RoPE exactly, reRoPE restores target, and cross-theta remap matches HF target RoPE
    k_deroped = de_rope_k_torch(k_src, spec_src)
    assert torch.allclose(k_deroped, k_pre, atol=1e-5, rtol=1e-5)
    assert torch.allclose(re_rope_k_torch(k_deroped, spec_dst), k_dst_true, atol=1e-5, rtol=1e-5)

    k_remapped = remap_rope_k_torch(k_src, spec_src, spec_dst)
    rel_l2 = float(torch.linalg.norm(k_remapped - k_dst_true) / torch.linalg.norm(k_dst_true))
    assert rel_l2 < 1e-5

    # Contrast: legacy interleaved layout fails catastrophically on cross-theta HF keys
    k_legacy = remap_rope_k_torch(
        k_src,
        spec_src.with_layout(ROPE_LAYOUT_INTERLEAVED),
        spec_dst.with_layout(ROPE_LAYOUT_INTERLEAVED),
    )
    legacy_rel_l2 = float(torch.linalg.norm(k_legacy - k_dst_true) / torch.linalg.norm(k_dst_true))
    assert legacy_rel_l2 > 1.0

    # NumPy path also matches Split-Half round-trip
    cos_np, sin_np = build_rope_cache(T, D, base=10_000.0)
    k_np_rot = apply_rope(k_pre.numpy(), cos_np, sin_np)
    assert np.allclose(k_np_rot, k_dst_true.numpy(), atol=1e-5, rtol=1e-5)
    assert np.allclose(invert_rope(k_np_rot, cos_np, sin_np), k_pre.numpy(), atol=1e-5, rtol=1e-5)


def test_reuse_weights_meta_tracks_rope_layout_and_autodetects_legacy(tmp_path):
    row = ReuseGroupWeights(
        enc_k=torch.eye(4),
        dec_k_b=torch.eye(4),
        enc_v=torch.eye(4),
        dec_v_b=torch.eye(4),
    )
    weights = ReuseWeights(group_size=1, rank=4, num_layers=1, num_groups=1, weights={0: row})
    assert weights.rope_layout == ROPE_LAYOUT_SPLIT_HALF

    new_dir = tmp_path / "new_reuse"
    save_reuse_weights(new_dir, weights, extra_meta={"head_dim": 4})
    loaded_new, meta_new = load_reuse_weights(new_dir)
    assert meta_new["rope_layout"] == ROPE_LAYOUT_SPLIT_HALF
    assert loaded_new.rope_layout == ROPE_LAYOUT_SPLIT_HALF

    # Remove rope_layout to simulate a pre-fix legacy checkpoint on disk
    import json

    meta_path = new_dir / "meta.json"
    legacy_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    legacy_meta.pop("rope_layout")
    meta_path.write_text(json.dumps(legacy_meta), encoding="utf-8")

    loaded_legacy, _ = load_reuse_weights(new_dir)
    assert loaded_legacy.rope_layout == ROPE_LAYOUT_INTERLEAVED

    with pytest.raises(ValueError, match="RoPE"):
        RopeSpec(rope_theta=10_000.0, head_dim=128, rotary_dim=128, layout="invalid")


@pytest.mark.parametrize("seq_len", [1, 16, 48])
def test_icml_v4_split_half_compiled_is_bitwise_identical_to_reference(seq_len):
    profile, prefix, state, assets, projections_ref = _build_mistral_like_fixture(
        seq_len, SPLIT_HALF_ROPE_NUMERIC_VERSION
    )
    projections_fast = TargetProjectionProvider.from_assets(assets)

    ref_backend = ICMLBackend()
    ref_out = ref_backend.convert(state, assets, projections_ref, return_packed=False)
    assert ref_backend._compiled_plan is None

    fast_backend = ICMLBackend()
    plan = fast_backend.compile_plan(assets, projections_fast, device=torch.device("cpu"), max_seq_len=128)
    assert plan is not None and plan.reuse_plan is not None and plan.reuse_plan.use_split_half_rope is True

    fast_packed = fast_backend.convert(state, assets, projections_fast, return_packed=True)
    for layer_idx in range(profile.target.num_layers):
        ref_k, ref_v = ref_out.layers[layer_idx]
        p_k, p_v = fast_packed.layers[layer_idx]
        assert torch.equal(p_k.contiguous(), ref_k)
        assert torch.equal(p_v.contiguous(), ref_v)

    old_profile = dataclasses.replace(profile, numeric_version=NATIVE_ROPE_NUMERIC_VERSION)
    assert profile_fingerprint(old_profile) != profile_fingerprint(profile)


def test_icml_v4_split_half_reuse_exact_cross_theta_alignment(profile, prefix):
    D = 16
    T = len(prefix.token_ids)
    source = dataclasses.replace(
        profile.source,
        head_dim=D,
        num_layers=1,
        rope={"theta": 1_000_000.0},
        attention={"layer_types": ("full",), "sliding_window": None},
    )
    target = dataclasses.replace(
        profile.target,
        head_dim=D,
        num_layers=1,
        rope={"theta": 10_000.0},
        attention={"layer_types": ("full",), "sliding_window": None},
    )
    p_v4 = dataclasses.replace(
        profile,
        method_id="icml_reuse_patch",
        source=source,
        target=target,
        layer_map=(0,),
        numeric_version=SPLIT_HALF_ROPE_NUMERIC_VERSION,
        route={
            "reuse_layers": [0],
            "patch_layers": [],
            "fit_mode": "direct_kv_v1",
            "reuse_key_space": "pre_rope",
        },
    )
    torch.manual_seed(7)
    k_pre = torch.randn(1, 1, T, D, dtype=torch.float32)
    k_src_bf16 = _hf_apply_key_rope(k_pre, 1_000_000.0).to(torch.bfloat16)
    k_tgt_true = _hf_apply_key_rope(k_pre, 10_000.0)
    v_src = torch.randn(1, 1, T, D, dtype=torch.bfloat16)

    tensors = {f"reuse.0.{name}": torch.eye(D, dtype=torch.float32) for name in ("enc_k", "dec_k", "enc_v", "dec_v")}
    assets_v4 = MethodAssets(p_v4, Path("."), tensors, {})
    state = SourceState(source, prefix, ((k_src_bf16, v_src),), {})

    out_v4 = ICMLBackend().convert(state, assets_v4, None)
    rel_l2_v4 = float(torch.linalg.norm(out_v4.layers[0][0].float() - k_tgt_true) / torch.linalg.norm(k_tgt_true))
    assert rel_l2_v4 < 0.01  # Only BF16 wire quantization remains

    # Compare against legacy v3 interleaved on the exact same HF input
    p_v3 = dataclasses.replace(p_v4, numeric_version=NATIVE_ROPE_NUMERIC_VERSION)
    out_v3 = ICMLBackend().convert(state, MethodAssets(p_v3, Path("."), tensors, {}), None)
    rel_l2_v3 = float(torch.linalg.norm(out_v3.layers[0][0].float() - k_tgt_true) / torch.linalg.norm(k_tgt_true))
    assert rel_l2_v3 > 0.5


def test_normalize_icml_enforces_rope_layout_contract():
    identity_src = SimpleNamespace(rope={"theta": 1_000_000, "rope_type": "default"}, head_dim=4, num_layers=1)
    identity_tgt = SimpleNamespace(rope={"theta": 10_000, "rope_type": "default"}, head_dim=4, num_layers=1)
    p_v4 = SimpleNamespace(
        source=identity_src,
        target=identity_tgt,
        layer_map=(0,),
        numeric_version=SPLIT_HALF_ROPE_NUMERIC_VERSION,
        route={
            "reuse_layers": [0],
            "patch_layers": [],
            "reuse_key_space": "pre_rope",
            "fit_mode": "xnorm_nativekv_shared_residual_mlp_v1",
        },
    )
    p_v3 = SimpleNamespace(**{**p_v4.__dict__, "numeric_version": NATIVE_ROPE_NUMERIC_VERSION})
    patch = {
        "meta": {"fit_mode": "xnorm_nativekv_shared_residual_mlp_v1", "residual_num_blocks": 2},
        "arrays": {"xnorm_nativekv_shared_residual_patch.delta_h_weight": torch.ones(1)},
    }
    reuse_split = {
        "meta": {
            "group_size": 1,
            "k_de_rope": True,
            "k_re_rope": True,
            "rope_layout": "split_half",
            "group_layers": {"0": [0]},
        },
        "arrays": {f"{name}.0": torch.eye(4) for name in ("enc_k", "enc_v", "dec_k_b", "dec_v_b")},
    }
    reuse_legacy = {
        "meta": {
            "group_size": 1,
            "k_de_rope": True,
            "k_re_rope": True,
            "group_layers": {"0": [0]},
        },
        "arrays": reuse_split["arrays"],
    }

    _, meta_v4 = normalize_icml({"reuse": reuse_split, "patch": patch}, p_v4, {})
    assert meta_v4["reuse_rope_layout"] == "split_half"

    _, meta_v3 = normalize_icml({"reuse": reuse_legacy, "patch": patch}, p_v3, {})
    assert meta_v3["reuse_rope_layout"] == "interleaved"

    with pytest.raises(UnsupportedProfile, match="rope_layout"):
        normalize_icml({"reuse": reuse_legacy, "patch": patch}, p_v4, {})

    with pytest.raises(UnsupportedProfile, match="rope_layout"):
        normalize_icml({"reuse": reuse_split, "patch": patch}, p_v3, {})


def test_shared_packed_batch_dedup_counts_unique_bytes_and_reuses_step_paged_cache():
    seq_len = 32
    profile, prefix, state, assets, projections = _build_mistral_like_fixture(
        seq_len, SPLIT_HALF_ROPE_NUMERIC_VERSION
    )
    backend = ICMLBackend()
    backend.compile_plan(assets, projections, device=torch.device("cpu"), max_seq_len=64)
    kv = backend.convert(state, assets, projections, return_packed=True)
    single_bytes = kv.packed_kv.numel() * kv.packed_kv.element_size()

    cap = EngineCapability(
        "0.18.0",
        "FLASH_ATTN",
        "bfloat16",
        1,
        1,
        16,
        1,
        profile.target.attention,
        False,
        False,
        False,
        4096,
    )
    # Capacity fits only 1 physical snapshot, yet 2 deduplicated entries sharing the same packed buffer succeed
    reg = ResidentRegistry(profile, "a" * 32, single_bytes, device="cpu", max_entries=2, capability=cap)
    m1 = reg.publish(kv, adopt_packed=True, sync_on_publish=False, check_finite=True)
    m2 = reg.publish(kv, adopt_packed=True, sync_on_publish=False, check_finite=True)
    assert reg.status()["entries"] == 2
    assert reg.status()["snapshot_bytes"] == single_bytes
    assert reg._entries[m1["artifact_id"]]["packed"].data_ptr() == reg._entries[m2["artifact_id"]]["packed"].data_ptr()

    prompt_ids = prefix.token_ids + (7, 8)
    a1 = reg.admit(m1["artifact_id"], prompt_ids, "req1", 16)
    a2 = reg.admit(m2["artifact_id"], prompt_ids, "req2", 16)

    L, H, D = profile.target.num_layers, profile.target.num_kv_heads, profile.target.head_dim
    dst = {i: torch.full((6, H, 16, 2 * D), -1.0, dtype=torch.bfloat16) for i in range(L)}
    expected = {i: t.clone() for i, t in dst.items()}
    slots1 = list(range(0, 32))
    slots2 = list(range(32, 64))
    for i in range(L):
        write_layer(expected[i], kv.layers[i], torch.tensor(slots1, dtype=torch.int64), cap)
        write_layer(expected[i], kv.layers[i], torch.tensor(slots2, dtype=torch.int64), cap)

    step_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
    reg.load_packed_fast(a1, "req1-deadbeef", dst, slots1, cap, sync_after_write=False, paged_cache=step_cache)
    assert len(step_cache) == 1
    cached_tensor = next(iter(step_cache.values()))
    reg.load_packed_fast(a2, "req2-deadbeef", dst, slots2, cap, sync_after_write=False, paged_cache=step_cache)
    assert len(step_cache) == 1 and next(iter(step_cache.values())) is cached_tensor

    for i in range(L):
        assert torch.equal(dst[i], expected[i])
    reg.finish(a1)
    reg.finish(a2)
    assert reg.status()["entries"] == 0 and reg.status()["snapshot_bytes"] == 0

    # Mutation of a shared buffer is still rejected fail-closed
    m3 = reg.publish(kv, adopt_packed=True, sync_on_publish=False, check_finite=True)
    a3 = reg.admit(m3["artifact_id"], prompt_ids, "req3", 16)
    kv.packed_kv.add_(1.0)
    with pytest.raises(ArtifactCorrupt):
        reg.load_packed_fast(a3, "req3-deadbeef", dst, slots1, cap, sync_after_write=False)
    reg.release(m3["artifact_id"], a3.lease_id)


def test_preloaded_connector_block_sequential_scatter_and_filename_cache(monkeypatch, tmp_path):
    from collections import OrderedDict
    import scd_vllm.preloaded_connector as pc

    # Exercise SCDPreloadedConnector.start_load_kv on CPU with mocked vLLM metadata types
    class FakeMeta:
        def __init__(self, requests):
            self.requests = requests

    class FakeTritonMeta:
        pass

    monkeypatch.setattr(pc, "ExampleConnectorMetadata", FakeMeta)
    monkeypatch.setattr(pc, "TritonAttentionMetadata", FakeTritonMeta)

    class StubPreloaded(pc.SCDPreloadedConnector):
        def __init__(self, block_size: int):
            self._block_size = block_size
            self._scd_cache_device = "cpu"
            self._scd_max_cache_bytes = 1024**3
            self._scd_tensor_cache = OrderedDict()
            self._scd_filename_cache = OrderedDict()
            self._scd_max_filename_cache = 64
            self._scd_cached_bytes = 0
            self._scd_cache_hits = 0
            self._scd_cache_misses = 0
            self._scd_stats_dir = ""
            self.filename_calls = 0

        def _get_connector_metadata(self):
            return self._meta

        def _generate_filename_debug(self, layer_name, token_ids, mm_hashes):
            self.filename_calls += 1
            return f"layer::{layer_name}::{len(token_ids)}"

    conn = StubPreloaded(block_size=4)
    torch.manual_seed(11)
    # 1. Standard [2, num_pages, page_size, H, D] layout (2 full blocks = 8 tokens)
    src_std = torch.randn(2, 8, 2, 4, dtype=torch.bfloat16)
    conn._scd_tensor_cache["layer::l0::8"] = src_std
    dst_fast = torch.zeros(2, 4, 4, 2, 4, dtype=torch.bfloat16)
    dst_ref = dst_fast.clone()
    slots_seq = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3], dtype=torch.int64)  # blocks 2 then 0
    dst_ref.reshape(2, 16, -1)[:, slots_seq, ...] = src_std.reshape(2, 8, -1)

    req1 = SimpleNamespace(is_store=False, token_ids=[1, 2, 3, 4, 5, 6, 7, 8], mm_hashes=[], slot_mapping=slots_seq)
    req2 = SimpleNamespace(is_store=False, token_ids=[1, 2, 3, 4, 5, 6, 7, 8], mm_hashes=[], slot_mapping=slots_seq)
    conn._meta = FakeMeta([req1, req2])
    fwd = SimpleNamespace(
        virtual_engine=0,
        attn_metadata={"l0": object()},
        no_compile_layers={"l0": SimpleNamespace(kv_cache=[dst_fast])},
    )
    conn.start_load_kv(fwd)
    assert torch.equal(dst_fast, dst_ref)
    assert conn.filename_calls == 1  # Second identical request hit _scd_filename_cache

    # 2. Triton [num_pages, H, page_size, 2D] layout
    src_triton = torch.randn(8, 2, 8, dtype=torch.bfloat16)
    conn._scd_tensor_cache["layer::l1::8"] = src_triton
    dst_t_fast = torch.zeros(4, 2, 4, 8, dtype=torch.bfloat16)
    dst_t_ref = dst_t_fast.clone()
    dst_t_ref[slots_seq // 4, :, slots_seq % 4] = src_triton
    conn._meta = FakeMeta([req1])
    fwd_t = SimpleNamespace(
        virtual_engine=0,
        attn_metadata={"l1": FakeTritonMeta()},
        no_compile_layers={"l1": SimpleNamespace(kv_cache=[dst_t_fast])},
    )
    conn.start_load_kv(fwd_t)
    assert torch.equal(dst_t_fast, dst_t_ref)

    conn.shutdown()
    assert len(conn._scd_tensor_cache) == 0 and len(conn._scd_filename_cache) == 0


def test_icml_v5_split_half_bf16_fused_matches_v4_fp32_within_bf16_tolerance():
    from scd_runtime.methods.icml.reuse import SPLIT_HALF_BF16_NUMERIC_VERSION

    profile_v4, _, state, assets_v4, proj_v4 = _build_mistral_like_fixture(32, SPLIT_HALF_ROPE_NUMERIC_VERSION)
    profile_v5 = dataclasses.replace(profile_v4, numeric_version=SPLIT_HALF_BF16_NUMERIC_VERSION)
    assets_v5 = dataclasses.replace(assets_v4, profile=profile_v5)
    proj_v5 = TargetProjectionProvider.from_assets(assets_v5)

    be_v4 = ICMLBackend()
    be_v4.compile_plan(assets_v4, proj_v4, device=torch.device("cpu"), max_seq_len=64)
    out_v4 = be_v4.convert(state, assets_v4, proj_v4, return_packed=True)

    be_v5 = ICMLBackend()
    plan_v5 = be_v5.compile_plan(assets_v5, proj_v5, device=torch.device("cpu"), max_seq_len=64)
    assert plan_v5 is not None
    assert plan_v5.compute_dtype == torch.bfloat16
    assert plan_v5.batched_patch_projections is True
    assert plan_v5.shared_patch_plan is not None and len(plan_v5.shared_patch_plan.fused_blocks) == 2
    out_v5 = be_v5.convert(state, assets_v5, proj_v5, return_packed=True)

    # BF16 fused path matches FP32 reference closely across all 8 Reuse+Patch layers
    rel_l2 = float(
        torch.linalg.norm(out_v5.packed_kv.float() - out_v4.packed_kv.float())
        / torch.linalg.norm(out_v4.packed_kv.float())
    )
    assert rel_l2 < 0.015
    assert profile_fingerprint(profile_v5) != profile_fingerprint(profile_v4)


@pytest.mark.parametrize("layout_kind", ["5d_2nbhd", "5d_n2bhd"])
@pytest.mark.parametrize("sequential", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_5d_kv_layouts_fp16_and_tp2_head_slicing_parity(layout_kind, sequential, dtype):
    from scd_vllm.layout import detect_kv_layout, write_packed_layers_fast

    seq_len = 23  # 1 full block (16) + 7 tail tokens
    profile, _, state, assets, proj = _build_mistral_like_fixture(seq_len, SPLIT_HALF_ROPE_NUMERIC_VERSION)
    backend = ICMLBackend()
    backend.compile_plan(assets, proj, device=torch.device("cpu"), max_seq_len=64)
    kv = backend.convert(state, assets, proj, return_packed=True)

    L, H_total, D = profile.target.num_layers, profile.target.num_kv_heads, profile.target.head_dim
    tp_size = 2
    H_local = H_total // tp_size
    B = 16
    num_blocks = 4
    cap = SimpleNamespace(block_size=B)

    slots_list = [16 + i for i in range(seq_len)] if sequential else [35, 1, 20, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24]
    slots_t = torch.tensor(slots_list, dtype=torch.int64)

    for tp_rank in range(tp_size):
        if layout_kind == "5d_2nbhd":
            dst_fast = {i: torch.full((2, num_blocks, B, H_local, D), -5.0, dtype=dtype) for i in range(L)}
        else:
            dst_fast = {i: torch.full((num_blocks, 2, B, H_local, D), -5.0, dtype=dtype) for i in range(L)}
        dst_ref = {i: t.clone() for i, t in dst_fast.items()}

        detected, nb, hl = detect_kv_layout(
            dst_fast[0], num_kv_heads=H_total, block_size=B, head_dim=D, tp_size=tp_size, allow_fp16=True
        )
        assert (detected, nb, hl) == (layout_kind, num_blocks, H_local)

        for i in range(L):
            write_layer(dst_ref[i], kv.layers[i], slots_t, cap, tp_rank=tp_rank, tp_size=tp_size, allow_fp16=True)
        write_packed_layers_fast(
            dst_fast, kv.packed_kv, slots_list, cap, tp_rank=tp_rank, tp_size=tp_size, allow_fp16=True
        )
        for i in range(L):
            assert torch.equal(dst_fast[i], dst_ref[i])


def test_train_reuse_parser_defaults_to_split_half_and_pre_rope_even_same_theta():
    from scd_repro.cli.train_reuse import build_parser
    from scd_runtime.contracts.capability import check_capability
    from scd_vllm.preloaded_connector import _MAX_PIN_MEMORY_BYTES

    args = build_parser().parse_args(["--pairs", "p", "--train-config", "c", "--out", "o"])
    assert args.rope_layout == ROPE_LAYOUT_SPLIT_HALF
    assert args.k_space == "pre_rope"
    assert _MAX_PIN_MEMORY_BYTES == 256 * 1024 * 1024

    # Verify check_capability opt-in flags allow TP=2, FP16, and chunked_prefill cleanly
    profile, _, _, _, _ = _build_mistral_like_fixture(16, SPLIT_HALF_ROPE_NUMERIC_VERSION)
    cap_tp = EngineCapability(
        "0.18.0", "FLASH_ATTN", "float16", 2, 1, 16, 1, profile.target.attention, False, True, False, 4096
    )
    with pytest.raises(UnsupportedProfile):
        check_capability(profile, cap_tp)
    check_capability(profile, cap_tp, allow_tp=True, allow_fp16=True, allow_chunked_prefill=True)


def test_reuse_moments_float64_prevents_high_bias_catastrophic_cancellation():
    """Verify float64 moment accumulation & centering avoids FP32 cancellation on high-bias keys (e.g. Qwen2.5)."""
    from scd_repro.reuse import train_reuse_group_from_moments_torch

    torch.manual_seed(0)
    n, d = 4096, 32
    # High DC bias (~500) + unit-scale signal, analogous to Qwen2.5 k_proj.bias outlier layers
    bias_a = torch.full((d,), 500.0, dtype=torch.float64)
    bias_b = torch.full((d,), -350.0, dtype=torch.float64)
    w_true = torch.randn(d, d, dtype=torch.float64) * 0.25 + torch.eye(d, dtype=torch.float64)
    x = torch.randn(n, d, dtype=torch.float64)
    a = x + bias_a
    b = x @ w_true + bias_b + 0.01 * torch.randn(n, d, dtype=torch.float64)

    aa64 = a.T @ a
    ab64 = a.T @ b
    bb64 = b.T @ b
    enc, dec, ma, mb = train_reuse_group_from_moments_torch(
        aa64,
        ab64,
        bb64,
        rank=d,
        ridge_lambda=1e-4,
        sum_a=a.sum(dim=0),
        sum_b=b.sum(dim=0),
        count=float(n),
        center_before_svd=True,
    )
    a32 = a.float()
    b32 = b.float()
    pred = ((a32 - ma) @ enc) @ dec + mb
    rel_l2 = float(torch.linalg.norm(pred - b32) / torch.linalg.norm(b32))
    assert rel_l2 < 1e-3, f"expected <1e-3 rel L2 on high-bias float64 moments, got {rel_l2}"


def test_llama3_piecewise_rope_scaling_matches_hf_formula():
    import math
    from scd_repro.rope import build_rope_cache, build_rope_cache_torch, rope_spec_from_config_dict

    cfg = {
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "rope_theta": 500000.0,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
    }
    spec = rope_spec_from_config_dict(cfg)
    assert spec.scaling_type == "llama3" and spec.low_freq_factor == 1.0 and spec.high_freq_factor == 4.0
    cos_t, sin_t = build_rope_cache_torch(16, spec, dtype=torch.float32)
    cos_n, sin_n = build_rope_cache(
        16,
        spec.head_dim,
        base=spec.rope_theta,
        scaling_type=spec.scaling_type,
        scaling_factor=spec.scaling_factor,
        original_max_position_embeddings=spec.original_max_position_embeddings,
        low_freq_factor=spec.low_freq_factor,
        high_freq_factor=spec.high_freq_factor,
    )
    assert torch.allclose(cos_t, torch.from_numpy(cos_n), atol=1e-6)
    # Channel 0 is highest frequency (wavelen = 2*pi << 2048), so must stay UNSCALED (angle at pos=1 is 1.0, NOT 1/8)
    assert abs(float(cos_t[1, 0].item()) - math.cos(1.0)) < 1e-6
    assert abs(float(sin_t[1, 0].item()) - math.sin(1.0)) < 1e-6

    # Verify Transformers 5.x nested rope_parameters dict is parsed identically
    tf5_mistral = {
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "max_position_embeddings": 32768,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
    }
    spec_m = rope_spec_from_config_dict(tf5_mistral)
    assert spec_m.rope_theta == 1000000.0 and spec_m.scaling_type == "none"

    tf5_llama3 = {
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "max_position_embeddings": 131072,
        "rope_parameters": {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
            "rope_theta": 500000.0,
        },
    }
    spec_l = rope_spec_from_config_dict(tf5_llama3)
    assert spec_l == spec





