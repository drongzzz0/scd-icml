"""Unit tests for the integrated SCALE-KV (scale_kv_v1) cross-size backend."""
from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scd_runtime.assets.legacy_import import import_legacy
from scd_runtime.assets.manifest import file_sha256, load_assets
from scd_runtime.contracts.capability import VLLM_COMMIT
from scd_runtime.contracts.identity import canonical_bytes, profile_fingerprint, sha256
from scd_runtime.contracts.prefix import plan_import
from scd_runtime.contracts.types import (
    EngineCapability,
    MethodAssets,
    MethodProfile,
    ModelIdentity,
    PrefixContract,
    ReaderIdentity,
    SourceState,
    profile_from_dict,
    to_data,
)
from scd_runtime.errors import AssetMismatch, MissingAsset, UnsupportedProfile
from scd_runtime.methods import SUPPORTED_METHOD_IDS, get_backend
from scd_runtime.methods.common import rope_tables, rotate
from scd_runtime.methods.scale_kv import (
    SCALE_KV_BF16_NUMERIC_VERSION,
    SCALE_KV_EXACT_NUMERIC_VERSION,
    ScaleKVBackend,
)
from scd_runtime.runner import prepare
from scd_runtime.transport.resident import ResidentRegistry, validate_scheduled_request
from scd_runtime.transport.store import ArtifactStore
from scd_vllm.layout import write_packed_layers_fast


def _hex(ch: str) -> str:
    return ch * 64


def _make_model_identity(
    *,
    tag: str,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    theta: float = 1_000_000.0,
) -> ModelIdentity:
    return ModelIdentity(
        manifest_sha256=_hex(tag),
        config_sha256=_hex(tag),
        tokenizer_sha256=_hex('a'),
        chat_template_sha256=_hex('b'),
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype='bfloat16',
        rope={'rope_type': 'default', 'theta': theta},
        attention={'layer_types': ('full',) * num_layers, 'sliding_window': None},
    )


def _make_scale_kv_bundle(
    tmp_path,
    *,
    l_src: int = 4,
    h_src: int = 2,
    d_src: int = 16,
    l_tgt: int = 6,
    h_tgt: int = 4,
    d_tgt: int = 16,
    layer_map: tuple[int, ...] = (0, 0, 1, 2, 3, 3),
    numeric_version: str = SCALE_KV_EXACT_NUMERIC_VERSION,
    has_k_res: bool = True,
    has_v_ro: bool = True,
    vres_features: str = 'kvh',
    hid_dim: int = 24,
    exact_chunk_size: int = 1,
    reader: ReaderIdentity | None = None,
    seed: int = 20260915,
):
    g = torch.Generator(device='cpu').manual_seed(seed)
    source = _make_model_identity(tag='1', num_layers=l_src, num_kv_heads=h_src, head_dim=d_src, theta=1_000_000.0)
    target = _make_model_identity(tag='2', num_layers=l_tgt, num_kv_heads=h_tgt, head_dim=d_tgt, theta=1_000_000.0)
    reader = reader or ReaderIdentity('none', target.manifest_sha256)
    route = {
        'has_k_residual': has_k_res,
        'has_v_readout': has_v_ro,
        'vres_features': vres_features,
        'exact_chunk_size': exact_chunk_size,
    }
    profile = MethodProfile(
        profile_id='scale-kv-unit-test',
        method_id='scale_kv_v1',
        source=source,
        target=target,
        reader=reader,
        route=route,
        layer_map=layer_map,
        numeric_version=numeric_version,
        asset_manifest_sha256=_hex('9'),
    )

    f_in = h_src * d_src
    f_out = h_tgt * d_tgt
    # Build well-conditioned QR-like orthonormal columns for basis E (matching SCALE-KV frozen QR basis)
    e_layers = []
    for _ in range(l_tgt):
        e_heads = []
        for _ in range(h_tgt):
            q, _ = torch.linalg.qr(torch.randn(f_in, d_tgt, generator=g))
            e_heads.append(q)
        e_layers.append(torch.stack(e_heads))  # [H_tgt, F_in, D_tgt]

    tensors = {
        'scale_kv.k_weight': torch.randn(l_tgt, f_in, f_out, generator=g) * 0.08,
        'scale_kv.k_bias': torch.randn(l_tgt, f_out, generator=g) * 0.05,
        'scale_kv.v_basis_E': torch.stack(e_layers),
        'scale_kv.v_decoder_R': torch.randn(l_tgt, h_tgt, d_tgt, d_tgt, generator=g) * 0.15,
        'scale_kv.v_decoder_b': torch.randn(l_tgt, h_tgt, d_tgt, generator=g) * 0.05,
    }
    if has_k_res:
        r_k = 6
        tensors.update({
            'scale_kv.k_res.A': torch.randn(l_tgt, f_in, r_k, generator=g) * 0.1,
            'scale_kv.k_res.a': torch.randn(l_tgt, r_k, generator=g) * 0.05,
            'scale_kv.k_res.B': torch.randn(l_tgt, r_k, f_out, generator=g) * 0.1,
            'scale_kv.k_res.mean': torch.randn(l_tgt, f_in, generator=g) * 0.1,
            'scale_kv.k_res.std': torch.rand(l_tgt, f_in, generator=g) + 0.5,
        })
    if has_v_ro:
        tensors.update({
            'scale_kv.v_readout.weight': torch.randn(l_tgt, h_tgt, d_tgt, d_tgt, generator=g) * 0.08,
            'scale_kv.v_readout.bias': torch.randn(l_tgt, h_tgt, d_tgt, generator=g) * 0.03,
        })
    if vres_features:
        r_v = 5
        tensors['scale_kv.v_res.a'] = torch.randn(l_tgt, r_v, generator=g) * 0.05
        tensors['scale_kv.v_res.B'] = torch.randn(l_tgt, r_v, f_out, generator=g) * 0.08
        for i, feat in enumerate(vres_features):
            f_dim = hid_dim if feat == 'h' else f_in
            tensors[f'scale_kv.v_res.A.{i}'] = torch.randn(l_tgt, f_dim, r_v, generator=g) * 0.1
            tensors[f'scale_kv.v_res.mean.{i}'] = torch.randn(l_tgt, f_dim, generator=g) * 0.1
            tensors[f'scale_kv.v_res.std.{i}'] = torch.rand(l_tgt, f_dim, generator=g) + 0.5

    assets = MethodAssets(profile, tmp_path, tensors, {'scale_kv_format': 'scale_kv_v1'})
    n = 20
    prefix = PrefixContract(tuple(range(10, 10 + n)), 0, source.tokenizer_sha256, source.chat_template_sha256)
    kv = tuple(
        (
            torch.randn(1, h_src, n, d_src, generator=g).to(torch.bfloat16),
            torch.randn(1, h_src, n, d_src, generator=g).to(torch.bfloat16),
        )
        for _ in range(l_src)
    )
    hidden = {
        (s, 'attention_input'): torch.randn(1, n, hid_dim, generator=g).to(torch.bfloat16)
        for s in range(l_src)
    }
    state = SourceState(source, prefix, kv, hidden)
    return profile, assets, state


def _reference_fast_convert(state: SourceState, assets: MethodAssets):
    """Direct reference implementation matching scd-iclr sprint_v1/fast_convert.py (chunk=1, vres_chunk=1)."""
    p = assets.profile
    t = assets.tensors
    L = p.target.num_layers
    h_src, d_src = p.source.num_kv_heads, p.source.head_dim
    h_tgt, d_tgt = p.target.num_kv_heads, p.target.head_dim
    f_in = h_src * d_src
    n = len(state.prefix.token_ids)
    dev = state.kv[0][0].device

    sc, ss = rope_tables(p.source, n, dev, torch.bfloat16, native_cpu_init=True)
    tc, ts = rope_tables(p.target, n, dev, torch.bfloat16, native_cpu_init=True)

    sk = torch.stack([state.kv[s][0] for s in p.layer_map]).view(L, h_src, n, d_src)
    xk16 = rotate(sk, (sc, ss), inverse=True).transpose(1, 2).reshape(L, n, f_in)
    xv16 = torch.stack([state.kv[s][1] for s in p.layer_map]).view(L, h_src, n, d_src).transpose(1, 2).reshape(L, n, f_in)

    xk = xk16.float()
    base = torch.baddbmm(t['scale_kv.k_bias'].unsqueeze(1), xk, t['scale_kv.k_weight'])
    if 'scale_kv.k_res.A' in t:
        xs = (xk - t['scale_kv.k_res.mean'].unsqueeze(1)) / t['scale_kv.k_res.std'].unsqueeze(1)
        z = F.silu(torch.baddbmm(t['scale_kv.k_res.a'].unsqueeze(1), xs, t['scale_kv.k_res.A']))
        canonical = base + torch.bmm(z, t['scale_kv.k_res.B'])
    else:
        canonical = base
    k16 = canonical.view(L, n, h_tgt, d_tgt).transpose(1, 2).to(torch.bfloat16)
    keys = rotate(k16, (tc, ts), inverse=False)

    e64 = t['scale_kv.v_basis_E'].permute(0, 2, 1, 3).reshape(L, f_in, h_tgt * d_tgt).double()
    values = torch.empty(L, h_tgt, n, d_tgt, device=dev, dtype=torch.bfloat16)
    vres_feats = p.route.get('vres_features', '')
    xv = xv16.float() if 'v' in vres_feats else None
    for layer in range(L):
        z_l = (xv16[layer].double() @ e64[layer]).float().view(n, h_tgt, d_tgt).transpose(0, 1).to(torch.bfloat16)
        zf = z_l.unsqueeze(0).float()
        v = torch.einsum('bhnd,hdf->bhnf', zf, t['scale_kv.v_decoder_R'][layer]) + t['scale_kv.v_decoder_b'][layer].view(1, h_tgt, 1, d_tgt)
        if 'scale_kv.v_readout.weight' in t:
            ro = torch.einsum('bhnd,hde->bhne', zf, t['scale_kv.v_readout.weight'][layer]) + t['scale_kv.v_readout.bias'][layer].view(1, h_tgt, 1, d_tgt)
            v = v + ro
        if vres_feats:
            pre = None
            for i, feat in enumerate(vres_feats):
                x = xk[layer] if feat == 'k' else (xv[layer] if feat == 'v' else state.hidden[(p.layer_map[layer], 'attention_input')][0].float())
                xs = (x - t[f'scale_kv.v_res.mean.{i}'][layer]) / t[f'scale_kv.v_res.std.{i}'][layer]
                m = torch.matmul(xs, t[f'scale_kv.v_res.A.{i}'][layer])
                pre = (t['scale_kv.v_res.a'][layer] + m) if pre is None else (pre + m)
            delta = torch.matmul(F.silu(pre), t['scale_kv.v_res.B'][layer])
            v[0] = v[0] + delta.view(n, h_tgt, d_tgt).transpose(0, 1)
        values[layer].copy_(v[0])
    return keys, values


def test_scale_kv_exact_bitwise_parity_cross_size_and_chunking(tmp_path):
    profile, assets, state = _make_scale_kv_bundle(
        tmp_path,
        l_src=4,
        h_src=2,
        d_src=16,
        l_tgt=6,
        h_tgt=4,
        d_tgt=16,
        layer_map=(0, 0, 1, 2, 3, 3),
        numeric_version=SCALE_KV_EXACT_NUMERIC_VERSION,
        has_k_res=True,
        has_v_ro=True,
        vres_features='kvh',
        exact_chunk_size=1,
    )
    ref_k, ref_v = _reference_fast_convert(state, assets)

    backend = get_backend('scale_kv_v1')
    assert isinstance(backend, ScaleKVBackend)
    assert not backend.requires_target_projections(profile)
    assert not backend.uses_bf16_tensor_cores(profile)
    req = backend.required_features(profile)
    assert req.kv_layers == (0, 1, 2, 3)
    assert req.hidden_hooks == tuple((s, 'attention_input') for s in (0, 1, 2, 3))

    out_unpacked = backend.convert(state, assets, return_packed=False)
    out_packed = backend.convert(state, assets, return_packed=True)
    assert out_unpacked.packed_kv is None
    assert out_packed.packed_kv is not None
    assert tuple(out_packed.packed_kv.shape) == (6, 20, 4, 32)
    assert out_packed.packed_kv.dtype == torch.bfloat16
    assert out_packed.packed_kv.is_contiguous()
    assert not out_packed.packed_kv.is_inference()

    for layer in range(profile.target.num_layers):
        assert torch.equal(out_unpacked.layers[layer][0], ref_k[layer:layer + 1])
        assert torch.equal(out_unpacked.layers[layer][1], ref_v[layer:layer + 1])
        assert torch.equal(out_packed.layers[layer][0], ref_k[layer:layer + 1])
        assert torch.equal(out_packed.layers[layer][1], ref_v[layer:layer + 1])

    # Chunked exact mode (exact_chunk_size=3) must closely match / stay bitwise on CPU
    chunked_profile = replace(profile, route={**dict(profile.route), 'exact_chunk_size': 3})
    chunked_assets = replace(assets, profile=chunked_profile)
    out_chunked = ScaleKVBackend().convert(state, chunked_assets, return_packed=True)
    for layer in range(profile.target.num_layers):
        assert torch.allclose(out_chunked.layers[layer][0].float(), ref_k[layer:layer + 1].float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(out_chunked.layers[layer][1].float(), ref_v[layer:layer + 1].float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    'has_k_res,has_v_ro,vres_features,expect_hooks',
    [
        (False, False, '', False),
        (True, False, '', False),
        (True, True, '', False),
        (True, True, 'kv', False),
        (True, True, 'kvh', True),
    ],
)
def test_scale_kv_optional_components_exact_parity(tmp_path, has_k_res, has_v_ro, vres_features, expect_hooks):
    profile, assets, state = _make_scale_kv_bundle(
        tmp_path,
        has_k_res=has_k_res,
        has_v_ro=has_v_ro,
        vres_features=vres_features,
    )
    backend = ScaleKVBackend()
    req = backend.required_features(profile)
    assert bool(req.hidden_hooks) is expect_hooks

    ref_k, ref_v = _reference_fast_convert(state, assets)
    out = backend.convert(state, assets, return_packed=True)
    for layer in range(profile.target.num_layers):
        assert torch.equal(out.layers[layer][0], ref_k[layer:layer + 1])
        assert torch.equal(out.layers[layer][1], ref_v[layer:layer + 1])


def test_scale_kv_bf16_fused_fidelity_and_readout_fusion(tmp_path):
    profile_exact, assets_exact, state = _make_scale_kv_bundle(
        tmp_path,
        numeric_version=SCALE_KV_EXACT_NUMERIC_VERSION,
        has_k_res=True,
        has_v_ro=True,
        vres_features='kvh',
    )
    profile_bf16 = replace(profile_exact, numeric_version=SCALE_KV_BF16_NUMERIC_VERSION)
    assets_bf16 = replace(assets_exact, profile=profile_bf16)

    exact_out = ScaleKVBackend().convert(state, assets_exact, return_packed=True)
    bf16_backend = ScaleKVBackend()
    assert bf16_backend.uses_bf16_tensor_cores(profile_bf16)
    bf16_out = bf16_backend.convert(state, assets_bf16, return_packed=True)

    ek = torch.cat([p[0] for p in exact_out.layers], dim=0).float()
    ev = torch.cat([p[1] for p in exact_out.layers], dim=0).float()
    bk = torch.cat([p[0] for p in bf16_out.layers], dim=0).float()
    bv = torch.cat([p[1] for p in bf16_out.layers], dim=0).float()

    cos_k = float(F.cosine_similarity(ek.flatten(), bk.flatten(), dim=0))
    cos_v = float(F.cosine_similarity(ev.flatten(), bv.flatten(), dim=0))
    rel_k = float((ek - bk).norm() / ek.norm())
    rel_v = float((ev - bv).norm() / ev.norm())
    assert cos_k > 0.999
    assert cos_v > 0.999
    assert rel_k < 0.03
    assert rel_v < 0.03

    # Verify R_fused = R + W_ro pre-fusion gives bitwise identical output to manually pre-merged weights
    merged_tensors = dict(assets_bf16.tensors)
    merged_tensors['scale_kv.v_decoder_R'] = merged_tensors['scale_kv.v_decoder_R'] + merged_tensors.pop('scale_kv.v_readout.weight')
    merged_tensors['scale_kv.v_decoder_b'] = merged_tensors['scale_kv.v_decoder_b'] + merged_tensors.pop('scale_kv.v_readout.bias')
    merged_profile = replace(profile_bf16, route={**dict(profile_bf16.route), 'has_v_readout': False})
    merged_assets = MethodAssets(merged_profile, tmp_path, merged_tensors, assets_bf16.metadata)
    merged_out = ScaleKVBackend().convert(state, merged_assets, return_packed=True)
    assert torch.equal(bf16_out.packed_kv, merged_out.packed_kv)


def test_scale_kv_legacy_import_roundtrip(tmp_path):
    profile, assets, state = _make_scale_kv_bundle(
        tmp_path,
        has_k_res=True,
        has_v_ro=True,
        vres_features='kv',
    )
    L = profile.target.num_layers
    t = assets.tensors

    # Construct raw scd-iclr format files (mapper, basis, base readout, joint checkpoint overriding readout + adding residual & vres)
    mapper = {
        'kind': 'CHAT_DEV_AFFINE_RIDGE_INITIALIZER',
        'layer_map': list(profile.layer_map),
        'weights': [
            (
                torch.cat((t['scale_kv.k_weight'][layer], t['scale_kv.k_bias'][layer].unsqueeze(0)), dim=0),
                torch.zeros(t['scale_kv.k_weight'].shape[1] + 1, t['scale_kv.k_weight'].shape[2]),
            )
            for layer in range(L)
        ],
    }
    basis = {
        'kind': 'FROZEN_QR_SOURCE_VALUE_BASIS',
        'E': [t['scale_kv.v_basis_E'][layer] for layer in range(L)],
        'R': [t['scale_kv.v_decoder_R'][layer] for layer in range(L)],
        'b': [t['scale_kv.v_decoder_b'][layer] for layer in range(L)],
    }
    # Base readout intentionally zero; joint checkpoint['readout'] overrides it
    base_readout = {
        'state_dict': {
            **{f'layers.{layer}.weight': torch.zeros_like(t['scale_kv.v_readout.weight'][layer]) for layer in range(L)},
            **{f'layers.{layer}.bias': torch.zeros_like(t['scale_kv.v_readout.bias'][layer]) for layer in range(L)},
        }
    }
    checkpoint = {
        'residual': {
            'A': t['scale_kv.k_res.A'],
            'a': t['scale_kv.k_res.a'],
            'B': t['scale_kv.k_res.B'],
            'mean': t['scale_kv.k_res.mean'],
            'std': t['scale_kv.k_res.std'],
        },
        'readout': {
            **{f'layers.{layer}.weight': t['scale_kv.v_readout.weight'][layer] for layer in range(L)},
            **{f'layers.{layer}.bias': t['scale_kv.v_readout.bias'][layer] for layer in range(L)},
        },
        'vres_cfg': {'features': 'kv'},
        'vres': {
            'a': t['scale_kv.v_res.a'],
            'B': t['scale_kv.v_res.B'],
            'A.0': t['scale_kv.v_res.A.0'],
            'mean0': t['scale_kv.v_res.mean.0'],
            'std0': t['scale_kv.v_res.std.0'],
            'A.1': t['scale_kv.v_res.A.1'],
            'mean1': t['scale_kv.v_res.mean.1'],
            'std1': t['scale_kv.v_res.std.1'],
        },
    }

    raw_dir = tmp_path / 'raw_iclr'
    raw_dir.mkdir()
    profile_path = raw_dir / 'profile.json'
    profile_path.write_bytes(canonical_bytes(to_data(profile)))
    paths = {}
    for name, obj in (('mapper', mapper), ('basis', basis), ('readout', base_readout), ('checkpoint', checkpoint)):
        p_file = raw_dir / f'{name}.pt'
        torch.save(obj, p_file)
        paths[name] = p_file

    meta_path = raw_dir / 'metadata.json'
    meta_path.write_text(
        json.dumps({
            'legacy_format': 'scale_kv_v1',
            'expected_input_sha256': {k: file_sha256(v) for k, v in paths.items()},
        }),
        encoding='utf-8',
    )

    dest = tmp_path / 'imported_scale_kv'
    import_legacy(
        profile.profile_id,
        {'profile': profile_path, 'metadata': meta_path, **paths},
        dest,
        trusted_legacy=True,
    )
    bound_profile = profile_from_dict(json.loads((dest / 'profile.json').read_text(encoding='utf-8')))
    loaded_assets = load_assets(dest, bound_profile)

    expected = ScaleKVBackend().convert(state, assets, return_packed=True)
    actual = ScaleKVBackend().convert(state, loaded_assets, return_packed=True)
    assert torch.equal(actual.packed_kv, expected.packed_kv)


def test_scale_kv_prepare_resident_and_vllm_4d_5d_fp16_tp_layouts(tmp_path):
    profile, assets, state = _make_scale_kv_bundle(
        tmp_path,
        l_src=4,
        h_src=2,
        d_src=16,
        l_tgt=6,
        h_tgt=4,
        d_tgt=16,
        numeric_version=SCALE_KV_BF16_NUMERIC_VERSION,
        has_k_res=True,
        has_v_ro=True,
        vres_features='kv',
    )
    # 1. File-store prepare() works end-to-end with scale_kv_v1 without TargetProjectionProvider
    store = ArtifactStore(tmp_path / 'store', capacity_bytes=64 * 1024 * 1024)
    prepared = prepare(profile, state.prefix, assets, store, source_state=state)
    assert prepared.artifact_id
    assert prepared.metrics['target_kv_tensor_bytes'] > 0

    # 2. ResidentRegistry zero-copy publish + load_packed_fast on 4D layout
    kv = get_backend('scale_kv_v1').convert(state, assets, return_packed=True)
    session_id = 'a' * 32
    registry = ResidentRegistry(profile, session_id, 64 * 1024 * 1024, device='cpu')
    receipt = registry.publish(kv, adopt_packed=True)
    prompt_ids = (*state.prefix.token_ids, 999)
    block_size = 16
    admission = registry.admit(receipt['artifact_id'], prompt_ids, 'req-scale-kv-1', block_size)
    assert admission.plan.imported_tokens == 16

    L = profile.target.num_layers
    H = profile.target.num_kv_heads
    D = profile.target.head_dim
    cap = EngineCapability(VLLM_COMMIT, 'FLASH_ATTN', 'bfloat16', 1, 1, block_size, 1, profile.target.attention, False, False, False)
    slots = list(range(16, 32))  # block 1

    # 4D [blocks, H, B, 2D] via ResidentRegistry.load_packed_fast
    dst_4d = {layer: torch.zeros((4, H, block_size, 2 * D), dtype=torch.bfloat16) for layer in range(L)}
    registry.load_packed_fast(admission, 'req-scale-kv-1', dst_4d, slots, cap, sync_after_write=False)
    for layer in range(L):
        written_k = dst_4d[layer][1, :, :, :D].unsqueeze(0)
        written_v = dst_4d[layer][1, :, :, D:].unsqueeze(0)
        assert torch.equal(written_k, kv.layers[layer][0][:, :, :16, :])
        assert torch.equal(written_v, kv.layers[layer][1][:, :, :16, :])

    # 5D FA2/FA3 [2, blocks, B, H, D] in FP16
    dst_5d_fa = {layer: torch.zeros((2, 4, block_size, H, D), dtype=torch.float16) for layer in range(L)}
    write_packed_layers_fast(dst_5d_fa, kv.packed_kv, slots, cap, allow_fp16=True)
    for layer in range(L):
        assert torch.equal(dst_5d_fa[layer][0, 1].transpose(0, 1).unsqueeze(0), kv.layers[layer][0][:, :, :16, :].to(torch.float16))
        assert torch.equal(dst_5d_fa[layer][1, 1].transpose(0, 1).unsqueeze(0), kv.layers[layer][1][:, :, :16, :].to(torch.float16))

    # 5D FlashInfer [blocks, 2, B, H, D] with TP=2 head slicing
    dst_tp0 = {layer: torch.zeros((4, 2, block_size, H // 2, D), dtype=torch.bfloat16) for layer in range(L)}
    dst_tp1 = {layer: torch.zeros((4, 2, block_size, H // 2, D), dtype=torch.bfloat16) for layer in range(L)}
    write_packed_layers_fast(dst_tp0, kv.packed_kv, slots, cap, tp_rank=0, tp_size=2)
    write_packed_layers_fast(dst_tp1, kv.packed_kv, slots, cap, tp_rank=1, tp_size=2)
    for layer in range(L):
        k_full = torch.cat((dst_tp0[layer][1, 0].transpose(0, 1), dst_tp1[layer][1, 0].transpose(0, 1)), dim=0).unsqueeze(0)
        v_full = torch.cat((dst_tp0[layer][1, 1].transpose(0, 1), dst_tp1[layer][1, 1].transpose(0, 1)), dim=0).unsqueeze(0)
        assert torch.equal(k_full, kv.layers[layer][0][:, :, :16, :])
        assert torch.equal(v_full, kv.layers[layer][1][:, :, :16, :])


def test_scale_kv_contracts_and_reader_validation(tmp_path):
    assert 'icml_reuse_patch' in SUPPORTED_METHOD_IDS
    assert 'scale_kv_v1' in SUPPORTED_METHOD_IDS

    source = _make_model_identity(tag='1', num_layers=2, num_kv_heads=2, head_dim=8)
    target = _make_model_identity(tag='2', num_layers=3, num_kv_heads=4, head_dim=8)

    # vllm_lora reader is allowed on scale_kv_v1
    lora_reader = ReaderIdentity(
        kind='vllm_lora',
        base_manifest_sha256=target.manifest_sha256,
        weights_sha256=_hex('c'),
        rank=16,
        alpha=32.0,
        targets=('q_proj', 'v_proj'),
        numeric_mode='vllm_native_lora',
    )
    p_lora = MethodProfile(
        profile_id='scale-kv-lora',
        method_id='scale_kv_v1',
        source=source,
        target=target,
        reader=lora_reader,
        route={'vres_features': ''},
        layer_map=(0, 1, 1),
        numeric_version=SCALE_KV_BF16_NUMERIC_VERSION,
        asset_manifest_sha256=_hex('d'),
    )
    assert profile_from_dict(to_data(p_lora)) == p_lora

    # vllm_lora reader is strictly rejected on icml_reuse_patch
    with pytest.raises(ValueError):
        MethodProfile(
            profile_id='icml-bad-lora',
            method_id='icml_reuse_patch',
            source=source,
            target=source,
            reader=replace(lora_reader, base_manifest_sha256=source.manifest_sha256),
            route={'reuse_layers': [0, 1], 'patch_layers': []},
            layer_map=(0, 1),
            numeric_version='icml-v5-split-half-bf16',
            asset_manifest_sha256=_hex('d'),
        )

    # validate_scheduled_request enforces lora_request matching reader.kind
    prefix = PrefixContract(tuple(range(1, 18)), 0, source.tokenizer_sha256, source.chat_template_sha256)
    prompt = (*prefix.token_ids, 99)
    plan = plan_import(prefix, prompt, 16)
    admission = SimpleNamespace(
        session_id='a' * 32,
        artifact_id='b' * 64,
        lease_id='c' * 32,
        request_id='req-1',
        profile_fingerprint=profile_fingerprint(p_lora),
        prefix_digest=sha256(prefix),
        block_size=16,
        plan=plan,
    )
    req_without_lora = SimpleNamespace(request_id='req-1', prompt_token_ids=list(prompt), lora_request=None)
    req_with_lora = SimpleNamespace(request_id='req-1', prompt_token_ids=list(prompt), lora_request=object())
    with pytest.raises(UnsupportedProfile):
        validate_scheduled_request(admission, req_without_lora, p_lora, 16)
    validate_scheduled_request(admission, req_with_lora, p_lora, 16)

    # Backend fail-closed errors: missing hidden state, non-positive std, unknown numeric_version
    profile, assets, state = _make_scale_kv_bundle(tmp_path, vres_features='kvh')
    state_no_hid = replace(state, hidden={})
    with pytest.raises(MissingAsset):
        ScaleKVBackend().convert(state_no_hid, assets)

    bad_tensors = dict(assets.tensors)
    bad_tensors['scale_kv.k_res.std'] = torch.zeros_like(bad_tensors['scale_kv.k_res.std'])
    with pytest.raises(AssetMismatch):
        ScaleKVBackend().convert(state, replace(assets, tensors=bad_tensors))

    bad_ver = replace(profile, numeric_version='scale-kv-unknown')
    with pytest.raises(UnsupportedProfile):
        ScaleKVBackend().convert(state, replace(assets, profile=bad_ver))


def test_scale_kv_example_profile_parses():
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / 'profiles' / 'scale_kv_qwen3_4b_to_14b.example.json'
    parsed = profile_from_dict(json.loads(example.read_text(encoding='utf-8')))
    assert parsed.method_id == 'scale_kv_v1'
    assert parsed.source.num_layers == 36
    assert parsed.target.num_layers == 40
    assert len(parsed.layer_map) == 40
