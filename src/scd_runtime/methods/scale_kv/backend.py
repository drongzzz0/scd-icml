"""SCALE-KV backend: cross-size small-to-large KV cache conversion (e.g. 4B -> 14B).

Implements the exact inference equations of SCALE-KV (ICLR):
  - Keys: inverse Split-Half source RoPE -> FP32 ridge affine base + optional
    standardized rank-r SiLU residual -> BF16 -> target Split-Half RoPE.
  - Values: frozen QR basis projection E -> BF16 Z bank -> FP32 affine decoder
    (R, b) + optional affine readout (W_ro, b_ro) + optional rank-r SiLU V
    residual fed by standardized ('k', 'v', 'h') source features -> BF16.

Supports two explicit numeric contracts:
  - ``scale-kv-v1-exact``: Bitwise-aligned with SCALE-KV ``fast_convert.py``
    (FP32 K + FP64 basis E -> BF16 Z -> FP32 decoder/readout/V-residual).
  - ``scale-kv-v1-bf16``: Production BF16 Tensor-Core fused mode that pre-fuses
    ``R_fused = R + W_ro`` and ``b_fused = b + b_ro`` and executes batched
    strided GEMMs directly in BF16.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch.nn import functional as F

from ...contracts.identity import fingerprint
from ...contracts.types import FeatureRequest, TargetKV
from ...errors import AssetMismatch, MissingAsset, UnsupportedProfile
from ..common import rope_tables, rotate, tensor, validate_source

SCALE_KV_EXACT_NUMERIC_VERSION = 'scale-kv-v1-exact'
SCALE_KV_BF16_NUMERIC_VERSION = 'scale-kv-v1-bf16'
SUPPORTED_SCALE_KV_VERSIONS = frozenset((
    SCALE_KV_EXACT_NUMERIC_VERSION,
    SCALE_KV_BF16_NUMERIC_VERSION,
))
_VALID_VRES_FEATURES = frozenset(('k', 'v', 'h'))


def check_scale_kv_numeric_version(version: str) -> None:
    if version not in SUPPORTED_SCALE_KV_VERSIONS:
        raise UnsupportedProfile(f'unknown SCALE-KV numeric version: {version!r}')


def parse_vres_features(route) -> str:
    feats = route.get('vres_features', '')
    if feats is None:
        return ''
    if not isinstance(feats, str):
        raise UnsupportedProfile('vres_features must be a string subset of "kvh"')
    if len(set(feats)) != len(feats) or any(ch not in _VALID_VRES_FEATURES for ch in feats):
        raise UnsupportedProfile(f'invalid vres_features: {feats!r}')
    return feats


def _tensor_signature(tensors_dict) -> tuple | None:
    items = []
    for k in sorted(tensors_dict):
        t = tensors_dict[k]
        if not isinstance(t, torch.Tensor):
            return None
        try:
            ver = t._version
        except RuntimeError:
            return None
        items.append((k, id(t), ver, tuple(t.shape), t.dtype, t.device))
    return tuple(items)


def _resolve_optional_flag(route, flag_name: str, present: bool, label: str) -> bool:
    declared = route.get(flag_name)
    if declared is None:
        return present
    if type(declared) is not bool:
        raise UnsupportedProfile(f'{flag_name} must be boolean when provided')
    if declared and not present:
        raise MissingAsset(f'{label} declared in route but tensors are missing')
    if not declared and present:
        raise AssetMismatch(f'{label} disabled in route but tensors are present')
    return declared


def _require_finite_shape(t: torch.Tensor, expected_shape: tuple[int, ...], name: str) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not t.is_floating_point():
        raise AssetMismatch(f'{name} must be a floating-point tensor')
    if tuple(t.shape) != expected_shape:
        raise AssetMismatch(f'{name} shape {tuple(t.shape)} != expected {expected_shape}')
    if not bool(torch.isfinite(t).all()):
        raise AssetMismatch(f'{name} contains non-finite values')
    return t


@dataclass
class CompiledScaleKVPlan:
    device: torch.device
    max_seq_len: int
    asset_signature: tuple | None
    bf16_fused: bool
    layer_map: tuple[int, ...]
    vres_features: str
    exact_chunk_size: int
    src_rope_tables: tuple[torch.Tensor, torch.Tensor]
    tgt_rope_tables: tuple[torch.Tensor, torch.Tensor]
    # Keys
    wk: torch.Tensor
    bk: torch.Tensor
    has_k_res: bool
    k_A: torch.Tensor | None
    k_a: torch.Tensor | None
    k_B: torch.Tensor | None
    k_mean: torch.Tensor | None
    k_std: torch.Tensor | None
    k_inv_std: torch.Tensor | None
    # Values (exact mode uses e64, r_dec, b_dec, optional w_ro, b_ro; bf16 fused uses e_bf16, r_fused, b_fused)
    e64: torch.Tensor | None
    r_dec: torch.Tensor | None
    b_dec: torch.Tensor | None
    w_ro: torch.Tensor | None
    b_ro: torch.Tensor | None
    e_bf16: torch.Tensor | None
    r_fused: torch.Tensor | None
    b_fused: torch.Tensor | None
    # Optional V residual
    v_A: tuple[torch.Tensor, ...]
    v_mean: tuple[torch.Tensor, ...]
    v_std: tuple[torch.Tensor, ...]
    v_inv_std: tuple[torch.Tensor, ...]
    v_a: torch.Tensor | None
    v_B: torch.Tensor | None


class ScaleKVBackend:
    """Cross-size KV converter supporting both exact SCALE-KV parity and fused BF16 serving."""

    def __init__(self):
        self._compiled_plan: CompiledScaleKVPlan | None = None
        self._compiled_assets_ref = None

    def requires_target_projections(self, profile) -> bool:
        return False

    def uses_bf16_tensor_cores(self, profile) -> bool:
        return profile.numeric_version == SCALE_KV_BF16_NUMERIC_VERSION

    def required_features(self, profile) -> FeatureRequest:
        cached = getattr(profile, '_cached_required_features', None)
        if cached is not None:
            return cached
        kv_layers = tuple(sorted(set(profile.layer_map)))
        vres_feats = parse_vres_features(profile.route)
        hidden_hooks = (
            tuple((s, 'attention_input') for s in kv_layers)
            if 'h' in vres_feats
            else ()
        )
        req = FeatureRequest(kv_layers, hidden_hooks)
        try:
            object.__setattr__(profile, '_cached_required_features', req)
        except (AttributeError, TypeError):
            pass
        return req

    def _validate_assets_and_route(self, assets, device: torch.device):
        p = assets.profile
        if p.method_id != 'scale_kv_v1':
            raise AssetMismatch('wrong method assets; expected scale_kv_v1')
        check_scale_kv_numeric_version(p.numeric_version)
        vres_feats = parse_vres_features(p.route)
        exact_chunk = p.route.get('exact_chunk_size', 1)
        if type(exact_chunk) is not int or exact_chunk < 1:
            raise UnsupportedProfile('exact_chunk_size must be a positive integer')

        L = p.target.num_layers
        f_in = p.source.num_kv_heads * p.source.head_dim
        h_tgt = p.target.num_kv_heads
        d_tgt = p.target.head_dim
        f_out = h_tgt * d_tgt

        wk = _require_finite_shape(tensor(assets, 'scale_kv.k_weight', device, torch.float32), (L, f_in, f_out), 'scale_kv.k_weight')
        bk = _require_finite_shape(tensor(assets, 'scale_kv.k_bias', device, torch.float32), (L, f_out), 'scale_kv.k_bias')
        e_raw = _require_finite_shape(tensor(assets, 'scale_kv.v_basis_E', device), (L, h_tgt, f_in, d_tgt), 'scale_kv.v_basis_E')
        r_dec = _require_finite_shape(tensor(assets, 'scale_kv.v_decoder_R', device, torch.float32), (L, h_tgt, d_tgt, d_tgt), 'scale_kv.v_decoder_R')
        b_dec = _require_finite_shape(tensor(assets, 'scale_kv.v_decoder_b', device, torch.float32), (L, h_tgt, d_tgt), 'scale_kv.v_decoder_b')

        has_k_res = _resolve_optional_flag(p.route, 'has_k_residual', 'scale_kv.k_res.A' in assets.tensors, 'K residual')
        k_res = None
        if has_k_res:
            k_A = tensor(assets, 'scale_kv.k_res.A', device, torch.float32)
            if k_A.ndim != 3 or k_A.shape[0] != L or k_A.shape[1] != f_in or k_A.shape[2] < 1:
                raise AssetMismatch(f'invalid scale_kv.k_res.A shape: {tuple(k_A.shape)}')
            r_k = k_A.shape[2]
            _require_finite_shape(k_A, (L, f_in, r_k), 'scale_kv.k_res.A')
            k_a = _require_finite_shape(tensor(assets, 'scale_kv.k_res.a', device, torch.float32), (L, r_k), 'scale_kv.k_res.a')
            k_B = _require_finite_shape(tensor(assets, 'scale_kv.k_res.B', device, torch.float32), (L, r_k, f_out), 'scale_kv.k_res.B')
            k_mean = _require_finite_shape(tensor(assets, 'scale_kv.k_res.mean', device, torch.float32), (L, f_in), 'scale_kv.k_res.mean')
            k_std = _require_finite_shape(tensor(assets, 'scale_kv.k_res.std', device, torch.float32), (L, f_in), 'scale_kv.k_res.std')
            if bool((k_std <= 0).any()):
                raise AssetMismatch('scale_kv.k_res.std must be strictly positive')
            k_res = (k_A, k_a, k_B, k_mean, k_std)

        has_v_ro = _resolve_optional_flag(p.route, 'has_v_readout', 'scale_kv.v_readout.weight' in assets.tensors, 'V readout')
        v_ro = None
        if has_v_ro:
            w_ro = _require_finite_shape(tensor(assets, 'scale_kv.v_readout.weight', device, torch.float32), (L, h_tgt, d_tgt, d_tgt), 'scale_kv.v_readout.weight')
            b_ro = _require_finite_shape(tensor(assets, 'scale_kv.v_readout.bias', device, torch.float32), (L, h_tgt, d_tgt), 'scale_kv.v_readout.bias')
            v_ro = (w_ro, b_ro)

        v_res = None
        if vres_feats:
            v_a = tensor(assets, 'scale_kv.v_res.a', device, torch.float32)
            if v_a.ndim != 2 or v_a.shape[0] != L or v_a.shape[1] < 1:
                raise AssetMismatch(f'invalid scale_kv.v_res.a shape: {tuple(v_a.shape)}')
            r_v = v_a.shape[1]
            _require_finite_shape(v_a, (L, r_v), 'scale_kv.v_res.a')
            v_B = _require_finite_shape(tensor(assets, 'scale_kv.v_res.B', device, torch.float32), (L, r_v, f_out), 'scale_kv.v_res.B')
            v_A_list = []
            v_mean_list = []
            v_std_list = []
            for i, feat in enumerate(vres_feats):
                a_i = tensor(assets, f'scale_kv.v_res.A.{i}', device, torch.float32)
                if a_i.ndim != 3 or a_i.shape[0] != L or a_i.shape[2] != r_v or a_i.shape[1] < 1:
                    raise AssetMismatch(f'invalid scale_kv.v_res.A.{i} shape: {tuple(a_i.shape)}')
                if feat in ('k', 'v') and a_i.shape[1] != f_in:
                    raise AssetMismatch(f'scale_kv.v_res.A.{i} feature dim {a_i.shape[1]} != {f_in}')
                f_feat = a_i.shape[1]
                _require_finite_shape(a_i, (L, f_feat, r_v), f'scale_kv.v_res.A.{i}')
                m_i = _require_finite_shape(tensor(assets, f'scale_kv.v_res.mean.{i}', device, torch.float32), (L, f_feat), f'scale_kv.v_res.mean.{i}')
                s_i = _require_finite_shape(tensor(assets, f'scale_kv.v_res.std.{i}', device, torch.float32), (L, f_feat), f'scale_kv.v_res.std.{i}')
                if bool((s_i <= 0).any()):
                    raise AssetMismatch(f'scale_kv.v_res.std.{i} must be strictly positive')
                v_A_list.append(a_i)
                v_mean_list.append(m_i)
                v_std_list.append(s_i)
            v_res = (tuple(v_A_list), tuple(v_mean_list), tuple(v_std_list), v_a, v_B)

        return p, vres_feats, exact_chunk, wk, bk, e_raw, r_dec, b_dec, k_res, v_ro, v_res

    def compile_plan(
        self,
        assets,
        projections=None,
        *,
        device: torch.device,
        max_seq_len: int = 4096,
    ) -> CompiledScaleKVPlan:
        """Pre-stage SCALE-KV matrices, RoPE tables, and (in BF16 mode) fused R+W_ro on device."""
        device = torch.device(device)
        sig = _tensor_signature(assets.tensors)
        if (
            sig is not None
            and self._compiled_plan is not None
            and self._compiled_assets_ref is assets
            and self._compiled_plan.asset_signature == sig
            and self._compiled_plan.device == device
            and self._compiled_plan.max_seq_len >= max_seq_len
        ):
            return self._compiled_plan

        p, vres_feats, exact_chunk, wk, bk, e_raw, r_dec, b_dec, k_res, v_ro, v_res = self._validate_assets_and_route(assets, device)
        bf16_fused = p.numeric_version == SCALE_KV_BF16_NUMERIC_VERSION
        L = p.target.num_layers
        f_in = p.source.num_kv_heads * p.source.head_dim
        h_tgt = p.target.num_kv_heads
        d_tgt = p.target.head_dim
        f_out = h_tgt * d_tgt

        src_tables = rope_tables(p.source, max_seq_len, device, torch.bfloat16, native_cpu_init=True)
        tgt_tables = rope_tables(p.target, max_seq_len, device, torch.bfloat16, native_cpu_init=True)
        e_perm = e_raw.permute(0, 2, 1, 3).reshape(L, f_in, f_out)

        if bf16_fused:
            wk_staged = wk.to(torch.bfloat16).contiguous()
            bk_staged = bk.to(torch.bfloat16).unsqueeze(1).contiguous()
            if k_res is not None:
                k_A, k_a, k_B, k_mean, k_std = k_res
                k_A_s = k_A.to(torch.bfloat16).contiguous()
                k_a_s = k_a.to(torch.bfloat16).unsqueeze(1).contiguous()
                k_B_s = k_B.to(torch.bfloat16).contiguous()
                k_mean_s = k_mean.to(torch.bfloat16).unsqueeze(1).contiguous()
                k_std_s = None
                k_inv_std_s = (1.0 / k_std).to(torch.bfloat16).unsqueeze(1).contiguous()
            else:
                k_A_s = k_a_s = k_B_s = k_mean_s = k_std_s = k_inv_std_s = None

            e64 = r_staged = b_staged = w_ro_s = b_ro_s = None
            e_bf16 = e_perm.to(torch.bfloat16).contiguous()
            r_sum = r_dec + v_ro[0] if v_ro is not None else r_dec
            b_sum = b_dec + v_ro[1] if v_ro is not None else b_dec
            r_fused = r_sum.reshape(L * h_tgt, d_tgt, d_tgt).to(torch.bfloat16).contiguous()
            b_fused = b_sum.reshape(L * h_tgt, 1, d_tgt).to(torch.bfloat16).contiguous()

            if v_res is not None:
                v_A_l, v_m_l, v_s_l, v_a, v_B = v_res
                v_A_s = tuple(t.to(torch.bfloat16).contiguous() for t in v_A_l)
                v_mean_s = tuple(t.to(torch.bfloat16).unsqueeze(1).contiguous() for t in v_m_l)
                v_std_s = ()
                v_inv_std_s = tuple((1.0 / t).to(torch.bfloat16).unsqueeze(1).contiguous() for t in v_s_l)
                v_a_s = v_a.to(torch.bfloat16).unsqueeze(1).contiguous()
                v_B_s = v_B.to(torch.bfloat16).contiguous()
            else:
                v_A_s = v_mean_s = v_std_s = v_inv_std_s = ()
                v_a_s = v_B_s = None
        else:
            wk_staged = wk.contiguous()
            bk_staged = bk.contiguous()
            if k_res is not None:
                k_A, k_a, k_B, k_mean, k_std = k_res
                k_A_s = k_A.contiguous()
                k_a_s = k_a.contiguous()
                k_B_s = k_B.contiguous()
                k_mean_s = k_mean.contiguous()
                k_std_s = k_std.contiguous()
                k_inv_std_s = None
            else:
                k_A_s = k_a_s = k_B_s = k_mean_s = k_std_s = k_inv_std_s = None

            e64 = e_perm.double().contiguous()
            r_staged = r_dec.contiguous()
            b_staged = b_dec.contiguous()
            w_ro_s = v_ro[0].contiguous() if v_ro is not None else None
            b_ro_s = v_ro[1].contiguous() if v_ro is not None else None
            e_bf16 = r_fused = b_fused = None

            if v_res is not None:
                v_A_l, v_m_l, v_s_l, v_a, v_B = v_res
                v_A_s = tuple(t.contiguous() for t in v_A_l)
                v_mean_s = tuple(t.contiguous() for t in v_m_l)
                v_std_s = tuple(t.contiguous() for t in v_s_l)
                v_inv_std_s = ()
                v_a_s = v_a.contiguous()
                v_B_s = v_B.contiguous()
            else:
                v_A_s = v_mean_s = v_std_s = v_inv_std_s = ()
                v_a_s = v_B_s = None

        plan = CompiledScaleKVPlan(
            device=device,
            max_seq_len=max_seq_len,
            asset_signature=sig,
            bf16_fused=bf16_fused,
            layer_map=p.layer_map,
            vres_features=vres_feats,
            exact_chunk_size=exact_chunk,
            src_rope_tables=src_tables,
            tgt_rope_tables=tgt_tables,
            wk=wk_staged,
            bk=bk_staged,
            has_k_res=k_res is not None,
            k_A=k_A_s,
            k_a=k_a_s,
            k_B=k_B_s,
            k_mean=k_mean_s,
            k_std=k_std_s,
            k_inv_std=k_inv_std_s,
            e64=e64,
            r_dec=r_staged,
            b_dec=b_staged,
            w_ro=w_ro_s,
            b_ro=b_ro_s,
            e_bf16=e_bf16,
            r_fused=r_fused,
            b_fused=b_fused,
            v_A=v_A_s,
            v_mean=v_mean_s,
            v_std=v_std_s,
            v_inv_std=v_inv_std_s,
            v_a=v_a_s,
            v_B=v_B_s,
        )
        if sig is not None:
            self._compiled_assets_ref = assets
            self._compiled_plan = plan
        return plan

    def _pack_or_split(self, p, state, keys: torch.Tensor, values: torch.Tensor, *, return_packed: bool) -> TargetKV:
        L = p.target.num_layers
        h_tgt = p.target.num_kv_heads
        d_tgt = p.target.head_dim
        n = len(state.prefix.token_ids)
        if return_packed:
            with torch.inference_mode(False), torch.no_grad():
                packed_kv = torch.empty((L, n, h_tgt, 2 * d_tgt), device=keys.device, dtype=torch.bfloat16)
                packed_kv[:, :, :, :d_tgt].copy_(keys.transpose(1, 2).detach())
                packed_kv[:, :, :, d_tgt:].copy_(values.transpose(1, 2).detach())
                layers = tuple(
                    (
                        packed_kv[i, :, :, :d_tgt].transpose(0, 1).unsqueeze(0),
                        packed_kv[i, :, :, d_tgt:].transpose(0, 1).unsqueeze(0),
                    )
                    for i in range(L)
                )
            return TargetKV(p.target, p.reader, state.prefix, layers, fingerprint(p, state.prefix), packed_kv=packed_kv)

        layers = tuple(
            (keys[i:i + 1].contiguous(), values[i:i + 1].contiguous())
            for i in range(L)
        )
        return TargetKV(p.target, p.reader, state.prefix, layers, fingerprint(p, state.prefix), packed_kv=None)

    def _validate_hidden_features(self, state, p, vres_feats: str, v_A: tuple[torch.Tensor, ...]) -> None:
        if 'h' not in vres_feats:
            return
        h_idx = vres_feats.index('h')
        expected_dim = v_A[h_idx].shape[1]
        n = len(state.prefix.token_ids)
        device = state.kv[0][0].device
        for s in sorted(set(p.layer_map)):
            hid = state.hidden.get((s, 'attention_input'))
            if hid is None:
                raise MissingAsset(f'SCALE-KV V-residual hidden state missing for source layer {s}')
            if hid.ndim != 3 or hid.shape[0] != 1 or hid.shape[1] != n or hid.shape[2] != expected_dim or hid.device != device:
                raise AssetMismatch(f'invalid source hidden shape/device at layer {s}: {tuple(hid.shape)}')

    @torch.inference_mode()
    def convert(self, state, assets, projections=None, *, return_packed: bool = False) -> TargetKV:
        p = assets.profile
        if p.method_id != 'scale_kv_v1':
            raise AssetMismatch('wrong method assets; expected scale_kv_v1')
        device = validate_source(state, p, require_same_geometry=False)
        n = len(state.prefix.token_ids)
        max_len = max(4096, ((n + 255) // 256) * 256)
        plan = self.compile_plan(assets, projections, device=device, max_seq_len=max_len)
        self._validate_hidden_features(state, p, plan.vres_features, plan.v_A)

        L = p.target.num_layers
        h_src = p.source.num_kv_heads
        d_src = p.source.head_dim
        f_in = h_src * d_src
        h_tgt = p.target.num_kv_heads
        d_tgt = p.target.head_dim

        sk = torch.stack([state.kv[s][0] for s in plan.layer_map]).view(L, h_src, n, d_src)
        xk16 = rotate(sk, plan.src_rope_tables, inverse=True).transpose(1, 2).reshape(L, n, f_in)
        xv16 = torch.stack([state.kv[s][1] for s in plan.layer_map]).view(L, h_src, n, d_src).transpose(1, 2).reshape(L, n, f_in)

        if plan.bf16_fused:
            keys, values = self._convert_bf16_fused(state, plan, xk16, xv16, L, n, h_tgt, d_tgt)
        else:
            keys, values = self._convert_exact(state, plan, xk16, xv16, L, n, h_tgt, d_tgt)
        return self._pack_or_split(p, state, keys, values, return_packed=return_packed)

    def _convert_exact(
        self,
        state,
        plan: CompiledScaleKVPlan,
        xk16: torch.Tensor,
        xv16: torch.Tensor,
        L: int,
        n: int,
        h_tgt: int,
        d_tgt: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = plan.device
        feats = plan.vres_features
        with torch.autocast(device_type=device.type, enabled=False):
            # Keys: FP32 affine base + optional rank-r SiLU residual -> BF16 -> target Split-Half RoPE
            xk = xk16.float()
            base = torch.baddbmm(plan.bk.unsqueeze(1), xk, plan.wk)
            if plan.has_k_res:
                xs = (xk - plan.k_mean.unsqueeze(1)) / plan.k_std.unsqueeze(1)
                z = F.silu(torch.baddbmm(plan.k_a.unsqueeze(1), xs, plan.k_A))
                canonical = base + torch.bmm(z, plan.k_B)
            else:
                canonical = base
            k16 = canonical.view(L, n, h_tgt, d_tgt).transpose(1, 2).to(torch.bfloat16)
            keys = rotate(k16, plan.tgt_rope_tables, inverse=False)

            # Values: FP64 E projection -> BF16 Z bank -> FP32 decoder (+ readout) + optional V residual -> BF16
            values = torch.empty((L, h_tgt, n, d_tgt), device=device, dtype=torch.bfloat16)
            xv = xv16.float() if 'v' in feats else None
            chunk = plan.exact_chunk_size
            for l0 in range(0, L, chunk):
                l1 = min(L, l0 + chunk)
                c = l1 - l0
                if chunk == 1:
                    z_l = (xv16[l0].double() @ plan.e64[l0]).float().view(n, h_tgt, d_tgt).transpose(0, 1).to(torch.bfloat16)
                    zf = z_l.unsqueeze(0).float()
                    v = torch.einsum('bhnd,hdf->bhnf', zf, plan.r_dec[l0]) + plan.b_dec[l0].view(1, h_tgt, 1, d_tgt)
                    if plan.w_ro is not None:
                        ro = torch.einsum('bhnd,hde->bhne', zf, plan.w_ro[l0]) + plan.b_ro[l0].view(1, h_tgt, 1, d_tgt)
                        v = v + ro
                else:
                    z_c = torch.bmm(xv16[l0:l1].double(), plan.e64[l0:l1]).float().view(c, n, h_tgt, d_tgt).transpose(1, 2).to(torch.bfloat16)
                    zf = z_c.float()
                    v = torch.einsum('lhnd,lhdf->lhnf', zf, plan.r_dec[l0:l1]) + plan.b_dec[l0:l1].view(c, h_tgt, 1, d_tgt)
                    if plan.w_ro is not None:
                        ro = torch.einsum('lhnd,lhde->lhne', zf, plan.w_ro[l0:l1]) + plan.b_ro[l0:l1].view(c, h_tgt, 1, d_tgt)
                        v = v + ro

                if feats:
                    for layer in range(l0, l1):
                        pre = None
                        for i, feat in enumerate(feats):
                            if feat == 'k':
                                x = xk[layer]
                            elif feat == 'v':
                                x = xv[layer]
                            else:
                                x = state.hidden[(plan.layer_map[layer], 'attention_input')][0].float()
                            xs = (x - plan.v_mean[i][layer]) / plan.v_std[i][layer]
                            m = torch.matmul(xs, plan.v_A[i][layer])
                            pre = (plan.v_a[layer] + m) if pre is None else (pre + m)
                        delta = torch.matmul(F.silu(pre), plan.v_B[layer])
                        v[layer - l0] = v[layer - l0] + delta.view(n, h_tgt, d_tgt).transpose(0, 1)

                values[l0:l1].copy_(v)
        return keys, values

    def _convert_bf16_fused(
        self,
        state,
        plan: CompiledScaleKVPlan,
        xk16: torch.Tensor,
        xv16: torch.Tensor,
        L: int,
        n: int,
        h_tgt: int,
        d_tgt: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keys: batched BF16 Tensor Core GEMMs + Split-Half RoPE
        base = torch.baddbmm(plan.bk, xk16, plan.wk)
        if plan.has_k_res:
            xs = (xk16 - plan.k_mean) * plan.k_inv_std
            z = F.silu(torch.baddbmm(plan.k_a, xs, plan.k_A))
            canonical = torch.baddbmm(base, z, plan.k_B)
        else:
            canonical = base
        keys = rotate(canonical.view(L, n, h_tgt, d_tgt).transpose(1, 2), plan.tgt_rope_tables, inverse=False)

        # Values: batched BF16 basis projection + single pre-fused (R + W_ro) strided GEMM
        zbank = torch.bmm(xv16, plan.e_bf16).view(L, n, h_tgt, d_tgt).transpose(1, 2).reshape(L * h_tgt, n, d_tgt)
        values = torch.baddbmm(plan.b_fused, zbank, plan.r_fused).view(L, h_tgt, n, d_tgt)

        if plan.vres_features:
            pre = None
            for i, feat in enumerate(plan.vres_features):
                if feat == 'k':
                    x = xk16
                elif feat == 'v':
                    x = xv16
                else:
                    x = torch.stack([state.hidden[(s, 'attention_input')][0] for s in plan.layer_map]).to(torch.bfloat16)
                xs = (x - plan.v_mean[i]) * plan.v_inv_std[i]
                if pre is None:
                    pre = torch.baddbmm(plan.v_a, xs, plan.v_A[i])
                else:
                    pre = torch.baddbmm(pre, xs, plan.v_A[i])
            delta = torch.bmm(F.silu(pre), plan.v_B).view(L, n, h_tgt, d_tgt).transpose(1, 2)
            values = values + delta

        return keys, values
