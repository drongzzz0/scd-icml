"""Checked translation of the pinned SCD-ICML Reuse/Patch checkpoint format."""
import torch
from ..errors import AssetMismatch, MissingAsset, UnsupportedProfile


def _bank_metadata(raw, role):
    embedded = raw[role].get('meta') or {}
    sidecar = raw.get(role + '_meta')
    if sidecar is not None:
        if not isinstance(sidecar, dict) or not sidecar:
            raise MissingAsset(f'{role} metadata is empty')
        if embedded and embedded != sidecar:
            raise AssetMismatch(f'{role} embedded and sidecar metadata differ')
        return sidecar
    if not embedded:
        raise MissingAsset(f'{role}_meta sidecar required for this TensorBundle')
    return embedded


def normalize_icml(raw, profile, metadata):
    from ..methods.icml.reuse import (
        COMPILED_NUMERIC_VERSIONS,
        check_numeric_version,
        reuse_uses_split_half_rope,
    )
    check_numeric_version(profile.numeric_version)
    use_split_half = reuse_uses_split_half_rope(profile)
    try:
        reuse = raw['reuse']
        patch = raw['patch']
        rmeta = _bank_metadata(raw, 'reuse')
        pmeta = _bank_metadata(raw, 'patch')
        ra = reuse['arrays']
        pa = patch['arrays']
    except KeyError as exc:
        raise MissingAsset('ICML requires reuse/patch TensorBundle files') from exc

    key_space = profile.route.get('reuse_key_space')
    flags = (rmeta.get('k_de_rope'), rmeta.get('k_re_rope'))
    if rmeta.get('group_size') != 1:
        raise UnsupportedProfile('released importer requires layerwise Reuse')
    if ((key_space == 'pre_rope' and flags != (True, True))
            or (key_space == 'post_rope' and (flags != (False, False) or profile.source.rope != profile.target.rope))
            or key_space not in ('pre_rope', 'post_rope')):
        raise UnsupportedProfile('Reuse archive and model RoPE contracts differ')
    if key_space == 'pre_rope':
        bank_layout = rmeta.get('rope_layout', 'interleaved')
        expected_layout = 'split_half' if use_split_half else 'interleaved'
        if bank_layout != expected_layout:
            raise UnsupportedProfile(
                f'Reuse archive rope_layout={bank_layout!r} differs from profile {profile.numeric_version!r} '
                f'(expected {expected_layout!r})'
            )
    if profile.numeric_version in COMPILED_NUMERIC_VERSIONS:
        groups = rmeta['group_layers']
        if len(groups) != profile.source.num_layers or any(len(value) != 1 for value in groups.values()):
            raise UnsupportedProfile('batched original Reuse requires one group per source layer')
        shapes = {
            tuple(tuple(ra[f'{name}.{gid}'].shape) for name in ('enc_k', 'enc_v', 'dec_k_b', 'dec_v_b'))
            for gid in groups
        }
        if len(shapes) != 1:
            raise UnsupportedProfile('original Reuse does not select its batched path for these shapes')
    if pmeta.get('fit_mode') != profile.route.get('fit_mode'):
        raise AssetMismatch('Patch fit mode differs from profile')

    result = {}
    for layer in profile.route['reuse_layers']:
        matches = [key for key, value in rmeta['group_layers'].items() if value == [layer]]
        if len(matches) != 1:
            raise AssetMismatch('layer-to-group binding differs')
        gid = matches[0]
        for old, new in (('enc_k', 'enc_k'), ('dec_k_b', 'dec_k'), ('enc_v', 'enc_v'), ('dec_v_b', 'dec_v')):
            try:
                result[f'reuse.{layer}.{new}'] = ra[f'{old}.{gid}'].detach().cpu().clone()
            except KeyError as exc:
                raise MissingAsset(str(exc)) from exc
        for kind in ('mean_a_k', 'mean_b_k', 'mean_a_v', 'mean_b_v'):
            if f'{kind}.{gid}' in ra:
                result[f'reuse.{layer}.{kind}'] = ra[f'{kind}.{gid}'].detach().cpu().clone()
            elif rmeta.get('center_before_svd'):
                raise MissingAsset('centered Reuse statistics missing')

    prefix = 'xnorm_nativekv_shared_residual_patch.'
    if pmeta['fit_mode'] == 'xnorm_nativekv_shared_residual_mlp_v1':
        result.update({
            'shared.' + key[len(prefix):]: value.detach().cpu().clone()
            for key, value in pa.items()
            if key.startswith(prefix)
        })
        if not any(key.startswith('shared.') for key in result):
            raise MissingAsset('shared residual state missing')
        metadata = {
            **metadata,
            'shared_num_blocks': pmeta['residual_num_blocks'],
            **(
                {'reuse_rope_layout': rmeta.get('rope_layout', 'interleaved')}
                if key_space == 'pre_rope'
                else {}
            ),
        }
    else:
        raise UnsupportedProfile('automatic ICML import supports shared-residual Patch banks')
    return result, metadata


def _extract_readout_tensors(readout_obj, num_layers: int, torch):
    state = readout_obj.get('state_dict', readout_obj) if isinstance(readout_obj, dict) else None
    if not isinstance(state, dict):
        raise AssetMismatch('SCALE-KV readout must be a dict or state_dict wrapper')
    weights = []
    biases = []
    for layer in range(num_layers):
        wk = f'layers.{layer}.weight'
        bk = f'layers.{layer}.bias'
        if wk not in state or bk not in state:
            raise MissingAsset(f'SCALE-KV readout missing {wk}/{bk}')
        weights.append(state[wk].detach().cpu().float())
        biases.append(state[bk].detach().cpu().float())
    return torch.stack(weights).contiguous(), torch.stack(biases).contiguous()


def normalize_scale_kv(raw, profile, metadata):
    """Checked translation of SCALE-KV (mapper/basis/readout/checkpoint) into canonical safetensors."""
    from ..methods.scale_kv.backend import check_scale_kv_numeric_version, parse_vres_features

    if profile.method_id != 'scale_kv_v1':
        raise AssetMismatch('normalize_scale_kv requires method_id="scale_kv_v1"')
    check_scale_kv_numeric_version(profile.numeric_version)
    vres_feats = parse_vres_features(profile.route)

    try:
        mapper = raw['mapper']
        basis = raw['basis']
    except KeyError as exc:
        raise MissingAsset('SCALE-KV import requires mapper and basis inputs') from exc

    L = profile.target.num_layers
    f_in = profile.source.num_kv_heads * profile.source.head_dim
    h_tgt = profile.target.num_kv_heads
    d_tgt = profile.target.head_dim
    f_out = h_tgt * d_tgt

    if 'layer_map' in mapper and list(mapper['layer_map']) != list(profile.layer_map):
        raise AssetMismatch('SCALE-KV mapper layer_map differs from profile')

    weights = mapper.get('weights')
    if not isinstance(weights, (list, tuple)) or len(weights) != L:
        raise AssetMismatch(f'SCALE-KV mapper weights length mismatch; expected {L}')
    wk_list = []
    bk_list = []
    for layer, entry in enumerate(weights):
        w_k = entry[0] if isinstance(entry, (list, tuple)) else entry
        if not isinstance(w_k, torch.Tensor) or tuple(w_k.shape) != (f_in + 1, f_out):
            raise AssetMismatch(f'SCALE-KV mapper weight[{layer}] shape differs from {(f_in + 1, f_out)}')
        w_k_cpu = w_k.detach().cpu().float()
        wk_list.append(w_k_cpu[:-1])
        bk_list.append(w_k_cpu[-1])

    for key in ('E', 'R', 'b'):
        if key not in basis or len(basis[key]) != L:
            raise MissingAsset(f'SCALE-KV basis missing {key} for {L} layers')

    e_stack = torch.stack([x.detach().cpu() for x in basis['E']]).contiguous()
    r_stack = torch.stack([x.detach().cpu().float() for x in basis['R']]).contiguous()
    b_stack = torch.stack([x.detach().cpu().float() for x in basis['b']]).contiguous()
    if tuple(e_stack.shape) != (L, h_tgt, f_in, d_tgt):
        raise AssetMismatch(f'SCALE-KV basis.E shape {tuple(e_stack.shape)} != {(L, h_tgt, f_in, d_tgt)}')
    if tuple(r_stack.shape) != (L, h_tgt, d_tgt, d_tgt) or tuple(b_stack.shape) != (L, h_tgt, d_tgt):
        raise AssetMismatch('SCALE-KV basis R/b geometry differs from target')

    result = {
        'scale_kv.k_weight': torch.stack(wk_list).contiguous(),
        'scale_kv.k_bias': torch.stack(bk_list).contiguous(),
        'scale_kv.v_basis_E': e_stack,
        'scale_kv.v_decoder_R': r_stack,
        'scale_kv.v_decoder_b': b_stack,
    }

    checkpoint = raw.get('checkpoint')
    if checkpoint is not None and not isinstance(checkpoint, dict):
        raise AssetMismatch('SCALE-KV checkpoint input must be a dict')

    # Readout: joint checkpoint['readout'] takes precedence over base raw['readout']
    readout_src = None
    if checkpoint is not None and checkpoint.get('readout') is not None:
        readout_src = checkpoint['readout']
    elif raw.get('readout') is not None:
        readout_src = raw['readout']
    if readout_src is not None:
        w_ro, b_ro = _extract_readout_tensors(readout_src, L, torch)
        result['scale_kv.v_readout.weight'] = w_ro
        result['scale_kv.v_readout.bias'] = b_ro
    elif profile.route.get('has_v_readout') is True:
        raise MissingAsset('SCALE-KV profile declares has_v_readout=True but no readout provided')

    # K residual: from checkpoint['residual'] or direct raw['residual']
    residual_src = None
    if checkpoint is not None and checkpoint.get('residual') is not None:
        residual_src = checkpoint['residual']
    elif raw.get('residual') is not None:
        residual_src = raw['residual']
    if residual_src is not None:
        for name in ('A', 'a', 'B', 'mean', 'std'):
            if name not in residual_src:
                raise MissingAsset(f'SCALE-KV K residual missing {name}')
            result[f'scale_kv.k_res.{name}'] = residual_src[name].detach().cpu().float().contiguous()
    elif profile.route.get('has_k_residual') is True:
        raise MissingAsset('SCALE-KV profile declares has_k_residual=True but no residual provided')

    # V residual: from checkpoint['vres'] or raw['vres']
    vres_src = None
    vres_cfg = None
    if checkpoint is not None and checkpoint.get('vres') is not None:
        vres_src = checkpoint['vres']
        vres_cfg = checkpoint.get('vres_cfg') or {}
    elif raw.get('vres') is not None:
        vres_src = raw['vres']
        vres_cfg = raw.get('vres_cfg') or {}
    if vres_feats:
        if vres_src is None:
            raise MissingAsset(f'SCALE-KV profile requires vres_features={vres_feats!r} but no vres provided')
        cfg_feats = vres_cfg.get('features') if isinstance(vres_cfg, dict) else None
        if cfg_feats is not None and cfg_feats != vres_feats:
            raise AssetMismatch(f'SCALE-KV vres_cfg features {cfg_feats!r} != profile {vres_feats!r}')
        for name in ('a', 'B'):
            if name not in vres_src:
                raise MissingAsset(f'SCALE-KV V residual missing {name}')
            result[f'scale_kv.v_res.{name}'] = vres_src[name].detach().cpu().float().contiguous()
        for i in range(len(vres_feats)):
            a_key = f'A.{i}'
            m_key = f'mean{i}' if f'mean{i}' in vres_src else f'mean.{i}'
            s_key = f'std{i}' if f'std{i}' in vres_src else f'std.{i}'
            for k_src, k_dst in ((a_key, f'scale_kv.v_res.A.{i}'), (m_key, f'scale_kv.v_res.mean.{i}'), (s_key, f'scale_kv.v_res.std.{i}')):
                if k_src not in vres_src:
                    raise MissingAsset(f'SCALE-KV V residual missing {k_src}')
                result[k_dst] = vres_src[k_src].detach().cpu().float().contiguous()
    elif vres_src is not None:
        raise AssetMismatch('SCALE-KV checkpoint contains vres weights but profile vres_features is empty')

    metadata = {
        **metadata,
        'scale_kv_format': 'scale_kv_v1',
        'scale_kv_has_k_residual': 'scale_kv.k_res.A' in result,
        'scale_kv_has_v_readout': 'scale_kv.v_readout.weight' in result,
        'scale_kv_vres_features': vres_feats,
    }
    return result, metadata
