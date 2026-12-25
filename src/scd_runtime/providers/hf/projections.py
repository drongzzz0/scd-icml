"""Frozen target attention parameters, without a target prefill interface."""
import json
from pathlib import Path
import torch
from ...errors import MissingAsset, IdentityMismatch


class TargetProjectionProvider:
    def __init__(self, identity, tensors):
        self.identity = identity
        self.tensors = tensors
        self._compiled_device = None
        self._compiled_layers = {}
        self._batched_kv_plan = None

    @classmethod
    def from_assets(cls, assets):
        if assets.metadata.get('projection_model_sha256') != assets.profile.target.manifest_sha256:
            raise IdentityMismatch('projection model binding missing or different')
        return cls(assets.profile.target, assets.tensors)

    def prepare_device(self, device, layers):
        """Pre-bind BF16 projection tensors on the target device once at setup."""
        dev = torch.device(device)
        if self._compiled_device == dev and set(layers).issubset(self._compiled_layers):
            return
        cache = dict(self._compiled_layers) if self._compiled_device == dev else {}
        for layer in layers:
            if layer in cache:
                continue
            prefix = f'projection.{layer}.'
            try:
                wk = self.tensors[prefix + 'k_weight'].to(device=dev, dtype=torch.bfloat16)
                wv = self.tensors[prefix + 'v_weight'].to(device=dev, dtype=torch.bfloat16)
            except KeyError as exc:
                raise MissingAsset(f'projection weights missing for layer {layer}') from exc
            bk = self.tensors.get(prefix + 'k_bias')
            bv = self.tensors.get(prefix + 'v_bias')
            bk = None if bk is None else bk.to(device=dev, dtype=torch.bfloat16)
            bv = None if bv is None else bv.to(device=dev, dtype=torch.bfloat16)
            norm = self.tensors.get(prefix + 'k_norm')
            eps = None
            if norm is not None:
                raw_eps = self.tensors.get(prefix + 'norm_eps')
                if raw_eps is None:
                    raise MissingAsset('K norm epsilon missing')
                norm = norm.to(device=dev, dtype=torch.float32)
                eps = float(raw_eps)
            cache[layer] = (wk, bk, wv, bv, norm, eps)
        self._compiled_device = dev
        self._compiled_layers = cache

    def prepare_batched_kv(self, device, layers: tuple[int, ...]) -> bool:
        """Stack uniform Patch layers' (k_proj, v_proj) weights into one [P, H_in, 2*KV_dim] Tensor-Core bmm plan."""
        layers_tuple = tuple(layers)
        if not layers_tuple:
            self._batched_kv_plan = None
            return False
        dev = torch.device(device)
        if (
            self._batched_kv_plan is not None
            and self._batched_kv_plan['device'] == dev
            and self._batched_kv_plan['layers'] == layers_tuple
        ):
            return True
        self.prepare_device(dev, layers_tuple)
        entries = [self._compiled_layers[layer] for layer in layers_tuple]
        wk_shapes = {tuple(e[0].shape) for e in entries}
        wv_shapes = {tuple(e[2].shape) for e in entries}
        if len(wk_shapes) != 1 or len(wv_shapes) != 1:
            self._batched_kv_plan = None
            return False
        # Fuse [wk; wv] transposed for torch.bmm: [P, H_in, 2 * KV_dim]
        w_kv_t = torch.stack(
            [torch.cat((wk, wv), dim=0).transpose(0, 1) for wk, _, wv, _, _, _ in entries],
            dim=0,
        ).contiguous()
        has_bias = any(bk is not None or bv is not None for _, bk, _, bv, _, _ in entries)
        kv_dim = entries[0][0].shape[0]
        b_kv = None
        if has_bias:
            zero_vec = torch.zeros(kv_dim, device=dev, dtype=torch.bfloat16)
            b_kv = torch.stack(
                [
                    torch.cat((bk if bk is not None else zero_vec, bv if bv is not None else zero_vec), dim=0)
                    for _, bk, _, bv, _, _ in entries
                ],
                dim=0,
            ).unsqueeze(1).contiguous()
        has_norm = any(norm is not None for _, _, _, _, norm, _ in entries)
        norm_stack = None
        norm_eps = None
        if has_norm:
            if not all(norm is not None for _, _, _, _, norm, _ in entries):
                self._batched_kv_plan = None
                return False
            eps_set = {eps for _, _, _, _, _, eps in entries}
            if len(eps_set) != 1:
                self._batched_kv_plan = None
                return False
            norm_stack = torch.stack([norm for _, _, _, _, norm, _ in entries], dim=0)[:, None, None, :].contiguous()
            norm_eps = next(iter(eps_set))
        self._batched_kv_plan = {
            'device': dev,
            'layers': layers_tuple,
            'w_kv_t': w_kv_t,
            'b_kv': b_kv,
            'norm_stack': norm_stack,
            'norm_eps': norm_eps,
            'kv_dim': kv_dim,
        }
        return True

    def project_batched(self, layers: tuple[int, ...], stacked_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project [P, n, H_in] across all P Patch layers in one fused BF16 Tensor-Core bmm.

        Returns (k_all, v_all) each of shape [P, H, n, D] in bfloat16.
        """
        plan = self._batched_kv_plan
        if plan is None or plan['layers'] != tuple(layers) or plan['device'] != stacked_hidden.device:
            if not self.prepare_batched_kv(stacked_hidden.device, tuple(layers)):
                raw_k, raw_v = [], []
                for idx, layer in enumerate(layers):
                    k_i, v_i = self.project(layer, stacked_hidden[idx:idx + 1])
                    raw_k.append(k_i.to(torch.bfloat16))
                    raw_v.append(v_i.to(torch.bfloat16))
                return torch.cat(raw_k, dim=0), torch.cat(raw_v, dim=0)
            plan = self._batched_kv_plan

        P, n, _ = stacked_hidden.shape
        h, d = self.identity.num_kv_heads, self.identity.head_dim
        kv_dim = plan['kv_dim']
        x = stacked_hidden if stacked_hidden.dtype == torch.bfloat16 else stacked_hidden.to(dtype=torch.bfloat16)
        kv = torch.bmm(x, plan['w_kv_t'])
        if plan['b_kv'] is not None:
            kv = kv + plan['b_kv']
        k_flat, v_flat = kv.split(kv_dim, dim=-1)
        k = k_flat.reshape(P, n, h, d).transpose(1, 2)
        v = v_flat.reshape(P, n, h, d).transpose(1, 2)
        if plan['norm_stack'] is not None:
            kn = k.float()
            kn = kn * torch.rsqrt(kn.square().mean(-1, keepdim=True) + plan['norm_eps'])
            k = (kn * plan['norm_stack']).to(torch.bfloat16)
        return k, v

    def project(self, layer, hidden):
        h, d = self.identity.num_kv_heads, self.identity.head_dim
        x = hidden if hidden.dtype == torch.bfloat16 else hidden.to(dtype=torch.bfloat16)
        if self._compiled_device == x.device and layer in self._compiled_layers:
            wk, bk, wv, bv, norm, eps = self._compiled_layers[layer]
            k = torch.nn.functional.linear(x, wk, bk)
            v = torch.nn.functional.linear(x, wv, bv)
            k = k.reshape(1, -1, h, d).transpose(1, 2)
            v = v.reshape(1, -1, h, d).transpose(1, 2)
            if norm is not None:
                kn = k.float()
                kn = kn * torch.rsqrt(kn.square().mean(-1, keepdim=True) + eps)
                k = (kn * norm).to(x.dtype)
            return k, v

        prefix = f'projection.{layer}.'
        try:
            wk = self.tensors[prefix + 'k_weight']
            wv = self.tensors[prefix + 'v_weight']
        except KeyError as exc:
            raise MissingAsset(f'projection weights missing for layer {layer}') from exc
        bk = self.tensors.get(prefix + 'k_bias')
        bv = self.tensors.get(prefix + 'v_bias')
        k = torch.nn.functional.linear(x, wk.to(device=x.device, dtype=x.dtype), None if bk is None else bk.to(device=x.device, dtype=x.dtype))
        v = torch.nn.functional.linear(x, wv.to(device=x.device, dtype=x.dtype), None if bv is None else bv.to(device=x.device, dtype=x.dtype))
        k = k.reshape(1, -1, h, d).transpose(1, 2)
        v = v.reshape(1, -1, h, d).transpose(1, 2)
        norm = self.tensors.get(prefix + 'k_norm')
        if norm is not None:
            eps = self.tensors.get(prefix + 'norm_eps')
            if eps is None:
                raise MissingAsset('K norm epsilon missing')
            kn = k.float()
            kn = kn * torch.rsqrt(kn.square().mean(-1, keepdim=True) + float(eps))
            k = (kn * norm.to(kn.device)).to(x.dtype)
        return k, v


def extract_projection_tensors(root, layers):
    """Called only after verify_model; reads selected tensors, not a target forward."""
    from safetensors import safe_open
    from ...assets.manifest import safe_path
    root = Path(root)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    index = root / 'model.safetensors.index.json'
    if not index.is_file():
        index = root / 'pytorch_model.bin.index.json'
    bin_cache = {}

    def load_bin(path):
        if str(path) not in bin_cache:
            bin_cache.clear()
            bin_cache[str(path)] = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        return bin_cache[str(path)]

    if index.is_file():
        mapping = json.loads(index.read_text(encoding='utf-8'))['weight_map']
    else:
        single = root / 'model.safetensors'
        if single.is_file():
            with safe_open(str(single), framework='pt', device='cpu') as f:
                mapping = {k: single.name for k in f.keys()}
        else:
            single = root / 'pytorch_model.bin'
            if not single.is_file():
                raise MissingAsset('target model weights/index required')
            mapping = {k: single.name for k in load_bin(single)}

    result = {}
    for layer in layers:
        prefix = f'model.layers.{layer}.self_attn.'
        keys = [
            ('k_proj.weight', 'k_weight', True),
            ('v_proj.weight', 'v_weight', True),
            ('k_proj.bias', 'k_bias', False),
            ('v_proj.bias', 'v_bias', False),
            ('k_norm.weight', 'k_norm', False),
        ]
        for old, new, required in keys:
            key = prefix + old
            if key not in mapping:
                if required:
                    raise MissingAsset(key)
                continue
            shard = safe_path(root, mapping[key])
            if shard.suffix == '.safetensors':
                with safe_open(str(shard), framework='pt', device='cpu') as f:
                    result[f'projection.{layer}.{new}'] = f.get_tensor(key).clone()
            else:
                result[f'projection.{layer}.{new}'] = load_bin(shard)[key].clone()
            if new == 'k_norm':
                if 'rms_norm_eps' not in config:
                    raise MissingAsset('norm epsilon unavailable')
                result[f'projection.{layer}.norm_eps'] = torch.tensor(config['rms_norm_eps'])
    return result
