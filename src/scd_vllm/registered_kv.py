"""Bind scheduler-block views through the public worker registration interface."""
import re

from scd_runtime.errors import UnsupportedProfile
from .layout import detect_kv_layout


class RegisteredKVMixin:
    def _cache_contract(self):
        core = getattr(self, 'core', self)
        return core.profile, core.capability

    def register_kv_caches(self, kv_caches):
        events = getattr(self, '_events', None)
        if events is not None and events.owner is not None and events.owner._jobs:
            raise UnsupportedProfile('cannot replace registered destinations during an in-flight transfer')
        # Failed re-registration must not leave stale destinations usable.
        self._scd_registered_kv = None
        self._scd_registered_layout = None
        profile, capability = self._cache_contract()
        if not isinstance(kv_caches, dict) or not kv_caches:
            raise UnsupportedProfile('registered KV cache mapping required')
        tp_size = max(1, int(getattr(capability, 'tp', 1) or 1))
        allow_fp16 = getattr(capability, 'dtype', 'bfloat16') == 'float16'
        destinations = {}
        geometries = set()
        for name, tensor in kv_caches.items():
            match = re.search(r'(?:^|\.)layers\.(\d+)\.', name) if isinstance(name, str) else None
            if match is None:
                raise UnsupportedProfile('registered attention layer name is unsupported')
            index = int(match.group(1))
            if index in destinations:
                raise UnsupportedProfile('duplicate registered attention layer')
            layout_kind, num_blocks, _ = detect_kv_layout(
                tensor,
                num_kv_heads=profile.target.num_kv_heads,
                block_size=capability.block_size,
                head_dim=profile.target.head_dim,
                tp_size=tp_size,
                allow_fp16=allow_fp16,
            )
            destinations[index] = tensor
            geometries.add((layout_kind, num_blocks, tensor.dtype, tensor.device))
        if set(destinations) != set(range(profile.target.num_layers)) or len(geometries) != 1:
            raise UnsupportedProfile('registered attention layers incomplete or inconsistent')
        # Keep original references, including non-contiguous views sharing a
        # backing allocation. Cloning would disconnect injection from attention.
        self._scd_registered_kv = destinations
        self._scd_registered_layout = next(iter(geometries))[0]

    def unregister_kv_caches(self):
        events = getattr(self, '_events', None)
        if events is not None and events.owner is not None and events.owner._jobs:
            raise UnsupportedProfile('cannot unregister destinations during an in-flight transfer')
        self._scd_registered_kv = None
        self._scd_registered_layout = None

    def _registered_destinations(self):
        destinations = getattr(self, '_scd_registered_kv', None)
        if destinations is None:
            raise UnsupportedProfile('worker KV caches are not registered')
        return destinations
