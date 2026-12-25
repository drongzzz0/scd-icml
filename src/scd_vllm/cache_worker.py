"""Worker extension exposing registered KV cache status without reader monkeypatches."""
from scd_runtime.contracts.identity import profile_fingerprint
from scd_runtime.errors import UnsupportedProfile


def unwrap_scd_connector(connector):
    """Unwrap thin delegators (upstream SCDConnectorV1 / SCDConnectorV1Impl) to the concrete connector."""
    seen = set()
    current = connector
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        nxt = getattr(current, '_scd_connector', None)
        if nxt is None:
            nxt = getattr(current, '_impl', None)
        if nxt is None:
            break
        current = nxt
    return current


class SCDCacheWorkerExtension:
    def scd_cache_status(self):
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        connector = unwrap_scd_connector(get_kv_transfer_group())
        destinations = connector._registered_destinations()
        profile, capability = connector._cache_contract()
        if not destinations:
            raise UnsupportedProfile('no registered KV cache layers')
        first = next(iter(destinations.values()))
        from .layout import detect_kv_layout
        layout_kind, num_blocks, _ = detect_kv_layout(
            first,
            num_kv_heads=profile.target.num_kv_heads,
            block_size=capability.block_size,
            head_dim=profile.target.head_dim,
            tp_size=max(1, int(getattr(capability, 'tp', 1) or 1)),
            allow_fp16=getattr(capability, 'dtype', 'bfloat16') == 'float16',
        )
        return {
            'profile_fingerprint': profile_fingerprint(profile),
            'registered_layers': len(destinations),
            'layout': layout_kind,
            'block_size': capability.block_size,
            'num_blocks': num_blocks,
            'capacity_tokens': int(num_blocks * capability.block_size),
            'device_types': sorted({t.device.type for t in destinations.values()}),
        }
