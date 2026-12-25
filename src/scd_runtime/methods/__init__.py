"""Separate method backends sharing explicit contracts."""
from ..contracts.types import SUPPORTED_METHOD_IDS
from ..errors import UnsupportedProfile


def get_backend(method_id: str):
    """Lazily instantiate the converter backend for a registered method_id."""
    if method_id == 'icml_reuse_patch':
        from .icml.backend import ICMLBackend
        return ICMLBackend()
    if method_id == 'scale_kv_v1':
        from .scale_kv.backend import ScaleKVBackend
        return ScaleKVBackend()
    raise UnsupportedProfile(f'unsupported method_id: {method_id!r}; expected one of {SUPPORTED_METHOD_IDS}')


__all__ = ['SUPPORTED_METHOD_IDS', 'get_backend']
