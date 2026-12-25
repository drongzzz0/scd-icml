"""Verify vllm.general_plugins entry-point configuration, idempotent registration, and SCDConnectorV1Impl dispatch."""
from pathlib import Path
import sys
import tomllib
from types import ModuleType, SimpleNamespace

import pytest

import scd_vllm.plugin as plugin_mod
from scd_vllm.vllm_v1_adapter import SCDConnectorV1Impl


def test_pyproject_declares_vllm_general_plugins_entrypoint():
    pyproject = Path(__file__).resolve().parents[2] / 'pyproject.toml'
    data = tomllib.loads(pyproject.read_text(encoding='utf-8'))
    ep = data['project']['entry-points']['vllm.general_plugins']
    assert ep == {'scd_icml': 'scd_vllm.plugin:register'}
    # PEP 621 regression guard: dependencies must live under [project], never [project.urls]
    assert isinstance(data['project'].get('dependencies'), list) and data['project']['dependencies']
    urls = data['project'].get('urls', {})
    assert 'dependencies' not in urls
    assert all(isinstance(v, str) for v in urls.values())


def test_plugin_register_is_idempotent_and_registers_all_three_connectors(monkeypatch):
    registered = {}

    class FakeFactory:
        _registry = registered

        @classmethod
        def register_connector(cls, name: str, module_path: str, class_name: str):
            if name in cls._registry:
                raise ValueError(f'duplicate registration: {name}')
            cls._registry[name] = (module_path, class_name)

    parts = ['vllm', 'vllm.distributed', 'vllm.distributed.kv_transfer', 'vllm.distributed.kv_transfer.kv_connector']
    for pkg_name in parts:
        mod = ModuleType(pkg_name)
        mod.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, pkg_name, mod)
    fake_mod = ModuleType('vllm.distributed.kv_transfer.kv_connector.factory')
    fake_mod.KVConnectorFactory = FakeFactory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'vllm.distributed.kv_transfer.kv_connector.factory', fake_mod)
    monkeypatch.setattr(plugin_mod, '_REGISTERED', False)

    first = plugin_mod.register()
    second = plugin_mod.register()  # Second call must be a clean no-op

    assert first == ['SCDConnectorV1', 'SCDGPUConnectorV1', 'SCDPreloadedConnector']
    assert second == []
    assert registered == {
        'SCDConnectorV1': ('scd_vllm.vllm_v1_adapter', 'SCDConnectorV1Impl'),
        'SCDGPUConnectorV1': ('scd_vllm.resident_connector', 'SCDGPUConnectorV1'),
        'SCDPreloadedConnector': ('scd_vllm.preloaded_connector', 'SCDPreloadedConnector'),
    }


@pytest.mark.parametrize(
    ('extra', 'expected_mode'),
    [
        ({'store_root': '/tmp/store'}, 'file'),
        ({'resident_session': 'a' * 32}, 'resident'),
        ({'shared_storage_path': '/tmp/example'}, 'preloaded'),
        ({'mode': 'gpu'}, 'resident'),
        ({'mode': 'store'}, 'file'),
        ({'mode': 'preloaded'}, 'preloaded'),
    ],
)
def test_scd_connector_v1_impl_mode_dispatch(monkeypatch, extra, expected_mode):
    created = []

    class DummyDelegate:
        def __init__(self, cfg, role, kv_cache_config=None):
            created.append((expected_mode, role, kv_cache_config))

        def get_num_new_matched_tokens(self, req, n):
            return 16, False

    if expected_mode == 'file':
        monkeypatch.setattr('scd_vllm.connector.SCDConnectorV1', DummyDelegate)
    elif expected_mode == 'resident':
        monkeypatch.setattr('scd_vllm.resident_connector.SCDGPUConnectorV1', DummyDelegate)
    else:
        monkeypatch.setattr('scd_vllm.preloaded_connector.SCDPreloadedConnector', DummyDelegate)

    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=dict(extra))
    )
    adapter = SCDConnectorV1Impl(vllm_cfg, role='worker', kv_cache_config='kv_cfg')
    assert adapter.mode == expected_mode
    assert created == [(expected_mode, 'worker', 'kv_cfg')]
    assert adapter.get_num_new_matched_tokens('r', 0) == (16, False)


def test_scd_connector_v1_impl_rejects_unknown_mode():
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={'mode': 'unknown_backend'})
    )
    with pytest.raises(ValueError, match='Unsupported SCDConnectorV1 mode'):
        SCDConnectorV1Impl(vllm_cfg, role='worker')


def test_scd_connector_v1_impl_forwards_all_lifecycle_and_async_hooks(monkeypatch):
    events = []

    class DummyDelegate:
        def __init__(self, cfg, role, kv_cache_config=None):
            events.append(('init', role))

        def register_kv_caches(self, kv_caches):
            events.append(('register_kv_caches', list(kv_caches)))

        def unregister_kv_caches(self):
            events.append(('unregister_kv_caches',))

        def bind_connector_metadata(self, meta):
            events.append(('bind_connector_metadata', meta))

        def clear_connector_metadata(self):
            events.append(('clear_connector_metadata',))

        def get_transfer_results(self, finished_req_ids):
            events.append(('get_transfer_results', set(finished_req_ids)))
            return SimpleNamespace(finished_recving={'r1'}, failed_recving=set())

        def get_block_ids_with_load_errors(self):
            events.append(('get_block_ids_with_load_errors',))
            return {3, 4}

        def update_connector_output(self, output):
            events.append(('update_connector_output', output))

        def take_events(self):
            events.append(('take_events',))
            yield 'ev-0'

        def shutdown(self):
            events.append(('shutdown',))

    monkeypatch.setattr('scd_vllm.resident_connector.SCDGPUConnectorV1', DummyDelegate)
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={'mode': 'resident'})
    )
    adapter = SCDConnectorV1Impl(vllm_cfg, role='worker', kv_cache_config='kv_cfg')
    adapter.register_kv_caches({'l0': 't'})
    adapter.bind_connector_metadata('meta')
    assert adapter.get_transfer_results({'r1'}).finished_recving == {'r1'}
    assert adapter.get_block_ids_with_load_errors() == {3, 4}
    adapter.update_connector_output('out')
    assert list(adapter.take_events()) == ['ev-0']
    adapter.clear_connector_metadata()
    adapter.unregister_kv_caches()
    adapter.shutdown()

    assert [e[0] for e in events] == [
        'init',
        'register_kv_caches',
        'bind_connector_metadata',
        'get_transfer_results',
        'get_block_ids_with_load_errors',
        'update_connector_output',
        'take_events',
        'clear_connector_metadata',
        'unregister_kv_caches',
        'shutdown',
    ]


def test_cache_worker_unwraps_delegating_connectors_and_rejects_empty_destinations(monkeypatch):
    import torch
    from scd_runtime.errors import UnsupportedProfile
    from scd_vllm.cache_worker import SCDCacheWorkerExtension, unwrap_scd_connector

    concrete = SimpleNamespace(
        _registered_destinations=lambda: {},
        _cache_contract=lambda: (SimpleNamespace(), SimpleNamespace(block_size=16)),
    )
    wrapped = SimpleNamespace(_scd_connector=SimpleNamespace(_impl=concrete))
    assert unwrap_scd_connector(wrapped) is concrete

    fake_kv_transfer = ModuleType('vllm.distributed.kv_transfer')
    fake_kv_transfer.get_kv_transfer_group = lambda: wrapped  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'vllm.distributed.kv_transfer', fake_kv_transfer)

    ext = SCDCacheWorkerExtension()
    with pytest.raises(UnsupportedProfile, match='no registered KV cache layers'):
        ext.scd_cache_status()

    # Verify projections.prepare_device preserves previously compiled layers on same device
    from scd_runtime.providers.hf.projections import TargetProjectionProvider

    tensors = {
        'projection.0.k_weight': torch.zeros(4, 4, dtype=torch.bfloat16),
        'projection.0.v_weight': torch.zeros(4, 4, dtype=torch.bfloat16),
        'projection.1.k_weight': torch.zeros(4, 4, dtype=torch.bfloat16),
        'projection.1.v_weight': torch.zeros(4, 4, dtype=torch.bfloat16),
    }
    proj = TargetProjectionProvider(SimpleNamespace(num_kv_heads=1, head_dim=4), tensors)
    proj.prepare_device(torch.device('cpu'), (0,))
    proj.prepare_device(torch.device('cpu'), (1,))
    assert set(proj._compiled_layers) == {0, 1}


def test_upstream_pr_bundle_files_match_patch_and_apply_cleanly(tmp_path):
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    pr_root = repo_root / 'upstream_pr'
    patch_text = (pr_root / 'scd_connector_v1.patch').read_text(encoding='utf-8')
    for rel in (
        'vllm/distributed/kv_transfer/kv_connector/v1/scd_connector.py',
        'tests/v1/kv_connector/unit/test_scd_connector_v1.py',
        'examples/disaggregated/scd_connector/README.md',
        'examples/disaggregated/scd_connector/cross_model_kv_handoff.py',
    ):
        assert f'diff --git a/{rel} b/{rel}' in patch_text
        # Confirm get_transfer_results is present in both files/ and patch
        if rel.endswith('scd_connector.py'):
            file_text = (pr_root / 'files' / rel).read_text(encoding='utf-8')
            assert 'def get_transfer_results' in file_text
            assert '+    def get_transfer_results' in patch_text

    # Dry-run apply_to_vllm_checkout.py onto a mock checkout
    mock_vllm = tmp_path / 'vllm'
    (mock_vllm / 'vllm/distributed/kv_transfer/kv_connector').mkdir(parents=True)
    (mock_vllm / 'vllm/distributed/kv_transfer/kv_connector/factory.py').write_text(
        '# factory\n', encoding='utf-8'
    )
    (mock_vllm / 'docs/features').mkdir(parents=True)
    (mock_vllm / 'docs/features/disagg_prefill.md').write_text(
        'Now supports 9 types of connectors:\n\n'
        '--kv-transfer-config \'{"kv_connector":"FlexKVConnectorV1","kv_role":"kv_both"}\'\n  ```\n',
        encoding='utf-8',
    )
    spec = importlib.util.spec_from_file_location('apply_pr', pr_root / 'apply_to_vllm_checkout.py')
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    touched = mod.apply_bundle(mock_vllm, pr_root)
    assert 'vllm/distributed/kv_transfer/kv_connector/v1/scd_connector.py' in touched
    assert 'vllm/distributed/kv_transfer/kv_connector/factory.py' in touched
    assert '"SCDConnectorV1"' in (mock_vllm / 'vllm/distributed/kv_transfer/kv_connector/factory.py').read_text(encoding='utf-8')
    assert 'Now supports 10 types of connectors:' in (mock_vllm / 'docs/features/disagg_prefill.md').read_text(encoding='utf-8')
