import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from combine_jax.methods.asymptotic import QUANTILES, expected_limits
from combine_jax.methods.root_output import audit_crossings, write_limit_tree
from combine_jax.runtime.options import add_limits_command, request


def parse(*extra):
    parser = argparse.ArgumentParser()
    add_limits_command(parser.add_subparsers(dest='command'))
    return parser.parse_args(['limits','--workspace','workspace.root','--poi','r',*extra])


def test_public_cli_blinding_and_combine_options():
    config = request(parse('--run','expected','--noFitAsimov','--setParameters','MX=2000,MX=4000',
        '--setParameterRanges','r=0,20:MX=1000,6000','--freezeParameters','MX','--mass','125'))
    assert config['parameters'] == {'MX':4000.}
    assert config['ranges'] == {'r':[0.,20.],'MX':[1000.,6000.]}
    assert config['no_fit_asimov'] and config['signal_strength']==0.
    assert config['float64'] and config['static_guard_gib']==8.
    assert config['host_memory_limit_gib']==11.
    # -m defaults to 120, as in Combine (combine.cpp).
    assert request(parse())['mass']==120.
    assert request(parse('--host-memory-limit-gib','30'))['host_memory_limit_gib']==30.
    assert request(parse('--backend','cpu','--threads','2'))['cpu_threads']==2
    # The compiler guard goes up to 16 GiB on either backend, as for MultiDimFit.
    for backend in ('cpu', 'gpu'):
        assert request(parse('--backend',backend,'--jax-static-memory-limit-gib','16'))['static_guard_gib']==16.
    with pytest.raises(SystemExit):
        parse('--jax-static-memory-limit-gib','17')
    with pytest.raises(ValueError,match='pre-fit only'):
        request(parse('--run','expected'))
    for run in ('observed', 'both'):
        with pytest.raises(ValueError, match='observed AsymptoticLimits are not implemented'):
            request(parse('--run', run))
    with pytest.raises(ValueError,match='exactly one POI'):
        request(parse('--poi','r,r2'))


def test_root_output_is_standard_expected_ttree_and_unresolved_is_nan(tmp_path):
    import uproot
    result = expected_limits(lambda mu:.5*mu*mu,0.,10.)
    rows = audit_crossings(result)
    assert all(row['status']=='resolved' for row in rows)
    # Simulate the known missing-lower-bracket case. The numerical midpoint is
    # diagnostic only and must never become a reported limit.
    result['trace'] = [r for r in result['trace'] if r['quantile'] != .025]
    rows = audit_crossings(result)
    assert rows[0]['limit'] is None and rows[0]['status']=='unresolved_crossing'
    output = tmp_path/'higgsCombineTest.AsymptoticLimits.mH125.0.root'
    write_limit_tree(output,rows,mass=125,seed=4,wall_seconds=2.)
    with output.open('rb') as stream, uproot.open(stream) as handle:
        tree = handle['limit']
        assert tree.classname=='TTree'
        arrays = tree.arrays(library='np')
        assert len(arrays['limit']) == 5
        assert np.isnan(arrays['limit'][0])
        np.testing.assert_array_equal(arrays['quantileExpected'],np.array(QUANTILES,np.float32))
        assert all(arrays['iSeed']==4) and all(arrays['mh']==125)
    # As Combine, writing again replaces the file.
    write_limit_tree(output,rows,mass=120,seed=5,wall_seconds=1.)
    with output.open('rb') as stream, uproot.open(stream) as handle:
        arrays = handle['limit'].arrays(library='np')
        assert all(arrays['iSeed']==5) and all(arrays['mh']==120)


def test_workspace_only_import_matches_card_checked_import(counting_path):
    import jax
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.model import from_workspace, make_model_function
    with open_workspace(counting_path) as workspace:
        checked = from_workspace(workspace,'tests/cards/counting.txt')
        standalone = from_workspace(workspace)
    assert standalone.metadata['provenance']['channel_source']=='workspace_modelconfig'
    assert standalone.metadata['parameter_names']==checked.metadata['parameter_names']
    for name in checked.arrays:
        np.testing.assert_array_equal(standalone.arrays[name],checked.arrays[name])
    point = standalone.arrays['parameter_info__initial']
    values = [jax.value_and_grad(make_model_function(model))(point,jax.device_put(dict(model.arrays)))
              for model in (checked,standalone)]
    np.testing.assert_array_equal(values[0][0],values[1][0])
    np.testing.assert_array_equal(values[0][1],values[1][1])


def test_gpu_check_rejects_condor_mig_allocation_before_cuda(monkeypatch):
    from combine_jax.runtime.fit import verify
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','MIG-b05acb82-d929-50be-bab0-285bc5b18f63')
    with pytest.raises(RuntimeError,match='MIG allocations are unsupported'):
        verify('gpu')


@pytest.mark.parametrize('truncated', [False, True])
def test_failed_batch_fit_transfers_checkpoint_without_masking_failure(tmp_path, monkeypatch, truncated):
    from combine_jax.runtime import controller
    prefix = tmp_path/'runtime'
    prefix.mkdir()
    (prefix/'runtime.json').write_text(json.dumps(dict(files={}, native_version='10.3.3',
        native_library_sha256='test', native_cmssw='/unused', lcg_view='/unused')))
    output = tmp_path/'limit.root'
    workdir = tmp_path/'work'
    monkeypatch.chdir(tmp_path)  # the relative workspace.root must exist, as for Combine
    (tmp_path/'workspace.root').write_bytes(b'stand-in')
    checkpoint = dict(status='failed', profiles=[dict(status=0, value=12.5)],
        resources=dict(peak_rss_mib=1234.))

    def stage(command, environment, log, *, rss_limit_mib):
        assert rss_limit_mib==30*1024
        if log.name != 'import.log':
            assert environment['COMBINE_JAX_CPU_THREADS']=='2'
        if log.name == 'fit.log':
            (log.parent/'fit.json').write_text('{' if truncated else json.dumps(checkpoint))
            log.with_suffix('.resources.json').write_text(json.dumps(dict(
                status='failed', sampled_group_peak_rss_mib=12000.,
                processes_at_peak=[dict(pid=123, rss_mib=12000.)])))
            raise RuntimeError('original fit failure')
        return dict(wall_seconds=0.)

    monkeypatch.setattr(controller, 'stage', stage)
    args = parse('--runtime', str(prefix), '--workdir', str(workdir),
                 '--output', str(output), '--backend', 'cpu','--threads','2','--host-memory-limit-gib','30')
    with pytest.raises(RuntimeError, match='original fit failure'):
        controller.run_limits(args)
    receipt = json.loads(output.with_suffix('.json').read_text())
    assert receipt['status'] == 'failed' and 'original fit failure' in receipt['error']
    assert receipt['request']['host_memory_limit_gib']==30.
    assert receipt['request']['cpu_threads']==2
    assert receipt['stages']['fit']['processes_at_peak'] == [dict(pid=123, rss_mib=12000.)]
    assert not output.exists()
    if truncated:
        assert 'fit_checkpoint_error' in receipt and 'fit' not in receipt
    else:
        assert receipt['fit'] == checkpoint


def test_memory_guard_preserves_parent_and_child_attribution(tmp_path):
    import os
    import sys
    from combine_jax.runtime.controller import stage
    child = 'import time; data=bytearray(48*1024**2); time.sleep(30)'
    parent = ('import subprocess,sys,time; data=bytearray(48*1024**2); '
              f'subprocess.Popen([sys.executable,"-c",{child!r}]); time.sleep(30)')
    log = tmp_path/'stage.log'
    with pytest.raises(MemoryError, match='Process group RSS'):
        stage([sys.executable, '-c', parent], dict(os.environ), log, rss_limit_mib=96.)
    evidence = json.loads(log.with_suffix('.resources.json').read_text())
    assert evidence['status'] == 'failed' and evidence['sampled_group_peak_rss_mib'] > 96.
    rows = evidence['processes_at_peak']
    assert len(rows) >= 2 and sum(row['rss_mib'] for row in rows) > 96.
    assert any(row['parent_pid'] in {p['pid'] for p in rows} for row in rows)
    assert evidence['detailed_process_sample'] and evidence['returncode'] != 0
    assert all('pss_mib' in row or 'smaps_error' in row for row in evidence['detailed_process_sample'])


def test_limit_profiler_takes_the_16_gib_guard(counting_path):
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.limit_profile import LimitProfiler
    from combine_jax.tensor.model import from_workspace
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace)
    LimitProfiler(model, 'r', compiler_memory_limit_gib=16., defer_compile=True)
    with pytest.raises(ValueError, match='must not exceed 16 GiB'):
        LimitProfiler(model, 'r', compiler_memory_limit_gib=17., defer_compile=True)


def test_cpu_compiler_guard_stays_below_the_rss_guard():
    # On the CPU an executable's memory is host memory: a guard at or above the RSS limit passes executables
    # the RSS monitor kills before the guard can economize them. The controller checks it once the backend is known.
    from combine_jax.runtime.options import check_cpu_memory_guards
    with pytest.raises(ValueError, match='must stay below --host-memory-limit-gib 11 on the CPU'):
        check_cpu_memory_guards(request(parse('--backend','cpu','--jax-static-memory-limit-gib','12')))
    check_cpu_memory_guards(request(parse('--backend','cpu','--jax-static-memory-limit-gib','12',
                                          '--host-memory-limit-gib','30')))
    check_cpu_memory_guards(request(parse('--backend','gpu','--jax-static-memory-limit-gib','16')))


def test_limits_compile_within_the_rss_limit(monkeypatch):
    # The limit runtime hands its RSS limit to the LimitProfiler's concurrent compilations, as MultiDimFit does.
    from types import SimpleNamespace
    from combine_jax.methods import runner
    from combine_jax.tensor import limit_profile

    class Stop(Exception):
        pass

    class Profiler:
        def __init__(self, model, poi, **kwargs):
            pass

        def compile(self):
            raise Stop(self.host_memory_limit_gib)
    monkeypatch.setattr(runner, 'validate_expected_model', lambda *a, **k: {})
    monkeypatch.setattr(limit_profile, 'LimitProfiler', Profiler)
    with pytest.raises(Stop) as stopped:
        runner.run_expected_model(SimpleNamespace(metadata={}), 'r', host_memory_limit_gib=7.)
    assert stopped.value.args == (7.,)
