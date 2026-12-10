"""Pip mode: without a CMSSW runtime every stage runs in this interpreter, native Combine from the
higgs-combine-tool wheel. The end-to-end test needs that wheel at a supported version (PIP_NATIVE)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from combine_jax.runtime import controller
from combine_jax.runtime.import_model import native_conventions
from combine_jax.runtime.native_asimov import PIP_NATIVE


def fake_wheel(tmp_path, monkeypatch, version):
    package = tmp_path/'site'/'cms_combine'
    (package/'lib').mkdir(parents=True)
    (package/'lib'/'libHiggsAnalysisCombinedLimit.so').write_bytes(b'stand-in library')
    module = types.ModuleType('cms_combine')
    module.__version__, module.__file__ = version, str(package/'__init__.py')
    cli = types.ModuleType('cms_combine.cli')
    cli.runtime_environment = lambda: dict(os.environ, ROOTSYS='/wheel/root', CMSSW_BASE=str(package/'cmssw'),
                                           LD_LIBRARY_PATH=str(package/'lib'), ROOT_INCLUDE_PATH='/wheel/include')
    monkeypatch.setitem(sys.modules, 'cms_combine', module)
    monkeypatch.setitem(sys.modules, 'cms_combine.cli', cli)
    return package


@pytest.mark.parametrize('wheel', ('11.0.0.post1', '11.0.0.post2'))
def test_without_a_runtime_every_stage_runs_in_this_interpreter(tmp_path, monkeypatch, wheel):
    package = fake_wheel(tmp_path, monkeypatch, wheel)
    monkeypatch.delenv('DHI_COMBINE_JAX', raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path/'workspace.root').write_bytes(b'stand-in')
    seen = {}

    def stage(command, environment, log, *, rss_limit_mib, on_poll=None):
        seen[log.stem] = (command, environment)
        if log.stem == 'fit':
            raise RuntimeError('stop after the fit command')
        return dict(wall_seconds=0.)
    monkeypatch.setattr(controller, 'stage', stage)
    import argparse
    from combine_jax.runtime.options import add_limits_command
    parser = argparse.ArgumentParser()
    add_limits_command(parser.add_subparsers(dest='command'))
    args = parser.parse_args(['limits', 'workspace.root', '--redefineSignalPOIs', 'r', '--run', 'blind',
                              '--backend', 'cpu', '--workdir', str(tmp_path/'work'), '--output', str(tmp_path/'limit.root')])
    with pytest.raises(RuntimeError, match='stop after the fit'):
        controller.run_limits(args)
    request = json.loads((tmp_path/'work'/'request.json').read_text())
    assert request['native_mode'] == 'pip' and request['native_version'] == wheel
    receipt = json.loads((tmp_path/'limit.json').read_text())
    assert receipt['runtime']['mode'] == 'pip' and receipt['runtime']['python'] == sys.executable
    native, env = seen['native_asimov']
    assert native[0] == sys.executable and native[1].endswith('combine_jax/runtime/native_asimov.py')
    # The wheel's launcher environment, with one native thread.
    assert env['LD_LIBRARY_PATH'] == str(package/'lib') and env['ROOTSYS'] == '/wheel/root'
    assert env['OMP_NUM_THREADS'] == '1'
    importer, env = seen['import']
    assert importer[:3] == [sys.executable, '-m', 'combine_jax.runtime.import_model'] and env['JAX_PLATFORMS'] == 'cpu'
    for name, module in (('device_check', 'combine_jax.runtime.fit'), ('fit', 'combine_jax.runtime.fit')):
        command, env = seen[name]
        assert command[:3] == [sys.executable, '-m', module]
        assert '--xla_cpu_multi_thread_eigen=false' in env['XLA_FLAGS'] and env['JAX_ENABLE_X64'] == 'true'


def test_pip_mode_refuses_combine_without_the_createhistogram_fix(tmp_path, monkeypatch):
    fake_wheel(tmp_path, monkeypatch, '11.0.0')
    with pytest.raises(RuntimeError, match='HiggsAnalysis-CombinedLimit#1345'):
        controller.PipRuntime()


def test_the_importer_follows_the_native_root():
    assert native_conventions('6.30/07') == ('root630', 'clip')
    assert native_conventions('6.40.00') == ('root640', 'reject')
    with pytest.raises(RuntimeError, match='6.30 or 6.40'):
        native_conventions('6.36/04')


def wheel_version():
    try:
        import cms_combine
    except ImportError:
        return None
    return cms_combine.__version__


@pytest.mark.skipif(wheel_version() not in PIP_NATIVE, reason='needs a supported higgs-combine-tool wheel')
def test_pip_mode_scan_and_limits_match_the_wheels_native_combine(tmp_path):
    import uproot
    card = Path(__file__).parent/'cards'/'counting.txt'
    (tmp_path/'counting.txt').write_text(card.read_text())
    binary = Path(sys.executable).parent
    env = {k: v for k, v in os.environ.items() if k not in ('DHI_COMBINE_JAX', 'PYTHONPATH')}
    env['PATH'] = str(binary)+os.pathsep+env.get('PATH', '')

    def call(*command):
        subprocess.run(command, cwd=tmp_path, env=env, check=True, capture_output=True)
    scan = ['--redefineSignalPOIs', 'r', '-t', '-1', '--setParameters', 'r=1', '--setParameterRanges', 'r=0,3',
            '--algo', 'grid', '--points', '4', '--alignEdges', '1', '-m', '120']
    call(str(binary/'combine-jax'), '-M', 'MultiDimFit', 'counting.txt', *scan, '--backend', 'cpu', '-n', '.jax',
         '--workdir', 'scan')
    call(str(binary/'combine'), '-M', 'MultiDimFit', 'counting.txt', *scan, '-n', '.native')
    trees = {n: uproot.open(tmp_path/f'higgsCombine.{n}.MultiDimFit.mH120.root')['limit'].arrays(['r', 'deltaNLL'],
             library='np') for n in ('jax', 'native')}
    assert list(trees['jax']['r']) == list(trees['native']['r'])
    assert max(abs(2*(trees['jax']['deltaNLL']-trees['native']['deltaNLL']))) < 1e-3
    call(str(binary/'combine-jax'), '-M', 'AsymptoticLimits', 'counting.txt', '--redefineSignalPOIs', 'r',
         '--run', 'blind', '-m', '120', '--backend', 'cpu', '-n', '.jax', '--workdir', 'limits')
    call(str(binary/'combine'), '-M', 'AsymptoticLimits', 'counting.txt', '--run', 'blind', '-n', '.native')
    limits = {n: uproot.open(tmp_path/f'higgsCombine.{n}.AsymptoticLimits.mH120.root')['limit']['limit'].array(
              library='np') for n in ('jax', 'native')}
    assert max(abs(limits['jax']/limits['native']-1)) < 1e-3
