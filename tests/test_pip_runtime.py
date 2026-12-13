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
from combine_jax.runtime.import_model import check_importer, native_conventions
from combine_jax.runtime.native_library import PIP_NATIVE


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


def cmssw_area(tmp_path, monkeypatch, release='v11.1.0'):
    """A CMSSW environment (cmsenv) with a Combine build and no higgs-combine-tool wheel."""
    base = tmp_path/'CMSSW_17_0_0'
    (base/'src/HiggsAnalysis/CombinedLimit/bin').mkdir(parents=True)
    (base/'src/HiggsAnalysis/CombinedLimit/bin/combine.cpp').write_text(f'std::string combineTagString = "{release}";\n')
    (base/'lib/el9_amd64_gcc13').mkdir(parents=True)
    (base/'lib/el9_amd64_gcc13/libHiggsAnalysisCombinedLimit.so').write_bytes(b'stand-in library')
    monkeypatch.setitem(sys.modules, 'cms_combine', None)
    monkeypatch.setenv('CMSSW_BASE', str(base))
    monkeypatch.setenv('SCRAM_ARCH', 'el9_amd64_gcc13')
    return base


def test_in_a_cmssw_area_native_combine_is_the_areas_build(tmp_path, monkeypatch):
    from combine_jax.runtime.resources import sha
    base = cmssw_area(tmp_path, monkeypatch)
    launcher = controller.PipRuntime()
    library = base/'lib/el9_amd64_gcc13/libHiggsAnalysisCombinedLimit.so'
    assert launcher.mode == 'cmssw' and launcher.record['native_version'] == '11.1.0'
    assert launcher.record['native_library_sha256'] == sha(library) and launcher.record['cmssw'] == str(base)
    # The native stages keep the cmsenv environment, with one native thread.
    command, env = launcher.native(['python3', 'native_asimov.py'], dict(LD_LIBRARY_PATH='/cmssw/lib'))
    assert command == ['python3', 'native_asimov.py'] and env['LD_LIBRARY_PATH'] == '/cmssw/lib'
    assert env['OMP_NUM_THREADS'] == '1'


def test_a_cmssw_area_without_a_supported_combine_is_refused(tmp_path, monkeypatch):
    cmssw_area(tmp_path, monkeypatch, release='v10.2.1')
    with pytest.raises(RuntimeError, match='has Combine 10.2.1; combine-jax takes 10.3.3 or 11.1.0'):
        controller.PipRuntime()
    monkeypatch.delenv('CMSSW_BASE')
    with pytest.raises(RuntimeError, match=r'combine-jax\[standalone\]'):
        controller.PipRuntime()


def test_the_importer_follows_the_native_root():
    assert native_conventions('6.30/07') == ('root630', 'clip')
    assert native_conventions('6.36/07') == ('root636', 'clip')
    assert native_conventions('6.40.00') == ('root640', 'reject')
    with pytest.raises(RuntimeError, match='6.30, 6.36 or 6.40'):
        native_conventions('6.38/00')


def test_the_importer_reads_the_native_release():
    for importer, native in (('11.0.0', '10.3.3'), ('11.1.0.post1', '10.3.3'), ('11.1.0.post1', '11.1.0'),
                             ('11.0.0.post2', '11.0.0.post2')):
        check_importer(importer, native)
    # The 11.0 library reads a v11.1 RooBernsteinFast<N> with empty names.
    with pytest.raises(RuntimeError, match='needs an importer with Combine 11.1 or later'):
        check_importer('11.0.0', '11.1.0')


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


@pytest.mark.skipif(wheel_version() not in PIP_NATIVE, reason='needs a supported higgs-combine-tool wheel')
def test_batch_impacts_files_are_collected_by_combinetool(tmp_path):
    """batch-impacts writes combineTool's files: its collect step and plotImpacts.py take them as its own."""
    binary = Path(sys.executable).parent
    env = {k: v for k, v in os.environ.items() if k not in ('DHI_COMBINE_JAX', 'PYTHONPATH')}
    env['PATH'] = str(binary)+os.pathsep+env.get('PATH', '')

    def call(*command, cwd=tmp_path):
        subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=True)
    (tmp_path/'card.txt').write_text((Path(__file__).parent/'cards'/'nuisances.txt').read_text())
    call(str(binary/'text2workspace.py'), 'card.txt', '-o', 'ws.root')
    common = ['-m', '125', '--setParameters', 'r=1', '--redefineSignalPOIs', 'r']
    native = tmp_path/'native'
    native.mkdir()
    impacts = [str(binary/'combineTool.py'), '-M', 'Impacts', '-d', '../ws.root', *common]
    call(*impacts, '-t', '-1', '--robustFit', '1', '--doInitialFit', cwd=native)
    call(*impacts, '-t', '-1', '--robustFit', '1', '--doFits', cwd=native)
    call(*impacts, '-o', 'impacts.json', cwd=native)
    call(str(binary/'combine-jax'), '-M', 'MultiDimFit', 'ws.root', *common, '-t', '-1', '--robustFit', '1',
         '--algo', 'batch-impacts', '--backend', 'cpu', '--output', 'jax', '--workdir', 'work')
    # The earlier fit_<i>.root names stay, in order, as links to the same files (the inference
    # repo's JAX impact task moves them by index).
    receipt = json.loads((tmp_path/'jax.json').read_text())
    for i, (parameter, entry) in enumerate(receipt['output_files'].items()):
        legacy = tmp_path/'jax'/f'fit_{i}.root'
        assert Path(entry['legacy_path']) == legacy and legacy.samefile(entry['path'])
    call(*impacts, '-o', 'impacts.json', cwd=tmp_path/'jax')
    call(str(binary/'plotImpacts.py'), '-i', 'impacts.json', '-o', 'impacts', cwd=tmp_path/'jax')
    assert (tmp_path/'jax'/'impacts.pdf').is_file()
    results = {n: json.loads((tmp_path/n/'impacts.json').read_text()) for n in ('native', 'jax')}
    poi = {n: result['POIs'][0]['fit'] for n, result in results.items()}
    sigma = (poi['native'][2]-poi['native'][0])/2
    assert max(abs(a-b) for a, b in zip(poi['native'], poi['jax'])) < .01*sigma
    params = {n: {p['name']: p for p in result['params']} for n, result in results.items()}
    assert set(params['jax']) == set(params['native']) and len(params['jax']) == 8
    for name, reference in params['native'].items():
        value = params['jax'][name]
        assert value['prefit'] == reference['prefit'] and value['type'] == reference['type']
        assert abs(value['impact_r']-reference['impact_r']) < .02*sigma
