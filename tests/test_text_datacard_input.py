"""A text datacard as input, converted by text2workspace.py as in Combine.cc (Combine::run)."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from combine_jax.runtime import controller
from combine_jax.runtime.multidim_options import add_multidim_command
from combine_jax.runtime.options import add_limits_command

CARD = Path(__file__).parent/'cards'/'counting.txt'
RUNTIME = os.environ.get('DHI_COMBINE_JAX')
COMMANDS = [('limits', ['--run', 'blind'], []),
            ('multidim', ['-t', '-1', '--setParameters', 'r=1', '--algo', 'singles'], ['--for-fits'])]


def run(command, *argv):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    add_limits_command(commands)
    add_multidim_command(commands)
    method = 'MultiDimFit' if command == 'multidim' else 'AsymptoticLimits'
    return controller.run_limits(parser.parse_args([command, '--poi', 'r', '--backend', 'cpu', *argv]), method=method)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Options of a runtime whose native CMSSW holds only text2workspace.py."""
    script = tmp_path/'cmssw/bin/arch/text2workspace.py'
    script.parent.mkdir(parents=True)
    script.touch()
    (tmp_path/'runtime').mkdir()
    (tmp_path/'runtime/runtime.json').write_text(json.dumps(dict(files={}, native_version='11.1.0',
        native_library_sha256='test', native_cmssw=str(tmp_path/'cmssw'), lcg_view='/unused')))
    monkeypatch.delenv('COMBINE_JAX_NATIVE_CMSSW', raising=False)
    return ['--runtime', str(tmp_path/'runtime'), '--workdir', str(tmp_path/'work'),
            '--output', str(tmp_path/'out.root')]


@pytest.mark.parametrize('command, options, for_fits', COMMANDS)
def test_text2workspace_command(tmp_path, monkeypatch, runtime, command, options, for_fits):
    commands = {}

    def stage(argv, environment, log, *, rss_limit_mib):
        commands[log.stem] = argv[3:]
        if log.stem == 'text2workspace':
            Path(argv[argv.index('-o')+1]).write_bytes(b'stand-in')
        if log.stem == 'native_asimov':
            raise RuntimeError('stop after the conversion')
        return dict(wall_seconds=0.)

    monkeypatch.setattr(controller, 'stage', stage)
    with pytest.raises(RuntimeError, match='stop after the conversion'):
        run(command, *options, '-d', str(CARD), '-v', '3', '--t2w-options', "--X-allow-no-signal -P 'a b'", *runtime)
    model = tmp_path/'work/model.root'
    assert commands['text2workspace'] == [str(tmp_path/'cmssw/bin/arch/text2workspace.py'), '-m', '125.000000',
        '--verbose', '2', *for_fits, str(CARD), '-b', '-o', str(model), '--X-allow-no-signal', '-P', 'a b']
    assert json.loads((tmp_path/'work/request.json').read_text())['workspace'] == str(model)
    assert not model.exists()


@pytest.mark.parametrize('exits', [True, False])
def test_failed_conversion_stops_as_combine(monkeypatch, runtime, exits):
    def stage(argv, environment, log, *, rss_limit_mib):
        if log.stem == 'text2workspace' and exits:
            raise RuntimeError('Stage exited 1')
        return dict(wall_seconds=0.)

    monkeypatch.setattr(controller, 'stage', stage)
    with pytest.raises(RuntimeError, match='^Failed to convert the input datacard'):
        run('limits', '-d', str(CARD), *runtime)


def test_missing_input_stops_as_combine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=f'^{re.escape(f"File {Path.cwd()}/card.txt does not exist")}$'):
        run('limits', '-d', 'card.txt')


def native(*command, cwd):
    """Run a command in the shell of the runtime's native CMSSW."""
    cmssw = (os.environ.get('COMBINE_JAX_NATIVE_CMSSW')
             or json.loads((Path(RUNTIME)/'runtime.json').read_text())['native_cmssw'])
    script = ('source /cvmfs/cms.cern.ch/cmsset_default.sh && cd "$0/src" && eval "$(scram runtime -sh)" '
              '&& cd "$1" && shift && exec "$@"')
    subprocess.run(['bash', '-c', script, cmssw, str(cwd), *command], env=dict(HOME=os.environ['HOME'],
                   PATH='/usr/bin:/bin'), check=True, capture_output=True, timeout=600)


@pytest.mark.skipif(not RUNTIME, reason='needs DHI_COMBINE_JAX (scripts/setup_runtime.sh)')
def test_text_datacard_fit_equals_workspace_fit(tmp_path):
    native('text2workspace.py', '-m', '125.000000', str(CARD), '-b', '-o', 'workspace.root', cwd=tmp_path)
    receipts = []
    for source in (CARD, tmp_path/'workspace.root'):
        output = tmp_path/f'higgsCombine.{source.stem}.root'
        subprocess.run([str(Path(RUNTIME)/'bin/combine-jax'), 'limits', '-d', str(source), '--poi', 'r',
                        '--run', 'blind', '--backend', 'cpu', '--output', str(output)],
                       cwd=tmp_path, check=True, timeout=1800)
        receipts.append(json.loads(output.with_suffix('.json').read_text()))
    card, workspace = receipts
    assert 'text2workspace' in card['stages'] and not Path(card['request']['workspace']).exists()
    assert card['fit']['rows'] == workspace['fit']['rows']
