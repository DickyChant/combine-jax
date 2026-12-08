"""A text datacard as input, converted by text2workspace.py as Combine.cc (Combine::run) does.

Ported from Xanda's text-datacard input (mr_T, e318a01/5afa26c).
"""
import argparse
import json
from pathlib import Path

import pytest

from combine_jax.runtime import controller
from combine_jax.runtime.combine_args import text2workspace_command
from combine_jax.runtime.multidim_options import add_multidim_command
from combine_jax.runtime.options import add_limits_command

CARD = Path(__file__).parent/'cards'/'counting.txt'
COMMANDS = [('limits', 'AsymptoticLimits', ['--run', 'blind'], []),
            ('multidim', 'MultiDimFit', ['-t', '-1', '--setParameters', 'r=1', '--algo', 'singles'], ['--for-fits'])]


def parse(command, *argv):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    add_limits_command(commands)
    add_multidim_command(commands)
    return parser.parse_args([command, '--redefineSignalPOIs', 'r', '--backend', 'cpu', *argv])


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """A runtime whose native CMSSW holds only text2workspace.py."""
    script = tmp_path/'cmssw/bin/arch/text2workspace.py'
    script.parent.mkdir(parents=True)
    script.touch()
    (tmp_path/'runtime').mkdir()
    (tmp_path/'runtime/runtime.json').write_text(json.dumps(dict(files={}, native_version='10.3.3',
        native_library_sha256='test', native_cmssw=str(tmp_path/'cmssw'), lcg_view='/unused')))
    monkeypatch.delenv('COMBINE_JAX_NATIVE_CMSSW', raising=False)
    return script, ['--runtime', str(tmp_path/'runtime'), '--workdir', str(tmp_path/'work'),
                    '--output', str(tmp_path/'out.root')]


def test_the_command_is_combines():
    assert text2workspace_command('t2w.py', 'card.txt', 'out.root', mass=125., verbose=0, multidim=False,
                                  extra='') == ['t2w.py', '-m', '125.000000', 'card.txt', '-b', '-o', 'out.root']
    assert text2workspace_command('t2w.py', 'card.txt', 'out.root', mass=125.38, verbose=3, multidim=True,
                                  extra="--X-allow-no-signal -P 'a b'") == [
        't2w.py', '-m', '125.380000', '--verbose', '2', '--for-fits', 'card.txt', '-b', '-o', 'out.root',
        '--X-allow-no-signal', '-P', 'a b']


@pytest.mark.parametrize('command, method, options, for_fits', COMMANDS)
def test_a_text_datacard_is_converted_before_the_native_stage(tmp_path, monkeypatch, runtime, command, method,
                                                              options, for_fits):
    script, paths = runtime
    calls = {}

    def stage(argv, environment, log, *, rss_limit_mib, **_):
        calls[log.stem] = argv[3:]
        if log.stem == 'text2workspace':
            Path(argv[argv.index('-o')+1]).write_bytes(b'stand-in')
        if log.stem.startswith('native'):
            raise RuntimeError('stop after the conversion')
        return dict(wall_seconds=0.)

    monkeypatch.setattr(controller, 'stage', stage)
    args = parse(command, *options, str(CARD), '-v', '3', '--text2workspace', "--X-allow-no-signal -P 'a b'", *paths)
    with pytest.raises(RuntimeError, match='stop after the conversion'):
        controller.run_limits(args, method=method)
    model = tmp_path/'work/text2workspace.root'
    assert list(calls) == ['device_check', 'text2workspace', 'native_asimov']
    assert calls['text2workspace'] == [str(script), '-m', '125.000000', '--verbose', '2', *for_fits, str(CARD),
                                       '-b', '-o', str(model), '--X-allow-no-signal', '-P', 'a b']
    assert json.loads((tmp_path/'work/request.json').read_text())['workspace'] == str(model)
    receipt = json.loads((tmp_path/'out.json').read_text())
    assert receipt['text_datacard']['path'] == str(CARD.resolve()) and receipt['request']['workspace'] == str(model)


@pytest.mark.parametrize('writes', [True, False])
def test_a_failed_conversion_stops_as_combine(monkeypatch, runtime, writes):
    _, paths = runtime

    def stage(argv, environment, log, *, rss_limit_mib, **_):
        if log.stem == 'text2workspace':
            if writes:
                raise RuntimeError('Stage exited 1')
            return dict(wall_seconds=0.)  # exits 0 but writes nothing
        return dict(wall_seconds=0.)

    monkeypatch.setattr(controller, 'stage', stage)
    with pytest.raises(RuntimeError, match='^Failed to convert the input datacard'):
        controller.run_limits(parse('limits', '-d', str(CARD), *paths))


def test_a_missing_input_stops_as_combine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=f'^File {tmp_path.resolve()}/card.txt does not exist$'):
        controller.run_limits(parse('limits', 'card.txt'))


def test_a_workspace_input_runs_no_conversion(tmp_path, monkeypatch, runtime):
    _, paths = runtime
    workspace = tmp_path/'workspace.root'
    workspace.write_bytes(b'stand-in')
    calls = []

    def stage(argv, environment, log, *, rss_limit_mib, **_):
        calls.append(log.stem)
        raise RuntimeError('stop')

    monkeypatch.setattr(controller, 'stage', stage)
    with pytest.raises(RuntimeError, match='stop'):
        controller.run_limits(parse('limits', str(workspace), *paths))
    assert calls == ['device_check']
