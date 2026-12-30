"""Combine's command line on -M AsymptoticLimits and -M MultiDimFit: CascadeMinimizer
options, --X-rtd, rgx{} patterns, -t -1, --floatOtherPOIs and --saveInactivePOI.

Ported in part from Xanda's tests (c7a856b) onto main's CLI.
"""
import argparse
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from combine_jax.runtime import multidim_options, options
from combine_jax.runtime.combine_args import (assigned_value, fallback_algorithm, freeze_patterns,
                                              split_runtime_definitions)
from combine_jax.runtime.native_asimov import assignment_targets, freeze_targets
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)

# The CWS option string, passed unchanged to both methods.
CWS = ('--mass 125.0 --toys -1 --redefineSignalPOIs r --setParameterRanges r=-1,5 '
       '--setParameters r=1.0,r_gghh=1.0,kl=1.0 --freezeParameters r_gghh,kl '
       '--cminDefaultMinimizerType Minuit2 --cminDefaultMinimizerStrategy 0 --cminDefaultMinimizerTolerance 0.1 '
       '--cminFallbackAlgo Minuit2,0:0.2 --cminFallbackAlgo Minuit2,0:0.4 '
       '--X-rtd MINIMIZER_freezeDisassociatedParams --X-rtd MINIMIZER_multiMin_hideConstants '
       '--X-rtd MINIMIZER_multiMin_maskConstraints --X-rtd MINIMIZER_multiMin_maskChannels=2 '
       '--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --X-rtd TMCSO_AdaptivePseudoAsimov=0 --X-rtd TMCSO_PseudoAsimov=0')
COMMANDS = dict(
    limits='-M AsymptoticLimits ws.root --run blind',
    singles='-M MultiDimFit ws.root --algo singles --floatOtherPOIs 1 --saveInactivePOI 1',
    grid='-M MultiDimFit ws.root --algo grid --floatOtherPOIs 1 --saveInactivePOI 1',
    impact='-M MultiDimFit ws.root --algo impact -P lumi --floatOtherPOIs 1 --saveInactivePOI 1')
DISCRETE = {'MINIMIZER_freezeDisassociatedParams': 1, 'MINIMIZER_multiMin_hideConstants': 1,
            'MINIMIZER_multiMin_maskConstraints': 1, 'MINIMIZER_multiMin_maskChannels': 2}


def run_cli(command, monkeypatch):
    """The request combine-jax builds for a full command line, through the -M dispatch."""
    from combine_jax import cli
    seen = []

    def run_limits(args, *, method='AsymptoticLimits'):
        build = multidim_options.request if method == 'MultiDimFit' else options.request
        seen.append(build(args))
    monkeypatch.setattr('combine_jax.runtime.controller.run_limits', run_limits)
    monkeypatch.setattr(sys, 'argv', ['combine-jax', *shlex.split(command)])
    cli.main()
    return seen.pop()


def parse(command):
    """The request of '-M <Method> ...', parsed without the CLI's thread setup."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    options.add_limits_command(commands)
    multidim_options.add_multidim_command(commands)
    flag, method, *rest = shlex.split(command)
    assert flag == '-M'
    args = parser.parse_args([{'AsymptoticLimits': 'limits', 'MultiDimFit': 'multidim'}[method], *rest])
    return (multidim_options.request if args.command == 'multidim' else options.request)(args)


def request(name, extra=''):
    return parse(f'{COMMANDS[name]} {CWS} {extra}')


@pytest.mark.parametrize('name', COMMANDS)
def test_cws_options_parse_on_both_methods(name, monkeypatch):
    config = run_cli(COMMANDS[name]+' '+CWS, monkeypatch)
    assert config['workspace'] == str(Path('ws.root').resolve()) and config['mass'] == 125.
    assert config['poi'] == 'r' and config['toys'] == -1 and config['ranges'] == {'r': [-1., 5.]}
    assert config['parameters'] == {'r': 1., 'r_gghh': 1., 'kl': 1.}
    assert config['freeze'] == ['r_gghh', 'kl']
    assert (config['minimizer_type'], config['minimizer_strategy']) == ('Minuit2', 0)
    assert (config['minimizer_tolerance'], config['discrete_tolerance']) == (.1, .001)
    assert [(f['type'], f['algo'], f['strategy'], f['tolerance']) for f in config['fallback_algorithms']] == [
        ('Minuit2', 'Migrad', 0, .2), ('Minuit2', 'Migrad', 0, .4)]
    assert config['runtime_definitions'] == {'REMOVE_CONSTANT_ZERO_POINT': 1}
    assert config['discrete_definitions'] == DISCRETE
    assert config['native_definitions'] == {'TMCSO_AdaptivePseudoAsimov': 0, 'TMCSO_PseudoAsimov': 0}
    assert config['discrete_policy'] == 'profile'
    json.dumps(config)  # the request is written as JSON
    if name == 'limits':
        assert config['run'] == 'blind' and config['signal_strength'] == 0.
        return
    assert config['algo'] == name and config['edm_validation'] == 'estimated'
    assert config['signal_strength'] == 1. and config['float_other_pois'] and config['save_inactive_poi']
    if name == 'grid':
        assert len(config['points']) == 50 and -1 < config['points'][0]['r'] < config['points'][-1]['r'] < 5
    else:
        assert config['impact_parameters'] == (['lumi'] if name == 'impact' else ['r'])


@pytest.mark.parametrize('name', ['limits', 'impact'])
def test_minimizer_tolerance_reaches_the_request(name):
    assert request(name, '--cminDefaultMinimizerTolerance 0.2')['minimizer_tolerance'] == .2
    assert request(name, '--cminDiscreteMinTol 0.01')['discrete_tolerance'] == .01
    # Without the options, Combine's defaults.
    config = parse(COMMANDS[name]+' -t -1 --setParameters r=1 --redefineSignalPOIs r')
    assert (config['minimizer_tolerance'], config['discrete_tolerance'], config['fallback_algorithms']) == (.1, .001, [])


@pytest.mark.parametrize('name, change, message', [
    ('limits', '--toys 10', '--toys'), ('impact', '--toys 3', '--toys'),
    ('impact', '--cminDefaultMinimizerType GSLMultiMin', '--cminDefaultMinimizerType'),
    ('limits', '--cminDefaultMinimizerType Minuit', '--cminDefaultMinimizerType'),
    ('limits', '--cminDefaultMinimizerTolerance 0', '--cminDefaultMinimizerTolerance'),
    ('grid', '--cminDefaultMinimizerTolerance nan', '--cminDefaultMinimizerTolerance'),
    ('singles', '--cminDiscreteMinTol -1', '--cminDiscreteMinTol'),
    ('limits', '--jax-max-iterations 0', '--jax-max-iterations'),
    ('impact', '--cminFallbackAlgo Minuit2', '--cminFallbackAlgo'),
    ('limits', '--cminFallbackAlgo Minuit2,Fumili,0', '--cminFallbackAlgo'),
    ('grid', '--cminFallbackAlgo Minuit2,0:x', '--cminFallbackAlgo'),
    ('limits', '--X-rtd TMCSO_PseudoAsimov=1', 'TMCSO_PseudoAsimov'),
    ('singles', '--X-rtd TMCSO_AdaptivePseudoAsimov', 'TMCSO_AdaptivePseudoAsimov'),
    ('limits', '--X-rtd UNKNOWN_CHANGE=1', 'Unsupported AsymptoticLimits runtime definition'),
    ('impact', '--X-rtd MINIMIZER_multiMin_maskChannels=1', 'Unsupported MultiDimFit runtime definition'),
    ('limits', '--X-rtd MINIMIZER_skipDiscreteIterations --discrete-policy profile', 'skipDiscreteIterations'),
    ('grid', '--floatOtherPOIs 2', '--floatOtherPOIs'),
    ('singles', '--saveInactivePOI 2', '--saveInactivePOI'),
    ('limits', '--freezeParameters rgx{prop(}', '--freezeParameters'),
    ('grid', '--freezeParameters kl,rgx{prop_bin', '--freezeParameters'),
    ('impact', '--setParameters r=1,rgx{[}=1', '--setParameters'),
    ('limits', '--setParameterRanges rgx{r.*}=0,1', '--setParameterRanges'),
    ('grid', '--jax-max-scan-seconds 0', '--jax-max-scan-seconds'),
    ('singles', '--jax-max-scan-seconds 60', '--jax-max-scan-seconds'),
    ('grid', '--jax-grid-indices 2,2', '--jax-grid-indices'), ('grid', '--jax-grid-indices 50', '--jax-grid-indices'),
    ('grid', '--jax-grid-indices 1 --firstPoint 1', '--jax-grid-indices'),
    ('singles', '--jax-grid-indices 1', '--jax-grid-indices')])
def test_unimplemented_values_stop_with_the_option_name(name, change, message, capsys):
    with pytest.raises((SystemExit, ValueError)) as error:
        request(name, change)
    # argparse prints its message before SystemExit; request() raises ValueError.
    assert message in str(error.value)+capsys.readouterr().err


def test_grid_indices_and_scan_seconds_reach_the_request():
    """--jax-grid-indices picks grid points in the given order; --jax-max-scan-seconds counts from the request."""
    import time
    ranged = request('grid', '--firstPoint 2 --lastPoint 7')['points']
    assert request('grid', '--jax-grid-indices 6,2,7')['points'] == [ranged[4], ranged[0], ranged[5]]
    before = time.time()
    assert before+60 <= request('grid', '--jax-max-scan-seconds 60')['scan_deadline'] <= time.time()+60


def test_runtime_definitions_are_shared_and_record_tmcso():
    runtime, discrete, native, bounds, policy = split_runtime_definitions(
        ['TMCSO_PseudoAsimov=0', 'MINIMIZER_skipDiscreteIterations', 'OPTIMIZE_BOUNDS=0'], 'reject', 'AsymptoticLimits')
    assert (runtime, discrete, bounds, policy) == ({}, {}, False, 'fixed')
    assert native == {'TMCSO_PseudoAsimov': 0, 'MINIMIZER_skipDiscreteIterations': 1, 'OPTIMIZE_BOUNDS': 0}
    # Limits take the skip as --discrete-policy fixed, as MultiDimFit does; OPTIMIZE_BOUNDS is only recorded.
    config = request('limits', '--X-rtd MINIMIZER_skipDiscreteIterations --X-rtd OPTIMIZE_BOUNDS=0')
    assert config['discrete_policy'] == 'fixed' and 'optimize_bounds' not in config
    assert config['native_definitions']['OPTIMIZE_BOUNDS'] == 0


@pytest.mark.parametrize('name', ['limits', 'grid'])
def test_discrete_policy_defaults_to_profile_as_combine(name):
    # Combine profiles every RooMultiPdf index that is not frozen; fixed and reject stay selectable.
    assert request(name)['discrete_policy'] == 'profile'
    for policy in ('fixed', 'reject'):
        assert request(name, '--discrete-policy '+policy)['discrete_policy'] == policy
    # Combine's switch for fixed choices selects fixed; with an explicit profile it contradicts it.
    assert request(name, '--X-rtd MINIMIZER_skipDiscreteIterations')['discrete_policy'] == 'fixed'
    with pytest.raises(ValueError, match='skipDiscreteIterations'):
        request(name, '--X-rtd MINIMIZER_skipDiscreteIterations --discrete-policy profile')


@pytest.mark.parametrize('text, parsed', [
    ('Minuit2,0:0.2', ('Minuit2', 'Migrad', 0, .2)),
    ('Minuit2,Simplex,1', ('Minuit2', 'Simplex', 1, .1)),
    ('GSLMultiMin,BFGS2,0;1e-3', ('GSLMultiMin', 'BFGS2', 0, 1e-3)),
    ('Minuit,2', ('Minuit', 'Migrad', 2, .1)),
    ('Migrad:0.5', ('Minuit2', 'Migrad', -1, .5))])
def test_fallback_algorithms_read_as_combine(text, parsed):
    algorithm = fallback_algorithm(text)
    assert (algorithm['type'], algorithm['algo'], algorithm['strategy'], algorithm['tolerance']) == parsed
    assert algorithm['option'] == text


@pytest.mark.parametrize('text', ['Minuit2', 'Minuit2:0.2', 'Minuit2,Migrad', 'Simplex,0', 'Minuit2,'])
def test_fallback_algorithms_combine_rejects(text):
    with pytest.raises(ValueError, match='--cminFallbackAlgo'):
        fallback_algorithm(text)


def test_freeze_patterns_split_as_combine_parse_regex():
    assert freeze_patterns('r_gghh,kl') == ['r_gghh', 'kl']
    assert freeze_patterns('kl,rgx{prop_bin.*},lumi') == ['kl', 'rgx{prop_bin.*}', 'lumi']
    # A regex runs to its first '}', commas included.
    assert freeze_patterns('rgx{(a|b),c},var{CMS_.*}') == ['rgx{(a|b),c}', 'var{CMS_.*}']
    assert freeze_patterns('') == [] and freeze_patterns(',kl,,') == ['kl']


def test_freeze_targets_as_combine():
    variables = ['r', 'kl', 'MH', 'lumi', 'lumi_13TeV', 'prop_binA_bin0', 'prop_binA_bin1']
    nuisances = ['lumi', 'lumi_13TeV', 'prop_binA_bin0', 'prop_binA_bin1']
    assert freeze_targets('rgx{lumi}', variables, nuisances) == ['lumi']  # full match
    assert freeze_targets('rgx{prop_bin.*_bin[0-9]+}', variables, nuisances) == ['prop_binA_bin0', 'prop_binA_bin1']
    assert freeze_targets('rgx{.*}', variables, nuisances) == nuisances  # nuisance parameters only
    assert freeze_targets('rgx{kl}', variables, nuisances) == []  # matching none freezes none
    assert freeze_targets('var{k.}', variables, nuisances) == ['kl']  # any variable
    # RooCategory indices freeze by name or var{}; rgx{} reads the nuisance parameters only, as Combine.
    categories = ['pdf_index', 'pdfindex_cat1']
    assert freeze_targets('var{pdf_.*}', variables, nuisances, categories) == ['pdf_index']
    assert freeze_targets('pdfindex_cat1', variables, nuisances, categories) == ['pdfindex_cat1']
    assert freeze_targets('rgx{pdf.*}', variables, nuisances, categories) == []
    assert freeze_targets('allConstrainedNuisances', variables, nuisances, categories) == nuisances
    assert freeze_targets('lumi*', variables, nuisances) == ['lumi', 'lumi_13TeV']  # plain names: fnmatch
    with pytest.raises(ValueError, match='matches no variable: missing'):
        freeze_targets('missing', variables, nuisances, categories)


def test_set_parameters_rgx_as_combine():
    variables, categories = ['r', 'r_gghh', 'kl', 'lumi'], ['pdf_index_a', 'pdf_index_b']
    assert assignment_targets('rgx{r.*}', variables, categories) == (['r', 'r_gghh'], [])
    assert assignment_targets('rgx{pdf_index_.}', variables, categories) == ([], categories)
    assert assignment_targets('rgx{x}', variables, categories) == ([], [])
    assert assignment_targets('kl', variables, categories) == (['kl'], [])
    assert assignment_targets('pdf_index_a', variables, categories) == ([], ['pdf_index_a'])
    with pytest.raises(ValueError, match='Unknown assigned parameter x'):
        assignment_targets('x', variables, categories)
    # In order, the last assignment wins, whether by name or by regex.
    values = options.assignments('r=1,rgx{r.*}=2,r=3')
    assert list(values) == ['rgx{r.*}', 'r'] and assigned_value(values, 'r') == 3.
    assert assigned_value(values, 'r_gghh') == 2. and assigned_value(values, 'kl') is None
    values = options.assignments('r=1,rgx{r.*}=2')
    assert assigned_value(values, 'r') == 2.
    # A POI other than r set only by a regex has its Asimov generation value.
    config = parse(COMMANDS['singles']+' -t -1 --redefineSignalPOIs kl --setParameters rgx{k.}=1.5')
    assert config['signal_strength'] == 1.5 and config['parameters'] == {'rgx{k.}': 1.5}
    # Combine.cc counts only a literal r=: an unmatched regex leaves r at --expectSignal's default, 0.
    config = parse(COMMANDS['singles']+' -t -1 --redefineSignalPOIs r --setParameters rgx{rr}=1')
    assert config['expect_signal'] == 0. and config['signal_strength'] == 0.
    config = parse(COMMANDS['singles']+' -t -1 --redefineSignalPOIs r --setParameters rgx{r}=1.5')
    assert config['expect_signal'] == 0. and config['signal_strength'] == 0.


@pytest.mark.parametrize('name, given, expected', [
    ('impact', '', (True, True)), ('impact', '--saveInactivePOI 0', (True, False)),
    ('singles', '', (False, False)), ('grid', '', (False, False)),
    ('grid', '--floatOtherPOIs 0 --saveInactivePOI 0', (False, False)),
    ('singles', '--floatOtherPOIs 1 --saveInactivePOI 1', (True, True))])
def test_float_other_pois_and_save_inactive_poi_defaults_as_combine(name, given, expected):
    command = COMMANDS[name].replace('--floatOtherPOIs 1 --saveInactivePOI 1', '')
    config = parse(command+' -t -1 --redefineSignalPOIs r --setParameters r=1 --setParameterRanges r=0,2 '+given)
    assert (config['float_other_pois'], config['save_inactive_poi']) == expected
    batch = parse('-M MultiDimFit ws.root --algo batch-impacts -t -1 --redefineSignalPOIs r --setParameters r=1')
    assert batch['float_other_pois'] and batch['save_inactive_poi']


@pytest.mark.parametrize('command, fixed', [
    ('--algo impact -P lumi', []), ('--algo impact -P lumi --floatOtherPOIs 0', ['r']),
    ('--algo batch-impacts -P lumi,bkg --floatOtherPOIs 0', ['r']),
    # singles has the POI in -P: nothing is fixed.
    ('--algo singles --floatOtherPOIs 0', [])])
def test_float_other_pois_0_fixes_the_pois_not_in_p(command, fixed):
    config = parse(f'-M MultiDimFit ws.root -t -1 --redefineSignalPOIs r --setParameters r=1 {command}')
    assert config['fixed_pois'] == fixed


def test_float_other_pois_0_stops_batch_impacts_without_p():
    # Without -P batch-impacts fits the POI too: there is no other POI to fix, so 0 is refused, not ignored.
    with pytest.raises(ValueError, match='--floatOtherPOIs 0 has no POI to fix'):
        parse('-M MultiDimFit ws.root -t -1 --redefineSignalPOIs r --setParameters r=1 '
              '--algo batch-impacts --floatOtherPOIs 0')


def edm_tolerances(monkeypatch, counting_path, **tolerance):
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor import profiling
    from combine_jax.tensor.limit_profile import LimitProfiler
    from combine_jax.tensor.model import from_workspace
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, 'tests/cards/counting.txt')
    requested = []
    original = profiling.make_profile_scan_function

    def capture(function, **options):
        requested.append(options['edm_tolerance'])
        return original(function, **options)
    monkeypatch.setattr(profiling, 'make_profile_scan_function', capture)
    LimitProfiler(model, 'r', defer_compile=True, **tolerance)
    MultiDimProfiler(model, conditional_parameters=[('r',)], defer_compile=True, **tolerance)
    return requested


def test_tolerance_sets_migrads_edm_threshold(counting_path, monkeypatch):
    # EDM < 0.002*T*Up with the effective Up 0.5: 1e-4 for Combine's default T = 0.1.
    assert edm_tolerances(monkeypatch, counting_path) == pytest.approx([1e-4]*4)
    assert edm_tolerances(monkeypatch, counting_path, minimizer_tolerance=.2) == pytest.approx([2e-4]*4)
    with pytest.raises(ValueError, match='Minimizer tolerance'):
        edm_tolerances(monkeypatch, counting_path, minimizer_tolerance=0.)


def test_limit_runner_passes_the_tolerances(monkeypatch):
    from combine_jax.methods import runner
    from combine_jax.methods.asymptotic import LimitOptions
    from combine_jax.tensor import limit_profile
    seen = {}

    class Stop(Exception):
        pass

    def profiler(model, poi, **kwargs):
        seen.update(kwargs)
        raise Stop
    monkeypatch.setattr(runner, 'validate_expected_model', lambda *a, **k: {})
    monkeypatch.setattr(limit_profile, 'LimitProfiler', profiler)
    with pytest.raises(Stop):
        runner.run_expected_model(SimpleNamespace(metadata={}), 'r', options=LimitOptions(minimizer_tolerance=.3),
                                  discrete_tolerance=.02)
    assert (seen['minimizer_tolerance'], seen['discrete_tolerance']) == (.3, .02)


def test_discrete_min_tol_reaches_the_discrete_fits(multipdf_path, monkeypatch):  # noqa: F811
    from combine_jax.tensor import discrete_fit
    from combine_jax.tensor.limit_profile import LimitProfiler
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    from test_impact_methods_discrete import multipdf_model
    model = multipdf_model(multipdf_path)
    requested = []
    original = discrete_fit.make_discrete_fit_function

    def capture(model, **kwargs):
        requested.append(kwargs['discrete_tolerance'])
        return original(model, **kwargs)
    monkeypatch.setattr(discrete_fit, 'make_discrete_fit_function', capture)
    LimitProfiler(model, 'r', defer_compile=True, discrete_tolerance=.05)
    MultiDimProfiler(model, conditional_parameters=[('r',)], defer_compile=True, discrete_tolerance=.05)
    assert requested and set(requested) == {.05}


def impact_controller(tmp_path, monkeypatch, *extra):
    """Run the multidim controller on stand-in stages; return the written tree."""
    import uproot
    from combine_jax.runtime import controller
    prefix = tmp_path/'runtime'
    prefix.mkdir()
    (prefix/'runtime.json').write_text(json.dumps(dict(files={}, native_version='10.3.3',
        native_library_sha256='test', native_cmssw='/unused', lcg_view='/unused')))
    output = tmp_path/'impact.root'
    rows = [dict(parameters=dict(r=r, lumi=lumi), deltaNLL=0., quantile=q, nll0=0., nll=0.)
            for r, lumi, q in [(1., 0., -1.), (.9, -1., .32), (1.1, 1., .32)]]

    def stage(command, environment, log, *, rss_limit_mib):
        if log.stem == 'fit':
            (log.parent/'fit.json').write_text(json.dumps(dict(status='complete', all_fits_converged=True,
                                                                rows=rows)))
        return dict(wall_seconds=0.)
    monkeypatch.setattr(controller, 'stage', stage)
    (tmp_path/'workspace.root').write_bytes(b'stand-in')
    parser = argparse.ArgumentParser()
    multidim_options.add_multidim_command(parser.add_subparsers(dest='command'))
    args = parser.parse_args(['multidim', str(tmp_path/'workspace.root'), '--redefineSignalPOIs', 'r', '-t', '-1',
        '--setParameters', 'r=1', '--algo', 'impact', '-P', 'lumi', '--backend', 'cpu', '--runtime', str(prefix),
        '--workdir', str(tmp_path/'work'), '--output', str(output), *extra])
    controller.run_limits(args, method='MultiDimFit')
    with uproot.open(output) as handle:
        return handle['limit'].arrays(library='np')


@pytest.mark.parametrize('found', ['cpu', 'gpu'])
def test_backend_auto_is_resolved_before_the_device_check(tmp_path, monkeypatch, found):
    from combine_jax.runtime import controller
    prefix = tmp_path/'runtime'
    prefix.mkdir()
    (prefix/'runtime.json').write_text(json.dumps(dict(files={}, native_version='10.3.3',
        native_library_sha256='test', native_cmssw='/unused', lcg_view='/unused')))
    monkeypatch.setenv('JAX_PLATFORMS', 'cpu')
    seen = {}

    def stage(command, environment, log, *, rss_limit_mib):
        seen[log.stem] = command, environment
        if log.stem == 'backend_probe':
            (log.parent/'backend.json').write_text(json.dumps(dict(backend=found)))
        if log.stem == 'native_asimov':
            raise RuntimeError('stop after the device check')
        return dict(wall_seconds=0.)
    monkeypatch.setattr(controller, 'stage', stage)
    (tmp_path/'workspace.root').write_bytes(b'stand-in')
    parser = argparse.ArgumentParser()
    multidim_options.add_multidim_command(parser.add_subparsers(dest='command'))
    words = ['multidim', str(tmp_path/'workspace.root'), '--redefineSignalPOIs', 'r', '-t', '-1',
             '--setParameters', 'r=1', '--algo', 'impact', '-P', 'lumi', '--runtime', str(prefix)]
    args = parser.parse_args(words+['--workdir', str(tmp_path/'work'), '--output', str(tmp_path/'impact.root')])
    with pytest.raises(RuntimeError, match='stop after the device check'):
        controller.run_limits(args, method='MultiDimFit')
    # JAX picks the device itself in the probe; the device check and every later stage get the result.
    probe, environment = seen['backend_probe']
    assert '--resolve-backend' in probe and 'JAX_PLATFORMS' not in environment
    command, environment = seen['device_check']
    assert command[-2:] == ['--verify', found]
    assert environment['JAX_PLATFORMS'] == ('cuda,cpu' if found == 'gpu' else 'cpu')
    request = json.loads((tmp_path/'work'/'request.json').read_text())
    width = 16 if found == 'gpu' else 1
    assert (request['backend'], request['backend_requested']) == (found, 'auto')
    assert request['hessian_batch'] == request['impact_batch'] == width
    receipt = json.loads((tmp_path/'impact.json').read_text())
    assert receipt['request']['backend'] == found
    # An explicit backend runs no probe and keeps its own checks.
    seen.clear()
    args = parser.parse_args(words+['--backend', 'gpu', '--workdir', str(tmp_path/'work2'),
                                    '--output', str(tmp_path/'impact2.root')])
    with pytest.raises(RuntimeError, match='stop after the device check'):
        controller.run_limits(args, method='MultiDimFit')
    assert 'backend_probe' not in seen and seen['device_check'][0][-2:] == ['--verify', 'gpu']


def test_resolve_backend_reads_jax_devices(tmp_path, monkeypatch):
    import jax
    from combine_jax.runtime.fit import resolve_backend
    assert resolve_backend(tmp_path/'cpu.json') == 'cpu'
    assert json.loads((tmp_path/'cpu.json').read_text())['backend'] == 'cpu'
    monkeypatch.setattr(jax, 'devices', lambda: [SimpleNamespace(platform='gpu', device_kind='NVIDIA H100')])
    assert resolve_backend(tmp_path/'gpu.json') == 'gpu'
    # --threads is CPU only: it selects cpu under auto.
    command = '-M MultiDimFit ws.root -t -1 --redefineSignalPOIs r --setParameters r=1 --threads 2'
    assert parse(command)['backend'] == 'cpu'
    assert parse('-M AsymptoticLimits ws.root --redefineSignalPOIs r')['backend'] == 'auto'


def test_impact_tree_writes_the_inactive_poi_and_itoy(tmp_path, monkeypatch):
    tree = impact_controller(tmp_path, monkeypatch)
    assert 'r' in tree and list(tree['lumi']) == [0., -1., 1.] and set(tree['iToy']) == {-1}


def test_save_inactive_poi_0_drops_the_poi_branch(tmp_path, monkeypatch):
    tree = impact_controller(tmp_path, monkeypatch, '--saveInactivePOI', '0')
    assert 'r' not in tree and list(tree['lumi']) == [0., -1., 1.]


def test_limit_tree_itoy(tmp_path):
    import uproot
    from combine_jax.methods.asymptotic import expected_limits
    from combine_jax.methods.root_output import audit_crossings, write_limit_tree
    rows = audit_crossings(expected_limits(lambda mu: .5*mu*mu, 0., 10.))
    for toy in (0, -1):
        write_limit_tree(tmp_path/f'{toy}.root', rows, toy=toy)
        with uproot.open(tmp_path/f'{toy}.root') as handle:
            assert np.all(handle['limit'].arrays(library='np')['iToy'] == toy)


def test_save_specified_and_expect_signal_options():
    base = '-M MultiDimFit ws.root -t -1 --redefineSignalPOIs r --setParameterRanges r=0,2 '
    config = parse(base+'--algo grid --setParameters r=1 --saveSpecifiedNuis all --saveSpecifiedIndex a,b')
    assert config['save_specified_nuisances'] == 'all' and config['save_specified_index'] == ['a', 'b']
    for algo in ('singles', 'impact -P lumi', 'batch-impacts'):
        for option in ('--saveSpecifiedNuis lumi', '--saveSpecifiedIndex a'):
            with pytest.raises(ValueError, match='implemented for --algo none and grid'):
                parse(f'{base}--setParameters r=1 --algo {algo} {option}')
    # --expectSignal: r's Asimov value with -t -1, over --setParameters, as Combine.cc.
    config = parse(base+'--expectSignal 1.5')
    assert config['expect_signal'] == 1.5 and config['signal_strength'] == 1.5
    assert parse(base+'--expectSignal 1.5 --setParameters r=0.3')['signal_strength'] == 1.5
    # Without -t, or without a POI named r, Combine ignores it. Given --setParameters or --expectSignal,
    # Combine.cc generates from the full model, at the workspace values of the POIs left unset.
    selected = parse('-M MultiDimFit ws.root -D toys/toy_asimov --redefineSignalPOIs r --expectSignal 1')
    assert selected['expect_signal'] is None
    other = parse('-M MultiDimFit ws.root -t -1 --redefineSignalPOIs kl --setParameters r=1')
    assert other['expect_signal'] is None and other['signal_strength'] is None
    both = parse(base.replace('--redefineSignalPOIs r', '--redefineSignalPOIs r,kl')+'--expectSignal 1')
    assert both['expect_signal'] == 1. and both['signal_strength'] == 1.
    unset_r = parse(base.replace('--redefineSignalPOIs r', '--redefineSignalPOIs kl,r')+'--setParameters kl=2')
    assert unset_r['expect_signal'] == 0. and unset_r['signal_strength'] == 2.
    # Neither: Combine generates from the background-only ModelConfig, with r at --expectSignal's default 0.
    background = parse('-M MultiDimFit ws.root -t -1 --redefineSignalPOIs kl')
    assert background['background_only'] and background['signal_strength'] is None
    background = parse('-M MultiDimFit ws.root -t -1 --redefineSignalPOIs r')
    assert background['background_only'] and background['expect_signal'] == 0.
    assert not other['background_only'] and not both['background_only'] and not selected['background_only']
    # --expectSignal alone also selects the full model, though without a POI r it sets nothing.
    alone = parse('-M MultiDimFit ws.root -t -1 --redefineSignalPOIs kl --expectSignal 1')
    assert alone['expect_signal'] is None and alone['signal_strength'] is None
    # AsymptoticLimits: recorded; the pre-fit expected limits use the background-only Asimov regardless.
    limits = parse('-M AsymptoticLimits ws.root --redefineSignalPOIs r --run blind -t -1 --expectSignal 1')
    assert limits['expect_signal'] == 1. and limits['signal_strength'] == 0.
    limits = parse('-M AsymptoticLimits ws.root --redefineSignalPOIs r --run blind --expectSignal 1')
    assert limits['expect_signal'] is None


@pytest.mark.parametrize('name', ['limits', 'singles'])
def test_execution_options_reach_the_request(name, tmp_path):
    base = COMMANDS[name]+' -t -1 --setParameters r=1 --redefineSignalPOIs r '
    config = parse(base)
    assert (config['cache_dir'], config['low_memory'], config['max_iterations'],
            config['all_discrete_combinations']) == (None, False, 10000, False)
    config = parse(base+f'--jax-cache-dir {tmp_path} --jax-low-memory --jax-max-iterations 500 '
                   '--cminRunAllDiscreteCombinations')
    assert (config['cache_dir'], config['low_memory'], config['max_iterations'],
            config['all_discrete_combinations']) == (str(tmp_path), True, 500, True)
