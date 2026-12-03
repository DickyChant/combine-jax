"""Combine's command line for limits and multidim, and Combine's names on the other commands."""
import argparse
from pathlib import Path
import shlex

import numpy as np
import pytest

from combine_jax.cli import method_argv
from combine_jax.methods.cli import add_limit_command
from combine_jax.methods.multidim import impacts
from combine_jax.runtime import multidim_options, options
from combine_jax.runtime.native_asimov import matches
from combine_jax.workflow_cli import add_commands

MINIMIZER = ('--cminDefaultMinimizerType Minuit2 --cminDefaultMinimizerStrategy 0 --cminDefaultMinimizerTolerance 0.1 '
             '--cminFallbackAlgo Minuit2,0:0.2 --cminFallbackAlgo Minuit2,0:0.4 '
             '--X-rtd MINIMIZER_freezeDisassociatedParams --X-rtd MINIMIZER_multiMin_hideConstants '
             '--X-rtd MINIMIZER_multiMin_maskConstraints --X-rtd MINIMIZER_multiMin_maskChannels=2 '
             '--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --X-rtd TMCSO_AdaptivePseudoAsimov=0 --X-rtd TMCSO_PseudoAsimov=0')
# The CWS UpperLimits and PullsAndImpacts (method default, nuisance branch) commands, and the same
# requests in combine-jax's own syntax.
CWS = dict(
    limits='--method AsymptoticLimits workspace.root --name Limits --verbose 0 --mass 125.0 --seed 1 --toys -1 '
           '--run expected --noFitAsimov --redefineSignalPOIs r --setParameters r=1.0,kl=1.0 --freezeParameters kl '
           + MINIMIZER,
    multidim='--method MultiDimFit workspace.root --algo impact --parameters lumi --floatOtherPOIs 1 '
             '--saveInactivePOI 1 --verbose 0 --mass 125.0 --seed 1 --toys -1 --redefineSignalPOIs r '
             '--setParameterRanges r=-1.0,5.0 --setParameters r=1.0,kl=1.0 --freezeParameters kl,rgx{prop_bin.*} '
             '--saveNLL ' + MINIMIZER)
OWN = dict(
    limits='limits -d workspace.root --name Limits --seed 1 --run expected --noFitAsimov --poi r '
           '--setParameters r=1,kl=1 --freezeParameters kl --cminDefaultMinimizerStrategy 0 '
           '--X-rtd REMOVE_CONSTANT_ZERO_POINT=1',
    multidim='multidim -d workspace.root --algo impact --parameters lumi --seed 1 -t -1 --poi r '
             '--setParameterRanges r=-1,5 --setParameters r=1,kl=1 --freezeParameters kl,rgx{prop_bin.*} --saveNLL '
             '--edm-validation estimated --X-rtd REMOVE_CONSTANT_ZERO_POINT=1')


def acting(config):
    """The request without the accepted Combine settings that no stage reads."""
    return {**config, 'fallbacks': [], 'runtime_definitions': {k: v for k, v in config['runtime_definitions'].items()
                                                               if k == 'REMOVE_CONSTANT_ZERO_POINT'}}


def request(command):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    options.add_limits_command(commands)
    multidim_options.add_multidim_command(commands)
    args = parser.parse_args(method_argv(shlex.split(command)))
    return (multidim_options.request if args.command == 'multidim' else options.request)(args)


@pytest.mark.parametrize('command, expected', [
    ('limits', dict(poi='r', run='expected', signal_strength=0., discrete_policy='reject', edm_validation='estimated')),
    ('multidim', dict(poi='r', algo='impact', impact_parameters=['lumi'], ranges={'r': [-1., 5.]},
                      edm_validation='estimated', float_other_pois=True, save_inactive_poi=True))])
def test_cws_commands(command, expected):
    config = request(CWS[command])
    assert {k: config[k] for k in expected} == expected
    assert config['workspace'] == str(Path('workspace.root').resolve()) and config['minimizer_tolerance'] == .1
    assert config['parameters'] == {'r': 1., 'kl': 1.} and config['freeze'][0] == 'kl'
    assert config['fallbacks'] == ['Minuit2,0:0.2', 'Minuit2,0:0.4']
    assert config['runtime_definitions']['MINIMIZER_multiMin_maskChannels'] == 2
    assert acting(config) == acting(request(OWN[command]))
    assert request(CWS[command]+' --cminDefaultMinimizerTolerance 0.2')['minimizer_tolerance'] == .2
    assert request(CWS[command]+' --X-rtd MINIMIZER_skipDiscreteIterations')['discrete_policy'] == 'fixed'
    assert request(CWS[command]+' --X-rtd MINIMIZER_skipDiscreteIterations --discrete-policy reject')[
        'discrete_policy'] == 'reject'


@pytest.mark.parametrize('command, strategy, validation', [
    (command, strategy, validation) for command in ('limits', 'multidim')
    for strategy, validation in [('', 'exact_hessian'), ('0', 'estimated'), ('1', 'exact_hessian')]]
    + [('multidim', '0 --edm-validation exact_hessian', 'exact_hessian')])
def test_strategy_selects_the_edm_check(command, strategy, validation):
    command = CWS[command].replace('--cminDefaultMinimizerStrategy 0', '')
    command += ' --cminDefaultMinimizerStrategy '+strategy if strategy else ''
    assert request(command)['edm_validation'] == validation


def test_limits_fits_with_the_exact_edm_check(counting_path):
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.limit_profile import LimitProfiler
    from combine_jax.tensor.model import from_workspace
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, 'tests/cards/counting.txt')
    drivers = {v: LimitProfiler(model, 'r', edm_validation=v) for v in ('estimated', 'exact_hessian')}
    values = {v: [driver.global_minimum(), driver(.4), driver(1.)] for v, driver in drivers.items()}
    np.testing.assert_allclose(values['exact_hessian'], values['estimated'], rtol=0, atol=1e-4)
    assert all(r['hessian_evaluations'] > 0 for r in drivers['exact_hessian'].records)
    assert all(r['hessian_evaluations'] == 0 for r in drivers['estimated'].records)
    model.metadata['discrete_profile'] = {}
    with pytest.raises(NotImplementedError, match='discrete'):
        LimitProfiler(model, 'r', edm_validation='exact_hessian', defer_compile=True)


@pytest.mark.parametrize('command, change', [
    ('limits', '--toys 10'), ('limits', '--cminDefaultMinimizerStrategy 2'),
    ('multidim', '--cminDefaultMinimizerStrategy 2'), ('multidim', '--cminDefaultMinimizerType GSLMultiMin'),
    ('multidim', '--cminDiscreteMinTol 0.01'), ('limits', '--cminRunAllDiscreteCombinations'),
    ('limits', '--cminDefaultMinimizerTolerance 0'), ('multidim', '--X-rtd TMCSO_PseudoAsimov=1'),
    ('limits', '--X-rtd MINIMIZER_analytic'), ('multidim', '--X-rtd REMOVE_CONSTANT_ZERO_POINT=x'),
    ('limits', '-d other.root'), ('multidim', '--algo grid --gridPoints 3 -P kl')])
def test_unimplemented_values_stop(command, change, capsys):
    with pytest.raises((SystemExit, ValueError)) as error:
        request(CWS[command]+' '+change)
    # The message names the Combine option (argparse prints it before SystemExit).
    assert change.split()[0] in str(error.value)+capsys.readouterr().err


def test_method_dispatch():
    assert method_argv(['-M', 'AsymptoticLimits', '--model', 'm'])[0] == 'limit'
    assert method_argv(['--method=AsymptoticLimits', '--workspace=w.root'])[0] == 'limit'
    assert method_argv(['-d', 'w.root', '--method', 'MultiDimFit']) == ['multidim', '-d', 'w.root']
    assert method_argv(['limits', '-d', 'w.root']) == ['limits', '-d', 'w.root']
    with pytest.raises(ValueError, match='-M HybridNew'):
        method_argv(['-M', 'HybridNew'])


def test_rgx_matches_as_combine():
    variables, nuisances = ['r', 'MH', 'lumi', 'lumi_13TeV', 'prop_binA_bin0'], ['lumi', 'lumi_13TeV', 'prop_binA_bin0']
    assert matches('rgx{lumi}', variables, nuisances) == ['lumi']  # full match
    assert matches('rgx{.*}', variables, nuisances) == nuisances  # nuisance parameters only
    assert matches('rgx{prop_bin.*_bin[0-9]+}', variables, nuisances) == ['prop_binA_bin0']
    assert matches('lumi*', variables, nuisances) == ['lumi', 'lumi_13TeV']  # plain names: fnmatch
    assert matches('rgx{kl}', variables, nuisances) == []


def test_combine_names_on_the_other_commands():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    add_commands(commands)
    add_limit_command(commands)
    pairs = [('import w.root -o m --analysis blind -D data_obs --snapshotName s --redefineSignalPOIs r '
              '--setParameters a=1 --freezeParameters a --setParameterRanges a=0,2 -m 125',
              'import w.root -o m --analysis blind --data data_obs --snapshot s --poi r --set a=1 --freeze a '
              '--ranges a=0,2 --mass 125'),
             ('fit m -o f.json --setParameters a=1 --freezeParameters a', 'fit m -o f.json --set a=1 --freeze a'),
             ('limit --model m --output o.json -m 125', 'limit --model m --output o.json --mass 125')]
    for combine, own in pairs:
        assert parser.parse_args(combine.split()) == parser.parse_args(own.split())
    impact = request(CWS['multidim'].replace('--parameters lumi', '-P r -P lumi').replace('impact', 'batch-impacts'))
    assert impact['impact_parameters'] == ['r', 'lumi']


def test_float_other_pois_and_save_inactive_poi(monkeypatch):
    from combine_jax.tensor import model as model_module
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    from test_multidim_seed import correlated_covariance, gaussian_model, quadratic
    covariance = correlated_covariance(3)
    model = gaussian_model(covariance, [1., 0., 0., 0.], [0., 1., 1., 1.], [-1., -4., -4., -4.], [5., 4., 4., 4.])
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quadratic)
    driver = MultiDimProfiler(model, conditional_parameters=[('theta_0',), ('theta_0', 'r')])
    floating = impacts(driver, 'r', ['theta_0'], nll0=0.)['theta_0']
    fixed = impacts(driver, 'r', ['theta_0'], nll0=0., fixed={'r': 1.}, save_inactive=False)['theta_0']
    # Delta NLL 0.5 at sigma(theta_0), r floating; at the width conditional on r = 1 with r fixed.
    conditional = covariance[1, 1]-covariance[0, 1]**2/covariance[0, 0]
    for result, variance in [(floating, covariance[1, 1]), (fixed, conditional)]:
        np.testing.assert_allclose([result['interval'][side]['value'] for side in ('lower', 'upper')],
                                   [-np.sqrt(variance), np.sqrt(variance)], atol=1e-3)
    assert [set(row['parameters']) for row in floating['rows']] == [{'r', 'theta_0'}]*3
    assert [set(row['parameters']) for row in fixed['rows']] == [{'theta_0'}]*3
    assert driver.records[-1]['fixed']['r'] == 1.
