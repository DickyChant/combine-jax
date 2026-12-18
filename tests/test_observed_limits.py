"""Observed AsymptoticLimits (--run both, observed) and the post-fit expected limits."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.optimize import brentq

from combine_jax.methods.asymptotic import QUANTILES, LimitOptions, asymptotic_cls, observed_limit
from combine_jax.methods.root_output import OBSERVED_QUANTILE, write_limit_tree


def test_data_best_fit_below_zero_takes_the_qtilde_branch():
    # NLL_D minimal at r = -1, so its minimum with r >= 0 is at 0 and q_mu = mu^2+2mu > q_A = mu^2.
    data = lambda mu: .5*(mu+1)**2
    asimov = lambda mu: .5*mu**2
    result = observed_limit(data, asimov, .5, 0., 0., 10., r_error=1.)
    assert all(row['q_mu'] > row['q_asimov'] for row in result['trace'])
    exact = brentq(lambda mu: asymptotic_cls(mu*mu+2*mu, mu*mu)['cls']-.05, 1e-6, 10.)
    assert result['observed_limit'] == pytest.approx(exact, abs=result['limit_error'])
    assert result['status'] == 'resolved'


def test_search_follows_runlimit():
    data = lambda mu: 7.+.5*(mu-.8)**2
    asimov = lambda mu: 3.+.5*mu**2
    result = observed_limit(data, asimov, 7., 3., .8, 10., r_error=.2)
    # rMin = mu_hat, rMax = rMin + 3 rErr with rErr = max(r->getError(), 0.02 rMax), doubled until CLs < 0.05.
    first = [row['mu'] for row in result['trace']][:2]
    assert first == pytest.approx([.8+.6, 2*(.8+.6)])
    assert result['trace'][0]['cls'] > .05 > result['trace'][1]['cls']
    assert result['bracketing_error'] == .2 and result['bracketing_error_source'] == 'supplied_poi_error'
    floored = observed_limit(data, asimov, 7., 3., .8, 50., r_error=.2)
    assert floored['bracketing_error'] == 1.
    # The half-width at the last step is within max(rRelAcc limit, rAbsAcc), as the do-while loop.
    options = LimitOptions()
    assert result['limit_error'] <= max(options.r_rel_accuracy*result['observed_limit'], options.r_abs_accuracy)


def test_unbracketed_search_returns_the_value_with_a_status():
    # No sensitivity: CLs 1 everywhere. Combine doubles rMax 5 times, then bisects in [rMin, 32 rMax0]
    # with CLs 0 assumed at the upper end, and returns that value.
    result = observed_limit(lambda mu: 0., lambda mu: 0., 0., 0., 0., 1.)
    assert result['status'] == 'unbracketed'
    assert [row['mu'] for row in result['trace']][:5] == pytest.approx([.06*2**k for k in range(5)])
    assert result['observed_limit'] == pytest.approx(32*.06, abs=result['limit_error'])
    assert result['cls_bracket'][1] == 0.


def test_tree_rows_expected_then_observed(tmp_path):
    import uproot
    rows = [dict(quantile=q, limit=1.+q, limit_error=None, status='resolved') for q in QUANTILES]
    rows.append(dict(quantile=OBSERVED_QUANTILE, limit=2.5, limit_error=.01, status='resolved'))
    for name, selected in (('both', rows), ('observed', rows[-1:]), ('expected', rows[:-1])):
        output = tmp_path/f'{name}.root'
        write_limit_tree(output, selected, mass=125., seed=1)
        with uproot.open(output) as handle:
            tree = handle['limit'].arrays(library='np')
        assert tree['quantileExpected'].tolist() == pytest.approx([r['quantile'] for r in selected])
        assert tree['limit'].tolist() == pytest.approx([r['limit'] for r in selected])
        errors = tree['limitErr']
        assert np.isnan(errors[tree['quantileExpected'] != -1]).all()
        assert errors[tree['quantileExpected'] == -1].tolist() == pytest.approx([.01]*(name != 'expected'))
    with pytest.raises(ValueError):
        write_limit_tree(tmp_path/'bad.root', rows[-1:]+rows[:-1])


def parse(*extra):
    from combine_jax.runtime.options import add_limits_command
    parser = argparse.ArgumentParser()
    add_limits_command(parser.add_subparsers(dest='command'))
    return parser.parse_args(['limits', '--workspace', 'workspace.root', '--poi', 'r', *extra])


def test_run_modes_and_the_data():
    from combine_jax.runtime.options import request
    config = request(parse())
    assert config['run'] == 'both' and not config['no_fit_asimov']
    assert config['observed_dataset']['name'] == 'data_obs'
    for run, no_fit, data in (('observed', False, True), ('expected', False, True), ('blind', True, False)):
        config = request(parse('--run', run))
        assert config['no_fit_asimov'] == no_fit and (config['observed_dataset'] is not None) == data
    config = request(parse('--run', 'expected', '--noFitAsimov'))
    assert config['no_fit_asimov'] and config['observed_dataset'] is None
    assert request(parse('--run', 'blind', '-t', '-1'))['toys'] == -1
    for run in ('both', 'observed', 'expected'):
        with pytest.raises(ValueError, match='not implemented'):
            request(parse('--run', run, '-t', '-1'))


def test_poi_error_is_minuits_reported_error():
    from combine_jax.methods.runner import poi_error
    assert poi_error(dict(parameter_values=[1.4, 0.], poi_inverse_variance=.81), 0, 20.) == pytest.approx(.9, rel=.01)
    # At the range's boundary Minuit's error is not resolved: 0, which leaves the 0.02 rMax floor.
    assert poi_error(dict(parameter_values=[0.], poi_inverse_variance=.81), 0, 20.) == 0.


# combine v11.1.0 (CMSSW_16_0_0, ROOT 6.36.07) on tests/cards/counting.txt:
#   text2workspace.py counting.txt -m 120; combine -M AsymptoticLimits counting.root -m 120
# The higgs-combine-tool wheel (ROOT 6.40) stops after the expected rows: getCLs writes the previous
# fit's r above the r range it has just lowered, which ROOT 6.40 refuses (no silent clipping).
COMBINE_COUNTING_OBSERVED = 3.1113


def wheel_version():
    try:
        import cms_combine
    except ImportError:
        return None
    return cms_combine.__version__


@pytest.mark.skipif(wheel_version() is None, reason='needs the higgs-combine-tool wheel')
def test_counting_card_both_matches_combine(tmp_path):
    import uproot
    from combine_jax.runtime.native_library import PIP_NATIVE
    if wheel_version() not in PIP_NATIVE:
        pytest.skip('needs a supported higgs-combine-tool wheel')
    card = Path(__file__).parent/'cards'/'counting.txt'
    (tmp_path/'counting.txt').write_text(card.read_text())
    binary = Path(sys.executable).parent
    env = {k: v for k, v in os.environ.items() if k != 'DHI_COMBINE_JAX'}
    # This source tree, as the tests import it.
    env['PYTHONPATH'] = str(Path(__file__).parents[1]/'src')+os.pathsep+env.get('PYTHONPATH', '')
    env['PATH'] = str(binary)+os.pathsep+env.get('PATH', '')

    def call(*command, check=True):
        return subprocess.run(command, cwd=tmp_path, env=env, check=check, capture_output=True)
    subprocess.run(['text2workspace.py', 'counting.txt', '-o', 'counting.root', '-m', '120'], cwd=tmp_path,
                   env=env, check=True, capture_output=True)
    call(str(binary/'combine-jax'), '-M', 'AsymptoticLimits', 'counting.root', '--redefineSignalPOIs',
         'r', '-m', '120', '--backend', 'cpu', '-n', '.jax', '--workdir', 'limits')
    call(str(binary/'combine'), '-M', 'AsymptoticLimits', 'counting.root', '-m', '120', '-n', '.native',
         check=False)
    trees = {n: uproot.open(tmp_path/f'higgsCombine.{n}.AsymptoticLimits.mH120.root')['limit'].arrays(
             ['limit', 'limitErr', 'quantileExpected'], library='np') for n in ('jax', 'native')}
    jax, native = trees['jax'], trees['native']
    assert jax['quantileExpected'].tolist() == pytest.approx(list(QUANTILES)+[-1])
    # The post-fit expected rows, from the background Asimov generated at the r = 0 fit to the data.
    expected = native['quantileExpected'] != -1
    np.testing.assert_allclose(jax['limit'][:5], native['limit'][expected], rtol=1e-3)
    assert jax['limit'][5] == pytest.approx(COMBINE_COUNTING_OBSERVED, abs=max(jax['limitErr'][5], 5e-4))
