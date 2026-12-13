"""--jax-impact-top: profile impacts of the Hesse leaders until the top N is settled by a ratio bound."""
from pathlib import Path
import subprocess

import numpy as np
import pytest

from combine_jax.methods.multidim import (adaptive_top_impacts, batched_impacts, hesse_ranking, poi_shift,
                                          default_impact_parameters)


def result(poi, shift_low, shift_high, center=1.):
    """Impact rows: the global row, then the POI at the parameter's lower and upper ends."""
    return dict(rows=[dict(parameters={poi: center}), dict(parameters={poi: center+shift_low}),
                      dict(parameters={poi: center+shift_high})])


def synthetic(hesse, profile):
    """A Hesse ranking and a run() returning the given profile impacts (one-sided: up only)."""
    ranking = [dict(parameter=n, hesse_poi_shift=h) for n, h in sorted(hesse.items(), key=lambda x: -x[1])]
    calls = []

    def run(names):
        calls.append(list(names))
        return {n: result('r', -.5, .5) if n == 'r' else result('r', 0., profile[n]) for n in names}
    return ranking, run, calls


def test_settled_by_the_first_call():
    hesse = dict(a=1., b=.9, c=.2, d=.1, e=.01)
    ranking, run, calls = synthetic(hesse, dict(hesse))
    results, report = adaptive_top_impacts(run, 'r', ranking, 2, chunk=3, max_parameters=20)
    # POI plus the two leaders; c's Hesse shift times the floor 3.5 (0.7) is below the 2nd impact (0.9).
    assert calls == [['r', 'a', 'b']] and set(results) == {'r', 'a', 'b'}
    assert report['status'] == 'guaranteed' and report['guaranteed_top'] == 2
    assert report['ratio_bound'] == 3.5 and report['cutoff_parameter'] == 'c'
    assert report['cutoff_hesse'] == .2 and report['kth_impact'] == pytest.approx(.9)
    assert [row['parameter'] for row in report['leading']] == ['a', 'b']


def test_a_one_sided_impact_below_the_hesse_leaders_is_found():
    # d's profile impact is 3.65 x its Hesse shift: Hesse ranks it 4th, the profile 2nd.
    hesse = dict(a=1., b=.9, c=.5, d=.26, e=.2, f=.01, g=.005)
    profile = dict(hesse, d=.949)
    ranking, run, calls = synthetic(hesse, profile)
    results, report = adaptive_top_impacts(run, 'r', ranking, 2, chunk=3, max_parameters=20)
    assert calls == [['r', 'a', 'b'], ['c', 'd', 'e']]
    assert [row['parameter'] for row in report['leading']] == ['a', 'd']
    assert report['status'] == 'guaranteed' and report['parameters_fitted'] == 5
    # The bound grew from the floor to 1.2 x the ratio seen; f (0.01) times it is below 0.949.
    assert report['ratio_max_observed'] == pytest.approx(.949/.26)
    assert report['ratio_bound'] == pytest.approx(1.2*.949/.26)
    assert [state['ratio_bound'] for state in report['rounds']] == [3.5, pytest.approx(1.2*.949/.26)]
    assert report['ratios']['d'] == pytest.approx(.949/.26)


def test_the_cap_stops_the_search_and_reports_what_is_settled():
    hesse = {f'p{i}': 1./(i+1) for i in range(12)}
    ranking, run, calls = synthetic(hesse, dict(hesse))
    results, report = adaptive_top_impacts(run, 'r', ranking, 3, chunk=3, max_parameters=4)
    # The cap of 4 fitted parameters: the second call only takes one.
    assert calls == [['r', 'p0', 'p1'], ['p2', 'p3']] and report['status'] == 'cap'
    # p4 is next (1/5): 3.5/5 = 0.7 is below 1 (p0) only.
    assert report['parameters_fitted'] == 4 and report['guaranteed_top'] == 1


def test_every_parameter_fitted_is_exhaustive():
    hesse = dict(a=1., b=.99, c=.98)
    ranking, run, calls = synthetic(hesse, dict(hesse))
    results, report = adaptive_top_impacts(run, 'r', ranking, 2, chunk=3, max_parameters=20)
    assert calls == [['r', 'a', 'b'], ['c']] and report['status'] == 'exhaustive'
    assert report['guaranteed_top'] == 2 and report['cutoff_parameter'] is None


def test_progress_and_argument_checks():
    hesse = dict(a=1., b=.9, c=.5, d=.4)
    ranking, run, calls = synthetic(hesse, dict(hesse))
    states = []
    adaptive_top_impacts(run, 'r', ranking, 1, chunk=2, max_parameters=10, progress=states.append)
    assert states and all(state['status'] == 'running' for state in states)
    assert poi_shift(result('r', -.2, .3), 'r') == pytest.approx(.3)
    for kwargs, message in [(dict(top=0, chunk=2, max_parameters=5), 'top must'),
                            (dict(top=2, chunk=1, max_parameters=5), 'chunk must'),
                            (dict(top=3, chunk=2, max_parameters=2), 'max_parameters'),
                            (dict(top=1, chunk=2, max_parameters=5, ratio_floor=.5), 'ratio_floor')]:
        with pytest.raises(ValueError, match=message):
            adaptive_top_impacts(run, 'r', ranking, **kwargs)
    with pytest.raises(ValueError, match='exclude the POI'):
        adaptive_top_impacts(run, 'r', ranking+[dict(parameter='r', hesse_poi_shift=.1)], 1, chunk=2,
                             max_parameters=5)


def test_options(tmp_path):
    import argparse
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    base = ['multidim', 'model.root', '--redefineSignalPOIs', 'r', '-t', '-1', '--setParameters', 'r=1',
            '--algo', 'batch-impacts']
    config = request(parser.parse_args(base+['--jax-impact-top', '5']))
    assert (config['impact_top'], config['impact_top_max'], config['impact_top_ratio'],
            config['impact_top_chunk']) == (5, None, 3.5, None)
    config = request(parser.parse_args(base+['--jax-impact-top', '5', '--jax-impact-top-max', '40',
                                              '--jax-impact-ratio', '5', '--jax-impact-chunk', '8']))
    assert (config['impact_top_max'], config['impact_top_ratio'], config['impact_top_chunk']) == (40, 5., 8)
    for extra, message in [(['--jax-impact-top', '5', '--jax-impact-top-max', '4'], 'at least --jax-impact-top'),
                           (['--jax-impact-top', '5', '--jax-impact-ratio', '.9'], 'at least 1'),
                           (['--jax-impact-top', '5', '--jax-impact-chunk', '1'], 'at least 2'),
                           (['--jax-impact-top-max', '40'], 'need --jax-impact-top')]:
        with pytest.raises(ValueError, match=message):
            request(parser.parse_args(base+extra))
    # -n: combineTool's file-name tag for batch-impacts, Test by default as in combineTool.
    assert request(parser.parse_args(base))['impact_name'] == 'Test'
    assert request(parser.parse_args(base+['-n', 'X']))['impact_name'] == 'X'


CARD = Path(__file__).parent/'cards'/'nuisances.txt'


@pytest.fixture(scope='module')
def nuisance_card(tmp_path_factory):
    directory = tmp_path_factory.mktemp('impact_top')
    (directory/'card.txt').write_text(CARD.read_text())
    subprocess.run(['text2workspace.py', 'card.txt', '-o', 'workspace.root'], cwd=directory, check=True,
                   capture_output=True)
    return directory/'workspace.root'


def test_chunks_share_one_lane_executable_and_match_one_call(nuisance_card):
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.model import from_workspace
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    with open_workspace(nuisance_card) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    driver = MultiDimProfiler(model, conditional_parameters=[], edm_validation='estimated')
    driver.global_minimum()
    parameters = default_impact_parameters(driver, 'r')[0]
    _, ranking = hesse_ranking(driver, 'r', parameters, nll0=0.)

    def run(names):
        return batched_impacts(driver, 'r', names, nll0=0., batch_size=1, lane_count=2*2)
    results, report = adaptive_top_impacts(run, 'r', ranking, 1, chunk=2, max_parameters=20)
    lanes = [key for key in driver.executables if key.startswith('impact_lanes_')]
    assert lanes == ['impact_lanes_4x1'] and len(report['rounds']) > 1
    assert report['status'] in ('guaranteed', 'exhaustive') and report['guaranteed_top'] == 1
    # The same intervals as one call over the fitted parameters.
    reference = batched_impacts(driver, 'r', list(results), nll0=0., batch_size=1)
    for name, value in results.items():
        assert poi_shift(value, 'r') == pytest.approx(poi_shift(reference[name], 'r'), abs=1e-6)
    # The one-sided lnN impacts exceed Hesse's linear prediction.
    assert max(report['ratios'].values()) > 1.05
    impacts = {n: poi_shift(results[n], 'r') for n in results if n != 'r'}
    assert report['leading'][0]['parameter'] == max(impacts, key=impacts.get)
    assert np.isfinite(report['kth_impact'])
