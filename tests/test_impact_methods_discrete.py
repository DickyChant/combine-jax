"""Batched and Hesse impacts with profiled RooMultiPdf choices, for both discrete drivers."""
import jax
import numpy as np
import pytest

from combine_jax.methods.multidim import batched_impacts, hesse_impacts, impacts
from combine_jax.root_io import open_workspace
from combine_jax.tensor.model import from_workspace
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_discrete_shared_import import registered_fixture

jax.config.update('jax_enable_x64', True)
ACCEPTED = ('crossing', 'bound_truncated', 'at_bound')


def ends(result, poi):
    return {p: np.array([row['parameters'][poi] for row in v['rows'][1:]]) for p, v in result.items()}


def multipdf_model(path, index=None):
    with open_workspace(path) as workspace:
        for name, error in (('multi_slope', .005), ('multi_c1', .1), ('multi_c2', .1)):
            workspace.var(name).setError(error)
        if index is None:
            return from_workspace(workspace, discrete_policy='profile')
        workspace.cat('pdf_index').setIndex(index)
        return from_workspace(workspace)


def test_batched_discrete_lanes_reach_the_crossing_of_the_envelope(multipdf_path):
    model = multipdf_model(multipdf_path)
    names = ['r', 'lumi', 'background_norm']
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
    assert driver.discrete and driver.discrete_driver == 'independent'
    driver.global_minimum()
    sequential = impacts(driver, 'r', names, nll0=0.)
    batched = batched_impacts(driver, 'r', names, nll0=0., batch_size=2)
    assert not driver.failed_lanes and 'impact_lanes_6x2' in driver.executables
    sigma = (ends(sequential, 'r')['r'][1]-ends(sequential, 'r')['r'][0])/2
    for name in names:
        interval = batched[name]['interval']
        assert interval['algorithm'] == 'batched_newton_profile'
        for k, side in enumerate(('lower', 'upper')):
            end = interval[side]
            assert end['status'] in ACCEPTED
            # An independent sequential discrete fit at the batched value agrees
            # on the envelope NLL, the discrete choice and the conditional POI.
            values, record = driver.profile({name: end['value']})
            assert record['discrete_indices'] == end['discrete_indices']
            if end['status'] == 'crossing':
                assert abs(record['value']-driver.global_value-.5) < 2e-3
            assert abs(float(values[driver.names.index('r')])-ends(batched, 'r')[name][k]) < .02*sigma
    for name in names:
        # Sequential estimated-EDM fits stop early (PR #3), hence the 0.03 sigma.
        np.testing.assert_allclose(ends(batched, 'r')[name], ends(sequential, 'r')[name], atol=.03*sigma)


def test_batched_lane_follows_a_discrete_switch(multipdf_path):
    # The best choice changes from index 0 to 1 near r = 3.7 (DeltaNLL ~ 20), so
    # the upper r end at DeltaNLL = 21 lies past the switch and its lane
    # crosses it.
    model = multipdf_model(multipdf_path)
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
    driver.global_minimum()
    assert np.asarray(driver.global_indices).tolist() == [0]
    batched = batched_impacts(driver, 'r', ['r'], nll0=0., delta_nll=21.)
    sequential = impacts(driver, 'r', ['r'], nll0=0., delta_nll=21.)
    upper = batched['r']['interval']['upper']
    assert upper['status'] == 'crossing' and upper['discrete_indices'] == [1]
    _, record = driver.profile({'r': upper['value']})
    assert record['discrete_indices'] == [1] and abs(record['value']-driver.global_value-21.) < 2e-3
    np.testing.assert_allclose(upper['value'], sequential['r']['interval']['upper']['value'], atol=5e-3)


def test_hesse_discrete_is_the_frozen_choice_covariance(multipdf_path):
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[])
    driver.global_minimum()
    names = ['r', 'lumi', 'background_norm']
    hesse = hesse_impacts(driver, 'r', names, nll0=0.)
    record = driver.curvature_record
    assert record['status'] == 0 and record['active_parameters'] == 4 and record['free_parameters'] == 6
    index = np.asarray(driver.global_indices).tolist()
    assert all(hesse[n]['interval']['discrete_indices'] == index for n in names)
    # The same choice imported as a fixed RooMultiPdf gives the same Hesse impacts.
    frozen = MultiDimProfiler(multipdf_model(multipdf_path, index=index[0]), conditional_parameters=[])
    frozen.global_minimum()
    reference = hesse_impacts(frozen, 'r', names, nll0=0.)
    for name in names:
        np.testing.assert_allclose(hesse[name]['interval']['sigma'], reference[name]['interval']['sigma'], rtol=2e-3)
        np.testing.assert_allclose(ends(hesse, 'r')[name], ends(reference, 'r')[name], atol=2e-3)


def test_discrete_failed_lanes_compile_the_sequential_fallback(multipdf_path):
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[])
    driver.global_minimum()
    assert 'conditional_1' not in driver.executables
    batched = batched_impacts(driver, 'r', ['lumi'], nll0=0., tolerance=1e-12, max_rounds=1)
    assert driver.failed_lanes and 'conditional_1' in driver.executables
    interval = batched['lumi']['interval']
    assert interval['algorithm'] == 'brentq_profile_after_batched_lane_failure'
    assert all(lane['status'] == 'rounds_exhausted' for lane in interval['batched_lanes'].values())
    reference = impacts(driver, 'r', ['lumi'], nll0=0.)
    np.testing.assert_allclose(ends(batched, 'r')['lumi'], ends(reference, 'r')['lumi'], atol=1e-12)


def test_native_batched_driver_profiles_and_batches():
    root, workspace, held = registered_fixture()
    model = from_workspace(workspace, data='toy_asimov', discrete_policy='profile',
                           discrete_profile_mode='native_batched')
    driver = MultiDimProfiler(model, conditional_parameters=[('kl',)])
    assert driver.discrete_driver == 'native_batched'
    driver.global_minimum()
    sequential = impacts(driver, 'kl', ['kl'], nll0=0.)
    batched = batched_impacts(driver, 'kl', ['kl'], nll0=0., batch_size=2)
    hesse = hesse_impacts(driver, 'kl', ['kl'], nll0=0.)
    assert not driver.failed_lanes
    interval = batched['kl']['interval']
    sigma = (interval['upper']['value']-interval['lower']['value'])/2
    for side in ('lower', 'upper'):
        assert interval[side]['status'] in ACCEPTED
        _, record = driver.profile({'kl': interval[side]['value']})
        assert record['discrete_indices'] == interval[side]['discrete_indices']
        if interval[side]['status'] == 'crossing':
            assert abs(record['value']-driver.global_value-.5) < 2e-3
        assert abs(interval[side]['value']-sequential['kl']['interval'][side]['value']) < .03*sigma
    assert driver.curvature_record['status'] == 0
    assert np.isfinite(hesse['kl']['interval']['sigma'])


@pytest.fixture(scope='module')
def shared_card_path(tmp_path_factory):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/'scripts/build_multipdf_fixture.py'
    spec = importlib.util.spec_from_file_location('build_multipdf_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_shared_multipdf_fixture(tmp_path_factory.mktemp('shared_multipdf'))


def test_native_batched_card_impacts_with_constrained_nuisances(shared_card_path):
    # A text2workspace card whose two RooMultiPdfs share a shape parameter,
    # with lnN nuisances, as the MultiDimFit CLI imports it.
    with open_workspace(shared_card_path) as workspace:
        model = from_workspace(workspace, discrete_policy='profile', discrete_profile_mode='native_batched',
                               fit_policy='combine_v11_default')
    names = ['r', 'lumi', 'background_norm']
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
    assert driver.discrete_driver == 'native_batched'
    driver.global_minimum()
    # Fixing a shape parameter of the alternatives needs a restricted short fit, as in profile.
    with pytest.raises(NotImplementedError, match='discrete component shape parameter'):
        batched_impacts(driver, 'r', ['shared_slope'], nll0=0.)
    sequential = impacts(driver, 'r', names, nll0=0.)
    batched = batched_impacts(driver, 'r', names, nll0=0., batch_size=4)
    assert not driver.failed_lanes
    sigma = (ends(sequential, 'r')['r'][1]-ends(sequential, 'r')['r'][0])/2
    for name in names:
        interval = batched[name]['interval']
        for side in ('lower', 'upper'):
            assert interval[side]['status'] in ACCEPTED
            _, record = driver.profile({name: interval[side]['value']})
            assert record['discrete_indices'] == interval[side]['discrete_indices']
        np.testing.assert_allclose(ends(batched, 'r')[name], ends(sequential, 'r')[name], atol=.03*sigma)


def test_a_discrete_global_fit_restarts_from_a_conditional_point(multipdf_path):
    # A restart from a profiled point re-runs the discrete global fit with the same executable.
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[('r',)])
    driver.global_minimum()
    value, indices = driver.global_value, list(np.asarray(driver.global_indices))
    r = float(driver.global_point[driver.names.index('r')])
    point, record = driver.profile({'r': r+.5})
    assert record['value'] > value
    restart = driver.global_minimum(start=point)
    assert restart['restart'] and abs(driver.global_value-value) < 1e-4
    assert list(np.asarray(driver.global_indices)) == indices
    assert abs(float(driver.global_point[driver.names.index('r')])-r) < .02


def test_without_robust_fit_the_search_keeps_the_global_choice_and_the_edges_search(multipdf_path):
    # Combine without --robustFit 1: Minos keeps the RooMultiPdf indices, doImpact's two edge fits
    # search them. The choice switches from 0 to 1 near r = 3.7 (DeltaNLL ~ 20), below the upper end
    # at DeltaNLL = 21, so the fixed-choice crossing differs from the envelope's.
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[('r',)])
    driver.global_minimum()
    assert np.asarray(driver.global_indices).tolist() == [0]
    first = len(driver.records)
    fixed = impacts(driver, 'r', ['r'], nll0=0., delta_nll=21., search=False)
    searched = [r for r in driver.records[first:] if r['kind'] == 'conditional_1']
    kept = [r for r in driver.records[first:] if r['kind'] == 'conditional_1_fixed_choice']
    assert kept and all(r['discrete_indices'] == [0] for r in kept)
    assert len(searched) == 2  # the two edge fits only
    upper = fixed['r']['interval']['upper']
    envelope = impacts(driver, 'r', ['r'], nll0=0., delta_nll=21.)['r']['interval']['upper']
    assert upper['status'] == envelope['status'] == 'crossing'
    _, at_fixed = driver.profile({'r': upper['value']}, search=False)
    assert abs(at_fixed['value']-driver.global_value-21.) < 2e-3 and at_fixed['discrete_indices'] == [0]
    assert upper['value'] < envelope['value']-1e-3  # the other choice is lower past the switch
    # The batched lanes do the same: fixed-choice rounds, then one searching edge fit.
    batched = batched_impacts(driver, 'r', ['r'], nll0=0., delta_nll=21., search=False)
    assert any(k.startswith('impact_lanes_') and k.endswith('_edges') for k in driver.executables)
    lane = batched['r']['interval']['upper']
    np.testing.assert_allclose(lane['value'], upper['value'], atol=5e-3)
    assert lane['discrete_indices'] == [1]
    # Near the minimum no choice switches: both searches give the same ends.
    names = ['r', 'lumi', 'background_norm']
    np.testing.assert_allclose([ends(batched_impacts(driver, 'r', names, nll0=0., search=False), 'r')[n] for n in names],
                               [ends(batched_impacts(driver, 'r', names, nll0=0.), 'r')[n] for n in names], atol=2e-3)


def test_default_impacts_leave_out_the_alternative_shape_parameters(multipdf_path):
    from combine_jax.methods.multidim import floating_parameters, skipped_parameters
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[])
    driver.global_minimum()
    shapes = {'multi_slope', 'multi_c1', 'multi_c2'}
    names = floating_parameters(driver, 'r')
    assert names[0] == 'r' and not shapes & set(names) and {'lumi', 'background_norm'} <= set(names)
    skipped = skipped_parameters(driver)
    assert {s['parameter'] for s in skipped} == shapes and all('RooMultiPdf' in s['reason'] for s in skipped)
    # The default list runs; naming such a parameter still stops with the reason.
    assert batched_impacts(driver, 'r', names, nll0=0.).keys() == set(names)
    for run in (impacts, batched_impacts):
        with pytest.raises(NotImplementedError, match='discrete component shape parameter'):
            run(driver, 'r', ['multi_slope'], nll0=0.)
