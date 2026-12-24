"""Independent RooMultiPdf candidate fits as lanes of one vmapped fit: the native sequential search, together."""
import functools
import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest

from combine_jax.root_io import open_workspace
from combine_jax.tensor import discrete_fit
from combine_jax.tensor.discrete_batch import orthogonal_offsets
from combine_jax.tensor.discrete_fit import candidate_rounds
from combine_jax.tensor.model import from_workspace
from combine_jax.tensor.multidim_profile import MultiDimProfiler

jax.config.update('jax_enable_x64', True)


@pytest.fixture(scope='module')
def independent_path(tmp_path_factory):
    path = Path(__file__).resolve().parents[1]/'scripts/build_multipdf_fixture.py'
    spec = importlib.util.spec_from_file_location('build_multipdf_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_independent_multipdf_fixture(tmp_path_factory.mktemp('independent'))


def test_rounds_keep_candidates_that_share_a_channel_apart():
    # Channels 0 and 1 hold categories 0 and 1; channel 2 holds categories 2 and 3.
    membership = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    offsets = orthogonal_offsets(np.array([3, 2, 2, 3], dtype=np.int32), np.arange(4, dtype=np.int32))
    plan = candidate_rounds(membership, offsets)
    # Candidates: 0 the anchor, 1-2 category 0, 3 category 1, 4 category 2, 5-6 category 3.
    assert plan['rounds'].tolist() == [[0, -1, -1], [1, 3, 4], [2, 5, -1], [6, -1, -1]]
    assert plan['rounds'].reshape(-1)[plan['position']].tolist() == list(range(len(offsets)))
    assert plan['changed'].tolist() == [-1, 0, 0, 1, 2, 3, 3]
    assert plan['affected'].tolist()[4:] == [[False, False, True]]*3
    narrow = candidate_rounds(membership, offsets, width=2)
    assert narrow['rounds'].tolist() == [[0, -1], [1, 3], [2, 4], [5, -1], [6, -1]]
    assert candidate_rounds(membership, np.array([[0, 0, 0, 0], [1, 1, 0, 0]])) is None


def test_lanes_reproduce_the_sequential_search(independent_path, monkeypatch):
    with open_workspace(independent_path) as workspace:
        model = from_workspace(workspace, discrete_policy='profile')
    a = model.arrays
    plan = candidate_rounds(a['discrete_profile__channel_categories'], a['discrete_profile__orthogonal_offsets'])
    assert plan['rounds'].shape == (4, 4)
    original = discrete_fit.make_discrete_fit_function
    results = {}
    for lanes in (False, True):
        monkeypatch.setattr(discrete_fit, 'make_discrete_fit_function',
                            functools.partial(original, candidate_lanes=lanes))
        driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
        record = driver.global_minimum()
        profiles = [driver.profile({'r': r})[1] for r in (0., 2., 3.)]
        results[lanes] = record, profiles, np.asarray(driver.global_point)
    (record, profiles, point), (lane_record, lane_profiles, lane_point) = results[False], results[True]
    assert len({tuple(p['discrete_indices']) for p in profiles}) > 1
    for key in ('status', 'discrete_indices', 'short_fits', 'continuous_fits', 'candidate_failures'):
        assert lane_record[key] == record[key]
        assert [p[key] for p in lane_profiles] == [p[key] for p in profiles]
    np.testing.assert_allclose(lane_point, point, rtol=0, atol=1e-10)
    np.testing.assert_allclose([lane_record['value'], *(p['value'] for p in lane_profiles)],
                               [record['value'], *(p['value'] for p in profiles)], rtol=1e-13, atol=0)


@pytest.mark.parametrize('batch_size', [1, 3])
def test_candidate_lanes_inside_impact_lanes(independent_path, monkeypatch, batch_size):
    # Two vmaps: impact lanes of one device call, each running its candidate fits as lanes.
    with open_workspace(independent_path) as workspace:
        model = from_workspace(workspace, discrete_policy='profile')
    original = discrete_fit.make_discrete_fit_function
    found = {}
    for lanes in (False, True):
        monkeypatch.setattr(discrete_fit, 'make_discrete_fit_function',
                            functools.partial(original, candidate_lanes=lanes))
        driver = MultiDimProfiler(model, conditional_parameters=[])
        driver.global_minimum()
        names = [n for n, used in zip(driver.names, driver.union) if not used
                 and n in {driver.names[i] for i in driver._seed_free}][:3]
        found[lanes] = driver.impact_crossings(names, delta_nll=.5, batch_size=batch_size)
    for sequential, together in zip(found[False], found[True], strict=True):
        for key in ('parameter', 'side', 'status', 'rounds', 'discrete_indices'):
            assert together[key] == sequential[key], key
        # A metric over fewer parameters rounds differently, which can move a fit by an iteration.
        assert abs(together['iterations']-sequential['iterations']) <= .02*sequential['iterations']
        np.testing.assert_allclose(together['value'], sequential['value'], rtol=1e-9)
        np.testing.assert_allclose(together['delta_nll'], sequential['delta_nll'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(together['values'], sequential['values'], rtol=0, atol=1e-8)


def test_the_last_pass_keeps_the_fit_as_combine(independent_path, monkeypatch):
    # CascadeMinimizer stops after 15 passes and keeps the result; here after one, the indices still moving.
    with open_workspace(independent_path) as workspace:
        model = from_workspace(workspace, discrete_policy='profile')
    original, found = discrete_fit.make_discrete_fit_function, {}
    for passes in (1, 15):
        monkeypatch.setattr(discrete_fit, 'make_discrete_fit_function',
                            functools.partial(original, maximum_discrete_iterations=passes))
        driver = MultiDimProfiler(model, conditional_parameters=[])
        found[passes] = driver.global_minimum()
    assert found[1]['status'] == found[15]['status'] == 0 and not found[15]['discrete_pass_limit']
    assert found[1]['discrete_pass_limit'] and found[1]['continuous_fits'] == 2
    assert found[1]['value'] >= found[15]['value']
