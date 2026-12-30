"""Fits that end on a false estimated EDM next to a singular bound (``tensor/stalled.py``)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.stalled import STALLED_DROP, make_second_derivatives, single_parameter_drop, steep_parameters
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_impact_methods_discrete import multipdf_model
from test_multidim_seed import gaussian_model

jax.config.update('jax_enable_x64', True)


def nll(theta, arrays):
    """r and a nuisance, and a yield multiplier y with a Poisson constraint of one event, minimum near 1."""
    r, a, y = theta
    return arrays['offset']+.5*(r-1+.3*a)**2+.5*a**2+y-jnp.log(y)+.05*a*y


def test_the_drop_along_one_parameter():
    assert steep_parameters([.01, -3., np.nan, .5]) == [1, 3]
    assert not steep_parameters(np.full(20, .1))
    # -log(y) next to 0: Newton doubles y and expects 1/2, the true decrease being larger.
    assert single_parameter_drop(1e-3, -1e3, 1e6, 1e-12, 30.) == pytest.approx(.5)
    assert single_parameter_drop(0., -1., 1., -1., .5) == pytest.approx(.375)  # cut at the range
    assert single_parameter_drop(0., -1., -1., -1., 1.) == 0.
    second = jax.jit(make_second_derivatives(nll))(jnp.array([1., 0., 1e-3]), jnp.array([2, 0]), dict(offset=0.))
    np.testing.assert_allclose(second, [1e6, 1.], rtol=1e-12)


@pytest.mark.parametrize('stalls', [False, True])
@pytest.mark.parametrize('fixed', [{}, {'r': 1.5}])
def test_a_stalled_fit_is_continued_to_the_minimum(monkeypatch, stalls, fixed):
    from combine_jax.tensor import model as model_module
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: nll)
    model = gaussian_model(np.eye(3), [1., 0., 1.], [1., 1., 1.], [-5., -7., 1e-12], [5., 7., 30.], offset=1e5)
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
    if fixed:
        driver.global_minimum()
    attempt, before = driver._attempt, len(driver.records)

    def stalled(*args, **options):
        """The first fit ends as on the H->WW model: converged, by its own EDM, at y = 0.0013."""
        result, record = attempt(*args, **options)
        if stalls and len(driver.records) == before+1:
            c = args[1]
            point = result['values'][0].at[2].set(.0013)
            value, gradient = jax.value_and_grad(nll)(point, driver.arrays)
            free = c['free_indices'][0]
            result = {**result, 'values': point[None], 'free_gradient': gradient[free][None],
                      'projected_gradient': (gradient[free]*c['scale'][0])[None]}
            record['value'] = float(value)
        return result, record
    monkeypatch.setattr(driver, '_attempt', stalled)
    if fixed:
        point, record = driver.profile(fixed)
    else:
        record = driver.global_minimum()
        point = driver.global_point
    fits = driver.records[before:]
    if stalls:
        (found,) = [p for p in fits[0]['stalled'] if p['parameter'] == 'theta_1']
        assert found['expected_drop'] > STALLED_DROP and record['continues_stalled'] and record['status'] == 0
    else:
        assert len(fits) == 1 and 'stalled' not in record and 'second_derivatives' not in driver.executables
    gradient = np.array(jax.grad(nll)(point, driver.arrays))
    gradient[[0] if fixed else []] = 0
    assert np.abs(gradient).max() < .02
    assert float(point[2]) == pytest.approx(1., abs=.05)
    if fixed:
        assert float(point[0]) == 1.5


def test_a_stalled_index_search_is_checked_at_its_chosen_indices(monkeypatch, multipdf_path):  # noqa: F811
    """The search moves the index from its start; the check and the continuation take the chosen one."""
    model = multipdf_model(multipdf_path)
    reference = MultiDimProfiler(model, conditional_parameters=[('r',)])
    reference.global_minimum()
    chosen = np.asarray(reference.global_indices)
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
    other = 1-chosen
    attempt, starts = driver._attempt, []

    def stalled(key, coordinates, fixed, arrays, **options):
        starts.append(np.asarray(arrays['binned__discrete_indices']).tolist())
        result, record = attempt(key, coordinates, fixed, arrays, **options)
        if len(driver.records) == 1:
            at = {**driver.arrays, 'binned__discrete_indices': result['discrete_indices'][0]}
            free = coordinates['free_indices'][0]
            i = driver.names.index('lumi')
            point = result['values'][0].at[i].add(1.)
            value, gradient = jax.value_and_grad(driver._function)(point, at)
            result = {**result, 'values': point[None], 'free_gradient': gradient[free][None],
                      'projected_gradient': (gradient[free]*coordinates['scale'][0])[None]}
            record['value'] = float(value)
        return result, record
    monkeypatch.setattr(driver, '_attempt', stalled)
    record = driver.global_minimum(start=driver.initial, indices=other)
    assert starts == [other.tolist(), chosen.tolist()]
    (found,) = [p for p in driver.records[0]['stalled'] if p['parameter'] == 'lumi']
    at = {**driver.arrays, 'binned__discrete_indices': jnp.asarray(chosen)}
    assert found['second_derivative'] > 0 and found['expected_drop'] > STALLED_DROP and record['continues_stalled']
    assert np.asarray(driver.global_indices).tolist() == chosen.tolist()
    assert record['value'] == pytest.approx(reference.global_value, abs=2e-4)
    assert float(driver._function(driver.global_point, at)) == pytest.approx(record['value'], abs=1e-9)
