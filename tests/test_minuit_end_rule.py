"""BFGS ends a fit that no longer lowers the NLL as Minuit2's VariableMetricBuilder does."""
import jax
import jax.numpy as jnp
import pytest

from combine_jax.tensor.optimize import make_bfgs


def _stalled_quadratic(end_rule, tolerance, ripple=1e-8, max_iterations=300, offset=1e9):
    # A large constant puts the NLL's rounding (4 eps |NLL| ~ 1e-6) above the change the
    # last steps can make, and a ripple below it keeps the gradient (and so the EDM) from
    # vanishing: the Armijo search then accepts rounding-level steps, as in a real
    # likelihood whose gradient is not exactly that of its rounded values.
    matrix = jnp.array([[17., 3., 0.], [3., 2., .1], [0., .1, .07]])
    center = jnp.array([.3, -1.7, 2.1])

    def objective(x, a):
        d = x-a['center']
        return a['offset']+.5*d@a['matrix']@d+a['ripple']*jnp.sum(jnp.sin(1e6*x))
    fn = make_bfgs(objective, stopping_criterion='edm', edm_tolerance=tolerance, max_iterations=max_iterations,
                   minuit_end_rule=end_rule)
    arrays = dict(matrix=matrix, center=center, offset=jnp.array(offset), ripple=jnp.array(ripple))
    result = jax.device_get(jax.jit(fn)(jnp.zeros(3), arrays, jnp.full(3, -10.), jnp.full(3, 10.)))
    d = result['x']-center
    return result, float(.5*d@matrix@d)


def test_a_fit_stalled_at_rounding_level_ends_close_to_limit_as_in_minuit():
    tolerance = 1e-5
    result, gap = _stalled_quadratic(True, tolerance)
    # Migrad: "No improvement in line search", then "Edm is close to limit" (EDM < 10 x target).
    assert result['status'] == 0 and bool(result['edm_close_to_limit']) and bool(result['flat_step'])
    assert tolerance <= result['corrected_estimated_edm'] < 10*tolerance
    assert gap < 1e-3
    # The steps are the same without the rule; with the same budget the strict fit is not done.
    strict, _ = _stalled_quadratic(False, tolerance, max_iterations=int(result['iteration']))
    assert strict['status'] == 1 and float(strict['value']) == float(result['value'])


def test_the_machine_limit_follows_the_change_of_the_nll_not_its_constant():
    # eps2 |NLL| would be 60 here and accept the start of the fit; Combine's Minuit sees the NLL
    # minus its value at the start, so the limit stays at 10 times the threshold.
    result, gap = _stalled_quadratic(True, 1e-5)
    assert result['status'] == 0 and result['corrected_estimated_edm'] < 1e-4 and gap < 1e-3
    # Too tight a threshold for the rounding: the fit is not accepted above 10 times it.
    tight, _ = _stalled_quadratic(True, 1e-12)
    assert tight['status'] != 0 or tight['corrected_estimated_edm'] < 1e-6


def test_a_run_time_threshold_equals_the_compiled_one():
    objective = lambda x, a: jnp.sum((x-1.)**4)+.5*x@x  # noqa: E731
    bounds = jnp.full(3, -5.), jnp.full(3, 5.)
    start = jnp.array([3., -2., .5])
    loose = make_bfgs(objective, stopping_criterion='edm', edm_tolerance=1e-2)
    tight = make_bfgs(objective, stopping_criterion='edm', edm_tolerance=1e-8)
    compiled = jax.jit(loose)(start, None, *bounds)
    run_time = jax.jit(lambda t: tight(start, None, *bounds, edm_target=t))(1e-2)
    assert compiled['iteration'] == run_time['iteration'] and compiled['value'] == run_time['value']
    assert tight(start, None, *bounds)['iteration'] > compiled['iteration']


def test_the_end_rule_leaves_a_fit_that_meets_its_target_unchanged():
    on, _ = _stalled_quadratic(True, 1e-4)
    off, _ = _stalled_quadratic(False, 1e-4)
    assert on['status'] == off['status'] == 0 and not bool(on['edm_close_to_limit'])
    assert on['iteration'] == off['iteration'] and float(on['value']) == float(off['value'])


def test_the_end_rule_option_is_boolean():
    with pytest.raises(ValueError):
        make_bfgs(lambda x, a: x@x, stopping_criterion='edm', minuit_end_rule=1)
