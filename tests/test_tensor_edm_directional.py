"""Independent curvature catches a collapsed inverse metric at a Poisson wall."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.tensor.bfgs_update import replace_directional_inverse, reset_directional_inverse
from combine_jax.tensor.optimize import make_bfgs
from combine_jax.tensor.fitting import make_fit_function


@pytest.mark.parametrize('block', [0, 2])
@pytest.mark.parametrize('offset', [0., 125831528.])
def test_poisson_inward_gradient_repairs_metric_and_continues(block, offset):
    origin, scale = 1.000246963409508, .2538334382387859
    physical_start = 8.445101882248451e-7
    def objective(x, _):
        physical = origin + scale*x[0]
        return offset + 8.*physical-jnp.log(physical) + .5*x[1]**2
    initial = jnp.array([(physical_start-origin)/scale, 0.])
    lower = jnp.array([(1.279963920484024e-12-origin)/scale, -10.])
    upper = jnp.array([(30.845151575602564-origin)/scale, 10.])
    metric = jnp.diag(jnp.array([1.8e-15, 1.]))
    opts = dict(stopping_criterion='edm', edm_tolerance=1e-4,
                inverse_update_block_size=block)
    old = jax.device_get(jax.jit(make_bfgs(objective, **opts))(
        initial, {}, lower, upper, metric, 0.))
    assert old['status'] == 0 and old['iteration'] == 0
    assert abs(old['projected_gradient'][0]) > 300000
    assert old['value'] - (offset+1.+np.log(8.)) > 10.
    fit = jax.jit(make_bfgs(objective, edm_directional_check=True, **opts))
    result = jax.device_get(fit(initial, {}, lower, upper, metric, 0.))
    assert result['status'] == 0
    assert result['iteration'] > 0 and result['edm_metric_repairs'] >= 1
    assert result['edm_directional_validated']
    assert result['edm_directional_max'] < 1e-4
    assert result['edm_hvp_evaluations'] == 2*result['edm_directional_checks']+result['edm_bundle_hvps']
    assert result['corrected_estimated_edm'] < 1e-4
    assert result['value']-(offset+1.+np.log(8.)) < 1e-4
    assert .12 < origin+scale*result['x'][0] < .13
    assert result['edm_first_repair_iteration'] == 0
    assert result['edm_first_repair_curvature'] > 9e10
    assert 'callback' not in str(jax.make_jaxpr(fit)(initial, {}, lower, upper, metric, 0.))


def test_metric_replacement_preserves_orthogonal_space_and_positive_curvature():
    rng = np.random.default_rng(39)
    a = rng.normal(size=(7, 7)); matrix = a@a.T + np.eye(7)
    u = rng.normal(size=7); u /= np.linalg.norm(u)
    h = 17.
    actual = np.asarray(jax.jit(lambda m, d: replace_directional_inverse(m, d, h, block_size=3))(
        jnp.asarray(matrix), jnp.asarray(u)))
    projection = np.eye(7)-np.outer(u, u)
    expected = projection@matrix@projection + np.outer(u, u)/h
    np.testing.assert_allclose(actual, expected, atol=8e-15, rtol=1e-14)
    np.testing.assert_allclose(actual@u, u/h, atol=4e-15)
    assert np.linalg.eigvalsh(actual).min() > 0


@pytest.mark.parametrize('offset', [0., 125831528.])
def test_several_collapsed_poisson_directions_reach_independent_exact_minimum(offset):
    # Unequal counts/scales need successive repairs, rather than fixing one
    # dominant score and accepting the still-collapsed orthogonal subspace.
    rates = jnp.array([2., 4., 8., 3.])
    counts = jnp.array([1., 2., 1., 3.])
    def objective(x, _):
        return offset+jnp.sum(rates*x-counts*jnp.log(x))
    initial = jnp.array([1e-6, 2e-6, 8e-7, 4e-6])
    args = (initial, {}, jnp.full(4, 1e-12), jnp.full(4, 31.),
            jnp.diag(jnp.array([1e-19, 2e-19, 1e-20, 4e-19])), 0.)
    options = dict(stopping_criterion='edm', inverse_update_block_size=2)
    old = jax.device_get(jax.jit(make_bfgs(objective, **options))(*args))
    result = jax.device_get(jax.jit(make_bfgs(objective,
        edm_directional_check=True, **options))(*args))
    exact_minimum = float(objective(counts/rates, {}))
    assert old['status'] == 0 and old['iteration'] == 0
    assert old['value']-exact_minimum > 80.
    assert result['status'] == 0 and result['edm_metric_repairs'] >= 2
    assert result['edm_directional_validated']
    assert abs(result['value']-exact_minimum) < 1e-4
    # Independent analytic full-Hessian EDM, not the implementation's two
    # directional checks or its BFGS metric.
    score = np.asarray(rates)-np.asarray(counts)/result['x']
    diagonal = np.asarray(counts)/result['x']**2
    assert .5*np.sum(score**2/diagonal) < 1e-4


def test_outward_bound_gradient_is_projected_before_curvature_check():
    def objective(x, _): return 3e5*x[0] + .5*(x[1]-.2)**2
    result = jax.device_get(jax.jit(make_bfgs(objective,
        stopping_criterion='edm', edm_directional_check=True))(
            jnp.array([0., 1.]), {}, jnp.array([0., -2.]), jnp.array([2., 2.])))
    assert result['status'] == 0
    assert result['gradient'][0] == 3e5 and result['projected_gradient'][0] == 0.
    assert result['x'][0] == 0. and result['edm_metric_repairs'] == 0


def test_directional_checks_do_not_change_a_valid_quadratic_path():
    def objective(x, _): return .5*jnp.sum(jnp.array([2., 5.])*(x-jnp.array([.3, -.7]))**2)
    args = (jnp.zeros(2), {}, jnp.full(2, -10.), jnp.full(2, 10.))
    results = [jax.device_get(jax.jit(make_bfgs(objective, stopping_criterion='edm',
        edm_directional_check=check))(*args)) for check in (False, True)]
    for key in ('x', 'value', 'gradient', 'iteration', 'function_evaluations'):
        np.testing.assert_array_equal(results[0][key], results[1][key])
    assert results[1]['edm_metric_repairs'] == 0
    assert results[1]['edm_directional_checks'] == 1


def test_zero_curvature_cannot_certify_a_false_edm_stop():
    result = jax.device_get(jax.jit(make_bfgs(lambda x, _: -x[0],
        stopping_criterion='edm', edm_directional_check=True, max_iterations=1))(
            jnp.zeros(1), {}, jnp.array([-10.]), jnp.array([10.]),
            jnp.array([[1e-16]]), 0.))
    assert result['status'] == 1 and result['iteration'] == 1
    assert result['edm_metric_repairs'] == 1
    assert not result['edm_directional_validated']
    assert result['value'] < 0.


def test_separately_scheduled_exact_curvature_retains_physical_mapping_and_fit():
    def objective(x, a):
        return a['offset'] + 8.*x[0]-jnp.log(x[0]) + .5*(x[1]-.2)**2
    reference=jnp.array([.01,1.])
    scale=jnp.array([.25,2.])
    physical_lower=jnp.array([1e-12,-10.]);physical_upper=jnp.array([31.,10.])
    c=dict(reference=reference,free_indices=jnp.arange(2),scale=scale,
           lower=(physical_lower-reference)/scale,upper=(physical_upper-reference)/scale,
           physical_lower=physical_lower,physical_upper=physical_upper)
    results=[]
    for alternate in (None,jax.checkpoint(objective)):
        fit=make_fit_function(objective,covariance=False,return_matrices=False,
            stopping_criterion='edm',edm_validation='directional',edm_curvature_function=alternate)
        results.append(jax.device_get(jax.jit(fit)(c,{'offset':jnp.array(125831528.)})))
    for result in results:
        assert result['status']==0 and result['edm_directional_validated']
        assert result['edm_hvp_evaluations']>0
    for key in ('values','value','gradient','iteration','function_evaluations'):
        np.testing.assert_array_equal(results[0][key],results[1][key])


def test_full_reset_preserves_stiff_inverse_and_restores_other_coordinates():
    matrix=jnp.diag(jnp.array([1e-30,1e-20,1e12]))
    result=np.asarray(jax.jit(lambda m:reset_directional_inverse(m,jnp.array([1.,0.,0.]),
        1e24,block_size=2))(matrix))
    np.testing.assert_allclose(result,np.diag([1e-24,1.,1.]),rtol=3e-16,atol=0.)
