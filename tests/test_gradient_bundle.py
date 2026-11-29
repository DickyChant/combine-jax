"""Independent small-QP checks; no fit convergence claim from sampled gradients."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from combine_jax.tensor.gradient_bundle import minimum_norm_hull


def solve(gradients, **kw):
    return jax.device_get(jax.jit(lambda g: minimum_norm_hull(g, **kw))(
        jnp.asarray(gradients,dtype=jnp.float64)))


def test_kink_tangent_is_not_stationary():
    result = solve([[-.2,-1.8],[3.8,2.2]])
    assert result['solved']
    np.testing.assert_allclose(result['projected_gradient'], [.8,-.8], atol=1e-12)
    assert .5*result['norm']**2 == pytest.approx(.64)
    # The tangent step reaches the analytically known minimum exactly.
    np.testing.assert_allclose(np.array([.8,.2])-result['projected_gradient'],[0.,1.],atol=1e-12)


def test_clipping_minimum_has_zero_hull_gradient():
    result = solve([[-1.,-1.],[3.,3.]])
    assert result['solved']
    np.testing.assert_allclose(result['projected_gradient'],0.,atol=1e-12)
    np.testing.assert_allclose(result['weights'],[.75,.25],atol=1e-12)


@pytest.mark.parametrize('seed', range(5))
def test_random_small_hulls_against_independent_scipy(seed):
    rng=np.random.default_rng(seed)
    gradients=rng.normal(size=(8,15))
    result=solve(gradients)
    reference=minimize(lambda w: .5*np.linalg.norm(w@gradients)**2,
        np.ones(8)/8,jac=lambda w: gradients@(w@gradients),method='SLSQP',
        bounds=[(0.,1.)]*8,constraints=[{'type':'eq','fun':lambda w:w.sum()-1.,
                                      'jac':lambda w:np.ones(8)}],
        options={'ftol':1e-13,'maxiter':1000})
    assert reference.success and result['solved']
    assert .5*result['norm']**2 == pytest.approx(reference.fun,abs=1e-11)
    assert np.min(result['weights']) >= 0.
    assert result['weights'].sum() == pytest.approx(1.,abs=1e-13)


def test_project_the_combination_not_individual_gradients():
    # The lower-bound normal can cancel a positive first component only
    # after combination. Projecting each vertex solves a different problem.
    gradients=np.array([[4.,-1.],[-1.,1.]])
    result=solve(gradients,at_lower=jnp.array([True,False]))
    assert result['solved']
    np.testing.assert_allclose(result['projected_gradient'],0.,atol=1e-6)
    assert result['gradient'][0] >= 0.
    assert result['weights'][0] == pytest.approx(.5,abs=1e-6)


def test_unfilled_invalid_rows_do_not_contaminate_hull():
    result=solve([[-1.,-1.],[3.,3.],[np.nan,np.nan]],valid=jnp.array([True,True,False]))
    assert result['solved'] and result['weights'][2] == 0.
    np.testing.assert_allclose(result['projected_gradient'],0.,atol=1e-12)
    assert not solve([[1.,2.],[np.nan,0.]])['solved']
    assert not solve([[1.,2.]],valid=jnp.array([False]))['solved']


def test_budget_exhaustion_never_reports_solved():
    result=solve(np.random.default_rng(42).normal(size=(8,15)),max_iterations=1)
    assert not result['solved'] and result['gap'] > result['gap_tolerance']


@pytest.mark.parametrize('seed',range(3))
def test_box_projected_hulls_against_independent_scipy(seed):
    rng=np.random.default_rng(91+seed)
    gradients=rng.normal(size=(6,9))
    lower=np.array([True,False,False]*3); upper=np.array([False,True,False]*3)
    def projected(g):
        return np.where((lower&(g>0))|(upper&(g<0)),0.,g)
    result=solve(gradients,at_lower=jnp.asarray(lower),at_upper=jnp.asarray(upper))
    reference=minimize(lambda w:.5*np.linalg.norm(projected(w@gradients))**2,
        np.ones(6)/6,jac=lambda w:gradients@projected(w@gradients),method='SLSQP',
        bounds=[(0.,1.)]*6,constraints=[{'type':'eq','fun':lambda w:w.sum()-1.,
                                      'jac':lambda w:np.ones(6)}],
        options={'ftol':1e-13,'maxiter':1000})
    assert reference.success and result['solved']
    assert .5*result['norm']**2 == pytest.approx(reference.fun,abs=1e-11)


@pytest.mark.parametrize('point,stationary',[([0.,1.],True),([.8,.2],False)])
def test_local_hull_rechecks_smaller_radius_at_clipping_surface(point,stationary):
    from combine_jax.tensor.gradient_bundle import make_local_gradient_hull
    def objective(x,_):
        return .5*jnp.sum((x-jnp.array([1.,2.]))**2)+4*jnp.maximum(x.sum()-1.,0.)
    vg=jax.value_and_grad(objective)
    x=jnp.array(point);v,g=vg(x,{})
    result=jax.device_get(jax.jit(make_local_gradient_hull(vg))(
        x,v,g,{},jnp.full(2,-10.),jnp.full(2,10.)))
    assert bool(result['sampled_stationary']) is stationary
    assert result['solved']
    if stationary:
        assert result['samples']>=2 and result['norm']<=1e-6
    else:
        np.testing.assert_allclose(result['gradient'],[.8,-.8],atol=2e-6)


def test_local_hull_cannot_hide_steep_smooth_minimum_inside_sampling_ball():
    from combine_jax.tensor.gradient_bundle import make_local_gradient_hull
    vg=jax.value_and_grad(lambda x,_:1e12*jnp.sum(x**2))
    x=jnp.array([1e-7]);v,g=vg(x,{})
    result=jax.device_get(jax.jit(make_local_gradient_hull(vg))(
        x,v,g,{},jnp.array([-1.]),jnp.array([1.])))
    assert not result['sampled_stationary'] and result['norm']>1e5
