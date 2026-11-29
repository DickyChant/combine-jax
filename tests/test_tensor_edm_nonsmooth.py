"""Convergence safeguards must handle exact likelihood clipping surfaces."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.tensor.optimize import make_bfgs


@pytest.mark.parametrize('offset', [0., 125831528.])
@pytest.mark.parametrize('gradient_tolerance',[1e-6,1e-7])
def test_edm_guard_converges_at_clipped_convex_minimum(offset,gradient_tolerance):
    # Along x+y=1 the exact minimizer is (0,1), with objective offset+1.
    # The limiting gradients are (-1,-1) and (3,3): their convex hull
    # contains zero, although neither smooth-side Hessian certifies EDM.
    def objective(x, _):
        return offset+.5*jnp.sum((x-jnp.array([1.,2.]))**2)+4*jnp.maximum(x.sum()-1.,0.)
    result = jax.device_get(jax.jit(make_bfgs(objective,
        stopping_criterion='edm', edm_tolerance=1e-4,gradient_tolerance=gradient_tolerance,
        edm_directional_check=True, max_iterations=1000))(
            jnp.array([.4,.4]), {}, jnp.full(2,-10.), jnp.full(2,10.)))
    assert result['status'] == 0
    assert abs(result['value']-(offset+1.)) < 1e-4
    assert np.max(np.abs(result['x']-np.array([0.,1.]))) < .01
    assert result['edm_guard_validated'] and result['corrected_estimated_edm'] < 1e-4
    assert result['edm_bundle_validated'] and result['edm_bundle_norm'] <= gradient_tolerance
    assert result['edm_bundle_radii_checked'] == 2


def test_guard_does_not_accept_nonoptimal_tangent_on_clipping_surface():
    """Coordinate/negative-gradient trials alone miss the (-1,+1) descent."""
    def objective(x, _):
        return .5*jnp.sum((x-jnp.array([1.,2.]))**2)+4*jnp.maximum(x.sum()-1.,0.)
    result = jax.device_get(jax.jit(make_bfgs(objective,
        stopping_criterion='edm', edm_directional_check=True,
        max_iterations=1000))(jnp.array([.8,.2]), {},
            jnp.full(2,-10.), jnp.full(2,10.), jnp.eye(2)*1e-20, 0.))
    assert result['status'] == 0
    assert abs(result['value']-1.) < 1e-4


@pytest.mark.parametrize('offset',[0.,125831528.])
def test_multiple_clipping_normals_leave_a_nonoptimal_tangent(offset):
    a=jnp.array([[1.,1.,0.,0.],[0.,1.,1.,0.]])
    target=jnp.array([1.,3.,2.,.3])
    def objective(x,_):
        return offset+.5*jnp.sum((x-target)**2)+4*jnp.maximum(a@x,0.).sum()
    result=jax.device_get(jax.jit(make_bfgs(objective,stopping_criterion='edm',
        edm_directional_check=True,max_iterations=1000))(
            jnp.array([.7,-.7,.7,-1.]),{},jnp.full(4,-10.),jnp.full(4,10.),
            jnp.eye(4)*1e-20,0.))
    # At (0,0,0,.3), subgradient weights 1 and 2 (both in [0,4])
    # cancel the smooth gradient. Convexity proves the global minimum.
    assert result['status']==0
    assert abs(result['value']-(offset+7.)) < 1e-4
    np.testing.assert_allclose(result['x'],[0.,0.,0.,.3],atol=.01)


def test_small_raw_gradient_in_flat_smooth_direction_cannot_claim_a_kink():
    def objective(x,_):return .5e-24*(x[0]+1e17)**2
    result=jax.device_get(jax.jit(make_bfgs(objective,stopping_criterion='edm',
        edm_directional_check=True,max_iterations=100))(
            jnp.zeros(1),{},jnp.full(1,-1e20),jnp.full(1,1e20),jnp.eye(1)*1e-20,0.))
    assert result['status']==0 and result['iteration']>0
    assert result['value']<1e-4


def test_clipping_normal_cannot_hide_flat_tangent_curvature():
    def objective(x,_):return .5*x[0]**2+4*jnp.maximum(x[0],0.)-x[0]+.5e-24*(x[1]+1e17)**2
    result=jax.device_get(jax.jit(make_bfgs(objective,stopping_criterion='edm',
        edm_directional_check=True,max_iterations=100))(
            jnp.zeros(2),{},jnp.full(2,-1e20),jnp.full(2,1e20),jnp.eye(2)*1e-20,0.))
    assert result['status'] != 0 or result['value'] < 1e-4


def test_stiff_clipping_surface_reaches_known_convex_minimum():
    # f = .5*x'H*x + 2*abs(x+y), with positive definite H, has the unique
    # minimum x=0, f=0. Curvature ranges and rotations change the normal /
    # tangent coupling. Calibrating clipping secants only AFTER sampled
    # stationarity failed the (100, 0) case by exhausting its line search.
    def objective(x, arrays):
        return .5*x@arrays['h']@x-2*x.sum()+4*jnp.maximum(x.sum(),0.)
    run=jax.jit(make_bfgs(objective,stopping_criterion='edm',
        edm_directional_check=True,gradient_tolerance=1e-7,max_iterations=1000))
    for stiffness in (1.,1e2,1e4,1e6):
        for angle in (0.,.4):
            rotation=np.array([[np.cos(angle),-np.sin(angle)],
                               [np.sin(angle),np.cos(angle)]])
            h=rotation@np.diag([stiffness,1.])@rotation.T
            result=jax.device_get(run(jnp.array([.5,-.5]),{'h':jnp.asarray(h)},
                jnp.full(2,-10.),jnp.full(2,10.),jnp.eye(2)*1e-20,0.))
            case=(stiffness,angle)
            assert result['status']==0,case
            assert abs(result['value'])<1e-4,case
            assert np.linalg.norm(result['x'])<.01,case
            assert result['edm_guard_validated'],case
            assert result['corrected_estimated_edm']<1e-4,case


def _rippled_guard_fit(**options):
    # The guard's curvature function carries a small ripple the ordinary
    # objective does not, so its checks keep failing at the true minimum
    # while the NLL no longer moves: endless repairs without a limit.
    a=jnp.array([1.,3.,10.])
    def objective(x,_):return 1000.+.5*jnp.sum(a*(x-1.)**2)+.1*jnp.sum((x-1.)**4)
    def rippled(x,_):return objective(x,_)+1e-2*jnp.sum(jnp.cos(1e2*x))
    return jax.device_get(jax.jit(make_bfgs(objective,stopping_criterion='edm',
        edm_directional_check=True,edm_curvature_function=rippled,max_iterations=300,
        **options))(jnp.array([.2,-.3,.5]),{},jnp.full(3,-10.),jnp.full(3,10.)))


def test_guard_patience_stops_stalled_repairs_without_accepting():
    unbounded=_rippled_guard_fit()
    assert unbounded['status']==1 and unbounded['edm_metric_repairs']>200
    bounded=_rippled_guard_fit(edm_guard_patience=3)
    assert bounded['status']==5 and not bounded['edm_guard_validated']
    assert bounded['edm_stalled_repairs']==3 and bounded['iteration']<20
    assert bounded['value']-1000.<1e-4
    assert abs(bounded['value']-unbounded['value'])<1e-4


def test_guard_patience_does_not_change_a_validated_fit():
    def objective(x, _):
        return .5*jnp.sum((x-jnp.array([1.,2.]))**2)+4*jnp.maximum(x.sum()-1.,0.)
    run=lambda **o:jax.device_get(jax.jit(make_bfgs(objective,stopping_criterion='edm',
        edm_directional_check=True,max_iterations=1000,**o))(
            jnp.array([.8,.2]),{},jnp.full(2,-10.),jnp.full(2,10.),jnp.eye(2)*1e-20,0.))
    plain,bounded=run(),run(edm_guard_patience=3)
    assert plain['status']==bounded['status']==0
    for name in ('x','value','iteration','edm_metric_repairs'):
        np.testing.assert_array_equal(plain[name],bounded[name])


def test_guard_patience_must_be_a_nonnegative_integer():
    with pytest.raises(ValueError):
        make_bfgs(lambda x,_:jnp.sum(x**2),edm_guard_patience=-1)
