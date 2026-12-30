"""make_bfgs(migrad=True) against a numpy transcription of Minuit2's VariableMetricBuilder."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.tensor.fitting import make_fit_function
from combine_jax.tensor.optimize import make_bfgs
from test_migrad_line_search import reference as line_search
from test_minuit_strategy import binned_model, binned_nll, coordinates

jax.config.update('jax_enable_x64', True)
EPS = 4*np.finfo(float).eps


def packed(m):
    return np.abs(m[np.triu_indices(len(m))]).sum()


def variable_metric_builder(value, gradient, x, V, edmval, maxiter=1000):
    """VariableMetricBuilder::Minimum (Minuit2 6.32) from metric V, without bounds or MnPosDef."""
    f0, g = value(x), gradient(x)
    dcovar, iterations = 1., 0
    edm = .5*g@V@g*(1+3*dcovar)
    while iterations < maxiter:
        step = -V@g
        gdel = step@g
        assert gdel < 0
        xvmin, fvmin, _ = line_search(lambda t: value(x+t*step), f0, gdel, np.min(np.abs(x[x != 0]/step[x != 0]),
                                                                                     initial=0.))
        if abs(fvmin-f0) <= abs(f0)*EPS:
            break
        x1 = x+xvmin*step
        g1 = gradient(x1)
        dx, dg = x1-x, g1-g
        delgam, vg = dx@dg, V@dg
        gvg = dg@vg
        edm = .5*g1@V@g1
        if delgam != 0 and gvg > 0:
            upd = np.outer(dx, dx)/delgam-np.outer(vg, vg)/gvg
            if delgam > gvg:
                w = dx/delgam-vg/gvg
                upd += gvg*np.outer(w, w)
            V = V+upd
            dcovar = .5*(dcovar+packed(upd)/packed(V))
        x, f0, g = x1, value(x1), g1
        iterations += 1
        if edm*(1+3*dcovar) <= edmval:
            break
    return x, f0, iterations, dcovar


def quartic(x, a):
    delta = x-a['center']
    return a['offset']+.5*delta@a['matrix']@delta+.1*jnp.sum(delta**4)


def problems():
    rng = np.random.default_rng(3)
    for seed in (7, 8, 9):
        a = binned_model(20, seed)
        yield 'poisson', binned_nll, a, np.zeros(20)
    for n in (5, 12):
        q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        a = dict(matrix=q@np.diag(np.geomspace(.05, 20, n))@q.T, center=rng.normal(size=n), offset=1e5)
        yield 'quartic', quartic, a, np.zeros(n)


@pytest.mark.parametrize('name,objective,arrays,start', list(problems()))
def test_migrad_mode_follows_minuits_variable_metric_builder(name, objective, arrays, start):
    value = jax.jit(objective)
    gradient = jax.jit(jax.grad(objective))
    n = len(start)
    x, f, iterations, dcovar = variable_metric_builder(lambda x: float(value(x, arrays)),
                                                       lambda x: np.asarray(gradient(x, arrays)),
                                                       start.astype(float), np.eye(n), 1e-4)
    optimize = jax.jit(make_bfgs(objective, stopping_criterion='edm', edm_tolerance=1e-4, seed_metric=True,
                                 migrad=True))
    result = jax.device_get(optimize(jnp.asarray(start, dtype=jnp.float64), arrays,
                                     jnp.full(n, -jnp.inf), jnp.full(n, jnp.inf)))
    assert result['status'] == 0 and result['iteration'] == iterations
    # The quartic is flat at its minimum: rounding in the steps (it differs between JAX versions)
    # moves the point by up to 1e-7 at the same value.
    np.testing.assert_allclose(result['x'], x, rtol=1e-7, atol=1e-6 if name == 'quartic' else 1e-9)
    assert result['value'] == pytest.approx(f, rel=1e-13)
    assert result['inverse_uncertainty'] == pytest.approx(dcovar, rel=1e-6)


def test_migrad_mode_takes_fewer_steps_than_bfgs_with_armijo():
    a = binned_model(40, 5)
    fits = {mode: jax.device_get(jax.jit(make_fit_function(binned_nll, covariance=False, stopping_criterion='edm',
                                                           edm_validation='estimated', seed_metric=True,
                                                           migrad=mode == 'migrad'))(coordinates(np.zeros(40)), a))
            for mode in ('bfgs', 'migrad')}
    assert all(f['status'] == 0 for f in fits.values())
    assert fits['migrad']['iteration'] < fits['bfgs']['iteration']
    assert fits['migrad']['value'] == pytest.approx(fits['bfgs']['value'], abs=2e-4)


def test_migrad_mode_keeps_to_the_box():
    def objective(x, _):
        return jnp.sum((x-jnp.array([2., -3., .5]))**2)
    optimize = jax.jit(make_bfgs(objective, stopping_criterion='edm', edm_tolerance=1e-8, seed_metric=True,
                                 migrad=True))
    lower, upper = jnp.array([-1., -1., -1.]), jnp.array([1., 1., 1.])
    result = jax.device_get(optimize(jnp.zeros(3), {}, lower, upper))
    assert result['status'] == 0
    np.testing.assert_allclose(result['x'], [1., -1., .5], atol=1e-6)


def test_migrad_needs_edm_stopping_and_the_dense_update():
    with pytest.raises(ValueError, match='migrad'):
        make_bfgs(quartic, migrad=True)
    with pytest.raises(ValueError, match='migrad'):
        make_bfgs(quartic, stopping_criterion='edm', inverse_update_block_size=4, migrad=True)


def test_multidim_profiles_take_migrad_steps(monkeypatch):
    from combine_jax.tensor import model as model_module
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    from test_multidim_seed import correlated_covariance, gaussian_model
    from test_multidim_seed import quartic as quartic_nll
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quartic_nll)
    model = gaussian_model(correlated_covariance(6), [1., .3, -.2, .1, 0., .2, -.1], [.5]+[1.]*6, [-5.]*7, [5.]*7)
    drivers = {m: MultiDimProfiler(model, conditional_parameters=[('r',)], minimizer=m) for m in ('bfgs', 'migrad')}
    assert drivers['migrad']._fit_options['migrad'] and not drivers['bfgs']._fit_options['migrad']
    for driver in drivers.values():
        assert driver.global_minimum()['status'] == 0
        assert driver.profile({'r': 1.5})[1]['status'] == 0
    np.testing.assert_allclose(np.asarray(drivers['migrad'].global_point), np.asarray(drivers['bfgs'].global_point),
                               atol=2e-3)
    with pytest.raises(ValueError, match='minimizer'):
        MultiDimProfiler(model, conditional_parameters=[], minimizer='simplex')


def test_a_start_at_the_minimum_ends_as_migrad_ends():
    # Started at the minimum, no line-search trial lowers the NLL: Migrad stops and keeps the seed.
    def objective(x, _):
        return 7.6e7+.5*jnp.sum(x**2)
    optimize = jax.jit(make_bfgs(objective, stopping_criterion='edm', edm_tolerance=1e-4, seed_metric=True,
                                 migrad=True))
    result = jax.device_get(optimize(jnp.full(4, 1e-5), {}, jnp.full(4, -jnp.inf), jnp.full(4, jnp.inf)))
    assert result['status'] == 0 and result['accepted_steps'] == 0 and not result['line_ok']


def test_minuit_internal_scale_is_the_sin_transform_derivative():
    from combine_jax.tensor.fitting import minuit_internal_scale
    c = dict(reference=jnp.array([0., 1., 3., -2.]), free_indices=jnp.array([0, 1, 2, 3]),
             scale=jnp.array([.5, 2., 1., .1]), physical_lower=jnp.array([-4., 0., 3., -jnp.inf]),
             physical_upper=jnp.array([4., 10., 7., jnp.inf]))
    z = jnp.array([.2, .3, 0., 5.])
    x = c['reference']+z*c['scale']
    w = np.asarray(minuit_internal_scale(z, c))
    # u = asin(2(x-a)/(b-a)-1): du/dz = du/dx * scale.
    for i in (0, 1):
        a, b = float(c['physical_lower'][i]), float(c['physical_upper'][i])
        dudx = float(jax.grad(lambda t: jnp.arcsin(2*(t-a)/(b-a)-1))(x[i]))
        assert w[i] == pytest.approx(dudx*float(c['scale'][i]), rel=1e-12)
    # At a bound Minuit holds u at pi/2 - 8 sqrt(eps2); an unbounded parameter keeps its scale.
    eps2 = 2*np.sqrt(4*np.finfo(float).eps)
    assert w[2] == pytest.approx(1/(2.*np.sin(8*np.sqrt(eps2))), rel=1e-12)
    assert w[3] == pytest.approx(.1)
