"""BFGS from Migrad's seed diag(1/g2): impacts with the estimated EDM check, one step before it."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.graph import Parameter
from combine_jax.tensor.bundle import TensorBundle
from combine_jax.tensor.parameter_info import pack_parameter_info, attach_parameter_info
from combine_jax.tensor.fitting import make_fit_function
from combine_jax.tensor.multidim_profile import MultiDimProfiler, make_seed_scale
from combine_jax.tensor.optimize import make_bfgs
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)

jax.config.update('jax_enable_x64', True)


def quadratic(theta, arrays):
    delta = theta-arrays['center']
    return arrays['offset']+.5*delta@arrays['matrix']@delta


def quartic(theta, arrays):
    """A minimum at the centre whose curvature grows away from it: g2 depends on the point."""
    return quadratic(theta, arrays)+.25*jnp.sum((theta-arrays['center'])**4)


def gaussian_model(covariance, center, errors, lower, upper, offset=0.):
    """Model bundle of a Gaussian NLL; parameter 0 is r."""
    names = ['r']+[f'theta_{i}' for i in range(len(center)-1)]
    info = pack_parameter_info([Parameter(n, float(c), float(lo), float(hi), float(e), 'poi' if not i else 'nuisance')
                                for i, (n, c, e, lo, hi) in enumerate(zip(names, center, errors, lower, upper))])
    base = TensorBundle(dict(schema='combine-jax.tensor.v1', parameter_names=names),
                        dict(scalars__parameter_initial=np.asarray(center, dtype=np.float64),
                             scalars__parameter_fixed=np.asarray(lower) == np.asarray(upper),
                             center=np.asarray(center, dtype=np.float64),
                             matrix=np.linalg.inv(covariance), offset=np.float64(offset)))
    return attach_parameter_info(base, info)


def correlated_covariance(n, seed=7):
    """sigma_r 1.4, nuisance widths 0.5-1, all correlated with r."""
    rng = np.random.default_rng(seed)
    sigma = np.concatenate([[1.4], rng.uniform(.5, 1., n)])
    factors = rng.normal(size=(n+1, 4))
    correlation = factors@factors.T+np.diag(rng.uniform(4., 8., n+1))
    d = np.sqrt(np.diag(correlation))
    correlation = correlation/np.outer(d, d)
    return correlation*np.outer(sigma, sigma)


@pytest.mark.parametrize('batch_size', [1, 3])
def test_seed_scale_is_migrads_diagonal_seed(batch_size):
    matrix = np.array([[4., 1., 0., 0.], [1., 25., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 9.]])
    point = np.array([1., 0., 0., 2.])
    inputs = jnp.asarray(np.stack([point, [-1., -4., -4., 2.], [5., 4., 4., 3.], [.1, 1., 1., 1.]]))
    arrays = dict(center=jnp.zeros(4), matrix=jnp.asarray(matrix), offset=jnp.float64(1e4))
    scale = np.asarray(jax.jit(make_seed_scale(quadratic, np.arange(4), batch_size=batch_size))(inputs, arrays))
    # Exact for a quadratic up to rounding of the 1e4 offset: 1/sqrt of the diagonal.
    np.testing.assert_allclose(scale[:2], [.5, .2], rtol=1e-6)
    # A flat direction and a parameter at its bound keep their scale.
    np.testing.assert_array_equal(scale[2:], [1., 1.])
    if batch_size > 1:  # vectorized evaluations give the sequential seed
        sequential = np.asarray(jax.jit(make_seed_scale(quadratic, np.arange(4)))(inputs, arrays))
        np.testing.assert_allclose(scale, sequential, rtol=1e-12)
    with pytest.raises(ValueError, match='batch size'):
        make_seed_scale(quadratic, np.arange(4), batch_size=0)


@pytest.mark.parametrize('validation', ['estimated', 'exact_hessian'])
def test_estimated_edm_impacts_move_r_to_the_conditional_minimum(monkeypatch, validation):
    from combine_jax.tensor import model as model_module
    n = 30
    covariance = correlated_covariance(n)
    center = np.concatenate([[1.], np.zeros(n)])
    errors = np.concatenate([[0.], np.ones(n)])  # r: no imported error, scale 0.1
    model = gaussian_model(covariance, center, errors, np.concatenate([[-1.], np.full(n, -np.inf)]),
                           np.concatenate([[5.], np.full(n, np.inf)]), offset=3.6e4)
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quadratic)
    nuisances = [f'theta_{i}' for i in range(n)]
    driver = MultiDimProfiler(model, conditional_parameters=[(name,) for name in nuisances],
                              edm_validation=validation)
    # The start is the minimum with an exactly zero gradient: the only stop at
    # iteration 0. The conditional fits reuse the seed taken there.
    assert driver.global_minimum()['iteration'] == 0
    assert driver.seed_scale is driver.global_seed_scale
    errors, impacts = [], []
    for k, name in enumerate(nuisances, start=1):
        for shift in (-1., 1.):
            value = shift*np.sqrt(covariance[k, k])
            point, record = driver.profile({name: value})
            exact = 1.+covariance[0, k]/covariance[k, k]*value  # conditional minimum of r
            assert record['status'] == 0 and record['iteration'] >= 1
            errors.append(abs(float(point[0])-exact))
            impacts.append(abs(exact-1.))
    # The seed: 1/sqrt of the diagonal of the Hessian at the global minimum.
    np.testing.assert_allclose(np.asarray(driver.seed_scale), 1/np.sqrt(np.diag(np.linalg.inv(covariance))),
                               rtol=1e-4)
    # EDM < 1e-4 leaves r within about sqrt(2e-4)*sigma_r = 0.02 of the minimum.
    assert max(errors) < .025
    # r reaches the conditional minimum: its error is below half of every impact above 0.05.
    assert all(e < .5*i for e, i in zip(errors, impacts) if i > .05)


@pytest.mark.parametrize('objective, start, iterations', [
    (lambda x, _: jnp.dot(x, x), 1e-12, 1),  # at the minimum: seed EDM 4e-24, still one step
    (lambda x, _: .5e-6*(x[0]-100.)**2, 0., 1),  # flat quadratic: seed EDM 0.02, one Newton step
    (lambda x, _: jnp.dot(x, x), 0., 0)])  # exactly stationary: the only stop at iteration 0
def test_seed_metric_takes_one_step_before_its_edm_check(objective, start, iterations):
    scale = make_seed_scale(objective, np.arange(1))(jnp.array([[start], [-jnp.inf], [jnp.inf], [1.]]), {})
    unbounded = jnp.full(1, jnp.inf)
    coordinates = dict(reference=jnp.array([start]), free_indices=jnp.arange(1), scale=scale, lower=-unbounded,
                       upper=unbounded, physical_lower=-unbounded, physical_upper=unbounded)
    fit = make_fit_function(objective, covariance=False, stopping_criterion='edm', edm_validation='estimated',
                            seed_metric=True)
    result = jax.device_get(jax.jit(fit)(coordinates, {}))
    assert result['status'] == 0 and result['iteration'] == iterations and result['value'] < 1e-4
    assert result['accepted_steps'] == iterations


@pytest.mark.parametrize('block', [0, 1])
def test_one_accepted_step_suffices_without_a_secant_update(block):
    # The finite-difference seed (g2 = 2.02 with step 0.1) moves the start 1e-12
    # to 1e-14: too short a secant for an update, yet not exactly stationary.
    objective = lambda x, _: jnp.dot(x, x)+jnp.sum(x**4)  # noqa: E731
    start = jnp.array([1e-12])
    scale = make_seed_scale(objective, np.arange(1))(jnp.array([start, [-5.], [5.], [1.]]), {})
    np.testing.assert_allclose(1/scale**2, [2.02], rtol=1e-10)
    args = (start, {}, jnp.array([-5.]), jnp.array([5.]))
    settings = dict(stopping_criterion='edm', edm_tolerance=1e-4, max_iterations=4, inverse_update_block_size=block)
    result = jax.device_get(jax.jit(make_bfgs(objective, seed_metric=True, **settings))(
        *args, initial_inverse=jnp.diag(scale**2)))
    assert result['status'] == 0 and result['iteration'] == result['accepted_steps'] == 1
    assert result['skipped_updates'] == 1 and np.all(result['projected_gradient'] != 0.)
    # The usual rule waits for a secant update that never comes.
    plain = jax.device_get(jax.jit(make_bfgs(objective, **settings))(*args, initial_inverse=jnp.diag(scale**2)))
    assert plain['status'] != 0 and plain['skipped_updates'] == plain['iteration']
    with pytest.raises(ValueError, match='seed_metric must be boolean'):
        make_bfgs(objective, seed_metric=1)


def test_global_fit_starts_from_the_seed_at_its_start(monkeypatch):
    """--algo none with only r floating, started 1e-9 from the minimum, as a stat-only Asimov fit."""
    from combine_jax.tensor import model as model_module
    covariance = correlated_covariance(3)
    model = gaussian_model(covariance, [1., 0., 0., 0.], [0., 1., 1., 1.], [-1., 0., 0., 0.], [5., 0., 0., 0.])
    monkeypatch.setattr(model_module, 'make_model_function',
                        lambda *a, **k: lambda theta, arrays: quadratic(theta-1e-9, arrays))
    driver = MultiDimProfiler(model, conditional_parameters=[])
    record = driver.global_minimum()
    # One step, as Migrad: the seed's 4*EDM of order 1e-18 is not tested at iteration 0.
    assert record['status'] == 0 and record['iteration'] == 1 and 'seed_seconds' in driver.timings
    np.testing.assert_allclose(np.asarray(driver.global_seed_scale)[0], np.sqrt(1/np.linalg.inv(covariance)[0, 0]),
                               rtol=1e-6)
    # The fit moved, so conditional fits would take g2 again at the global minimum.
    assert driver.seed_scale is None


def test_global_restart_seeds_at_its_start_and_conditional_fits_at_the_new_minimum(monkeypatch):
    from combine_jax.tensor import model as model_module
    covariance = correlated_covariance(3)
    center = np.array([1., 0., 0., 0.])
    model = gaussian_model(covariance, center, [0., 1., 1., 1.], [-10.]*4, [10.]*4)
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quartic)
    driver = MultiDimProfiler(model, conditional_parameters=[('theta_0',)])
    matrix, step = np.linalg.inv(covariance), np.array([.01, .1, .1, .1])  # 0.1 * the imported scales

    def g2(point):  # central second differences of quartic, exact up to rounding
        d = np.asarray(point)-center
        return np.diag(matrix)+3*d**2+step**2/2

    driver.global_minimum()
    start = driver.global_point+jnp.array([.5, -.8, 1.2, .3])
    record = driver.global_minimum(start=start)
    assert record['restart'] and record['status'] == 0 and record['iteration'] >= 1
    np.testing.assert_allclose(np.asarray(driver.global_seed_scale), 1/np.sqrt(g2(start)), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(driver.global_point), center, atol=.02)
    assert driver.seed_scale is None
    driver.profile({'theta_0': .5})
    np.testing.assert_allclose(np.asarray(driver.seed_scale), 1/np.sqrt(g2(driver.global_point)), rtol=1e-6)
    seeds = driver.timings['seed_seconds']
    driver.profile({'theta_0': -.5})  # one seed per global point
    assert driver.timings['seed_seconds'] == seeds


VALLEYS = {'-0.95': (-.95, .03, -.01), '-0.99': (-.99, .01, .003), '-0.999': (-.999, .004, .001),
           '-0.999 symmetric': (-.999, .004, .004)}


@pytest.mark.parametrize('valley', VALLEYS)
def test_impacts_in_a_near_degenerate_valley(monkeypatch, valley):
    """r and theta_0 form a valley; theta_1, fixed at +-1 sigma, couples weakly to both.

    The start's gradient is small in the diagonal seed metric, so its EDM
    estimate passes at iteration 0 although r moves 0.07-0.18 sigma_r to the
    conditional minimum. Main without the seed stopped there after its first
    secant update; an iteration-0 stop missed both -0.999 valleys. One step
    before the first EDM test finds every impact.
    """
    from combine_jax.tensor import model as model_module
    c, e_r, e_0 = VALLEYS[valley]
    hessian = np.array([[1., c, e_r], [c, 1., e_0], [e_r, e_0, 1.]])
    covariance = np.linalg.inv(hessian)
    sigma = np.sqrt(np.diag(covariance))
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quadratic)
    model = gaussian_model(covariance, [1., 0., 0.], [0., 1., 1.], [-200., -np.inf, -np.inf], [200., np.inf, np.inf])
    found = {}
    for validation in ('estimated', 'exact_hessian'):
        driver = MultiDimProfiler(model, conditional_parameters=[('theta_1',)], edm_validation=validation)
        driver.global_minimum()
        for shift in (-1., 1.):
            point, record = driver.profile({'theta_1': shift*sigma[2]})
            assert record['status'] == 0 and record['iteration'] >= 1
            found[validation, shift] = float(point[0])
    for shift in (-1., 1.):
        exact = 1.+covariance[0, 2]/covariance[2, 2]*shift*sigma[2]  # conditional minimum of r
        assert abs(exact-1.) > .06*sigma[0]
        for validation in ('estimated', 'exact_hessian'):
            assert abs(found[validation, shift]-exact) < .01*sigma[0]
        assert abs(found['estimated', shift]-found['exact_hessian', shift]) < .01*sigma[0]


# Minuit2 (iminuit 2.33, strategy 0, tolerance 0.1, errordef 0.5, errors 1, r in [-200, 200])
# from the global minimum of the -0.999 valley stops at r = 1.0076 (theta_1 = -sigma) and
# 0.9924 (+sigma), EDM 2.4e-5, 0.111 sigma_r short of the conditional minima; strategy 1
# reaches them.
MINUIT_STRATEGY0_STOP = {-1.: 1.0076, 1.: .9924}


def test_migrad_mode_stops_where_minuit_stops_and_strategy_1_finds_the_impact(monkeypatch):
    from combine_jax.tensor import model as model_module
    c, e_r, e_0 = VALLEYS['-0.999']
    hessian = np.array([[1., c, e_r], [c, 1., e_0], [e_r, e_0, 1.]])
    covariance = np.linalg.inv(hessian)
    sigma = np.sqrt(np.diag(covariance))
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quadratic)
    model = gaussian_model(covariance, [1., 0., 0.], [0., 1., 1.], [-200., -np.inf, -np.inf], [200., np.inf, np.inf])
    for validation in ('estimated', 'minuit'):
        driver = MultiDimProfiler(model, conditional_parameters=[('theta_1',)], edm_validation=validation,
                                  minimizer='migrad')
        driver.global_minimum()
        for shift in (-1., 1.):
            point, record = driver.profile({'theta_1': shift*sigma[2]})
            assert record['status'] == 0
            exact = 1.+covariance[0, 2]/covariance[2, 2]*shift*sigma[2]
            r = float(point[0])
            if validation == 'estimated':
                assert r == pytest.approx(MINUIT_STRATEGY0_STOP[shift], abs=2e-4)
                assert abs(r-exact) > .1*sigma[0]
            else:
                assert abs(r-exact) < .01*sigma[0]


def test_discrete_fits_start_from_the_common_scales(multipdf_path):
    # Migrad's g2 for the parameters outside every RooMultiPdf, once; the alternatives' keep their scales.
    from test_impact_methods_discrete import multipdf_model
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[('r',)])
    assert driver.discrete and 'seed_scale' not in driver.executables
    driver.global_minimum()
    _, record = driver.profile({'r': float(driver.global_point[driver.names.index('r')])+.1})
    assert record['status'] == 0
    assert driver.global_seed_scale is None and driver.seed_scale is None and driver.timings['seed_seconds'] > 0
    scale, stored = np.asarray(driver.common_seed), np.asarray(driver._seed_inputs[3])
    np.testing.assert_array_equal(scale[driver.union], stored[driver.union])
    i = driver.names.index('r')
    h = 1e-3*scale[i]
    point = np.asarray(driver.initial)
    nll = [float(driver.executables['objective'](point+k*h*np.eye(len(point))[i], driver.arrays)) for k in (-1, 0, 1)]
    assert abs(scale[i]*np.sqrt((nll[0]-2*nll[1]+nll[2])/h**2)-1) < .05


def test_seed_batch_width_halves_when_the_memory_guard_trips(monkeypatch):
    """The seed compiles with the fits; a guard trip halves its width, and the seed stays the same."""
    from combine_jax.tensor import model as model_module
    from combine_jax.tensor.profile_compiler import ProfileCompiler
    covariance = correlated_covariance(4)
    model = gaussian_model(covariance, [1., .3, -.2, .1, 0.], [.5, 1., 1., 1., 1.],
                           [-5., -5., -5., -5., -5.], [5., 5., 5., 5., 5.])
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quadratic)
    reference = MultiDimProfiler(model, conditional_parameters=[])
    reference.global_minimum()
    compile_ = ProfileCompiler._compile
    widths = []

    def guarded(self, function, arguments, name, limit):
        if name == 'seed_scale':
            widths.append(self.seed_batch_size)
            if self.seed_batch_size > 2:
                raise MemoryError('seed_scale executable needs more than the guard')
        return compile_(self, function, arguments, name, limit)

    monkeypatch.setattr(ProfileCompiler, '_compile', guarded)
    driver = MultiDimProfiler(model, conditional_parameters=[], seed_batch_size=8)
    assert widths == [8, 4, 2] and driver.seed_batch_size == 2 and 'seed_scale' in driver.executables
    driver.global_minimum()
    np.testing.assert_allclose(np.asarray(driver.global_seed_scale), np.asarray(reference.global_seed_scale),
                               rtol=1e-12)
    np.testing.assert_allclose(np.asarray(driver.global_point), np.asarray(reference.global_point), atol=1e-9)
