"""Conditional fits start from Migrad's seed diag(1/g2): impacts with the estimated EDM check."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.graph import Parameter
from combine_jax.tensor.bundle import TensorBundle
from combine_jax.tensor.parameter_info import pack_parameter_info, attach_parameter_info
from combine_jax.tensor.fitting import make_fit_function
from combine_jax.tensor.multidim_profile import MultiDimProfiler, make_seed_scale


def quadratic(theta, arrays):
    delta = theta-arrays['center']
    return arrays['offset']+.5*delta@arrays['matrix']@delta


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


def test_seed_scale_is_migrads_diagonal_seed():
    matrix = np.array([[4., 1., 0., 0.], [1., 25., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 9.]])
    point = np.array([1., 0., 0., 2.])
    inputs = jnp.asarray(np.stack([point, [-1., -4., -4., 2.], [5., 4., 4., 3.], [.1, 1., 1., 1.]]))
    arrays = dict(center=jnp.zeros(4), matrix=jnp.asarray(matrix), offset=jnp.float64(1e4))
    scale = np.asarray(jax.jit(make_seed_scale(quadratic, np.arange(4)))(inputs, arrays))
    # Exact for a quadratic up to rounding of the 1e4 offset: 1/sqrt of the diagonal.
    np.testing.assert_allclose(scale[:2], [.5, .2], rtol=1e-6)
    # A flat direction and a parameter at its bound keep their scale.
    np.testing.assert_array_equal(scale[2:], [1., 1.])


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
    assert driver.global_minimum()['iteration'] == 0  # at its minimum: its seed serves the conditional fits
    errors, impacts = [], []
    for k, name in enumerate(nuisances, start=1):
        for shift in (-1., 1.):
            value = shift*np.sqrt(covariance[k, k])
            point, record = driver.profile({name: value})
            exact = 1.+covariance[0, k]/covariance[k, k]*value  # conditional minimum of r
            assert record['status'] == 0
            errors.append(abs(float(point[0])-exact))
            impacts.append(abs(exact-1.))
    # The seed: 1/sqrt of the diagonal of the Hessian at the global minimum.
    np.testing.assert_allclose(np.asarray(driver.seed_scale), 1/np.sqrt(np.diag(np.linalg.inv(covariance))),
                               rtol=1e-4)
    # EDM < 1e-4 leaves r within about sqrt(2e-4)*sigma_r = 0.02 of the minimum.
    assert max(errors) < .025
    # r reaches the conditional minimum: its error is below half of every impact above 0.05.
    assert all(e < .5*i for e, i in zip(errors, impacts) if i > .05)


@pytest.mark.parametrize('objective, start, accepted', [
    (lambda x, _: jnp.dot(x, x), 1e-12, True),  # at the minimum: EDM 4e-24
    (lambda x, _: .5e-6*(x[0]-100.)**2, 0., False)])  # flat quadratic: EDM 0.02 from the seed, 2e-8 from the identity
def test_seed_metric_accepts_a_start_at_the_minimum(objective, start, accepted):
    scale = make_seed_scale(objective, np.arange(1))(jnp.array([[start], [-jnp.inf], [jnp.inf], [1.]]), {})
    unbounded = jnp.full(1, jnp.inf)
    coordinates = dict(reference=jnp.array([start]), free_indices=jnp.arange(1), scale=scale, lower=-unbounded,
                       upper=unbounded, physical_lower=-unbounded, physical_upper=unbounded)
    fit = make_fit_function(objective, covariance=False, stopping_criterion='edm', edm_validation='estimated',
                            seed_metric=True)
    result = jax.device_get(jax.jit(fit)(coordinates, {}))
    assert result['status'] == 0 and (result['iteration'] == 0) == accepted and result['value'] < 1e-4


def test_global_fit_starts_from_the_seed_at_its_start(monkeypatch):
    """--algo none with only r floating, started 1e-9 from the minimum, as a stat-only Asimov fit."""
    from combine_jax.tensor import model as model_module
    covariance = correlated_covariance(3)
    model = gaussian_model(covariance, [1., 0., 0., 0.], [0., 1., 1., 1.], [-1., 0., 0., 0.], [5., 0., 0., 0.])
    monkeypatch.setattr(model_module, 'make_model_function',
                        lambda *a, **k: lambda theta, arrays: quadratic(theta-1e-9, arrays))
    driver = MultiDimProfiler(model, conditional_parameters=[])
    record = driver.global_minimum()
    assert record['status'] == 0 and record['iteration'] == 0 and 'seed_seconds' in driver.timings
    np.testing.assert_allclose(np.asarray(driver.seed_scale)[0], np.sqrt(1/np.linalg.inv(covariance)[0, 0]), rtol=1e-6)
