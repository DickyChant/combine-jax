"""Strategies 1 and 2 beyond continuous MultiDimFit: discrete fits (an exact Hessian over the
active parameters) and AsymptoticLimits' profiles (with Migrad's steps from Migrad's seed)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.root_io import open_workspace
from combine_jax.tensor.limit_profile import LimitProfiler
from combine_jax.tensor.model import from_workspace
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_impact_methods_discrete import multipdf_model
from test_minuit_strategy import coordinates

jax.config.update('jax_enable_x64', True)


def test_free_mask_certifies_the_coordinates_the_objective_reads():
    from combine_jax.tensor.fitting import make_fit_function
    # The NLL reads the first two coordinates; the third is a parameter it never reads,
    # as an unchosen RooMultiPdf alternative's in a discrete fit: zero gradient, zero Hessian row.
    matrix = jnp.array([[2., .6], [.6, 1.]])

    def objective(x, _):
        d = x[:2]-jnp.array([.3, -.4])
        return 1e3+.5*d@matrix@d
    results = {}
    for masked in (False, True):
        fit = jax.jit(make_fit_function(objective, covariance=False, stopping_criterion='edm', edm_tolerance=1e-10,
                                        edm_validation='exact_hessian',
                                        free_mask=(lambda data: jnp.array([True, True, False])) if masked else None))
        results[masked] = jax.device_get(fit(coordinates(np.zeros(3)), {}))
    # Unmasked, the singular Hessian cannot certify the EDM; masked, it is the Hessian of the
    # two coordinates that move the NLL, with an identity row for the third.
    assert results[False]['status'] == 0 and not results[False]['edm_curvature_validated']
    assert results[True]['status'] == 0 and results[True]['edm_curvature_validated']
    assert results[True]['hessian_evaluations'] >= 1
    np.testing.assert_allclose(results[True]['values'][:2], [.3, -.4], atol=1e-4)
    assert results[True]['values'][2] == 0.
    with pytest.raises(ValueError, match='free_mask'):
        make_fit_function(objective, free_mask=[True])


@pytest.mark.parametrize('validation', ['minuit', 'exact_hessian'])
def test_discrete_fits_take_strategy_1_and_2_checks(multipdf_path, validation):
    model = multipdf_model(multipdf_path)
    reference = MultiDimProfiler(model, conditional_parameters=[('r',)], edm_validation='estimated')
    checked = MultiDimProfiler(model, conditional_parameters=[('r',)], edm_validation=validation)
    base, record = reference.global_minimum(), checked.global_minimum()
    assert base['status'] == record['status'] == 0
    if validation == 'exact_hessian':
        # Strategy 2 checks every converged fit: the active-parameter Hessian certifies its EDM.
        assert record['hessian_evaluations'] >= 1 and record['edm_curvature_validated']
    assert record['value'] == pytest.approx(base['value'], abs=2e-4)
    np.testing.assert_array_equal(np.asarray(checked.global_indices), np.asarray(reference.global_indices))
    for r in (.5, 1.5):
        point, row = checked.profile({'r': r})
        _, base_row = reference.profile({'r': r})
        assert row['status'] == 0 and row['value'] == pytest.approx(base_row['value'], abs=2e-4)


def counting_model(counting_path):
    with open_workspace(counting_path) as workspace:
        return from_workspace(workspace, 'tests/cards/counting.txt')


@pytest.mark.parametrize('validation, minimizer', [('minuit', 'migrad'), ('exact_hessian', 'bfgs'),
                                                   ('estimated', 'migrad')])
def test_limit_profiles_take_the_strategy_and_migrads_steps(counting_path, validation, minimizer):
    model = counting_model(counting_path)
    reference = LimitProfiler(model, 'r', global_up=.5)
    driver = LimitProfiler(model, 'r', global_up=.5, edm_validation=validation, minimizer=minimizer)
    assert driver.migrad == (minimizer == 'migrad')
    assert driver.global_minimum() == pytest.approx(reference.global_minimum(), abs=2e-4)
    if minimizer == 'migrad':
        assert driver.global_seed_scale is not None
    for mu in (0., .5, 1.2):
        assert driver(mu) == pytest.approx(reference(mu), abs=2e-4)
    assert all(row['status'] == 0 for row in driver.records)
    if validation == 'exact_hessian':
        assert all(row['hessian_evaluations'] >= 1 and row['edm_curvature_validated'] for row in driver.records)


def test_expected_limits_agree_across_strategies(counting_path):
    from combine_jax.methods.asymptotic import expected_limits
    limits = {}
    for validation, minimizer in (('estimated', 'bfgs'), ('minuit', 'migrad')):
        profiler = LimitProfiler(counting_model(counting_path), 'r', edm_validation=validation, minimizer=minimizer)
        limits[validation] = np.array(expected_limits(profiler, profiler.global_minimum(), profiler.r_max)['limits'])
    np.testing.assert_allclose(limits['minuit'], limits['estimated'], rtol=2e-3)


def test_discrete_limit_profiles_take_the_strategy(multipdf_path):
    with open_workspace(multipdf_path) as workspace:
        model = from_workspace(workspace, discrete_policy='profile')
    reference = LimitProfiler(model, 'r', global_up=.5)
    driver = LimitProfiler(model, 'r', global_up=.5, edm_validation='exact_hessian', minimizer='migrad')
    # Discrete fits keep BFGS steps; their full continuous fits take the exact-Hessian check.
    assert not driver.migrad
    assert driver.global_minimum() == pytest.approx(reference.global_minimum(), abs=2e-4)
    for mu in (.5, 2.):
        assert driver(mu) == pytest.approx(reference(mu), abs=2e-4)
    assert all(row['status'] == 0 and row['hessian_evaluations'] >= 1 for row in driver.records)
