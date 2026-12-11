"""--cminDefaultMinimizerStrategy 1: Minuit2's strategy 1 with the exact AD Hessian."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.tensor import fitting
from combine_jax.tensor.fitting import make_fit_function, minuit_posdef


def coordinates(start):
    n = len(start)
    return dict(reference=jnp.asarray(start, dtype=jnp.float64), free_indices=jnp.arange(n), scale=jnp.ones(n),
                lower=jnp.full(n, -jnp.inf), upper=jnp.full(n, jnp.inf),
                physical_lower=jnp.full(n, -jnp.inf), physical_upper=jnp.full(n, jnp.inf))


def binned_nll(x, a):
    mu = jnp.exp(a['A']@x)*a['nominal']
    return jnp.sum(mu-a['k']*jnp.log(mu))+.5*jnp.sum(x[1:]**2)


def binned_model(n, seed):
    rng = np.random.default_rng(seed)
    A = np.zeros((3*n, n))
    A[:, 0] = 1.
    A[:, 1:] = rng.normal(size=(3*n, n-1))*.05
    nominal = rng.uniform(5, 50, size=3*n)
    return dict(A=A, nominal=nominal, k=rng.poisson(nominal*1.1).astype(float))


def fit(validation, **options):
    # As the profilers: the Hessian start follows the validation (strategy 2's 'exact_hessian').
    options.setdefault('hessian_seed', None)
    return jax.jit(make_fit_function(binned_nll if 'objective' not in options else options.pop('objective'),
                                     stopping_criterion='edm', edm_validation=validation, **options))


@pytest.mark.parametrize('matrix,expected,modified', [
    ([[2., .5], [.5, 1.]], [[2., .5], [.5, 1.]], False),
    # Correlation form with eigenvalues -1 and 3: diagonal scaled by 1 + 0.001*3 + 1.
    ([[1., 2.], [2., 1.]], [[2.003, 2.], [2., 2.003]], True),
    # Diagonal shifted by 0.5 + 1e-6 + 1; the correlation form is then the identity.
    ([[-1., 0.], [0., 2.]], [[.500001, 0.], [0., 3.500001]], True),
    ([[-2.]], [[1.]], True),
    ([[3.]], [[3.]], False),
])
def test_minuit_posdef_follows_mnposdef(matrix, expected, modified):
    result, made = jax.device_get(minuit_posdef(jnp.array(matrix)))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    assert bool(made) is modified


def test_strategy_one_checks_a_fit_only_while_dcovar_is_above_minuits_limit(monkeypatch):
    a = binned_model(20, 7)
    start = coordinates(np.zeros(20))
    estimated = jax.device_get(fit('estimated', covariance=False)(start, a))
    checked = jax.device_get(fit('minuit', covariance=False)(start, a))
    # This fit stops with Dcovar above 0.05, so MnHesse (here the exact Hessian) runs once and
    # confirms the EDM: the fit is the estimated-EDM fit, with one Hessian.
    assert estimated['inverse_uncertainty'] > fitting.MINUIT_DCOVAR_LIMIT
    assert checked['status'] == 0 and checked['hessian_evaluations'] == 1 and checked['edm_refinements'] == 0
    assert checked['edm_curvature_validated'] and 0 <= checked['hessian_edm'] < 1e-4
    np.testing.assert_array_equal(checked['values'], estimated['values'])
    # Below the limit no Hessian is computed and the fit is the estimated-EDM fit.
    monkeypatch.setattr(fitting, 'MINUIT_DCOVAR_LIMIT', 2.)
    skipped = jax.device_get(fit('minuit', covariance=False)(start, a))
    assert skipped['status'] == 0 and skipped['hessian_evaluations'] == 0
    assert np.isnan(skipped['hessian_edm']) and not skipped['edm_curvature_validated']
    np.testing.assert_array_equal(skipped['values'], estimated['values'])
    assert skipped['edm_refinement_enabled']


def test_strategy_one_continues_from_the_exact_hessian_as_migrad():
    def objective(x, a):
        delta = x-a['center']
        return .5*delta@a['matrix']@delta
    minuit = fit('minuit', covariance=False, objective=objective)
    every = fit('exact_hessian', covariance=False, objective=objective)
    rng = np.random.default_rng(358)
    continued = 0
    for _ in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(7, 7)))
        a = dict(matrix=q@np.diag(np.geomspace(.01, 100, 7))@q.T, center=rng.normal(size=7))
        one, two = (jax.device_get(f(coordinates(np.zeros(7)), a)) for f in (minuit, every))
        assert one['status'] == 0 and one['value'] < 1e-4
        # Strategy 2: MnHesse at the seed, then at every convergence.
        assert two['hessian_seed'] and two['hessian_evaluations'] == 2+two['edm_refinements']
        if one['edm_refinements']:
            continued += 1
            # The continued search starts from the inverse Hessian with Dcovar 0 and is
            # checked again only if its Dcovar ends above 0.05, as Minuit2's do-while loop.
            assert one['hessian_evaluations'] == 1+one['edm_refinements']*(one['inverse_uncertainty'] > .05)
            assert one['hessian_evaluations'] <= two['hessian_evaluations']
        else:
            assert one['hessian_evaluations'] == 1 and one['hessian_edm'] < 1e-4
    assert continued > 0


def test_strategy_one_edm_uses_mnposdef_but_reports_the_raw_covariance():
    # Started on x1 = 0, Migrad converges to the saddle at the origin: Hessian diag(2, -2).
    def objective(x, _):
        return x[0]**2-x[1]**2+x[1]**4
    result = jax.device_get(fit('minuit', covariance=True, objective=objective)(coordinates([1., 0.]), {}))
    assert result['status'] == 0 and result['hessian_made_posdef']
    assert 0 <= result['hessian_edm'] < 1e-4
    assert result['covariance_status'] == 4 and np.isnan(result['covariance']).all()
    exact = jax.device_get(fit('exact_hessian', covariance=True, objective=objective)(coordinates([1., 0.]), {}))
    assert exact['covariance_status'] == 4 and not exact['hessian_made_posdef']


def quadratic(x, a):
    delta = x-a['center']
    return .5*delta@a['matrix']@delta


def correlated(n, seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return dict(matrix=q@np.diag(np.geomspace(.01, 100, n))@q.T, center=rng.normal(size=n))


@pytest.mark.parametrize('migrad', [False, True])
def test_strategy_two_starts_from_the_exact_hessian(migrad):
    """MnSeedGenerator with strategy 2 runs MnHesse: on a quadratic the first step is Newton's."""
    a = correlated(7, 11)
    seeded = jax.device_get(fit('exact_hessian', covariance=False, objective=quadratic, migrad=migrad,
                                seed_metric=migrad)(coordinates(np.zeros(7)), a))
    diagonal = jax.device_get(fit('exact_hessian', covariance=False, objective=quadratic, migrad=migrad,
                                  seed_metric=migrad, hessian_seed=False)(coordinates(np.zeros(7)), a))
    assert seeded['hessian_seed'] and not seeded['hessian_seed_made_posdef']
    assert not diagonal['hessian_seed']
    assert seeded['status'] == diagonal['status'] == 0
    # One step reaches the minimum; Migrad's do-while still makes that step before its EDM test.
    assert seeded['iteration'] == 1 < diagonal['iteration']
    assert seeded['hessian_evaluations'] == 2 and seeded['edm_refinements'] == 0
    np.testing.assert_allclose(seeded['values'], a['center'], atol=1e-6)
    # The diagonal seed stops on its estimated EDM; the Hessian seed is at least as low.
    assert seeded['value'] <= diagonal['value']+1e-12 and diagonal['value'] < 1e-3


def test_strategy_two_seed_goes_through_mnposdef_and_masks():
    # A saddle at the start: diag(2, -2) is made positive definite, Dcovar 1.
    def saddle(x, _):
        return x[0]**2-x[1]**2+x[1]**4+(x[1]-.3)**2
    result = jax.device_get(fit('exact_hessian', covariance=False, objective=saddle)(coordinates([1., 0.]), {}))
    assert result['hessian_seed'] and result['hessian_seed_made_posdef']
    # A coordinate the objective ignores has a zero Hessian row: without the mask MnPosDef
    # shifts every diagonal element; with it the row is the identity and nothing changes.
    a = correlated(3, 5)

    def partial(x, a):
        return quadratic(x[:3], a)
    start = coordinates(np.zeros(4))
    unmasked = jax.device_get(fit('exact_hessian', covariance=False, objective=partial)(start, a))
    masked = jax.device_get(fit('exact_hessian', covariance=False, objective=partial,
                                free_mask=lambda data: jnp.array([True, True, True, False]))(start, a))
    assert unmasked['hessian_seed_made_posdef'] and not masked['hessian_seed_made_posdef']
    assert masked['iteration'] == 1 and masked['status'] == 0
    np.testing.assert_allclose(masked['values'][:3], a['center'], atol=1e-6)


def test_strategies_zero_and_one_and_a_given_metric_keep_their_seed():
    a = correlated(5, 2)
    for validation in ('estimated', 'minuit'):
        result = jax.device_get(fit(validation, covariance=False, objective=quadratic)(coordinates(np.zeros(5)), a))
        assert not result['hessian_seed']
    # A caller's metric (MnSeedGenerator's covariance) takes precedence, as for impact lanes.
    start = coordinates(np.zeros(5))
    start['initial_inverse'] = jnp.eye(5)
    given = jax.device_get(fit('exact_hessian', covariance=False, objective=quadratic)(start, a))
    assert not given['hessian_seed']
    with pytest.raises(ValueError, match='hessian_seed'):
        make_fit_function(quadratic, hessian_seed='yes')


def test_unknown_edm_validation_is_refused():
    with pytest.raises(ValueError, match='minuit'):
        make_fit_function(binned_nll, edm_validation='strategy1')


def test_the_hessian_start_is_off_unless_strategy_two_asks_for_it():
    """make_fit_function's default validation is 'exact_hessian'; only the profilers' strategy 2
    (hessian_seed=None, following the validation) starts from the Hessian."""
    def quadratic(x, a):
        return .5*jnp.sum((x-1.)**2)
    default = jax.device_get(jax.jit(make_fit_function(quadratic, stopping_criterion='edm', covariance=False))(
        coordinates(np.zeros(3)), {}))
    assert not default['hessian_seed'] and default['hessian_evaluations'] == 1+default['edm_refinements']
