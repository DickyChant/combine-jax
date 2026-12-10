"""Exact AD Hessians reuse the gradient's linearization; recompute it per column only past the memory guard."""
import jax
import numpy as np
import pytest

from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.profile_compiler import ProfileCompiler
from test_multidim_seed import correlated_covariance, gaussian_model, quartic

jax.config.update('jax_enable_x64', True)


@pytest.fixture
def model(monkeypatch):
    from combine_jax.tensor import model as model_module
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: quartic)
    return gaussian_model(correlated_covariance(4), [1., .3, -.2, .1, 0.], [.5, 1., 1., 1., 1.],
                          [-5.]*5, [5.]*5)


def guard(monkeypatch, trips):
    """Trip the static guard for the executables ``trips(name, driver)`` names; log every attempt."""
    original, attempts = ProfileCompiler._compile, []

    def compile(self, function, arguments, name, limit):
        attempts.append((name, self.curvature_linearization, self.hessian_batch_size))
        if trips(name, self):
            raise MemoryError(f'{name} executable needs more than the guard')
        return original(self, function, arguments, name, limit)
    monkeypatch.setattr(ProfileCompiler, '_compile', compile)
    return attempts


def fitted(model, **options):
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], **options)
    record = driver.global_minimum()
    value, conditional = driver.profile({'r': 1.4})
    return driver, record, conditional


@pytest.mark.parametrize('validation', ['minuit', 'exact_hessian'])
def test_hessian_fits_fall_back_to_recomputing_only_past_the_guard(model, monkeypatch, validation):
    reference, record, conditional = fitted(model, edm_validation=validation)
    assert reference.curvature_linearization == 'reuse' and record['hessian_evaluations'] >= 1
    # The guard trips for the conditional fit (compiled first) while it holds the gradient's
    # tape: it is rebuilt recomputing the intermediates, and so is every later Hessian executable.
    attempts = guard(monkeypatch, lambda name, d: name == 'conditional_1' and d.curvature_linearization == 'reuse')
    driver, again, conditional_again = fitted(model, edm_validation=validation)
    assert [a[:2] for a in attempts if a[0] in ('global', 'conditional_1')] == [
        ('conditional_1', 'reuse'), ('conditional_1', 'recompute'), ('global', 'recompute')]
    assert driver.curvature_linearization == 'recompute'
    for key in ('status', 'iteration', 'function_evaluations', 'hessian_evaluations'):
        assert again[key] == record[key] and conditional_again[key] == conditional[key]
    np.testing.assert_allclose(np.asarray(driver.global_point), np.asarray(reference.global_point),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(again['hessian_edm'], record['hessian_edm'], rtol=1e-9, atol=1e-15)


def test_a_fit_without_a_hessian_is_not_rebuilt(model, monkeypatch):
    attempts = guard(monkeypatch, lambda name, d: name == 'global')
    with pytest.raises(MemoryError, match='global executable'):
        MultiDimProfiler(model, conditional_parameters=[], edm_validation='estimated')
    assert [a[0] for a in attempts].count('global') == 1


def test_a_hessian_fit_that_trips_the_guard_either_way_fails(model, monkeypatch):
    attempts = guard(monkeypatch, lambda name, d: name == 'global')
    with pytest.raises(MemoryError, match='global executable'):
        MultiDimProfiler(model, conditional_parameters=[], edm_validation='minuit')
    assert [a[:2] for a in attempts if a[0] == 'global'] == [('global', 'reuse'), ('global', 'recompute')]


def test_the_global_covariance_recomputes_before_it_narrows_its_columns(model, monkeypatch):
    reference = MultiDimProfiler(model, conditional_parameters=[], hessian_batch_size=4)
    reference.global_minimum()
    expected = np.asarray(reference.global_covariance()['covariance'])
    assert reference.curvature_record['linearization'] == 'reuse'
    # Past the guard at 4 columns with the tape held and with it recomputed: 2 columns.
    attempts = guard(monkeypatch, lambda name, d: name == 'curvature_columns4')
    driver = MultiDimProfiler(model, conditional_parameters=[], hessian_batch_size=4)
    driver.global_minimum()
    covariance = np.asarray(driver.global_covariance()['covariance'])
    assert [a[:2] for a in attempts if a[0].startswith('curvature')] == [
        ('curvature_columns4', 'reuse'), ('curvature_columns4', 'recompute'), ('curvature_columns2', 'recompute')]
    assert driver.hessian_batch_size == 2 and driver.curvature_record['linearization'] == 'recompute'
    np.testing.assert_allclose(covariance, expected, rtol=1e-10, atol=1e-14)
