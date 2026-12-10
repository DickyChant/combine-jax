"""MultiDimFit memory policies: batched shape pullbacks and reused Hessian linearizations, with the
memory-saving pair (sequential pullbacks, recomputed intermediates) only past the static guard."""
import jax
import numpy as np
import pytest

from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.profile_compiler import ProfileCompiler
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_multidim_seed import correlated_covariance, gaussian_model, quartic

jax.config.update('jax_enable_x64', True)
SAVING = ('structural_sequential', 'recompute')


@pytest.fixture
def functions(monkeypatch):
    """The objective for each gradient policy: the same NLL, told apart by ``policy``."""
    from combine_jax.tensor import model as model_module
    made = {}

    def make(model, *, binned_gradient='ad', **_):
        def function(theta, arrays):
            return quartic(theta, arrays)
        function.policy = binned_gradient
        made[binned_gradient] = function
        return function
    monkeypatch.setattr(model_module, 'make_model_function', make)
    return made


@pytest.fixture
def model(functions):
    return gaussian_model(correlated_covariance(4), [1., .3, -.2, .1, 0.], [.5, 1., 1., 1., 1.],
                          [-5.]*5, [5.]*5)


def guard(monkeypatch, trips):
    """Trip the static guard for the executables ``trips(name, driver)`` names; log every attempt."""
    original, attempts = ProfileCompiler._compile, []

    def compile(self, function, arguments, name, limit):
        attempts.append((name, self.gradient_policy, self.curvature_linearization))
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


def test_batched_pullbacks_and_reused_linearizations_by_default(model, functions):
    driver = MultiDimProfiler(model, conditional_parameters=[], edm_validation='minuit')
    assert (driver.gradient_policy, driver.curvature_linearization) == ('structural', 'reuse')
    assert driver._function is functions['structural'] and set(functions) == {'structural', *SAVING[:1]}


@pytest.mark.parametrize('validation', ['minuit', 'exact_hessian'])
def test_hessian_fits_switch_to_the_saving_pair_only_past_the_guard(model, functions, monkeypatch, validation):
    reference, record, conditional = fitted(model, edm_validation=validation)
    assert record['hessian_evaluations'] >= 1
    # The guard trips for the conditional fit (compiled first) with the fast pair: it is
    # rebuilt with the saving pair, and so is every later executable.
    attempts = guard(monkeypatch, lambda name, d: name == 'conditional_1' and d.gradient_policy == 'structural')
    driver, again, conditional_again = fitted(model, edm_validation=validation)
    assert [a for a in attempts if a[0] in ('global', 'conditional_1')] == [
        ('conditional_1', 'structural', 'reuse'), ('conditional_1', *SAVING), ('global', *SAVING)]
    assert (driver.gradient_policy, driver.curvature_linearization) == SAVING
    assert driver._function is functions['structural_sequential']
    for key in ('status', 'iteration', 'function_evaluations', 'hessian_evaluations'):
        assert again[key] == record[key] and conditional_again[key] == conditional[key]
    np.testing.assert_allclose(np.asarray(driver.global_point), np.asarray(reference.global_point),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(again['hessian_edm'], record['hessian_edm'], rtol=1e-9, atol=1e-15)


def test_a_gradient_fit_switches_to_sequential_pullbacks_once(model, monkeypatch):
    attempts = guard(monkeypatch, lambda name, d: name == 'global' and d.gradient_policy == 'structural')
    driver = MultiDimProfiler(model, conditional_parameters=[], edm_validation='estimated')
    assert [a for a in attempts if a[0] == 'global'] == [('global', 'structural', 'reuse'), ('global', *SAVING)]
    assert driver.global_minimum()['status'] == 0
    attempts = guard(monkeypatch, lambda name, d: name == 'global')
    with pytest.raises(MemoryError, match='global executable'):
        MultiDimProfiler(model, conditional_parameters=[], edm_validation='estimated')
    assert [a[0] for a in attempts].count('global') == 2


def test_an_nll_only_executable_is_not_rebuilt(model, monkeypatch):
    attempts = guard(monkeypatch, lambda name, d: name == 'objective')
    with pytest.raises(MemoryError, match='objective executable'):
        MultiDimProfiler(model, conditional_parameters=[])
    assert attempts == [('objective', 'structural', 'reuse')]


def test_a_hessian_fit_that_trips_the_guard_either_way_fails(model, monkeypatch):
    attempts = guard(monkeypatch, lambda name, d: name == 'global')
    with pytest.raises(MemoryError, match='global executable'):
        MultiDimProfiler(model, conditional_parameters=[], edm_validation='minuit')
    assert [a for a in attempts if a[0] == 'global'] == [('global', 'structural', 'reuse'), ('global', *SAVING)]


def test_the_global_covariance_economizes_before_it_narrows_its_columns(model, monkeypatch):
    reference = MultiDimProfiler(model, conditional_parameters=[], hessian_batch_size=4)
    reference.global_minimum()
    expected = np.asarray(reference.global_covariance()['covariance'])
    assert reference.curvature_record['linearization'] == 'reuse'
    assert reference.curvature_record['gradient_policy'] == 'structural'
    # Past the guard at 4 columns with both pairs: 2 columns, with the saving pair.
    attempts = guard(monkeypatch, lambda name, d: name == 'curvature_columns4')
    driver = MultiDimProfiler(model, conditional_parameters=[], hessian_batch_size=4)
    driver.global_minimum()
    covariance = np.asarray(driver.global_covariance()['covariance'])
    assert [a for a in attempts if a[0].startswith('curvature')] == [
        ('curvature_columns4', 'structural', 'reuse'), ('curvature_columns4', *SAVING),
        ('curvature_columns2', *SAVING)]
    assert driver.hessian_batch_size == 2 and driver.curvature_record['linearization'] == 'recompute'
    np.testing.assert_allclose(covariance, expected, rtol=1e-10, atol=1e-14)


def test_discrete_models_keep_sequential_pullbacks(multipdf_path):
    from test_impact_methods_discrete import multipdf_model
    driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[('r',)])
    assert driver.discrete and set(driver._functions) == {'structural_sequential'}
    assert (driver.gradient_policy, driver.curvature_linearization) == ('structural_sequential', 'reuse')
    assert not driver._economize('gradient') and driver.curvature_linearization == 'reuse'
    assert driver._economize('hessian') and not driver._economize('hessian')
    assert driver.curvature_linearization == 'recompute'
