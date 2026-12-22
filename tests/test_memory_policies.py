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


def guard(monkeypatch, trips, workers=1):
    """Trip the static guard for the executables ``trips(name, driver)`` names; log every attempt.
    One worker compiles the queued executables in turn, so the log has their order."""
    original, attempts = ProfileCompiler._compile, []
    monkeypatch.setattr(ProfileCompiler, 'compile_workers', workers)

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


def test_concurrent_compilations_rebuild_only_what_tripped_the_guard(model, functions, monkeypatch):
    reference, record, conditional = fitted(model, edm_validation='minuit')
    attempts = guard(monkeypatch, lambda name, d: name == 'conditional_1' and d.gradient_policy == 'structural',
                     workers=4)
    driver, again, conditional_again = fitted(model, edm_validation='minuit')
    tried = [a for a in attempts if a[0] in ('global', 'conditional_1')]
    # Lowered and compiled together with the fast pair; the global fit passed the guard and keeps
    # it, the conditional fit is lowered again with the saving pair.
    assert sorted(tried[:2]) == [('conditional_1', 'structural', 'reuse'), ('global', 'structural', 'reuse')]
    assert tried[2:] == [('conditional_1', *SAVING)]
    assert (driver.gradient_policy, driver.curvature_linearization) == SAVING
    for key in ('status', 'iteration', 'function_evaluations', 'hessian_evaluations'):
        assert again[key] == record[key] and conditional_again[key] == conditional[key]
    np.testing.assert_allclose(np.asarray(driver.global_point), np.asarray(reference.global_point),
                               rtol=0, atol=1e-12)


def test_a_device_exhausted_by_concurrent_autotuning_compiles_again_alone(model, functions, monkeypatch):
    original, calls = ProfileCompiler._compile, []
    monkeypatch.setattr(ProfileCompiler, 'compile_workers', 4)

    def compile(self, function, arguments, name, limit):
        calls.append(name)
        if name == 'global' and calls.count('global') == 1:
            error = MemoryError('global compilation ran out of device memory: RESOURCE_EXHAUSTED')
            error.device_exhausted = True
            raise error
        return original(self, function, arguments, name, limit)
    monkeypatch.setattr(ProfileCompiler, '_compile', compile)
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], edm_validation='minuit')
    assert calls.count('global') == 2
    assert (driver.gradient_policy, driver.curvature_linearization) == ('structural', 'reuse')
    assert driver.global_minimum()['status'] == 0


def test_concurrent_compilations_stay_within_host_memory(monkeypatch):
    from combine_jax.tensor import profile_compiler
    monkeypatch.setattr(ProfileCompiler, 'compile_workers', None)  # the host decides
    driver = ProfileCompiler()
    monkeypatch.setattr(profile_compiler.os, 'sched_getaffinity', lambda pid: set(range(32)), raising=False)
    monkeypatch.setattr(profile_compiler, '_host_memory', lambda: (2**30, 100*2**30))
    assert driver._compile_workers(1) == 1 and driver._compile_workers(3) == 3 and driver._compile_workers(9) == 4
    # 4 GiB resident under an 11 GiB RSS limit: room for one more compilation's worth.
    monkeypatch.setattr(profile_compiler, '_host_memory', lambda: (4*2**30, 100*2**30))
    driver.host_memory_limit_gib = 11.
    assert driver._compile_workers(3) == 1
    driver.host_memory_limit_gib = None
    monkeypatch.setattr(profile_compiler, '_host_memory', lambda: None)
    assert driver._compile_workers(3) == 1
    driver.compile_workers = 2
    assert driver._compile_workers(3) == 2


def test_discrete_models_take_batched_pullbacks_until_the_guard(multipdf_path, monkeypatch):
    """RooMultiPdf fits start with batched shape pullbacks too; past the guard the discrete fits are
    rebuilt with the saving pair, to the same fits and choices."""
    from test_impact_methods_discrete import multipdf_model
    model = multipdf_model(multipdf_path)
    reference, record, conditional = fitted(model)
    assert reference.discrete and set(reference._functions) == {'structural', 'structural_sequential'}
    assert (reference.gradient_policy, reference.curvature_linearization) == ('structural', 'reuse')
    attempts = guard(monkeypatch, lambda name, d: name == 'conditional_1' and d.gradient_policy == 'structural')
    driver, again, conditional_again = fitted(model)
    assert [a for a in attempts if a[0] in ('global', 'conditional_1')] == [
        ('conditional_1', 'structural', 'reuse'), ('conditional_1', *SAVING), ('global', *SAVING)]
    assert (driver.gradient_policy, driver.curvature_linearization) == SAVING
    for key in ('status', 'discrete_indices', 'continuous_fits', 'short_fits'):
        assert again[key] == record[key] and conditional_again[key] == conditional[key]
    np.testing.assert_allclose(np.asarray(driver.global_point), np.asarray(reference.global_point),
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose([again['value'], conditional_again['value']], [record['value'], conditional['value']],
                               rtol=1e-12, atol=0)


def test_a_seed_and_a_fit_tripping_together_both_take_their_retry(model, functions, monkeypatch):
    # Compiled concurrently, the global fit and the seed trip the guard in one round: the fit economizes
    # and the seed halves in that round, so the seed is not compiled again at the width that tripped.
    widths = []

    def trips(name, driver):
        if name == 'seed_scale':
            widths.append(driver.seed_batch_size)
            return driver.seed_batch_size > 2
        return name == 'global' and driver.gradient_policy == 'structural'
    attempts = guard(monkeypatch, trips, workers=4)
    driver = MultiDimProfiler(model, conditional_parameters=[], seed_batch_size=4)
    assert widths == [4, 2] and driver.seed_batch_size == 2
    assert [a for a in attempts if a[0] == 'global'] == [('global', 'structural', 'reuse'), ('global', *SAVING)]


def compile_events(monkeypatch):
    """('lower' | 'compile', name) in order. The concurrent path lowers every queued executable before
    it compiles any; the sequential one lowers each inside its compilation."""
    events = []
    lower, compile = ProfileCompiler._lower, ProfileCompiler._compile

    def logged_lower(self, function, arguments, name):
        events.append(('lower', name))
        return lower(self, function, arguments, name)

    def logged_compile(self, function, arguments, name, limit):
        events.append(('compile', name))
        return compile(self, function, arguments, name, limit)
    monkeypatch.setattr(ProfileCompiler, '_lower', logged_lower)
    monkeypatch.setattr(ProfileCompiler, '_compile', logged_compile)
    return events


def test_limit_profiler_compiles_concurrently_to_the_same_fits(counting_path, monkeypatch):
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.limit_profile import LimitProfiler
    from combine_jax.tensor.model import from_workspace
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace)
    events, values = compile_events(monkeypatch), {}
    for workers in (1, 4):
        monkeypatch.setattr(ProfileCompiler, 'compile_workers', workers)
        events.clear()
        profiler = LimitProfiler(model, 'r', defer_compile=True)
        profiler.compile()
        assert len({name for _, name in events}) > 1
        assert ([kind for kind, _ in events[:2]] == ['lower', 'lower']) == (workers > 1)
        profiler.global_minimum()
        values[workers] = [float(profiler(mu)) for mu in (.5, 1.5)]
    assert values[4] == values[1]


def test_a_fixed_choice_fit_and_its_seed_compile_concurrently_to_the_same_fit(multipdf_path, monkeypatch):  # noqa: F811
    from test_impact_methods_discrete import multipdf_model
    events, fits = compile_events(monkeypatch), {}
    for workers in (1, 4):
        monkeypatch.setattr(ProfileCompiler, 'compile_workers', workers)
        driver = MultiDimProfiler(multipdf_model(multipdf_path), conditional_parameters=[('lumi',)])
        driver.global_minimum()
        events.clear()
        # The fit at the global choices (no search) compiles with the seed it starts from.
        values, record = driver.profile({'lumi': .5}, search=False)
        assert {name for _, name in events} == {'conditional_1_fixed_choice', 'seed_scale'}
        assert ([kind for kind, _ in events[:2]] == ['lower', 'lower']) == (workers > 1)
        fits[workers] = (np.asarray(values), record['value'], record['iteration'])
    np.testing.assert_array_equal(fits[4][0], fits[1][0])
    assert fits[4][1:] == fits[1][1:]


def test_a_cgroup_limit_bounds_the_memory_room(tmp_path):
    from combine_jax.tensor.profile_compiler import _cgroup_room
    membership = tmp_path/'cgroup'
    membership.write_text('0::/job/step\n')
    def write(path, maximum, current, inactive):
        path.mkdir(parents=True, exist_ok=True)
        (path/'memory.max').write_text(maximum)
        (path/'memory.current').write_text(str(current))
        (path/'memory.stat').write_text(f'anon 1\ninactive_file {inactive}\n')
    root = tmp_path/'fs'
    write(root/'job/step', 'max', 100, 0)
    assert _cgroup_room(root, membership) is None
    # The tightest limit of the hierarchy counts; reclaimable file cache is free.
    write(root/'job', '1000', 700, 200)
    assert _cgroup_room(root, membership) == 500
    write(root/'job/step', '400', 100, 0)
    assert _cgroup_room(root, membership) == 300
    assert _cgroup_room(root, tmp_path/'missing') is None
