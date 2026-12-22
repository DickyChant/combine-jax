"""--cminFallbackAlgo: a failed fit continues from where it stopped, as Combine's CascadeMinimizer."""
import jax
import pytest

from combine_jax.root_io import open_workspace
from combine_jax.runtime.combine_args import fallback_algorithm
from combine_jax.tensor.limit_profile import LimitProfiler
from combine_jax.tensor.model import from_workspace
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.profile_compiler import fallback_plan, fallback_program
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_impact_methods_discrete import multipdf_model
from test_strategy_limits_discrete import counting_model

jax.config.update('jax_enable_x64', True)


def plan(texts, tolerance=.1, validation='estimated'):
    return fallback_plan([fallback_algorithm(t) for t in texts], tolerance, validation)


def test_the_plan_reads_fallbacks_as_combine():
    # CWS's options: strategy 0, tolerance 0.1, then 0.2 and 0.4.
    assert [(p['tolerance'], p['edm_validation']) for p in plan(['Minuit2,0:0.2', 'Minuit2,0:0.4'])] == [
        (.2, 'estimated'), (.4, 'estimated')]
    # Algo::default_tolerance() (0.1, also when none is given) means the nominal tolerance,
    # and a fallback equal to the nominal settings is skipped.
    assert plan(['Minuit2,0', 'Minuit2,0:0.1'], tolerance=.5) == []
    assert [p['tolerance'] for p in plan(['Minuit2,1'], tolerance=.5)] == [.5]
    # Strategy -1 keeps the nominal strategy; the strategy maps to the EDM check.
    assert [p['edm_validation'] for p in plan(['Minuit2,Migrad,1:0.2', 'Migrad:0.3'], validation='exact_hessian')] == [
        'minuit', 'exact_hessian']
    # Another algorithm runs as Migrad's rule and says so, even with the nominal settings.
    (simplex,) = plan(['Minuit2,Simplex,0'])
    assert simplex['substituted'] and simplex['tolerance'] == .1
    with pytest.raises(ValueError, match='strategy'):
        plan(['Minuit2,3:0.2'])


def test_a_failed_limit_fit_continues_with_its_fallback(counting_path):
    model = counting_model(counting_path)
    reference = LimitProfiler(model, 'r', global_up=.5).global_minimum()
    with pytest.raises(RuntimeError, match='global fit failed'):
        LimitProfiler(model, 'r', global_up=.5, max_iterations=1).global_minimum()
    driver = LimitProfiler(model, 'r', global_up=.5, max_iterations=1,
                           fallback_algorithms=[fallback_algorithm('Minuit2,0:1000')])
    value = driver.global_minimum()
    first, second = driver.records[-2:]
    assert first['status'] != 0 and first['rescued_by_fallback'] == 'Minuit2,0:1000'
    assert second['status'] == 0 and second['fallback'] == 'Minuit2,0:1000' and second['fallback_tolerance'] == 1000.
    # The fallback continues the failed fit: it ends no higher than where that fit stopped.
    assert value <= first['value'] and value == pytest.approx(reference, abs=1.)


def test_fallbacks_run_in_order_until_one_converges(counting_path):
    model = counting_model(counting_path)
    driver = LimitProfiler(model, 'r', global_up=.5, max_iterations=1,
                           fallback_algorithms=[fallback_algorithm('Minuit2,0:0.2'), fallback_algorithm('Minuit2,0:1000'),
                                                fallback_algorithm('Minuit2,0:2000')])
    driver.global_minimum()
    statuses = [(r.get('fallback'), r['status'] == 0) for r in driver.records]
    # The tight fallback fails too; the next one converges and the third never runs.
    assert statuses == [(None, False), ('Minuit2,0:0.2', False), ('Minuit2,0:1000', True)]
    # The tolerance is a run-time value: every fallback ran in the fit's own executable.
    assert not any('fallback' in name for name in driver.executables)


def test_only_a_strategy_with_another_program_compiles_a_fallback(counting_path):
    assert fallback_program('minuit', 'estimated') == 'minuit' and fallback_program('estimated', 'minuit') == 'minuit'
    assert fallback_program('estimated', 'estimated') == 'estimated'
    assert fallback_program('minuit', 'exact_hessian') == 'exact_hessian'
    model = counting_model(counting_path)
    # Strategy 0 in strategy 1's program computes no Hessian, as strategy 0's own.
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], max_iterations=1, edm_validation='minuit',
                              fallback_algorithms=[fallback_algorithm('Minuit2,0:1000')])
    assert driver.global_minimum()['hessian_evaluations'] == 0 and 'global_fallback_estimated' not in driver.executables
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], max_iterations=1,
                              fallback_algorithms=[fallback_algorithm('Minuit2,2:1000')])
    assert driver.global_minimum()['hessian_evaluations'] > 0 and 'global_fallback_exact_hessian' in driver.executables


@pytest.mark.parametrize('discrete', [False, True])
def test_low_memory_keeps_one_fit_loaded_and_changes_no_result(counting_path, multipdf_path, discrete):
    model = multipdf_model(multipdf_path) if discrete else counting_model(counting_path)

    def run(low_memory):
        driver = MultiDimProfiler(model, conditional_parameters=[('r',)], defer_compile=True)
        driver.low_memory = low_memory
        driver.compile()
        values = [driver.global_minimum()['value']]
        loaded = {'global', 'conditional_1'} & set(driver.executables)
        values += [driver.profile({'r': x})[1]['value'] for x in (.5, 1.5)]
        return values, loaded, {'global', 'conditional_1'} & set(driver.executables)
    values, *_ = run(False)
    low, first, second = run(True)
    assert low == values and first == {'global'} and second == {'conditional_1'}


@pytest.mark.parametrize('discrete', [False, True])
def test_a_failed_multidimfit_continues_with_its_fallback(counting_path, multipdf_path, discrete):
    model = multipdf_model(multipdf_path) if discrete else counting_model(counting_path)
    # Enough iterations for the short fits that rank the RooMultiPdf choices, too few for the full fit.
    budget = 5 if discrete else 1
    with pytest.raises(RuntimeError, match='Nonconverged'):
        MultiDimProfiler(model, conditional_parameters=[('r',)], max_iterations=budget).global_minimum()
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], max_iterations=budget,
                              fallback_algorithms=[fallback_algorithm('Minuit2,0:1000')])
    record = driver.global_minimum()
    failed = driver.records[-2]
    assert failed['status'] != 0 and failed['rescued_by_fallback'] == 'Minuit2,0:1000'
    assert record['status'] == 0 and record['fallback'] == 'Minuit2,0:1000' and record['kind'] == 'global'
    assert record['value'] <= failed['value']
    _, row = driver.profile({'r': 1.5})
    assert row['status'] == 0
