"""--cminFallbackAlgo: a failed fit continues from where it stopped, as Combine's CascadeMinimizer."""
import jax
import pytest

from combine_jax.root_io import open_workspace
from combine_jax.runtime.combine_args import fallback_algorithm
from combine_jax.tensor.limit_profile import LimitProfiler
from combine_jax.tensor.model import from_workspace
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.profile_compiler import fallback_plan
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
    assert {'global_fallback0', 'global_fallback1'} <= set(driver.executables)
    assert 'global_fallback2' not in driver.executables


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
