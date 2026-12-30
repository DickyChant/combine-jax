"""AsymptoticLimits execution on explicitly prepared background-Asimov and observed-data artifacts."""
import math
import time

from .asymptotic import LimitOptions, expected_limits, observed_limit
from .contracts import validate_data_model, validate_expected_model


def _profiler(model, poi, options, *, host_memory_limit_gib=None, low_memory=False, **settings):
    from ..tensor.limit_profile import LimitProfiler
    profiler = LimitProfiler(model, poi, confidence_level=options.confidence_level, defer_compile=True,
                             minimizer_tolerance=options.minimizer_tolerance, **settings)
    profiler.low_memory = low_memory
    profiler.host_memory_limit_gib = host_memory_limit_gib
    return profiler


def run_expected_model(model, poi, *, data_model=None, expected=True, options=None, r_max=None, max_iterations=10000,
                       compiler_memory_limit_gib=8., discrete_policy='profile',
                       release_compile_cache=False, compile_progress=None, fit_progress=None,
                       progress_every=0, progress_path=False, discrete_tolerance=.001,
                       edm_validation='estimated', minimizer='bfgs', seed_method='direct',
                       host_memory_limit_gib=None, fallback_algorithms=(), low_memory=False,
                       all_discrete_combinations=False):
    """``edm_validation`` and ``minimizer`` are the LimitProfiler's: the strategy's
    EDM check and the continuous fits' steps (see ``LimitProfiler``).
    ``host_memory_limit_gib`` is the RSS limit the runtime enforces: concurrent
    compilations stay within it (``ProfileCompiler._compile_workers``).
    ``fallback_algorithms`` are the parsed --cminFallbackAlgo entries (``LimitProfiler``).
    ``low_memory`` keeps one fit executable loaded at a time (``ProfileCompiler``);
    ``all_discrete_combinations`` is --cminRunAllDiscreteCombinations.
    With ``data_model`` the observed limit follows, under 'observed' (--run both, or observed with
    ``expected`` False), as AsymptoticLimits::run: the data and the same Asimov, on the POI range the
    expected searches left (RooWorkspace::loadSnapshot restores values, not ranges)."""
    provenance = validate_expected_model(model, poi, discrete_policy=discrete_policy)
    choices = model.metadata.get('provenance', {}).get('discrete_choices')
    options = options or LimitOptions()
    settings = dict(r_max=r_max, max_iterations=max_iterations, compiler_memory_limit_gib=compiler_memory_limit_gib,
        release_compile_cache=release_compile_cache, compile_progress=compile_progress,
        fit_progress=fit_progress, progress_every=progress_every, progress_path=progress_path,
        discrete_tolerance=discrete_tolerance, edm_validation=edm_validation, minimizer=minimizer,
        seed_method=seed_method, host_memory_limit_gib=host_memory_limit_gib,
        fallback_algorithms=fallback_algorithms, low_memory=low_memory,
        all_discrete_combinations=all_discrete_combinations)
    profiler = _profiler(model, poi, options, **settings)
    data = None
    if data_model is not None:
        data_provenance = validate_data_model(data_model, poi, discrete_policy=discrete_policy)
        if compile_progress is not None:
            settings['compile_progress'] = lambda name, *rest: compile_progress('data_'+name, *rest)
        # runLimit's global fit to the data starts at r = 0.1 rMax.
        data = _profiler(data_model, poi, options, global_start_fraction=.1, **settings)
        if (profiler.names, profiler.categories) != (data.names, data.categories):
            raise ValueError('The data and Asimov models differ in their parameters or RooMultiPdf indices')
    # The runtime passes a temporary model, so these large host arrays can be
    # reclaimed before GPU compilation. Metadata and device inputs stay owned
    # by the profiler; callers that retain their model keep their own ownership.
    del model, data_model
    if release_compile_cache:
        from ..local import release_compilation_cache
        release_compilation_cache()
    profiler.compile()
    if data is not None:
        data.compile()
    start = time.perf_counter()
    result = {}
    if expected:
        minimum = profiler.global_minimum()
        result = expected_limits(profiler, minimum, profiler.r_max, options=options)
    from .root_output import audit_crossings
    if expected and any(row['status'] != 'resolved' for row in audit_crossings(result)):
        # Keep the native stepping result unchanged. Two additional conditional
        # fits distinguish a lost nuisance branch from a missing search bracket;
        # neither is silently substituted into a limit or denominator.
        from ..tensor.progress import task
        with task('baseline diagnostic'):
            result['unresolved_baseline_diagnostic'] = profiler.diagnose_global_baseline()
    if data is not None:
        result['observed'] = dict(_observed(data, profiler, options, result.get('final_r_max', profiler.r_max)),
            dataset=data_provenance, categories=data.categories, profile_fits=data.records,
            global_seed_checks=data.global_seed_checks, timings=data.timings, compiler_memory=data.compiler_memory)
    elapsed = time.perf_counter()-start
    result.update(status='computed', method='AsymptoticLimits', poi=poi,
        dataset=provenance, timings={**profiler.timings, 'execution_seconds':elapsed},
        compiler_memory=profiler.compiler_memory, profile_fits=profiler.records,
        global_seed_checks=getattr(profiler, 'global_seed_checks', []),
        global_seed_function_evaluations=len(getattr(profiler, 'global_seed_checks', [])),
        fit_error_definitions=getattr(profiler, 'fit_error_definitions', None),
        evaluation_counts={key: sum(row.get(key, 0) for row in profiler.records) for key in
            ('function_evaluations', 'gradient_evaluations', 'iteration', 'hessian_evaluations')},
        edm_validation=getattr(profiler, 'edm_validation', edm_validation),
        minimizer=getattr(profiler, 'minimizer', minimizer),
        seed=getattr(profiler, 'seed_report', None),
        steps='migrad' if getattr(profiler, 'migrad', False) else 'bfgs',
        curvature_linearization=getattr(profiler, 'curvature_linearization', None),
        gradient_policy='structural_sequential', float64=True,
        discrete_policy=discrete_policy,
        fixed_discrete_choices=provenance.get('fixed_discrete_choices', {}),
        scope='Expected CLs profile crossings with device-resident nuisance warm starts. Each fit loop is JIT compiled; scalar crossing control is on the host.')
    if choices and discrete_policy=='fixed':
        result.update(scope='Expected limits conditional on the recorded fixed RooMultiPdf choices, not the discrete envelope. Fit loops run on device; scalar crossing control is on the host.')
    return result


def poi_error(record, index, r_max):
    """r->getError() after the global fit to the data: Minuit's reported error (Int2extError on r's range
    [0, r_max]) from the POI's variance in the search metric; 0, which leaves runLimit's 0.02 rMax floor,
    where it is not resolved (at the range's numerical boundary)."""
    import numpy as np
    from ..tensor.reported_errors import minuit_reported_errors
    variance = record['poi_inverse_variance']
    sigma = math.sqrt(variance) if math.isfinite(variance) and variance >= 0 else math.nan
    error, status = minuit_reported_errors(np.array([record['parameter_values'][index]]), np.array([sigma]),
                                           np.array([0.]), np.array([float(r_max)]))
    return float(error[0]) if int(status[0]) == 0 else 0.


def _observed(data, asimov, options, r_max):
    """runLimit: the global fits to the data (r from 0.1 rMax) and to the Asimov (from the data's best
    fit, indices included), then the CLs search with conditional fits to both."""
    data.set_global_range(r_max)
    asimov.set_global_range(r_max)
    minimum_data = data.global_minimum()
    record = data.records[-1]
    minimum_asimov = asimov.global_minimum(initial=data.point(),
        indices=data.arrays['binned__discrete_indices'] if data.discrete else None)
    return dict(observed_limit(data, asimov, minimum_data, minimum_asimov,
        max(0., record['parameter_values'][data.index]), r_max, r_error=poi_error(record, data.index, r_max),
        options=options), r_max=r_max)


def run_background_fit(model, poi, *, options=None, discrete_policy='profile', release_compile_cache=False,
                       **settings):
    """The fit of the post-fit Asimov (AsimovUtils::asimovDatasetWithFit): the data model's fit with
    the POI fixed at 0, constrained, RooMultiPdf indices profiled, from the setup's values, with
    ``run_expected_model``'s settings. Its strategy is the command's (``edm_validation``): AsimovUtils sets
    strategy 1 on its CascadeMinimizer, but CascadeMinimizer::improve resets the static strategy to
    --cminDefaultMinimizerStrategy before Migrad runs (CascadeMinimizer.cc:115). Returns its values,
    the chosen indices and the analytic Barlow-Beeston parameters (autoMCStats) at their solution."""
    provenance = validate_data_model(model, poi, discrete_policy=discrete_policy)
    from ..tensor.model import make_profile_values
    profile_names, profile_values = make_profile_values(model)
    profiler = _profiler(model, poi, options or LimitOptions(), compile_kinds=('conditional',),
                         release_compile_cache=release_compile_cache, **settings)
    del model
    if release_compile_cache:
        from ..local import release_compilation_cache
        release_compilation_cache()
    profiler.compile()
    start = time.perf_counter()
    value = profiler(0.)
    import jax
    import numpy as np
    point = profiler.point()

    def values(names, array):
        return dict(zip(names, np.asarray(jax.device_get(array)).tolist(), strict=True)) if names else {}
    return dict(status='fitted', method='AsymptoticLimits', poi=poi, poi_value=0., nll=value,
        values=values(profiler.names, point),
        indices=values(profiler.categories, profiler.arrays.get('binned__discrete_indices')),
        profiles=values(profile_names, profile_values(jax.device_put(point), profiler.arrays) if profile_names else None),
        dataset=provenance, timings={**profiler.timings, 'execution_seconds': time.perf_counter()-start},
        compiler_memory=profiler.compiler_memory, profile_fits=profiler.records, discrete_policy=discrete_policy)
