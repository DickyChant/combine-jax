"""Expected-limit execution on an explicitly prepared background-Asimov artifact."""
import time

from .asymptotic import LimitOptions, expected_limits
from .contracts import validate_expected_model


def run_expected_model(model, poi, *, options=None, r_max=None, max_iterations=10000,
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
    ``all_discrete_combinations`` is --cminRunAllDiscreteCombinations."""
    provenance = validate_expected_model(model, poi, discrete_policy=discrete_policy)
    choices = model.metadata.get('provenance', {}).get('discrete_choices')
    from ..tensor.limit_profile import LimitProfiler
    options = options or LimitOptions()
    profiler = LimitProfiler(model, poi, confidence_level=options.confidence_level,
        r_max=r_max, max_iterations=max_iterations, compiler_memory_limit_gib=compiler_memory_limit_gib,
        release_compile_cache=release_compile_cache, compile_progress=compile_progress,
        fit_progress=fit_progress, defer_compile=True, progress_every=progress_every,
        progress_path=progress_path, minimizer_tolerance=options.minimizer_tolerance,
        discrete_tolerance=discrete_tolerance, edm_validation=edm_validation, minimizer=minimizer,
        seed_method=seed_method, fallback_algorithms=fallback_algorithms,
        all_discrete_combinations=all_discrete_combinations)
    profiler.low_memory = low_memory
    profiler.host_memory_limit_gib = host_memory_limit_gib
    # The runtime passes a temporary model, so these large host arrays can be
    # reclaimed before GPU compilation. Metadata and device inputs stay owned
    # by the profiler; callers that retain their model keep their own ownership.
    del model
    if release_compile_cache:
        from ..local import release_compilation_cache
        release_compilation_cache()
    profiler.compile()
    start = time.perf_counter()
    minimum = profiler.global_minimum()
    result = expected_limits(profiler, minimum, profiler.r_max, options=options)
    from .root_output import audit_crossings
    if any(row['status'] != 'resolved' for row in audit_crossings(result)):
        # Keep the native stepping result unchanged. Two additional conditional
        # fits distinguish a lost nuisance branch from a missing search bracket;
        # neither is silently substituted into a limit or denominator.
        from ..tensor.progress import task
        with task('baseline diagnostic'):
            result['unresolved_baseline_diagnostic'] = profiler.diagnose_global_baseline()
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
