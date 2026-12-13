"""Measured ROOT-free MultiDimFit execution on the prepared dataset (generated Asimov or selected)."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time

from .fit import verify
from .resources import Resources, provenance, save_json, sha

# Global refits allowed after conditional fits that went below the global fit.
MAX_GLOBAL_RESTARTS = 3


def resolve_impact_method(driver, config):
    """The impact method to run, and why the default fell back to profile (else None).

    The default (auto) batched method seeds its lanes from the global
    covariance, or from its saddle-free form when the Hessian has nonpositive
    eigenvalues; without either it falls back to Combine's sequential
    procedure, compiling the conditional executable it then needs. An explicit
    method is never changed.
    """
    method = config.get('impact_method', 'profile')
    if method != 'batched' or not config.get('impact_method_default'):
        return method, None
    try:
        driver.global_covariance(saddle_free=True)
    except RuntimeError as exc:
        driver.ensure_conditional(1)
        return 'profile', str(exc)
    return method, None


def save_fit_result(driver, path):
    """--saveFitResult: the global fit's floating values and Hesse covariance for RooFitResult fit_mdf.

    The covariance is the inverse exact Hessian at the global minimum (covariance quality 3, Minuit's
    "full, accurate"). A Hessian with nonpositive eigenvalues gives the saddle-free covariance (their
    absolute values), recorded as quality 2, Minuit's "forced positive definite". Parameters frozen
    in the fit are the constant parameters.
    """
    import jax
    import numpy as np
    curvature = driver.global_covariance(saddle_free=True)
    free = np.asarray(jax.device_get(curvature['free']))
    point = np.asarray(jax.device_get(driver.global_point))
    covariance = np.asarray(jax.device_get(curvature['covariance']), dtype=np.float64)
    constant = np.setdiff1d(np.arange(len(driver.names)), free)
    record = next(r for r in reversed(driver.records) if r.get('kind') == 'global')
    edm = record.get('hessian_edm')
    if edm is None or not np.isfinite(edm):
        edm = record.get('corrected_estimated_edm', float('nan'))
    np.savez(path, names=np.array([driver.names[i] for i in free]), values=point[free], covariance=covariance,
             constant_names=np.array([driver.names[i] for i in constant], dtype=str), constant_values=point[constant])
    return dict(npz=str(path), npz_sha256=sha(path), floating_parameters=int(len(free)),
                covariance_quality=2 if curvature['saddle_free'] else 3, nll=float(driver.global_value),
                edm=float(edm), curvature_status=(driver.curvature_record or {}).get('covariance_status'))


def with_global_restarts(driver, run, pois, report, save=lambda: None, max_restarts=MAX_GLOBAL_RESTARTS):
    """``run()``, refitting globally whenever a conditional fit goes below the global fit.

    Such a fit means the global fit stopped short of the minimum (e.g. in a
    flat or multimodal direction), so nothing measured from it may be
    reported. The global fit restarts from that conditional fit's point and
    ``run`` starts again. Each restart, with the POIs before and after, is
    listed in report['global_restarts']. With ``max_restarts`` 0
    (--jax-global-restarts 0) nothing restarts: as in Combine, such a point is
    written as it is, and listed in report['below_global_minimum'].
    """
    import jax
    from ..methods.multidim import BelowGlobalMinimum, BELOW_GLOBAL_TOLERANCE
    restarts = report['global_restarts'] = []
    pois = [n for n in pois if n in driver.names]  # not a POI fixed by --floatOtherPOIs 0
    ids = [driver.names.index(n) for n in pois]
    if max_restarts == 0:
        driver.below_global = report['below_global_minimum'] = []
        report['global_values'] = dict(zip(driver.names, jax.device_get(driver.global_point).tolist()))
        return run()
    while True:
        report['global_values'] = dict(zip(driver.names, jax.device_get(driver.global_point).tolist()))
        try:
            return run()
        except BelowGlobalMinimum as below:
            if len(restarts) == max_restarts:
                raise
            previous, before = driver.global_value, jax.device_get(driver.global_point)
            driver.global_minimum(start=below.values)
            after = jax.device_get(driver.global_point)
            restarts.append(dict(trigger=below.record, previous_global_value=previous,
                                 global_value=driver.global_value,
                                 pois={n: dict(previous=float(before[i]), restarted=float(after[i]))
                                       for n, i in zip(pois, ids)}))
            print('global restart', restarts[-1], flush=True)
            save()
            if driver.global_value > previous-BELOW_GLOBAL_TOLERANCE:
                raise RuntimeError('A global restart from a lower conditional fit did not lower the '
                                   'global minimum: '+repr(restarts[-1])) from below


def main(request_path, preparation_path, output):
    started = time.perf_counter()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stack = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (stack[1], stack[1]))
    config = json.loads(Path(request_path).read_text())
    if config['method'] != 'MultiDimFit' or config['run'] not in ('expected', 'selected'):
        raise ValueError('Explicit Asimov or selected-dataset MultiDimFit request required')
    if config['backend'] == 'gpu':
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    devices = verify(config['backend'], threads=config.get('cpu_threads'))
    import jax
    from ..tensor.bundle import TensorBundle
    from ..tensor.multidim_profile import MultiDimProfiler
    from ..methods.multidim import (scan, impacts, batched_impacts, hesse_impacts, hesse_ranking, adaptive_top_impacts,
                                    floating_parameters, skipped_parameters, DELTA68)
    from ..local import release_compilation_cache
    preparation = json.loads(Path(preparation_path).read_text())
    if preparation['generation']['config'] != config:
        raise ValueError('Generation request differs from the fit request')
    expected_status = ('imported_native_v10_selected_dataset' if config['run'] == 'selected'
                       else 'imported_native_v10_nominal_asimov')
    if preparation['status'] != expected_status:
        raise ValueError('Expected a '+expected_status+' preparation')
    path = Path(preparation['model'])
    for name, checksum in preparation['model_sha256'].items():
        if sha(path/name) != checksum:
            raise ValueError('Model checksum mismatch: '+name)
    model = TensorBundle.load(path)
    if model.metadata['multidim_asimov']['dataset_identity'] != preparation['dataset']['identity']:
        raise ValueError('Asimov dataset identity mismatch')
    monitor = Resources(config['backend'] == 'gpu', output,
        rss_limit_mib=config.get('host_memory_limit_gib',11.)*1024)
    report = dict(provenance(), status='running', config=config, preparation=preparation,
        devices=[dict(platform=d.platform, kind=d.device_kind) for d in devices],
        versions={n: version(n) for n in ('jax', 'jaxlib', 'numpy', 'scipy')},
        profiles=[], jax_allocator_samples=[], float64=True, static_guard_gib=config['static_guard_gib'],
        gradient_policy='structural', curvature_linearization='reuse',
        curvature_column_batch_size=config.get('hessian_batch', 1))
    if config['backend'] == 'gpu':
        report['versions']['jax-cuda12-plugin'] = version('jax-cuda12-plugin')
    def save():
        report['resources'] = monitor.snapshot()
        save_json(output, report)
    def compile_progress(name, stage, timings, memory):
        monitor.stage = name+'_'+stage
        report.update(timings=timings, compiler_memory=memory)
        print('compile', name, stage, flush=True)
        save()
    def fit_progress(record):
        monitor.stage = 'profiles'
        report['profiles'].append(record)
        report['jax_allocator_samples'].append(devices[0].memory_stats())
        save()
    driver = None
    try:
        method = config.get('impact_method', 'profile')
        # The POIs -P names for grid and none (all by default); the others float or are constant.
        scanned = config.get('scan_pois') or config['pois']
        groups = ([tuple(scanned)] if config['algo'] == 'grid'
                  else [(n,) for n in config['impact_parameters'] or ()])
        if config['algo'] != 'grid' and method != 'profile':
            # Batched lanes and Hesse need no conditional executable; a failed
            # lane compiles one on demand for its sequential retry.
            groups = []
        driver = MultiDimProfiler(model, conditional_parameters=groups,
            compiler_memory_limit_gib=config['static_guard_gib'], defer_compile=True,
            edm_validation=config['edm_validation'],
            global_edm_validation=config.get('global_edm_validation'),
            compile_progress=compile_progress, fit_progress=fit_progress,
            hessian_batch_size=config.get('hessian_batch', 1),
            # Migrad's seed takes 2n NLL evaluations; batch them as wide as the Hessian columns.
            seed_batch_size=config.get('hessian_batch', 1),
            minimizer_tolerance=config.get('minimizer_tolerance', .1),
            discrete_tolerance=config.get('discrete_tolerance', .001), minimizer=config.get('minimizer', 'bfgs'),
            seed_method=config.get('seed_method', 'direct'),
            progress_every=config.get('progress_every', 0), progress_path=config.get('progress_path', False))
        del model
        # Concurrent compilations stay within the RSS limit the controller enforces.
        driver.host_memory_limit_gib = config.get('host_memory_limit_gib', 11.)
        generation = preparation['generation']
        # Start values of what rows name but the model does not fit (it holds them constant).
        driver.constants = {**(generation.get('saved_nuisances') or {}), **(generation.get('saved_indices') or {}),
                            **(generation.get('fixed_pois') or {})}
        release_compilation_cache()
        driver.compile()
        begin = time.perf_counter()
        driver.global_minimum()
        nll0 = preparation['generation']['native_initial_offset_nll']

        def run_method():
            if config['algo'] in ('none', 'grid'):
                # --algo none has no points: the best-fit row only, as Combine writes it.
                # --saveInactivePOI 1 writes the POIs not scanned at each fit.
                saved = list(generation.get('saved_nuisances') or ())
                if config.get('save_inactive_poi'):
                    saved += [p for p in config['pois'] if p not in scanned]
                report['rows'] = scan(driver, scanned, config['points'], nll0=nll0, saved=saved,
                                      categories=list(generation.get('saved_indices') or ()),
                                      other_floating=len(config['pois'])-len(scanned)
                                      if config.get('float_other_pois') else 0)
                return
            delta = DELTA68 if config['robust_fit'] else preparation['generation']['minos_delta_nll']
            if delta is None:
                raise NotImplementedError('Native Minos error definition has not been audited for this PDF type')
            poi = config['poi']
            parameters = config['impact_parameters']
            if parameters is None:
                parameters = floating_parameters(driver, poi)
                report.update(impact_parameters=parameters, impact_parameters_skipped=skipped_parameters(driver))
                if report['impact_parameters_skipped']:
                    print('batch-impacts skips', len(report['impact_parameters_skipped']),
                          'RooMultiPdf shape parameters; see impact_parameters_skipped', flush=True)
            ranking = None
            if config.get('impact_top'):
                # Rank every parameter by its Hesse impact; the chosen method then runs on the leaders.
                ranked, ranking = hesse_ranking(driver, poi, parameters, nll0=nll0, delta_nll=delta)
                report.update(hesse_impact_results=ranked, impact_ranking=ranking)
                save()
            method, fallback = resolve_impact_method(driver, config)
            if fallback:
                print(f'impact method profile: {fallback}', flush=True)
                report['impact_method_fallback'] = fallback
            chunk = config.get('impact_top_chunk') or (config.get('impact_top') or 0)+1

            def run(names):
                if method == 'hesse':
                    return hesse_impacts(driver, poi, names, nll0=nll0, delta_nll=delta)
                if method == 'batched':
                    # Every --jax-impact-top call is padded to one lane count: one executable.
                    width = getattr(driver, 'impact_batch_size', None) or config['impact_batch']
                    output = batched_impacts(driver, poi, names, nll0=nll0, delta_nll=delta, batch_size=width,
                                             search=config['robust_fit'],
                                             lane_count=2*chunk if ranking is not None else None)
                    report.update(impact_batch_used=driver.impact_batch_size, failed_lanes=driver.failed_lanes,
                                  impact_seed_covariance=driver.impact_seed_covariance)
                    return output
                return impacts(driver, poi, names, nll0=nll0, delta_nll=delta, search=config['robust_fit'])
            if ranking is None:
                result = run(parameters)
            else:
                def progress(state):
                    report['impact_top'] = state
                    save()
                result, report['impact_top'] = adaptive_top_impacts(
                    run, poi, ranking, config['impact_top'], chunk=chunk,
                    max_parameters=config.get('impact_top_max') or 10*config['impact_top'],
                    ratio_floor=config.get('impact_top_ratio') or 3.5, progress=progress)
                report['impact_parameters_fitted'] = list(result)
            if driver.curvature_record:
                report['global_curvature'] = driver.curvature_record
            report.update(impact_results=result, impact_method=method)
            if config['algo'] != 'batch-impacts':
                report['rows'] = next(iter(result.values()))['rows']

        with_global_restarts(driver, run_method,
                             config['pois'] if config['algo'] in ('none', 'grid') else [config['poi']],
                             report, save, max_restarts=config.get('global_restarts', MAX_GLOBAL_RESTARTS))
        if config.get('save_fit_result'):
            report['fit_result'] = save_fit_result(driver, Path(output).with_name('fit_result.npz'))
            save()
        # Fits abandoned by an unresolved interval side (reported at the range edge, as Combine's
        # robust search does) are listed, not counted as a failed run.
        unresolved = sorted({(r['unresolved_search'], r.get('kind')) for r in driver.records if r.get('unresolved_search')})
        report.update(status='complete',
            all_fits_converged=all(r['status'] == 0 or r.get('unresolved_search') for r in driver.records),
            unresolved_searches=[dict(parameter=p, kind=k) for p, k in unresolved],
            unresolved_intervals=[dict(parameter=n, side=side, reason=res['interval'][side].get('reason'))
                                  for n, res in (report.get('impact_results') or {}).items()
                                  for side in ('lower', 'upper') if res['interval'][side]['status'] == 'unresolved'],
            execution_wall_seconds=time.perf_counter()-begin)
    except BaseException as exc:
        report.update(status='failed', error=repr(exc), all_fits_converged=False)
        raise
    finally:
        if driver is not None:
            report.update(timings=driver.timings, compiler_memory=driver.compiler_memory,
                          seed_batch_size_used=driver.seed_batch_size, seed=driver.seed_report,
                          gradient_policy=driver.gradient_policy,
                          curvature_linearization=driver.curvature_linearization)
            if driver.curvature_record:  # also when the covariance failed: it holds the diagnosis
                report['global_curvature'] = driver.curvature_record
        monitor.close()
        report.update(process_seconds=time.perf_counter()-started,
            jax_allocator_final=devices[0].memory_stats(), root_imported='ROOT' in sys.modules)
        save()


if __name__ == '__main__':
    main(*sys.argv[1:])
