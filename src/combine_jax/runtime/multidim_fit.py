"""Measured ROOT-free MultiDimFit execution on the prepared dataset (generated Asimov or selected)."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time

from .fit import low_memory, verify
from .multidim_options import MAX_GLOBAL_RESTARTS
from .resources import Resources, provenance, save_json, sha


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


def minuit_hesse(hessian):
    """Minuit2's Hesse on the exact second-derivative matrix: (covariance, quality, global correlations).

    MnHesse fails on a second derivative that is not positive ("2nd derivative zero"): no covariance,
    quality 0, written as zeros, as in Combine's fit_mdf after a failed Hesse. A Hessian that is not
    finite or not symmetric is no second-derivative matrix either. Otherwise MnPosDef
    (``minuit_posdef``) multiplies the diagonal by 1 + 0.001 lambda_max - lambda_min when the
    smallest eigenvalue of the correlation form is at most 1e-6 times the largest, and the inverse
    is the covariance: quality 2 (forced positive definite) if it did, else 3
    (Minuit2Minimizer::CovMatrixStatus). The global correlations are MnGlobalCorrelationCoeff's.
    """
    import numpy as np
    from ..tensor.fitting import minuit_posdef
    h = np.asarray(hessian, dtype=np.float64)
    n = len(h)
    if (not np.all(np.isfinite(h)) or not np.all(np.diag(h) > 0)
            or np.max(np.abs(h-h.T), initial=0.) > 1e-8*max(1., np.max(np.abs(h), initial=0.))):
        return np.zeros((n, n)), 0, np.zeros(n)
    fixed, made = minuit_posdef((h+h.T)/2)
    fixed = np.asarray(fixed)
    s = 1/np.sqrt(np.diag(fixed))
    covariance = s[:, None]*np.linalg.inv(s[:, None]*fixed*s[None, :])*s[None, :]
    covariance = (covariance+covariance.T)/2
    product = np.diag(covariance)*np.diag(fixed)
    correlations = np.where((product > 0) & (product < 1), 0., np.sqrt(1-1/np.maximum(product, 1.)))
    return covariance, 2 if bool(made) else 3, correlations


# Minuit2's status after a failed Hesse following Migrad: 100 x 3 from Minuit2Minimizer::Hesse and
# Migrad's 2, whose own Hesse failed at the same point; Combine's fit_mdf holds it.
HESSE_FAILED_STATUS = 302


def save_fit_result(driver, path, intervals=None, robust=False):
    """--saveFitResult: the global fit and Minuit's Hesse of its exact Hessian, for RooFitResult fit_mdf.

    The floating parameters are those of the global Hessian: with profiled RooMultiPdf indices, the
    parameters of the chosen alternatives. The analytic Barlow-Beeston parameters of autoMCStats float
    too, at their solution, as Combine's Hesse runs with the analytic minimization off
    (``MultiDimProfiler.hesse_hessian``). The model's other parameters, such as the shape parameters
    of the alternatives not chosen (flat at the global fit), are constant parameters, with the chosen
    RooMultiPdf indices (``category_names``, ``category_indices``). The covariance,
    its quality and the global correlations are ``minuit_hesse``'s; a Hessian that is no covariance
    gives a lower quality and never stops the run, as Combine writes fit_mdf after a failed Hesse.
    ``intervals`` (name: profile interval, as ``impacts`` gives) are the POIs' crossings, which fit_mdf
    holds as asymmetric errors and range err68 (``minos``) where Combine's Minos (FitterAlgoBase.cc:356-360)
    sets both ends or, failing, neither, and its --robustFit search (``robust``, FitterAlgoBase.cc:390-391)
    puts a side it did not find at the best fit.
    """
    import jax
    import numpy as np
    hesse = driver.hesse_hessian()
    active = hesse['active']
    covariance, quality, correlations = minuit_hesse(jax.device_get(hesse['hessian']))
    point = np.asarray(jax.device_get(driver.global_point))
    constant = np.setdiff1d(np.arange(len(driver.names)), active)
    record = next(r for r in reversed(driver.records) if r.get('kind') == 'global')
    edm = record.get('hessian_edm')
    if edm is None or not np.isfinite(edm):
        edm = record.get('corrected_estimated_edm', float('nan'))
    minos = {}
    for name, interval in (intervals or {}).items():
        ends = [None if interval[side]['status'] == 'unresolved' else interval[side]['value']
                for side in ('lower', 'upper')]
        if robust or None not in ends:
            minos[name] = [interval['center'] if end is None else end for end in ends]
    np.savez(path, names=np.array([driver.names[i] for i in active]+list(driver.profile_names)),
             values=np.concatenate((point[active], hesse['profiles'])), covariance=covariance,
             global_correlations=correlations,
             constant_names=np.array([driver.names[i] for i in constant], dtype=str), constant_values=point[constant],
             category_names=np.array(driver.categories, dtype=str),
             category_indices=np.asarray(jax.device_get(driver.global_indices) if driver.categories else [], dtype=int))
    return dict(npz=str(path), npz_sha256=sha(path), floating_parameters=int(len(active)+len(hesse['profiles'])),
                covariance_quality=quality, status=0 if quality else HESSE_FAILED_STATUS,
                nll=float(driver.global_value), edm=float(edm),
                curvature_status=(driver.curvature_record or {}).get('covariance_status'), minos=minos)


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
    from ..methods.multidim import BelowGlobalMinimum, below_global_allowance
    restarts = report['global_restarts'] = []
    pois = [n for n in pois if n in driver.names]  # not a POI fixed by --floatOtherPOIs 0
    ids = [driver.names.index(n) for n in pois]
    if max_restarts == 0:
        # below_global lists such a fit instead of raising, so run() returns once.
        driver.below_global = report['below_global_minimum'] = []
    while True:
        report['global_values'] = dict(zip(driver.names, jax.device_get(driver.global_point).tolist()))
        try:
            return run()
        except BelowGlobalMinimum as below:
            if len(restarts) == max_restarts:
                raise
            previous, before = driver.global_value, jax.device_get(driver.global_point)
            allowance = below_global_allowance(driver, below.record)
            indices = below.record.get('discrete_indices')
            driver.global_minimum(start=below.values, **(dict(indices=indices) if indices is not None else {}))
            after = jax.device_get(driver.global_point)
            restarts.append(dict(trigger=below.record, previous_global_value=previous,
                                 global_value=driver.global_value,
                                 pois={n: dict(previous=float(before[i]), restarted=float(after[i]))
                                       for n, i in zip(pois, ids)}))
            print('global restart', restarts[-1], flush=True)
            save()
            if driver.global_value > previous-allowance:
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
        from .cpu_threads import idle_cpus
        os.sched_setaffinity(0, idle_cpus(8))
    devices = verify(config['backend'], threads=config.get('cpu_threads'))
    import jax
    import numpy as np
    from ..tensor.bundle import TensorBundle
    from ..tensor.multidim_profile import MultiDimProfiler
    from ..methods.multidim import (tracked_values, scan, impacts, batched_impacts, hesse_impacts, hesse_ranking, adaptive_top_impacts,
                                    default_impact_parameters, DELTA68)
    from ..local import release_compilation_cache
    preparation = json.loads(Path(preparation_path).read_text())
    if preparation['generation']['config'] != config:
        raise ValueError('Generation request differs from the fit request')
    expected_status = ('imported_selected_dataset' if config['run'] == 'selected'
                       else 'imported_nominal_asimov')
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
        # MultiDimFit.cc:201-203: with --saveFitResult the initial fit runs Minos, or the --robustFit
        # search, on each POI of the list; fit_mdf holds the intervals. singles computes them anyway.
        minos_pois = list(scanned) if config['algo'] == 'none' and config.get('save_fit_result') else []
        groups = ([tuple(scanned)] if config['algo'] == 'grid'
                  else [(n,) for n in [*(config['impact_parameters'] or ()), *minos_pois]])
        if config['algo'] != 'grid' and method != 'profile':
            # Batched lanes and Hesse need no conditional executable; a failed
            # lane compiles one on demand for its sequential retry.
            groups = []
        def build(model):
            return MultiDimProfiler(model, conditional_parameters=groups,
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
                fallback_algorithms=config.get('fallback_algorithms', ()),
                max_iterations=config.get('max_iterations', 10000), fit_seconds=config.get('fit_seconds'),
                all_discrete_combinations=config.get('all_discrete_combinations', False),
                progress_every=config.get('progress_every', 0), progress_path=config.get('progress_path', False))
        driver = build(model)
        del model
        generation = preparation['generation']

        def prepare(driver):
            # Concurrent compilations stay within the RSS limit the controller enforces.
            driver.host_memory_limit_gib = config.get('host_memory_limit_gib', 11.)
            driver.low_memory = low_memory(config)
            # Start values of what rows name but the model does not fit (it holds them constant).
            driver.constants = {**(generation.get('saved_nuisances') or {}), **(generation.get('saved_indices') or {}),
                                **(generation.get('fixed_pois') or {})}
            start = generation.get('start_nuisances') or {}
            if driver.profile_names and set(driver.profile_names) <= set(start):
                driver.start_profiles = [start[n] for n in driver.profile_names]
            release_compilation_cache()
            driver.compile()
        prepare(driver)
        begin = time.perf_counter()
        nll0 = generation['native_initial_offset_nll']
        tracked = dict(generation.get('tracked_parameters') or {})

        def interval_delta():
            # Combine's Minos crossing, or the --robustFit threshold.
            return DELTA68 if config['robust_fit'] else preparation['generation']['minos_delta_nll']

        def run_method():
            if config.get('goodness_of_fit'):
                report['rows'] = [dict(tracked_values(driver, driver.global_point, tracked))]
                return
            if config['algo'] in ('none', 'grid'):
                # --algo none has no points: the best-fit row only, as Combine writes it.
                # --saveInactivePOI 1 writes the POIs not scanned at each fit.
                saved = list(generation.get('saved_nuisances') or ())
                if config.get('save_inactive_poi'):
                    saved += [p for p in config['pois'] if p not in scanned]
                report['rows'] = scan(driver, scanned, config['points'], nll0=nll0, saved=saved,
                                      categories=list(generation.get('saved_indices') or ()),
                                      other_floating=len(config['pois'])-len(scanned)
                                      if config.get('float_other_pois') else 0, tracked=tracked,
                                      fit_records=config.get('fit_records', False),
                                      deadline=config.get('scan_deadline'))
                if minos_pois:
                    report['poi_intervals'] = {p: impacts(driver, p, [p], nll0=nll0, delta_nll=interval_delta(),
                                                          search=config['robust_fit'])[p]['interval']
                                               for p in minos_pois}
                return
            delta = interval_delta()
            poi = config['poi']
            parameters = config['impact_parameters']
            if parameters is None:
                parameters, skipped = default_impact_parameters(driver, poi)
                report.update(impact_parameters=parameters, impact_parameters_skipped=skipped)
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

        def run_dataset():
            driver.global_minimum()
            with_global_restarts(driver, run_method,
                                 config['pois'] if config['algo'] in ('none', 'grid') else [config['poi']],
                                 report, save, max_restarts=config.get('global_restarts', MAX_GLOBAL_RESTARTS))
        datasets = preparation.get('toys') or [dict(toy=None)]
        numbered = datasets[0]['toy'] is not None
        rows, summaries, restarted, skipped_points = [], [], [], []
        first = driver
        for dataset in datasets:
            i = dataset['toy']
            if i is not None and i > 1:
                changes = Path(dataset['path'])
                if sha(changes if changes.is_file() else changes/'arrays.npz') != dataset['sha256']:
                    raise ValueError(f'Toy {i}: checksum mismatch')
                if dataset['own_layout']:
                    print(f'toy {i}: a layout of its own, compiled separately', flush=True)
                    driver = build(TensorBundle.load(changes))
                    driver.records, driver.constants = first.records, first.constants
                    prepare(driver)
                else:
                    driver = first
                    with np.load(changes, allow_pickle=False) as arrays:
                        driver.load_data({n: a for n, a in arrays.items() if not n.startswith('parameter_info__')})
                nll0 = generation['toy_initial_offset_nll'][i-1]
            tracked.update({n: v for n, v in dataset.get('constants', {}).items() if n in tracked})
            begun, before = time.perf_counter(), len(driver.records)
            summary = dict(toy=i, nll0=nll0)
            try:
                run_dataset()
            except RuntimeError as error:
                # As Combine, a toy whose fit fails has no entry, and the others go on.
                if not numbered or not driver.records or driver.records[-1]['status'] == 0:
                    raise
                for record in driver.records[before:]:
                    record['toy_skipped'] = i
                summaries.append(dict(summary, status='failed', error=repr(error)))
                print(f'toy {i}: fit failed, no entry', flush=True)
                save()
                continue
            for record in driver.records[before:]:
                record.update(toy=i) if numbered else None
            skipped_points += [dict(parameters=p, **({'toy': i} if numbered else {}))
                               for p in getattr(driver, 'skipped_points', ())]
            summary.update(status='complete', nll=driver.global_value, seconds=time.perf_counter()-begun)
            if config.get('goodness_of_fit'):
                saturated = dataset['saturated']
                statistic = 2*(driver.global_value-saturated['value'])
                summary.update(saturated_nll=saturated['value'], statistic=statistic)
                found = [dict(limit=statistic, **({'tracked': report['rows'][0]['tracked']} if tracked else {}),
                              toy=i if numbered else config.get('toys') or 0)]
            else:
                found = [dict(row, toy=i) if numbered else row for row in report.get('rows', ())]
            rows += found
            restarted += [dict(r, toy=i) if numbered else r for r in report['global_restarts']]
            summaries.append(summary)
            report.update(toys=summaries) if numbered or config.get('goodness_of_fit') else None
            save()
        if 'rows' in report:
            report['rows'] = rows
        report['global_restarts'] = restarted
        if not rows and numbered:
            raise RuntimeError('No toy fit converged')
        if config.get('save_workspace'):
            # What the snapshot holds beside the fitted parameters: the solved autoMCStats parameters and
            # the chosen RooMultiPdf indices.
            report['global_profiles'] = driver.profile_values(driver.global_point) if driver.profile_names else {}
            report['global_indices'] = (dict(zip(driver.categories, np.asarray(
                jax.device_get(driver.global_indices)).astype(int).tolist(), strict=True)) if driver.categories else {})
        if config.get('save_fit_result'):
            # The POIs' intervals, as Combine's Minos or --robustFit search sets them in fit_mdf.
            intervals = ({n: r['interval'] for n, r in report['impact_results'].items()}
                         if config['algo'] == 'singles' else report.get('poi_intervals'))
            report['fit_result'] = save_fit_result(driver, Path(output).with_name('fit_result.npz'), intervals,
                                                   robust=config['robust_fit'])
            save()
        # Fits abandoned by an unresolved interval side (reported at the range edge, as Combine's
        # robust search does) are listed, not counted as a failed run.
        unresolved = sorted({(r['unresolved_search'], r.get('kind')) for r in driver.records if r.get('unresolved_search')})
        report.update(status='complete',
            all_fits_converged=all(r['status'] == 0 or r.get('unresolved_search') or r.get('rescued_by_fallback')
                                   or r.get('toy_skipped') or r.get('grid_point_skipped')
                                   for r in driver.records),
            nonconverged_points=skipped_points,
            points_not_started=[dict(parameters=p) for p in getattr(driver, 'points_not_started', ())],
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
