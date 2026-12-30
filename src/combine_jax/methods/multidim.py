"""Grid scans and profile-error impacts over a converged profile-fit driver."""
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import chdtrc, chdtri


DELTA68 = .5*float(chdtri(1, .32))
# A conditional fit this far below the global fit means the global fit missed the minimum.
BELOW_GLOBAL_TOLERANCE = .01


def below_global_allowance(driver, record):
    """How far below the global fit a conditional fit may end before the global fit restarts from it.

    At other RooMultiPdf choices the global fit is in a local minimum of the short-combination
    search, which moves one index at a time and stops once a pass gains less than
    --cminDiscreteMinTol: any larger difference counts. At the same choices, BELOW_GLOBAL_TOLERANCE.
    """
    chosen = record.get('discrete_indices')
    here = getattr(driver, 'global_indices', None)
    if chosen is None or here is None or np.array_equal(np.asarray(chosen), np.asarray(here)):
        return BELOW_GLOBAL_TOLERANCE
    return min(BELOW_GLOBAL_TOLERANCE, getattr(driver, 'discrete_tolerance', BELOW_GLOBAL_TOLERANCE))


class BelowGlobalMinimum(RuntimeError):
    """A conditional fit ended below the global fit by more than ``below_global_allowance``.

    ``values`` is that fit's full parameter vector: the MultiDimFit runtime
    restarts the global fit from it (``MultiDimProfiler.global_minimum``)
    and reruns the method, instead of reporting results about a point that
    is not the minimum.
    """

    def __init__(self, record, values):
        super().__init__('Conditional fit improves global baseline by more than the allowance: '+repr(record))
        self.record, self.values = record, values


def below_global(driver, record, values):
    """A conditional fit below the global fit by more than ``below_global_allowance``.

    Raises BelowGlobalMinimum, for the runtime's global restart; or, when
    ``driver.below_global`` is a list (--jax-global-restarts 0), lists the
    fit there and returns, so that the point is written as it is, as Combine
    writes it.
    """
    if driver.below_global is None:
        raise BelowGlobalMinimum(record, values)
    # A batched lane's record has its delta_nll (and the fixed parameter value as 'value').
    driver.below_global.append(dict(record, delta_nll=record.get('delta_nll', record['value']-driver.global_value)))


def grid_points(pois, ranges, counts, first=0, last=None, *, align_edges=True):
    """Combine's grid, with the last axis varying fastest.

    alignEdges=1 puts the end points on the range edges; alignEdges=0 (Combine's
    default) puts each point at the centre of one of `count` equal intervals.
    """
    if not pois or len(set(pois)) != len(pois) or len(counts) != len(pois):
        raise ValueError('Distinct grid POIs and one count per axis are required')
    axes = []
    for name, count in zip(pois, counts, strict=True):
        if name not in ranges or type(count) is not int or count < (2 if align_edges else 1):
            raise ValueError('Each grid axis requires bounds and enough points')
        lo, hi = ranges[name]
        if not math.isfinite(lo+hi) or lo >= hi:
            raise ValueError('Grid bounds must be finite and increasing')
        if align_edges:
            axes.append(np.linspace(lo, hi, count))
        else:
            axes.append(lo + (np.arange(count)+.5)*((hi-lo)/count))
    size = math.prod(counts)
    last = size-1 if last is None else last
    if not 0 <= first <= last < size:
        raise ValueError('Invalid first/last grid point')
    return [dict(zip(pois, (float(axes[d][i]) for d, i in
        enumerate(np.unravel_index(index, tuple(counts)))), strict=True))
        for index in range(first, last+1)]


def tracked_values(driver, point, tracked):
    """--trackParameters at the fit ``point``: ``tracked`` (name: value before the fits) with the
    parameters the fit moved, fitted or solved (autoMCStats)."""
    if not tracked:
        return {}
    moved = [n for n in tracked if n in driver.names or n in driver.profile_names]
    return dict(tracked=dict(tracked, **parameter_values(driver, point, moved)))


def fit_summary(records):
    """A row's fit, for --jax-save-fit-records: the records of its attempts, the last one the fit kept."""
    last = records[-1]
    return dict(fit=dict(status=int(last['status']), iterations=int(sum(r.get('iteration', 0) for r in records)),
                         edm=float(last.get('corrected_estimated_edm', float('nan'))),
                         seconds=float(sum(r.get('execution_seconds', 0.) for r in records)),
                         attempts=len(records)))


def scan(driver, pois, points, *, nll0, saved=(), categories=(), other_floating=0, tracked=None,
         fit_records=False, deadline=None):
    """Standard best-fit and grid rows; never silently clip a negative deltaNLL.

    ``pois`` are the scanned POIs. Every row also writes the parameters
    ``saved`` (--saveSpecifiedNuis, the POIs not scanned with --saveInactivePOI)
    at its own fit, and the RooCategory indices ``categories``
    (--saveSpecifiedIndex) as ``indices``. A point whose fit does not converge has no row, as in
    Combine, and is listed in ``driver.skipped_points``. ``fit_records`` adds each row's ``fit``
    (``fit_summary``; the best-fit row's is the last global fit). quantileExpected counts the scanned POIs and the
    ``other_floating`` POIs that float in every fit (MultiDimFit's n + nOtherFloatingPoi_).
    With a ``deadline`` (time.time(), --jax-max-scan-seconds) no point starts that would end after it, judged by
    the longest point so far; the points left are in ``driver.points_not_started``.
    """
    from ..tensor.multidim_profile import NonconvergedFit
    if driver.global_point is None:
        driver.global_minimum()
    baseline = driver.global_value
    common = dict(nll0=float(nll0), nll=baseline-driver.initial_nll)

    def indices(choices):
        return dict(indices=category_values(driver, choices, categories)) if categories else {}
    rows = [dict(parameters=parameter_values(driver, driver.global_point, [*pois, *saved]),
                 deltaNLL=0., quantile=-1., **common, **indices(driver.global_indices),
                 **tracked_values(driver, driver.global_point, tracked))]
    if fit_records:
        rows[0].update(fit_summary([r for r in driver.records if r.get('kind') == 'global'][-1:]
                                   or [dict(status=0)]))
    driver.skipped_points, driver.points_not_started = [], []
    longest, begun = 0., time.time()
    for i, point in enumerate(points):
        if set(point) != set(pois):
            raise ValueError('Every scan point must fix exactly the requested POIs')
        now = time.time()
        longest, begun = max(longest, now-begun), now
        if deadline is not None and now+longest > deadline:
            driver.points_not_started = list(points[i:])
            break
        first = len(driver.records)
        try:
            values, record = driver.profile(point)
        except NonconvergedFit:
            # MultiDimFit::doGrid commits a point only if its minimization succeeded: no row, and
            # the grid goes on. The point's failed fits are marked and it is listed in the report.
            for failed in driver.records[first:]:
                failed['grid_point_skipped'] = True
            driver.skipped_points.append(dict(point))
            print('grid point', point, 'did not converge: no row, as in Combine', flush=True)
            continue
        delta = record['value']-baseline
        if delta < -below_global_allowance(driver, record):
            below_global(driver, record, values)
        rows.append(dict(parameters={**point, **parameter_values(driver, values, saved)}, deltaNLL=delta,
                         quantile=float(chdtrc(len(pois)+other_floating, max(0., 2*delta))), **common,
                         **indices(record.get('discrete_indices')), **tracked_values(driver, values, tracked),
                         **(fit_summary(driver.records[first:]) if fit_records else {})))
    return rows


def interval(driver, name, *, delta_nll=.5, relative_accuracy=1e-5, absolute_accuracy=1e-6, search=True):
    """Profile interval (native Minos/robustFit Up, not a Hessian surrogate).

    Bracket each side from the global estimate, respecting the imported bounds.
    Every conditional fit uses the same global start. Boundary truncation is
    explicit. A side whose search fails (a conditional fit that does not
    converge, e.g. from a NaN start, or no bracket) is 'unresolved': it reports
    the range edge, as Combine's robust search does, with the reason. Brent's method supplies a numerical crossing; its path differs
    from Minos/robustFit and must be validated against native interval outputs. ``search`` False keeps
    the global RooMultiPdf choices in every fit (Combine's Minos); True searches them (--robustFit 1).
    """
    if driver.global_point is None:
        driver.global_minimum()
    i = driver.names.index(name)
    center = float(driver.global_point[i])
    info = driver.info.arrays
    scale = float(info['error'][i])
    if scale <= 0:
        scale = .1*max(1., abs(center))
    if not math.isfinite(delta_nll) or delta_nll <= 0:
        raise ValueError('Positive finite interval threshold required')
    target = driver.global_value+delta_nll
    trace = []
    def evaluate(value):
        values, record = driver.profile({name: float(value)}, search=search)
        if record['value'] < driver.global_value-below_global_allowance(driver, record):
            below_global(driver, record, values)
        trace.append(dict(value=float(value), nll=record['value'], record=len(driver.records)-1))
        return record['value']-target
    ends = []
    for direction, bound in [(-1, float(info['lower'][i])), (1, float(info['upper'][i]))]:
        if center == bound:
            ends.append(dict(value=center, status='at_bound', delta_nll=0.))
            continue
        first = len(driver.records)
        try:
            ends.append(_interval_end(evaluate, center, bound, direction, scale, delta_nll,
                                      absolute_accuracy, relative_accuracy, name))
        except (BelowGlobalMinimum, NotImplementedError):
            # A parameter no conditional fit can fix is refused, not an unresolved side.
            raise
        except RuntimeError as exc:
            # As Combine's robust search ("No valid low-error found, will report difference to
            # minimum of range"): this side reports the range edge, and the reason is kept. Its
            # failed fits are marked, so they do not count as a failed run (``unresolved_search``).
            for record in driver.records[first:]:
                if record.get('status') != 0:
                    record['unresolved_search'] = name
            ends.append(dict(value=bound, status='unresolved', delta_nll=float('nan'), reason=str(exc)[:500]))
    return dict(parameter=name, center=center, lower=ends[0], upper=ends[1],
                delta_nll=delta_nll, trace=trace, algorithm='brentq_profile',
                absolute_accuracy=absolute_accuracy, relative_accuracy=relative_accuracy)


def _interval_end(evaluate, center, bound, direction, scale, delta_nll, absolute_accuracy, relative_accuracy, name):
    """One side of ``interval``: bracket by doubling steps from ``scale``, then Brent's root."""
    step = scale
    for _ in range(60):
        edge = min(center+step, bound) if direction > 0 else max(center-step, bound)
        value = evaluate(edge)
        if value >= 0:
            lo, hi = sorted([center, edge])
            def crossing(x):
                return -delta_nll if x == center else evaluate(x)
            root = float(brentq(crossing, lo, hi, xtol=absolute_accuracy,
                               rtol=relative_accuracy, maxiter=100))
            residual = evaluate(root)
            if abs(residual) > .005:
                raise RuntimeError('Profile interval crossing is unresolved: '+str(residual))
            return dict(value=root, status='crossing', delta_nll=residual+delta_nll)
        if edge == bound:
            return dict(value=edge, status='bound_truncated', delta_nll=value+delta_nll)
        step *= 2
    raise RuntimeError('Could not bracket profile interval for '+name)


IMPACT_METHODS = ('profile', 'batched', 'hesse')


def parameter_values(driver, point, names):
    """``names``' values in the fit vector ``point``. An analytic Barlow-Beeston
    parameter (autoMCStats) takes its solution at ``point``, as Combine's
    CMSHistErrorPropagator sets it. A parameter the model holds constant, such
    as a POI fixed by --floatOtherPOIs 0, has its value in ``driver.constants``."""
    profiles = driver.profile_values(point) if set(names) & set(driver.profile_names) else {}
    point = np.asarray(point)
    values = {}
    for n in names:
        if n in driver.names:
            values[n] = float(point[driver.names.index(n)])
        elif n in profiles:
            values[n] = profiles[n]
        elif n in driver.constants:
            values[n] = float(driver.constants[n])
        else:
            raise ValueError('Not a model parameter: '+n)
    return values


def category_values(driver, choices, names):
    """RooCategory indices ``names`` at a fit whose profiled choices are ``choices``
    (ordered as ``driver.categories``); an index the model does not profile has
    its value in ``driver.constants``."""
    profiled = list(driver.categories)
    choices = [] if choices is None else np.asarray(choices).tolist()
    constants = driver.constants
    values = {}
    for n in names:
        if n in profiled:
            values[n] = int(choices[profiled.index(n)])
        elif n in constants:
            values[n] = int(constants[n])
        else:
            raise ValueError('Not a RooCategory of the model: '+n)
    return values


def impact_rows(driver, poi, name, lower, upper, *, nll0):
    """The global row, then the parameter vectors at the lower and upper interval ends."""
    names = [poi] if name == poi else [poi, name]
    common = dict(nll0=float(nll0), nll=driver.global_value-driver.initial_nll)
    rows = [dict(parameters=parameter_values(driver, driver.global_point, names), deltaNLL=0., quantile=-1., **common)]
    for point, quantile in [(lower, -.32 if name == poi else .32), (upper, .32)]:
        # Native doSingles/doImpact never assign deltaNLL_ after the global
        # row. Keep the actual profile NLL in the receipt, not this branch.
        rows.append(dict(parameters=parameter_values(driver, point, names), deltaNLL=0., quantile=quantile, **common))
    return rows


def profile_impact(driver, poi, name, *, nll0, delta_nll=.5, search=True):
    """One impact from the sequential profile interval and two more conditional fits.

    The two edge fits always search the RooMultiPdf choices (Combine's doImpact); the interval's
    fits do with ``search`` (--robustFit 1), else they keep the global choices (Minos).
    """
    error = interval(driver, name, delta_nll=delta_nll, search=search)

    def end(side):
        if error[side]['status'] == 'unresolved':
            # No conditional fit at the range edge (the search failed there): the global point
            # with this parameter at the edge, so its rows report the edge and no POI shift.
            point = np.array(driver.global_point)
            point[driver.names.index(name)] = error[side]['value']
            return point
        return driver.profile({name: error[side]['value']})[0]
    return dict(rows=impact_rows(driver, poi, name, end('lower'), end('upper'), nll0=nll0), interval=error)


def _start(driver, parameters):
    if len(set(parameters)) != len(parameters):
        raise ValueError('Duplicate impact parameters')
    if driver.global_point is None:
        driver.global_minimum()


def impacts(driver, poi, parameters, *, nll0, delta_nll=.5, search=True):
    """Many nuisance impacts sharing one global and one conditional executable."""
    _start(driver, parameters)
    return {name: profile_impact(driver, poi, name, nll0=nll0, delta_nll=delta_nll, search=search)
            for name in parameters}


def hesse_impacts(driver, poi, parameters, *, nll0, delta_nll=.5, saddle_free=False):
    """Impacts from the global covariance, as combineTool -M Impacts --approx hesse.

    No conditional fits run. Each parameter's interval is theta_i +-
    sqrt(2 delta_nll) sigma_i, cut at its bounds, and the POI moves along
    the linear response C[poi, i] / C[i, i]. This is exact only when the NLL
    is quadratic: asymmetric lnN, low counts, bounds and discrete choices make
    the profile impacts differ. With profiled RooMultiPdf choices the
    covariance is taken at the global choices, which every point keeps.
    ``saddle_free`` accepts the saddle-free covariance of a Hessian that is
    not positive definite (``MultiDimProfiler.global_covariance``); each
    interval then says so in its algorithm.
    """
    _start(driver, parameters)
    curvature = driver.global_covariance(saddle_free=saddle_free)
    algorithm = 'hesse_saddle_free_covariance' if curvature['saddle_free'] else 'hesse_covariance'
    covariance = np.asarray(curvature['covariance'])
    free = [int(i) for i in curvature['free']]
    center = np.asarray(driver.global_point)
    lower, upper = driver.info.arrays['lower'], driver.info.arrays['upper']
    choices = ({'discrete_indices': np.asarray(driver.global_indices).tolist()}
               if getattr(driver, 'discrete', False) else {})
    output = {}
    for name in parameters:
        i = driver.names.index(name)
        if i not in free:
            raise ValueError('Impact parameter is not free in the global fit: '+name)
        slot = free.index(i)
        variance = covariance[slot, slot]
        response = np.zeros_like(center)
        response[free] = covariance[:, slot]/variance
        width = math.sqrt(2*delta_nll*variance)
        ends, points = {}, []
        for side, sign, bound in [('lower', -1, lower[i]), ('upper', 1, upper[i])]:
            target = center[i]+sign*width
            value = min(max(target, lower[i]), upper[i])
            status = 'at_bound' if center[i] == bound else 'bound_truncated' if value != target else 'hesse'
            shift = value-center[i]
            ends[side] = dict(value=float(value), status=status, delta_nll=float(.5*shift**2/variance))
            points.append(center+response*shift)
        output[name] = dict(rows=impact_rows(driver, poi, name, *points, nll0=nll0),
                            interval=dict(parameter=name, center=float(center[i]), lower=ends['lower'],
                                          upper=ends['upper'], delta_nll=delta_nll,
                                          sigma=math.sqrt(variance), algorithm=algorithm, **choices))
    return output


# Why batch-impacts without -P leaves a floating parameter out (``default_impact_parameters``).
DISCRETE_SHAPE = ('shape parameter of RooMultiPdf alternatives: a conditional fit cannot fix it while the '
                  'indices are profiled')


def default_impact_parameters(driver, poi):
    """batch-impacts without -P: ``(parameters, skipped)``. The parameters are the POI, then every other
    parameter left floating in the global fit (combineTool's default set). Shape parameters of profiled
    RooMultiPdf alternatives (``driver.union``) are skipped, with the reason, since a conditional fit
    cannot fix them (``MultiDimProfiler._check_parameters``)."""
    from ..tensor.parameter_info import fit_coordinates
    indices = [int(i) for i in fit_coordinates(driver.info)['free_indices']]
    free = [driver.names[i] for i in indices if not driver.union[i]]
    skipped = [dict(parameter=driver.names[i], reason=DISCRETE_SHAPE) for i in indices if driver.union[i]]
    if poi not in free:
        raise ValueError('The POI is not floating: '+poi)
    return [poi]+[n for n in free if n != poi], skipped


def hesse_ranking(driver, poi, parameters, *, nll0, delta_nll=.5):
    """Hesse impacts of ``parameters`` and the non-POI ones by decreasing POI shift.

    The shift is the larger of |POI(lower) - POI| and |POI(upper) - POI|, the
    quantity impact plots rank by. Returns (impacts, ranking). A Hessian
    that is not positive definite only along a few flat directions still
    ranks, through its saddle-free covariance.
    """
    result = hesse_impacts(driver, poi, parameters, nll0=nll0, delta_nll=delta_nll, saddle_free=True)
    center = float(np.asarray(driver.global_point)[driver.names.index(poi)])
    shift = {n: max(abs(r['rows'][k]['parameters'][poi]-center) for k in (1, 2)) for n, r in result.items()}
    ranked = sorted((n for n in parameters if n != poi), key=lambda n: -shift[n])
    return result, [dict(parameter=n, hesse_poi_shift=shift[n]) for n in ranked]


# --jax-impact-top: the bound on lane/Hesse impact ratios of parameters not fitted is the
# larger of this floor and IMPACT_RATIO_MARGIN times the largest ratio among those fitted.
IMPACT_RATIO_FLOOR = 3.5
IMPACT_RATIO_MARGIN = 1.2
# Ratios are taken only where the Hesse shift is at least this fraction of the largest one.
IMPACT_RATIO_MIN_HESSE = 1e-3


def poi_shift(result, poi):
    """The impact plots' quantity: the larger POI shift at the two interval ends."""
    rows = result['rows']
    return max(abs(rows[k]['parameters'][poi]-rows[0]['parameters'][poi]) for k in (1, 2))


def adaptive_top_impacts(run, poi, ranking, top, *, chunk, max_parameters, ratio_floor=IMPACT_RATIO_FLOOR,
                         margin=IMPACT_RATIO_MARGIN, progress=None):
    """Profile impacts of the Hesse leaders until the top ``top`` by profile impact is settled.

    ``ranking`` is ``hesse_ranking``'s (parameters by decreasing Hesse POI shift,
    POI excluded). ``run(parameters)`` returns impact results by name; it is
    called with ``chunk`` parameters at a time (the first call adds the POI in
    front of ``chunk - 1`` leaders), so batched lanes reuse one executable.
    After each call, with L the ``top``-th largest profile impact so far and
    r = max(``ratio_floor``, ``margin`` x the largest profile/Hesse ratio seen),
    a parameter not yet fitted can only reach the top ``top`` if its profile
    impact exceeds r times its Hesse shift. So the search stops once the next
    Hesse shift times r is below L ('guaranteed'), when every ranked parameter
    has been fitted ('exhaustive'), or at ``max_parameters`` fitted parameters
    ('cap'). Hesse underestimates one-sided impacts: on HIG-23-006 the ratio
    reached 2.9, so a fixed Hesse top 100 could miss a true top 20.

    Returns (results, report); ``report['guaranteed_top']`` is the largest
    k <= ``top`` whose membership the bound settles.
    """
    if type(top) is not int or top < 1:
        raise ValueError('top must be a positive integer')
    if type(chunk) is not int or chunk < 2:
        raise ValueError('chunk must be an integer of at least 2')
    if type(max_parameters) is not int or max_parameters < top:
        raise ValueError('max_parameters must be an integer of at least top')
    if not ratio_floor >= 1 or not margin >= 1:
        raise ValueError('ratio_floor and margin must be at least 1')
    order = [row['parameter'] for row in ranking]
    hesse = {row['parameter']: row['hesse_poi_shift'] for row in ranking}
    if poi in hesse:
        raise ValueError('The Hesse ranking must exclude the POI')
    largest = max(hesse.values(), default=0.)
    results, rounds, fitted = {}, [], 0
    report = dict(top=top, chunk=chunk, max_parameters=max_parameters, ratio_floor=ratio_floor,
                  margin=margin, ratio_min_hesse=IMPACT_RATIO_MIN_HESSE*largest, ranked_parameters=len(order))
    while True:
        batch = ([poi] if not results else [])+order[fitted:fitted+chunk-(0 if results else 1)]
        batch = batch[:len(batch)-max(0, fitted+len(batch)-(poi in batch)-max_parameters)]
        results.update(run(batch))
        fitted += len(batch)-(poi in batch)
        impacts = {n: poi_shift(results[n], poi) for n in order[:fitted]}
        ratios = {n: impacts[n]/hesse[n] for n in impacts if hesse[n] >= IMPACT_RATIO_MIN_HESSE*largest}
        observed = max(ratios.values(), default=0.)
        bound = max(ratio_floor, margin*observed)
        leading = sorted(impacts, key=lambda n: -impacts[n])
        kth = impacts[leading[top-1]] if fitted >= top else None
        cutoff = order[fitted] if fitted < len(order) else None
        state = dict(parameters_fitted=fitted, calls=len(rounds)+1, ratio_max_observed=observed,
                     ratio_bound=bound, kth_impact=kth, cutoff_parameter=cutoff,
                     cutoff_hesse=hesse[cutoff] if cutoff else None)
        rounds.append(state)
        if cutoff is None:
            status = 'exhaustive'
        elif kth is not None and hesse[cutoff]*bound < kth:
            status = 'guaranteed'
        elif fitted >= max_parameters:
            status = 'cap'
        else:
            if progress:
                progress(dict(report, status='running', rounds=rounds))
            continue
        break
    threshold = 0. if cutoff is None else hesse[cutoff]*bound
    guaranteed = 0
    for n in leading[:top]:
        if impacts[n] <= threshold:
            break
        guaranteed += 1
    report.update(status=status, guaranteed_top=guaranteed, rounds=rounds, **state,
                  leading=[dict(parameter=n, impact=impacts[n], hesse_poi_shift=hesse[n],
                                ratio=impacts[n]/hesse[n] if n in ratios else None) for n in leading[:top]],
                  ratios=ratios)
    return results, report


def batched_impacts(driver, poi, parameters, *, nll0, delta_nll=.5, batch_size=8, tolerance=5e-4,
                    max_rounds=12, lane_count=None, search=True):
    """Profile impacts with every (parameter, side) crossing search in one device call.

    See ``tensor.batched_impacts``. A parameter whose lane fails is redone
    with the sequential profile search, and its interval says so. ``lane_count``
    pads the call to that many lanes, so calls of fewer parameters reuse the
    executable compiled for it.
    """
    from ..tensor.batched_impacts import ACCEPTED
    _start(driver, parameters)
    lanes = driver.impact_crossings(parameters, delta_nll=delta_nll, batch_size=batch_size,
                                    tolerance=tolerance, max_rounds=max_rounds, lane_count=lane_count,
                                    discrete_every_fit=search)
    # The lowest first: without --jax-global-restarts 0 it restarts the global fit. Otherwise these
    # lanes are listed and, as failed lanes, redone sequentially below.
    for lane in sorted((lane for lane in lanes if lane['status'] == 'below_global_minimum'),
                       key=lambda lane: lane['delta_nll']):
        below_global(driver, {k: v for k, v in lane.items() if k != 'values'}, lane['values'])
    sides = {}
    for lane in lanes:
        sides.setdefault(lane['parameter'], {})[lane['side']] = lane
    center = np.asarray(driver.global_point)
    output = {}
    for name in parameters:
        ends = {side: {k: v for k, v in lane.items() if k not in ('parameter', 'side', 'values')}
                for side, lane in sides[name].items()}
        if any(end['status'] not in ACCEPTED for end in ends.values()):
            driver.ensure_conditional(1)
            result = profile_impact(driver, poi, name, nll0=nll0, delta_nll=delta_nll, search=search)
            result['interval'].update(algorithm=result['interval']['algorithm']+'_after_batched_lane_failure',
                                      batched_lanes=ends)
            output[name] = result
            continue
        output[name] = dict(rows=impact_rows(driver, poi, name, sides[name]['lower']['values'],
                                             sides[name]['upper']['values'], nll0=nll0),
                            interval=dict(parameter=name, center=float(center[driver.names.index(name)]),
                                          lower=ends['lower'], upper=ends['upper'], delta_nll=delta_nll,
                                          tolerance=tolerance, algorithm='batched_newton_profile'))
    return output
