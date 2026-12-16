"""Impacts from the global covariance, and device-batched profile crossings.

Native impacts (and ``methods.multidim.impacts``) find each parameter's
profile interval with a sequential root search, one conditional fit per probe.
Here every (parameter, side) pair is one lane of a single device program:

* the global covariance C, the inverse exact AD Hessian at the global minimum,
  predicts the crossing at theta_i +- sqrt(2 delta) sigma_i, and the linear
  response of the other parameters, C[:, i] / C[i, i];
* each lane fits with parameter i fixed, starting from that prediction. Its
  initial BFGS metric is the conditional covariance (the Schur complement of
  C without row and column i);
* Newton steps on s(t) = side * sqrt(2 DeltaNLL(t)) move t to DeltaNLL = delta.
* with profiled RooMultiPdf choices each conditional fit is the discrete
  envelope fit, starting from the global choices as the sequential profile
  does; the slope is taken with the choices that fit ends on. The covariance
  is the one at the global choices, and shape (union) parameters get an
  identity seed metric, since their scale is reconditioned by the discrete fit.
  By the envelope theorem the profile slope dDeltaNLL/dt is the partial
  derivative of the NLL in parameter i at the conditional minimum, so it costs
  one gradient. s is linear in t for a quadratic profile, so near-Gaussian
  lanes need a single Newton step.

``jax.lax.map(..., batch_size=k)`` vmaps k lanes at a time. A vmapped loop
runs until its slowest lane finishes, and the shared prediction keeps lanes
alike.
"""
import math

RUNNING = -1
LANE_STATUS = {0: 'crossing', 1: 'bound_truncated', 2: 'at_bound', 3: 'rounds_exhausted',
               4: 'fit_failed', 5: 'below_global_minimum'}
ACCEPTED = ('crossing', 'bound_truncated', 'at_bound')
LANE_FIELDS = ('index', 'side', 'free', 'slot', 'keep')


def make_global_curvature(function, *, column_batch_size=1, linearization='recompute'):
    """Return ``curvature(point, free, arrays)`` for an outer JIT.

    It gives the exact AD Hessian of the NLL in the ``free`` parameters at
    ``point`` (``hessian``), its unmodified inverse, and a status with the codes of
    ``fitting.COVARIANCE_STATUS``: 0 valid, 2 nonfinite, 3 asymmetric,
    4 not positive definite, 5 inverse failed.
    """
    import jax.numpy as jnp
    from .curvature import make_value_gradient_hessian

    def objective(x, data):
        point, free, arrays = data
        return function(point.at[free].set(x, unique_indices=True), arrays)
    hessian = make_value_gradient_hessian(objective, column_batch_size=column_batch_size,
                                          linearization=linearization)

    def curvature(point, free, arrays):
        value, gradient, h = hessian(point[free], (point, free, arrays))
        n = h.shape[0]
        finite = jnp.all(jnp.isfinite(h))
        asymmetry = jnp.max(jnp.abs(h-h.T), initial=0.)/jnp.maximum(1., jnp.max(jnp.abs(h), initial=0.))
        cholesky = jnp.linalg.cholesky(h, symmetrize_input=False)
        positive = jnp.all(jnp.isfinite(cholesky)) & jnp.all(jnp.diag(cholesky) > 0)
        inverse = jnp.linalg.inv(h)
        residual = jnp.max(jnp.abs(h@inverse-jnp.eye(n, dtype=h.dtype)), initial=0.)
        valid = jnp.all(jnp.isfinite(inverse)) & (residual <= 1e-6) & jnp.all(jnp.diag(inverse) > 0)
        status = jnp.where(~finite, 2, jnp.where(asymmetry > 1e-8, 3, jnp.where(~positive, 4,
                           jnp.where(~valid, 5, 0))))
        return dict(value=value, gradient=gradient, covariance=inverse, status=status,
                    asymmetry=asymmetry, inverse_residual=residual, hessian=h)
    return curvature


def make_impact_lanes(function, *, batch_size=8, tolerance=5e-4, max_rounds=12, discrete_fit=None,
                      discrete_every_fit=True, **fit_options):
    """Return ``run(lanes, shared, arrays)`` for an outer JIT.

    ``lanes`` stacks one row per (parameter, side): ``index`` (int32 position
    of the fixed parameter), ``side`` (-1. lower, +1. upper), ``free`` (int32,
    the global free indices without ``index``), ``slot`` (position of
    ``index`` in the global free list) and ``keep`` (positions of ``free`` in
    that list). ``shared`` holds the global ``point`` and NLL ``minimum``, the
    global free-parameter ``covariance`` and its ``free`` indices, physical
    ``lower``/``upper`` bounds and optimization ``scale`` for every parameter,
    and the target ``delta`` NLL, ``coupled`` (False for RooMultiPdf shape
    parameters) and the global discrete ``indices`` (a one-element placeholder
    without profiled choices; lax.map cannot batch zero-size outputs). ``discrete_fit(coordinates, short_coordinates, arrays)`` is the
    conditional discrete fit, or None. Each lane stops when |DeltaNLL - delta| is
    within ``tolerance``, at a bound below the target, or after ``max_rounds``
    conditional fits. Lane statuses are in ``LANE_STATUS``. With ``discrete_fit`` and
    ``discrete_every_fit`` False, the crossing search keeps the global ``indices`` (Combine's Minos)
    and one discrete fit at the crossing gives the edge (Combine's doImpact edge fits); with it True
    every fit of the search runs the discrete search (--robustFit 1).
    """
    import jax
    import jax.numpy as jnp
    from .fitting import make_fit_function
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive')
    if type(max_rounds) is not int or max_rounds < 1:
        raise ValueError('max_rounds must be a positive integer')
    fit = make_fit_function(function, covariance=False, return_matrices=False, **fit_options)
    gradient = jax.grad(function)
    if discrete_fit is not None:
        from .parameter_info import COORDINATE_FIELDS

    def lane(spec, shared, arrays):
        i, side, free, slot, keep = (spec[name] for name in LANE_FIELDS)
        point, covariance, delta = shared['point'], shared['covariance'], shared['delta']
        lower, upper = shared['lower'], shared['upper']
        center, variance = point[i], covariance[slot, slot]
        response = jnp.zeros_like(point).at[shared['free']].set(covariance[:, slot]/variance)
        bound = jnp.where(side > 0, upper[i], lower[i])
        target = jnp.sqrt(2*delta)
        scale = shared['scale'][free]
        cross = covariance[keep, slot]
        conditional = covariance[keep[:, None], keep[None, :]]-jnp.outer(cross, cross)/variance
        seed = .5*(conditional+conditional.T)/jnp.outer(scale, scale)
        coupled = shared['coupled'][free]
        seed = jnp.where(coupled[:, None] & coupled[None, :], seed, 0.)+jnp.diag(jnp.where(coupled, 0., 1.))
        physical_lower, physical_upper = lower[free], upper[free]

        def fit_at(t, start, search=True):
            reference = jnp.clip(start, lower, upper).at[i].set(t)
            c = dict(reference=reference, free_indices=free, scale=scale,
                     lower=(physical_lower-reference[free])/scale, upper=(physical_upper-reference[free])/scale,
                     physical_lower=physical_lower, physical_upper=physical_upper, initial_inverse=seed)
            if discrete_fit is None or not search:
                fixed = arrays if discrete_fit is None else {**arrays, 'binned__discrete_indices': shared['indices']}
                result = fit(c, fixed)
                return result, gradient(result['values'], fixed)[i], shared['indices']
            short = {n: arrays['discrete_fit__'+n] for n in COORDINATE_FIELDS}
            result = discrete_fit(c, short, {**arrays, 'binned__discrete_indices': shared['indices']})
            chosen = result['discrete_indices'].astype(shared['indices'].dtype)
            slope = gradient(result['values'], {**arrays, 'binned__discrete_indices': chosen})[i]
            return result, slope, chosen

        def body(s):
            result, slope, indices = fit_at(s['t'], s['start'], discrete_every_fit)
            t = s['t']
            delta_nll = result['value']-shared['minimum']
            miss = delta_nll-delta
            short = miss < 0
            inside = jnp.where(short, t, s['inside'])
            outside = jnp.where(short, s['outside'], t)
            # Newton on s(t) = side*root: s' = slope/s, so t - (s - s*)/s' is below.
            root = jnp.sqrt(jnp.maximum(delta_nll, 0.))*math.sqrt(2.)
            usable = (side*slope > 0) & (root > 1e-8)
            newton = t-(root-target)*root/jnp.where(usable, slope, 1.)
            # Without a usable slope, rescale the distance as for a quadratic profile.
            rescaled = center+(t-center)*jnp.clip(target/jnp.maximum(root, 1e-300), .25, 4.)
            proposal = jnp.where(usable, newton, rescaled)
            # Stay beyond the last point below the target and, once one is
            # known, before the last point above it; else bisect or extend.
            bracketed = jnp.isfinite(outside)
            valid = (side*(proposal-inside) > 0) & (~bracketed | (side*(outside-proposal) > 0))
            proposal = jnp.where(valid, proposal, jnp.where(bracketed, .5*(inside+outside), center+2*(t-center)))
            proposal = jnp.clip(proposal, lower[i], upper[i])
            rounds = s['rounds']+1
            status = jnp.where(result['status'] != 0, 4, jnp.where(delta_nll < -.01, 5,
                     jnp.where(jnp.abs(miss) <= tolerance, 0, jnp.where((t == bound) & short, 1,
                     jnp.where(rounds >= max_rounds, 3, RUNNING))))).astype(jnp.int32)
            running = status == RUNNING
            return dict(t=jnp.where(running, proposal, t), start=result['values']+response*(proposal-t),
                        inside=inside, outside=outside, rounds=rounds, status=status,
                        delta_nll=delta_nll, values=result['values'], slope=slope, indices=indices,
                        fit_status=result['status'].astype(jnp.int32),
                        iterations=s['iterations']+result['iteration'].astype(jnp.int32),
                        function_evaluations=s['function_evaluations']+result['function_evaluations'].astype(jnp.int32),
                        gradient_evaluations=s['gradient_evaluations']+result['gradient_evaluations'].astype(jnp.int32))

        at_bound = center == bound
        first = jnp.where(at_bound, center, jnp.clip(center+side*target*jnp.sqrt(variance), lower[i], upper[i]))
        zero = jnp.int32(0)
        state = dict(t=first, start=point+response*(first-center), inside=center,
                     outside=jnp.where(side > 0, jnp.inf, -jnp.inf), rounds=zero,
                     status=jnp.where(at_bound, 2, RUNNING).astype(jnp.int32), delta_nll=jnp.float64(0.),
                     values=point, slope=jnp.float64(0.), indices=shared['indices'], fit_status=zero, iterations=zero,
                     function_evaluations=zero, gradient_evaluations=zero)
        final = jax.lax.while_loop(lambda s: s['status'] == RUNNING, body, state)
        if discrete_fit is not None and not discrete_every_fit:
            # The edge: one fit with the discrete search at the crossing, from the search's point.
            result, slope, indices = fit_at(final['t'], final['values'])
            delta_nll = result['value']-shared['minimum']
            status = jnp.where(result['status'] != 0, 4, jnp.where(delta_nll < -.01, 5, final['status']))
            final = dict(final, values=result['values'], slope=slope, indices=indices, delta_nll=delta_nll,
                         status=status.astype(jnp.int32), fit_status=result['status'].astype(jnp.int32),
                         iterations=final['iterations']+result['iteration'].astype(jnp.int32),
                         function_evaluations=final['function_evaluations']+result['function_evaluations'].astype(jnp.int32),
                         gradient_evaluations=final['gradient_evaluations']+result['gradient_evaluations'].astype(jnp.int32))
        return {name: final[name] for name in ('t', 'delta_nll', 'status', 'rounds', 'values', 'slope', 'indices',
                                               'fit_status',
                                               'iterations', 'function_evaluations', 'gradient_evaluations')}

    def run(lanes, shared, arrays):
        if lanes['index'].shape[0] % batch_size:
            raise ValueError('Pad the lanes to a multiple of the batch size')
        return jax.lax.map(lambda spec: lane(spec, shared, arrays), lanes, batch_size=batch_size)
    return run
