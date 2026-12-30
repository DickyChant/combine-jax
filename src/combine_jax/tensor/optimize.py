"""Bounded BFGS with all numerical iterations inside JAX control flow."""
import math


OPTIMIZER_STATUS = {0: 'converged', 1: 'iteration_limit', 2: 'line_search_failed',
                    3: 'nonfinite', 4: 'invalid_initial_or_bounds', 5: 'edm_validation_failed'}


# Steps between two readings of the host clock in a fit with a time limit.
TIME_LIMIT_EVERY = 8


def make_bfgs(function, *, max_iterations=1000, max_linesearch=40,
              gradient_tolerance=1e-6,armijo_roundoff_multiplier=8.,
              stopping_criterion='projected_gradient', edm_tolerance=1e-4,
              inverse_update_block_size=0, inverse_transpose_gather=False, rescale_small_secants=False,
              edm_directional_check=False, edm_curvature_function=None, edm_guard_patience=0,
              progress_every=0, progress_parameters=None, seed_metric=False, migrad=False, time_limit=False,
              migrad_internal_scale=None, minuit_end_rule=True, value_and_gradient=None):
    """Return a JIT-compatible minimizer in caller-scaled free coordinates.

    Convergence uses the box-projected gradient by default. Optional ``edm``
    stopping compares .5 * projected_gradient.T @ inverse_BFGS @
    projected_gradient, multiplied by (1 + 3 * inverse_uncertainty), with a
    raw objective EDM threshold. The uncertainty averages the previous estimate
    with the relative L1 change of the inverse matrix, initially one. This is a BFGS
    estimate, not Minuit's implementation or an exact-Hessian certificate.
    At least one accepted secant update is required before using the estimate,
    except at an exactly stationary point. This prevents accepting a small
    gradient solely because the initial identity metric has the wrong scale.
    ``seed_metric=True`` declares the initial metric (the identity in the
    caller's coordinates, or ``initial_inverse``) to be Migrad's seed
    diag(1/g2), g2 the objective's second derivative along each coordinate
    (Minuit2 MnSeedGenerator; ``multidim_profile.make_seed_scale`` builds
    coordinates scaled by 1/sqrt(g2)). The estimate is then usable after the
    first accepted line-search step, even when that step's secant update is
    skipped (a start at the minimum may never get one). It is never usable
    at iteration 0, except at an exactly stationary point: Minuit2's
    VariableMetricBuilder is a do-while loop that makes one line search and
    one Davidon update before its first EDM test. A diagonal seed can make
    the start's estimate small in a near-degenerate valley that one step
    exposes. The uncertainty factor still starts at one (Migrad's seed
    Dcovar). A failed line search is not a step: until one is accepted the
    estimate stays unusable, as without the seed. ``accepted_steps`` counts
    accepted line searches.
    Feasible Armijo backtracking uses NLL-only trials; derivatives are evaluated
    at accepted points. The inverse BFGS approximation is a search metric, never
    a reported covariance. Equal-bound coordinates must be removed by the caller.
    Model buffers, starts and bounds are runtime arguments.
    Armijo comparisons allow a recorded multiple of eps*(1+abs(NLL)) to avoid
    rejecting unresolved decreases. This never changes the selected threshold.
    Bound-blocked coordinates are removed from both the search metric and its
    secant update. Their gradient changes must not enter free-space curvature.
    Optional positive inverse_update_block_size streams the same dense rank-two
    update and its L1 uncertainty reductions over row blocks, and creates the
    initial identity after evaluating the initial gradient. Zero retains the
    original implementation. Neither option is limited-memory BFGS.
    Opt-in ``rescale_small_secants`` rescales both secant vectors by the same
    positive number when their dot product is <=1e-18. The BFGS update is
    invariant under this rescaling. It avoids an absolute curvature cutoff
    preventing all updates at an already-near-stationary restart. Positive
    curvature, the relative angle check, and the requirement for an actual
    update before EDM acceptance remain enforced. Default behavior is unchanged.
    ``edm_directional_check`` additionally checks exact AD curvature along the
    largest projected-gradient coordinate and normalized projected gradient
    whenever estimated EDM would stop. A failure builds a bounded local hull
    of exact nearby gradients to distinguish a clipping normal from tangent
    descent. Sampled stationarity must pass the existing gradient tolerance
    independently at two radii, with objective variation below the existing
    EDM threshold and no negative tested smooth curvature. This is reported
    separately: a finite gradient hull is not an exact Clarke certificate or
    proof of a global minimum. Otherwise reset the full inverse search metric
    and continue with a feasible hull direction and exact directional scale.
    No template, likelihood derivative, precision or tolerance is changed.
    ``edm_curvature_function``, when supplied, must evaluate the SAME objective
    with an independently validated execution schedule. HVPs and local hull
    samples use it; ordinary optimization values, gradients and line searches
    keep ``function``. This permits sequential shape pullbacks for infrequent
    guard work without changing the ordinary search-gradient schedule.
    ``migrad=True`` (EDM stopping, dense inverse) takes Migrad's steps instead
    (Minuit2 VariableMetricBuilder, strategy 0/1): MnLineSearch's parabolic line
    search (``migrad_line_search``, confined to the box), the Davidon update
    with Fletcher's switch to BFGS when dx.dg > dg.V.dg, MnPosDef on a metric
    that gives no descent direction, the EDM from the metric before the
    update, and Dcovar from the update's packed (upper-triangle) L1 norm. That
    norm, unlike the steps, depends on the coordinates: Minuit takes it in its
    internal coordinates (sin-transformed for bounded parameters). An optional
    ``migrad_internal_scale(x, arrays)`` gives d(internal)/dx per coordinate at
    ``x``, and the metric is measured in those units; without it, in the
    caller's coordinates. A
    line search that lowers the NLL by no more than 4 eps |NLL| ends the
    iterations, as in Migrad: the fit converged if its corrected EDM is below
    10 times the threshold or eps2*|NLL| (Minuit's post-loop rule), and
    otherwise failed its line search (status 2).
    ``minuit_end_rule`` (EDM stopping; default True) gives BFGS steps the same
    end of fit: a step that changes the NLL by no more than 4 eps |NLL| (an
    accepted rounding-level step) or a failed line search ends the fit as
    converged when its corrected EDM is below 10 times the threshold or
    eps2*|NLL - NLL at the start| (Minuit2 VariableMetricBuilder: "No improvement in
    line search", then "Edm is close to limit"; Combine subtracts the NLL's value at
    the start before it minimizes). Above that the fit continues as before, so a
    stalled fit is never accepted further from its minimum than Migrad would
    accept it. False keeps the strict threshold.
    Positive ``edm_guard_patience`` bounds the guard, as Minuit bounds its
    Hessian re-checks: a failed check counts as stalled when the NLL is not
    lower than at the previous failed check by more than ``edm_tolerance``.
    After that many consecutive stalled failures the fit stops with status 5
    (EDM validation failed) at its current, lowest accepted point. It never
    accepts EDM: the guard still decides convergence. Zero, the default,
    repairs without limit (the original behavior).
    Positive ``progress_every`` sends a small record (iteration, NLL, EDM
    estimate, guard state) to the host every that many iterations and once at
    the end, through ``progress.emit``. Zero, the default, adds no callback.
    The record is read-only: it never changes the fit. An optional
    ``progress_parameters(x, arrays)`` adds its vector to each record as
    ``parameters`` (for example the physical parameter values), so the host can
    keep the fit path; without it records stay a few scalars.
    ``time_limit=True`` makes the fit read the host's deadline (``progress.deadline``) at its start
    and every ``progress_every`` (or ``TIME_LIMIT_EVERY``) iterations; past it the fit ends with
    status 1, as one out of iterations. A Hessian in progress is not interrupted.
    """
    import jax
    import jax.numpy as jnp
    if type(inverse_transpose_gather) is not bool or (inverse_transpose_gather and not inverse_update_block_size):
        raise ValueError('inverse_transpose_gather must be boolean and requires a positive inverse update block size')
    if type(rescale_small_secants) is not bool:
        raise ValueError('rescale_small_secants must be boolean')
    if type(seed_metric) is not bool:
        raise ValueError('seed_metric must be boolean')
    if type(minuit_end_rule) is not bool:
        raise ValueError('minuit_end_rule must be boolean')
    end_rule = minuit_end_rule and stopping_criterion == 'edm' and not migrad
    if type(migrad) is not bool or (migrad and (stopping_criterion != 'edm' or inverse_update_block_size
                                                or rescale_small_secants)):
        raise ValueError('migrad must be boolean and needs EDM stopping with the dense inverse update')
    if migrad_internal_scale is not None and not (migrad and callable(migrad_internal_scale)):
        raise ValueError('migrad_internal_scale must be callable and needs migrad')
    if type(edm_directional_check) is not bool:
        raise ValueError('edm_directional_check must be boolean')
    if edm_curvature_function is not None and not callable(edm_curvature_function):
        raise ValueError('edm_curvature_function must be callable or None')
    if type(inverse_update_block_size) is not int or inverse_update_block_size < 0:
        raise ValueError('inverse_update_block_size must be a nonnegative integer')
    if type(edm_guard_patience) is not int or edm_guard_patience < 0:
        raise ValueError('edm_guard_patience must be a nonnegative integer')
    if type(progress_every) is not int or progress_every < 0:
        raise ValueError('progress_every must be a nonnegative integer')
    if progress_parameters is not None and not callable(progress_parameters):
        raise ValueError('progress_parameters must be callable or None')
    if type(max_iterations) is not int or max_iterations < 0:
        raise ValueError('max_iterations must be a nonnegative integer')
    if type(max_linesearch) is not int or max_linesearch < 1:
        raise ValueError('max_linesearch must be a positive integer')
    if isinstance(gradient_tolerance, bool) or not math.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError('gradient_tolerance must be finite and positive')
    if stopping_criterion not in ('projected_gradient', 'edm'):
        raise ValueError('stopping_criterion must be projected_gradient or edm')
    if isinstance(edm_tolerance, bool) or not math.isfinite(edm_tolerance) or edm_tolerance <= 0:
        raise ValueError('edm_tolerance must be finite and positive')
    if isinstance(armijo_roundoff_multiplier,bool) or not math.isfinite(armijo_roundoff_multiplier) or armijo_roundoff_multiplier<0:
        raise ValueError('armijo_roundoff_multiplier must be finite and nonnegative')
    # ``value_and_gradient``, if given, is the objective's value and gradient
    # evaluated together; ``function`` remains its value.
    vg = value_and_gradient if value_and_gradient is not None else jax.value_and_grad(function)
    if migrad:
        from .fitting import minuit_posdef
        from .migrad_line_search import migrad_line_search
    curvature_gradient = jax.grad(edm_curvature_function or function)
    from .gradient_bundle import make_local_gradient_hull
    local_hull = make_local_gradient_hull(jax.value_and_grad(edm_curvature_function or function),
        gradient_tolerance=gradient_tolerance, edm_tolerance=edm_tolerance)

    def optimize(initial, arrays, lower, upper, initial_inverse=None,
                 initial_inverse_uncertainty=1., iteration_budget=None, progress_offset=0,
                 first_step=False, edm_target=None):
        # ``edm_target``: the EDM threshold as a run-time value (a --cminFallbackAlgo tolerance),
        # so that one executable serves several; the directional check keeps the compiled one.
        edm_threshold = edm_tolerance if edm_target is None else edm_target
        if initial.ndim != 1 or initial.dtype != jnp.float64:
            raise ValueError('Optimization requires a one-dimensional float64 vector')
        if any(b.shape != initial.shape or b.dtype != initial.dtype for b in (lower, upper)):
            raise ValueError('Bounds must match the initial vector shape and dtype')
        n = initial.shape[0]
        identity = jnp.eye(n, dtype=initial.dtype)
        if initial_inverse is not None and (initial_inverse.shape != identity.shape or initial_inverse.dtype != initial.dtype):
            raise ValueError('Initial inverse must match the free-coordinate matrix shape and dtype')
        budget = max_iterations if iteration_budget is None else jnp.minimum(max_iterations,iteration_budget)
        valid_initial = (jnp.all(jnp.isfinite(initial)) & jnp.all(lower <= initial)
                         & jnp.all(initial <= upper) & jnp.all(lower < upper))

        def blocked_coordinates(x, g):
            eps = 32 * jnp.finfo(initial.dtype).eps * (1 + jnp.abs(x))
            return ((x <= lower + eps) & (g > 0)) | ((x >= upper - eps) & (g < 0))

        def projected(x, g):
            return jnp.where(blocked_coordinates(x, g), 0., g)

        value, gradient = vg(initial, arrays)
        if initial_inverse is not None:
            seed_inverse=initial_inverse
        elif inverse_update_block_size and n:
            from .bfgs_update import deferred_identity
            seed_inverse=deferred_identity(gradient,block_size=inverse_update_block_size)
        else:
            seed_inverse=identity
        pg0 = projected(initial, gradient)
        state = dict(x=initial, value=value, gradient=gradient, inverse=seed_inverse,
                     migrad_edm=.5*jnp.dot(pg0, seed_inverse@pg0) if migrad and n else jnp.float64(0.),
                     iteration=jnp.int32(0), function_evaluations=jnp.int32(1),
                     gradient_evaluations=jnp.int32(1), line_search_evaluations=jnp.int32(0),
                     resets=jnp.int32(0), skipped_updates=jnp.int32(0), accepted_steps=jnp.int32(0),
                     inverse_uncertainty=jnp.float64(initial_inverse_uncertainty),
                     edm_directional_checks=jnp.int32(0), edm_metric_repairs=jnp.int32(0),
                     edm_stalled_repairs=jnp.int32(0), edm_repair_reference=jnp.float64(jnp.inf),
                     edm_directional_validated=jnp.array(False),
                     edm_directional_max=jnp.float64(jnp.nan),
                     edm_guard_validated=jnp.array(False),
                     edm_bundle_checks=jnp.int32(0),edm_bundle_evaluations=jnp.int32(0),
                     edm_bundle_hvps=jnp.int32(0),edm_bundle_validated=jnp.array(False),
                     edm_bundle_secant_updates=jnp.int32(0),
                     edm_bundle_norm=jnp.float64(jnp.nan),edm_bundle_gap=jnp.float64(jnp.nan),
                     edm_bundle_radius=jnp.float64(jnp.nan),edm_bundle_variation=jnp.float64(jnp.nan),
                     edm_bundle_qp_solved=jnp.array(False),edm_bundle_radii_checked=jnp.int32(0),
                     edm_bundle_gap_tolerance=jnp.float64(jnp.nan),
                     edm_bundle_directional_max=jnp.float64(jnp.nan),
                     edm_bundle_gradient_ratio=jnp.float64(jnp.nan),
                     guard_direction=jnp.zeros_like(initial),guard_direction_active=jnp.array(False),
                     edm_first_repair_iteration=jnp.int32(-1),
                     edm_first_repair_coordinate=jnp.int32(-1),
                     edm_first_repair_value=jnp.float64(jnp.nan),
                     edm_first_repair_gradient=jnp.float64(jnp.nan),
                     edm_first_repair_curvature=jnp.float64(jnp.nan),
                     edm_first_repair_estimated=jnp.float64(jnp.nan),
                     edm_first_repair_inverse_rayleigh=jnp.float64(jnp.nan),
                     roundoff_accepts=jnp.int32(0),maximum_roundoff_allowance=jnp.float64(0.),
                     line_ok=jnp.array(True), flat_step=jnp.array(False),
                     finite=jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient)) & jnp.all(jnp.isfinite(seed_inverse)))

        def raw_edm(s):
            # Migrad estimates the EDM at a new point with the metric of the step to it.
            if migrad:
                return s['migrad_edm']
            pg = projected(s['x'], s['gradient'])
            return .5*jnp.dot(pg, s['inverse']@pg)

        def end_limit(s):
            # Minuit's machine limit is eps2*|NLL| of the function it is given. Combine gives it the
            # NLL minus its value where the minimization starts (CascadeMinimizer, setZeroPoint), so the
            # limit follows the NLL's change, not its constant: 8e6 would pass an EDM of 0.5.
            eps2 = 2*jnp.sqrt(4*jnp.finfo(initial.dtype).eps)
            return jnp.maximum(10*edm_threshold, eps2*jnp.abs(s['value']-value))

        def estimated_converged(s):
            pg = projected(s['x'], s['gradient'])
            if stopping_criterion == 'projected_gradient':
                return jnp.max(jnp.abs(pg), initial=0.) <= gradient_tolerance
            edm = raw_edm(s)*(1+3*s['inverse_uncertainty'])
            # ``first_step``: a fresh Migrad from an exact seed metric (strategy 2's MnHesse,
            # Dcovar 0) still makes one step before its first EDM test (do-while).
            certain = (initial_inverse_uncertainty == 0.) & (not first_step)
            updated = (s['iteration'] > s['skipped_updates']) | certain
            if seed_metric:
                # Migrad's do-while: one step and update before the first test.
                updated = updated | (s['accepted_steps'] > 0)
            answer = jnp.all(pg == 0.) | (updated & jnp.isfinite(edm) & (edm >= 0.) & (edm < edm_threshold))
            if migrad:
                # VariableMetricBuilder after its loop: a line search that cannot lower the NLL
                # ends the iterations, and the point stands below 10 times the EDM threshold
                # ("close to limit") or the machine limit (``end_limit``), from the seed on.
                limit = end_limit(s)
                answer |= ~s['line_ok'] & s['finite'] & jnp.isfinite(edm) & (edm >= 0.) & (edm < limit)
            if end_rule:
                # The same rule for BFGS: its Armijo search accepts rounding-level steps
                # (``armijo_roundoff_multiplier``), so a step that does not change the NLL
                # beyond 4 eps |NLL| counts as Migrad's "no improvement in line search".
                limit = end_limit(s)
                ended = s['flat_step'] | ~s['line_ok']
                answer |= (updated & ended & s['finite'] & jnp.isfinite(edm) & (edm >= 0.) & (edm < limit))
            return answer

        def converged(s):
            answer = estimated_converged(s)
            if edm_directional_check and stopping_criterion == 'edm' and n:
                answer &= s['edm_guard_validated'] | jnp.all(projected(s['x'], s['gradient']) == 0.)
            return answer

        def guard_stalled(s):
            if not (edm_guard_patience and edm_directional_check and stopping_criterion == 'edm' and n):
                return jnp.array(False)
            return s['edm_stalled_repairs'] >= edm_guard_patience

        def condition(s):
            return (valid_initial & (s['iteration'] < budget) & s['line_ok'] & s['finite']
                    & ~converged(s) & ~guard_stalled(s))

        def step(s):
            x, g = s['x'], s['gradient']
            pg = projected(x, g)
            blocked = blocked_coordinates(x, g)
            # Decouple currently blocked rows/columns; reset their diagonal so
            # a coordinate that later becomes free can move immediately.
            if inverse_update_block_size and n:
                p = -jnp.where(blocked, 0., s['inverse'] @ pg)
            else:
                metric = jnp.where(blocked[:, None] | blocked[None, :], identity, s['inverse'])
                p = -metric @ pg
            p = jnp.where(s['guard_direction_active'], s['guard_direction'], p)
            eps = 32 * jnp.finfo(initial.dtype).eps * (1 + jnp.abs(x))
            p = jnp.where(((x <= lower + eps) & (p < 0)) | ((x >= upper - eps) & (p > 0)), 0., p)
            if migrad and n:
                # MnPosDef: a metric that gives no descent direction is made positive definite.
                def positive_definite(_):
                    fixed = minuit_posdef(metric)[0]
                    q = -fixed@pg
                    return fixed, jnp.where(((x <= lower + eps) & (q < 0)) | ((x >= upper - eps) & (q > 0)), 0., q)
                metric, p = jax.lax.cond(jnp.dot(g, p) < 0, lambda _: (metric, p), positive_definite, None)
            descent = jnp.dot(g, p) < 0
            p = jnp.where(descent, p, -pg)
            if not inverse_update_block_size or not n:
                base = jnp.where(descent, metric, identity)
            safe = jnp.where(p != 0, p, 1.)
            bound = jnp.where(p > 0, (upper-x)/safe, jnp.where(p < 0, (lower-x)/safe, jnp.inf))
            alpha = jnp.minimum(1., jnp.min(bound, initial=jnp.inf))
            slope = jnp.dot(g, p)
            allowance=armijo_roundoff_multiplier*jnp.finfo(initial.dtype).eps*(1+jnp.abs(s['value']))
            search = dict(alpha=alpha, x=x, value=s['value'], accepted=jnp.array(False), evaluations=jnp.int32(0),roundoff_used=jnp.array(False))

            def search_condition(t):
                return (t['evaluations'] < max_linesearch) & ~t['accepted'] & (t['alpha'] > 0)

            def search_body(t):
                candidate = jnp.clip(x + t['alpha']*p, lower, upper)
                # A limiting step can round one ulp into the box. Preserve the
                # exact bound it reached before the active mask freezes it.
                candidate = jnp.where((p < 0) & (t['alpha'] == bound), lower, candidate)
                candidate = jnp.where((p > 0) & (t['alpha'] == bound), upper, candidate)
                v = function(candidate, arrays)
                strict=v-s['value']<=1e-4*t['alpha']*slope
                accepted = jnp.isfinite(v) & jnp.any(candidate!=x) & (v-s['value'] <= 1e-4*t['alpha']*slope+allowance)
                return dict(alpha=jnp.where(accepted, t['alpha'], .5*t['alpha']), x=candidate,
                            value=v, accepted=accepted, evaluations=t['evaluations']+1,roundoff_used=accepted&~strict)

            if migrad:
                def point(t):
                    c = jnp.clip(x + t*p, lower, upper)
                    c = jnp.where((p < 0) & (t == bound), lower, c)
                    return jnp.where((p > 0) & (t == bound), upper, c)
                lowest = jnp.max(jnp.where(p > 0, (lower-x)/safe, jnp.where(p < 0, (upper-x)/safe, -jnp.inf)),
                                 initial=-jnp.inf)
                ratios = jnp.where((p != 0) & (x != 0), jnp.abs(x/safe), jnp.inf)
                slamin = jnp.min(ratios, initial=jnp.inf)
                xvmin, fvmin, evaluations = migrad_line_search(
                    lambda t: function(point(t), arrays), s['value'], slope,
                    slamin=jnp.where(jnp.isfinite(slamin), slamin, 0.), lowest=jnp.minimum(lowest, 0.),
                    highest=jnp.min(bound, initial=jnp.inf))
                lowered = jnp.isfinite(fvmin) & (jnp.abs(fvmin-s['value']) > 4*jnp.finfo(initial.dtype).eps*jnp.abs(s['value']))
                line = dict(accepted=lowered, x=point(xvmin), evaluations=evaluations, roundoff_used=jnp.array(False))
            else:
                line = jax.lax.while_loop(search_condition, search_body, search)
            candidate = jnp.where(line['accepted'], line['x'], x)
            newvalue, newgradient = jax.lax.cond(line['accepted'], lambda q: vg(q, arrays),
                                                lambda q: (s['value'], g), candidate)
            step, change = candidate-x, jnp.where(blocked, 0., newgradient-g)
            ys = jnp.dot(step, change)
            if rescale_small_secants:
                # Common scaling cancels from every BFGS term. Do not alter
                # ordinary updates, accepted parameters or line-search values.
                magnitude = jnp.maximum(jnp.max(jnp.abs(step), initial=0.),
                                        jnp.max(jnp.abs(change), initial=0.))
                scale = jnp.where((ys <= 1e-18) & (magnitude > 0.)
                                  & jnp.isfinite(magnitude), magnitude, 1.)
                step, change = step/scale, change/scale
                ys = jnp.dot(step, change)
                adequate = jnp.isfinite(ys) & (ys > 0.)
            else:
                adequate = ys > 1e-18
            adequate &= ys > 1e-12*jnp.linalg.norm(step)*jnp.linalg.norm(change)

            if inverse_update_block_size and n:
                from .bfgs_update import blocked_bfgs_update
                inverse, relative_change, finite_inverse = blocked_bfgs_update(
                    s['inverse'], step, change, block_size=inverse_update_block_size,
                    blocked=blocked, reset=~descent, update=adequate,transpose_gather=inverse_transpose_gather)
            elif migrad:
                # DavidonErrorUpdator: rank two (DFP), plus BFGS's term when dx.dg > dg.V.dg.
                delgam, hy = jnp.dot(step, change), base@change
                gvg = jnp.dot(change, hy)
                adequate = line['accepted'] & (delgam != 0.) & (gvg > 0.)

                def update(_):
                    d, c = jnp.where(delgam != 0., delgam, 1.), jnp.where(gvg > 0., gvg, 1.)
                    w = step/d-hy/c
                    result = jnp.outer(step, step)/d-jnp.outer(hy, hy)/c+jnp.where(delgam > gvg, gvg, 0.)*jnp.outer(w, w)
                    return .5*(result+result.T)
                change_matrix = jax.lax.cond(adequate, update, lambda _: jnp.zeros_like(base), operand=None)
                inverse = base+change_matrix

                # Dcovar in Minuit's internal coordinates: V_int = J V J with J = d(internal)/dx.
                w = (jnp.ones_like(x) if migrad_internal_scale is None
                     else migrad_internal_scale(candidate, arrays))
                weight = jnp.outer(w, w)

                def packed(m):
                    m = jnp.abs(m*weight)
                    return .5*(jnp.sum(m)+jnp.sum(jnp.diag(m)))
                relative_change = packed(change_matrix)/jnp.maximum(packed(inverse), jnp.finfo(initial.dtype).tiny)
                finite_inverse = jnp.all(jnp.isfinite(inverse))
            else:
                def update(_):
                    hy = base @ change
                    result = base + (ys+jnp.dot(change, hy))/(ys*ys)*jnp.outer(step, step)
                    result -= (jnp.outer(hy, step)+jnp.outer(step, hy))/ys
                    return .5*(result+result.T)
                inverse = jax.lax.cond(adequate, update, lambda _: base, operand=None)
                relative_change = jnp.sum(jnp.abs(inverse-base))/jnp.maximum(jnp.sum(jnp.abs(inverse)),jnp.finfo(initial.dtype).tiny)
                finite_inverse = jnp.all(jnp.isfinite(inverse))
            uncertainty = s['inverse_uncertainty']
            if stopping_criterion == 'edm':
                previous_uncertainty = jnp.where(descent, uncertainty, 1.)
                uncertainty = jnp.where(adequate, .5*(previous_uncertainty+relative_change), previous_uncertainty)
            accepted = line['accepted'].astype(jnp.int32)
            flat = line['accepted'] & (jnp.abs(newvalue-s['value']) <= 4*jnp.finfo(initial.dtype).eps*jnp.abs(s['value']))
            if migrad:
                pg1 = projected(candidate, newgradient)
                s = dict(s, migrad_edm=jnp.where(line['accepted'], .5*jnp.dot(pg1, base@pg1), s['migrad_edm']))
            return dict(s, x=candidate, value=newvalue, gradient=newgradient, inverse=inverse,
                        edm_directional_validated=jnp.array(False),
                        edm_guard_validated=jnp.array(False),edm_bundle_validated=jnp.array(False),
                        guard_direction_active=jnp.array(False),
                        iteration=s['iteration']+1,
                        function_evaluations=s['function_evaluations']+line['evaluations']+accepted,
                        gradient_evaluations=s['gradient_evaluations']+accepted,
                        line_search_evaluations=s['line_search_evaluations']+line['evaluations'],
                        resets=s['resets']+(~descent).astype(jnp.int32),
                        skipped_updates=s['skipped_updates']+(~adequate).astype(jnp.int32),
                        accepted_steps=s['accepted_steps']+accepted,
                        inverse_uncertainty=uncertainty,
                        roundoff_accepts=s['roundoff_accepts']+line['roundoff_used'].astype(jnp.int32),
                        maximum_roundoff_allowance=jnp.maximum(s['maximum_roundoff_allowance'],allowance),
                        line_ok=line['accepted'], flat_step=flat,
                        finite=jnp.isfinite(newvalue)
                        & jnp.all(jnp.isfinite(newgradient)) & finite_inverse)

        def check_directional(s):
            pg = projected(s['x'], s['gradient'])
            index = jnp.argmax(jnp.abs(pg)).astype(jnp.int32)
            directions = jnp.stack((jax.nn.one_hot(index, n, dtype=initial.dtype),
                                    pg / jnp.linalg.norm(pg)))
            # Stream two products through one HVP graph; retain no Hessian or
            # persistent gradient tape and never transfer fit state to the host.
            def curvature(direction):
                product = jax.jvp(lambda x: curvature_gradient(x, arrays), (s['x'],), (direction,))[1]
                return jnp.dot(direction, product)
            h = jax.lax.map(curvature, directions)
            slopes = directions @ pg
            valid = jnp.isfinite(h) & (h > 0.)
            decreases = jnp.where(valid, .5 * slopes**2 / h, jnp.inf)
            passed = jnp.all(jnp.isfinite(decreases) & (decreases < edm_tolerance))
            worst = jnp.argmax(decreases)
            direction = directions[worst]
            first = (s['edm_metric_repairs'] == 0) & ~passed
            checked = dict(s,
                edm_directional_checks=s['edm_directional_checks'] + 1,
                edm_directional_validated=passed,
                edm_directional_max=jnp.max(decreases),
                edm_first_repair_iteration=jnp.where(first, s['iteration'], s['edm_first_repair_iteration']),
                edm_first_repair_coordinate=jnp.where(first, index, s['edm_first_repair_coordinate']),
                edm_first_repair_value=jnp.where(first, s['value'], s['edm_first_repair_value']),
                edm_first_repair_gradient=jnp.where(first, slopes[worst], s['edm_first_repair_gradient']),
                edm_first_repair_curvature=jnp.where(first, h[worst], s['edm_first_repair_curvature']),
                edm_first_repair_estimated=jnp.where(first,
                    .5*jnp.dot(pg, s['inverse']@pg)*(1+3*s['inverse_uncertainty']),
                    s['edm_first_repair_estimated']),
                edm_first_repair_inverse_rayleigh=jnp.where(first,
                    jnp.dot(direction, s['inverse']@direction), s['edm_first_repair_inverse_rayleigh']))
            checked = dict(checked,edm_guard_validated=passed)
            def repair(t):
                from .bfgs_update import reset_directional_inverse
                bundle=local_hull(t['x'],t['value'],t['gradient'],arrays,lower,upper)
                # A small unscaled sample gradient alone cannot certify a
                # flat smooth direction. Check its exact directional curvature
                # too, and require an actual reduction from the raw score.
                q=bundle['gradient']; qnorm=jnp.linalg.norm(q)
                ratio=bundle['norm']/jnp.maximum(jnp.linalg.norm(pg),jnp.finfo(initial.dtype).tiny)
                candidate_stationary=bundle['sampled_stationary']&(ratio<.5)&jnp.all(jnp.isfinite(h)&(h>=0.))
                def bundle_curvature(_):
                    unit=q/jnp.maximum(qnorm,jnp.finfo(initial.dtype).tiny)
                    ds=jnp.stack((jax.nn.one_hot(jnp.argmax(jnp.abs(q)),n,dtype=initial.dtype),unit))
                    hs=jax.lax.map(curvature,ds); gs=ds@q
                    scores=jnp.where(jnp.isfinite(hs)&(hs>0.),.5*gs**2/hs,jnp.inf)
                    return jnp.max(scores)
                bundle_edm=jax.lax.cond(candidate_stationary&(qnorm>0.),bundle_curvature,
                    lambda _:jnp.where(candidate_stationary,0.,jnp.inf),operand=None)
                stationary=candidate_stationary&jnp.isfinite(bundle_edm)&(bundle_edm<edm_tolerance)
                useful=jnp.all(jnp.isfinite(q))&(bundle['norm']>0.)&(jnp.dot(pg,q)>0.)
                fallback=directions[worst]*slopes[worst]
                q=jnp.where(useful,q,fallback)
                norm=jnp.linalg.norm(q); unit=q/jnp.maximum(norm,jnp.finfo(initial.dtype).tiny)
                tangent_h=jax.lax.cond(stationary,lambda _:jnp.float64(1.),
                    lambda _:curvature(unit),operand=None)
                search_h=jnp.where(jnp.isfinite(tangent_h)&(tangent_h>0.),tangent_h,1.)
                metric=jax.lax.cond(stationary,lambda m:m,
                    lambda m:reset_directional_inverse(m,unit,search_h,
                        block_size=inverse_update_block_size or 128),t['inverse'])
                # Local gradient jumps supply normal curvature that smooth
                # HVPs omit, including while a tangent descent remains.
                # Waiting for sampled stationarity leaves that curvature
                # uncalibrated throughout the search. Calibrate along each
                # jump by ||delta_g||^2/(delta_g.delta_x), retaining orthogonal
                # search scales. This is not a covariance and does not replace
                # the gradient or move the fitted point. Unsolved QPs may still
                # propose a line-search direction, but never certify a stop.
                from .bfgs_update import replace_directional_inverse
                blocked=blocked_coordinates(t['x'],t['gradient'])
                def secant(i,carry):
                    metric,count=carry
                    step=bundle['steps'][i];change=jnp.where(blocked,0.,bundle['changes'][i])
                    ys=jnp.dot(step,change); norm_change=jnp.linalg.norm(change)
                    adequate=bundle['valid_samples'][i]&jnp.isfinite(ys)&(ys>1e-18)&(
                        ys>1e-12*jnp.linalg.norm(step)*norm_change)
                    def update(_):
                        new=replace_directional_inverse(metric,change/norm_change,
                            norm_change**2/ys,block_size=inverse_update_block_size or 128)
                        return new,count+1
                    return jax.lax.cond(adequate,update,lambda _:carry,operand=None)
                metric,secants=jax.lax.fori_loop(0,bundle['steps'].shape[0],secant,(metric,jnp.int32(0)))
                uncertainty=jnp.where(stationary&(secants==0),t['inverse_uncertainty'],1.)
                # No NLL descent beyond the tolerance since the previous
                # failed check: the repair did not move the fit.
                stalled=t['value']>t['edm_repair_reference']-edm_tolerance
                stalled_repairs=jnp.where(stationary,0,jnp.where(stalled,t['edm_stalled_repairs']+1,0))
                return dict(t,inverse=metric,
                    edm_stalled_repairs=stalled_repairs.astype(jnp.int32),
                    edm_repair_reference=jnp.where(stationary,jnp.inf,t['value']),
                    inverse_uncertainty=uncertainty,
                    edm_bundle_secant_updates=t['edm_bundle_secant_updates']+secants,
                    edm_guard_validated=stationary,edm_bundle_validated=stationary,
                    edm_bundle_checks=t['edm_bundle_checks']+1,
                    edm_bundle_evaluations=t['edm_bundle_evaluations']+bundle['samples'],
                    edm_bundle_hvps=t['edm_bundle_hvps']+(~stationary).astype(jnp.int32)
                        +2*(candidate_stationary&(qnorm>0.)).astype(jnp.int32),
                    edm_bundle_directional_max=bundle_edm,edm_bundle_gradient_ratio=ratio,
                    edm_bundle_norm=bundle['norm'],edm_bundle_gap=bundle['gap'],
                    edm_bundle_radius=bundle['radius'],edm_bundle_variation=bundle['variation'],
                    edm_bundle_qp_solved=bundle['solved'],edm_bundle_radii_checked=bundle['radii_checked'],
                    edm_bundle_gap_tolerance=bundle['gap_tolerance'],
                    function_evaluations=t['function_evaluations']+bundle['samples'],
                    gradient_evaluations=t['gradient_evaluations']+bundle['samples'],
                    guard_direction=-q/search_h,guard_direction_active=~stationary,
                    line_ok=t['line_ok']|stationary|useful,
                    edm_metric_repairs=t['edm_metric_repairs']+((~stationary)|(secants>0)).astype(jnp.int32))
            return jax.lax.cond(passed,lambda t:t,repair,checked)

        def progress_record(s, final, status=-1):
            # ``progress_offset`` keeps iteration counts increasing across
            # restarts of the same fit (exact-Hessian refinements).
            pg = projected(s['x'], s['gradient'])
            extra = {} if progress_parameters is None else dict(parameters=progress_parameters(s['x'], arrays))
            return dict(extra, iteration=s['iteration']+progress_offset, value=s['value'],
                edm=raw_edm(s)*(1+3*s['inverse_uncertainty']),
                max_gradient=jnp.max(jnp.abs(pg), initial=0.),
                directional_edm=s['edm_directional_max'], repairs=s['edm_metric_repairs'],
                validating=estimated_converged(s) & ~converged(s), active=condition(s),
                start=(s['iteration'] == 0) & (progress_offset == 0),
                final=jnp.array(final), status=jnp.asarray(status, jnp.int32),
                budget=jnp.asarray(budget, jnp.int64)+progress_offset,
                tolerance=jnp.float64(edm_threshold if stopping_criterion == 'edm' else gradient_tolerance),
                edm_criterion=jnp.array(stopping_criterion == 'edm'))

        def body(s):
            if edm_directional_check and stopping_criterion == 'edm' and n:
                # Keep one likelihood/HVP/hull graph for both guard sites.
                # Phase 0 checks prospective convergence, then takes the usual
                # step. Phase 1 checks a failed line search. This is the same
                # evaluation order as two explicit check_directional calls,
                # without duplicating their full-model compiler graphs.
                def guard_phase(carry):
                    phase,t=carry
                    required=jnp.where(phase==0,estimated_converged(t),
                                       ~t['line_ok']&t['finite'])
                    t=jax.lax.cond(required,check_directional,lambda q:q,t)
                    t=jax.lax.cond((phase==0)&~converged(t),step,lambda q:q,t)
                    return phase+1,t
                _,result=jax.lax.while_loop(lambda carry:carry[0]<2,
                    guard_phase,(jnp.int32(0),s))
                return result
            return step(s)

        if time_limit:
            # The host's deadline (``progress.deadline``) is asked at the start and between chunks of
            # steps, as the progress records below; a fit past it ends as one out of iterations (status 1).
            from .progress import emit, expired
            def timed_chunk(carry):
                s = carry[0]
                if progress_every:
                    emit(jnp.array(True), progress_record(s, False))
                end = s['iteration']+(progress_every or TIME_LIMIT_EVERY)
                s = jax.lax.while_loop(lambda t: condition(t) & (t['iteration'] < end), body, s)
                return s, expired(s['iteration'])
            result, _ = jax.lax.while_loop(lambda carry: condition(carry[0]) & ~carry[1], timed_chunk,
                                           (state, expired(state['iteration'])))
        elif progress_every:
            # A host callback inside the step loop changes how XLA compiles
            # it (results move at the 1e-11 level). Run the same steps in
            # chunks of ``progress_every`` with no callback inside, and send
            # the record between chunks, so results stay bit-identical.
            from .progress import emit
            def chunk(s):
                emit(jnp.array(True), progress_record(s, False))
                end = s['iteration']+progress_every
                return jax.lax.while_loop(lambda t: condition(t) & (t['iteration'] < end), body, s)
            result = jax.lax.while_loop(condition, chunk, state)
        else:
            result = jax.lax.while_loop(condition, body, state)
        status = jnp.where(~valid_initial, 4, jnp.where(~result['finite'], 3,
                 jnp.where(converged(result), 0, jnp.where(guard_stalled(result), 5,
                 jnp.where(~result['line_ok'], 2, 1)))))
        if progress_every:
            from .progress import emit
            emit(jnp.array(True), progress_record(result, True, status))
        pg = projected(result['x'], result['gradient'])
        return dict(result, status=status, projected_gradient=pg,
                    edm_hvp_evaluations=2*result['edm_directional_checks']+result['edm_bundle_hvps'],
                    estimated_edm=raw_edm(result),
                    corrected_estimated_edm=raw_edm(result)*(1+3*result['inverse_uncertainty']),
                    # Converged by the end rule, above the strict threshold (Minuit's "close to limit").
                    edm_close_to_limit=(status == 0) & ~(raw_edm(result)*(1+3*result['inverse_uncertainty']) < edm_threshold)
                        & (stopping_criterion == 'edm'))

    return optimize
