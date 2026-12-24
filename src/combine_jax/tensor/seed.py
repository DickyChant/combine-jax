"""Migrad's seed g2 from per-term second differences of structurally orthogonal parameters.

``multidim_profile.make_seed_scale`` takes g2 for each of the n free
parameters from the full NLL at x +- h_i e_i: 2n NLL evaluations. The NLL is a
sum of independent terms (channels and constraints, ``model.make_model_terms``),
and most parameters enter few of them. Parameters that share no term can be
shifted together: each term then sees at most one of them, and that
parameter's g2 is the sum of its terms' second differences, the same numbers
the direct seed sums (up to rounding of the other terms, which cancel exactly
there). Greedy colouring of the parameters by shared terms gives K colours,
and the seed costs 2K+1 evaluations of the term vector (Curtis, Powell and
Reid's compression, applied to central second differences).

Which terms a parameter enters comes from a one-time probe: per-term
reverse-mode derivatives at a point inside the seed's box, block by block (the
binned block's structural pullback is a custom VJP, which has no forward mode).
Nonzero or non-finite derivatives count as dependence. A parameter with no detected term
(unused, or flat at the probe point) gets a colour of its own over all terms,
which is the direct seed's computation for it.

The probe cannot see a dependence that is flat at its point (an active floor, a
piecewise function). The seed itself checks for one at no extra cost: in each
colour, a term that changes although none of the colour's parameters is known
to enter it reveals a missed dependence, and would also have mixed a cross
term into another parameter's g2. Such a seed is discarded and the direct seed
taken instead (``STRAY_TOLERANCE``). A missed term that a colour-mate does enter
is not caught: that mate's g2 then carries a cross term. Only Migrad's starting
metric depends on the seed, not where a fit converges.
"""
import time

import numpy as np

from .multidim_profile import SEED_ROUNDOFF_ULPS, unusable_seed_scale

# Probe offsets within the seed's box: a fixed pseudo-random point, so the plan is reproducible.
PROBE_SEED = 20261210
# A term none of a colour's parameters enters must not change when the colour moves:
# its inputs are the same. Allow reduction-order rounding, |d| <= 1e-12*max(1, |term|).
STRAY_TOLERANCE = 1e-12


def seed_steps(point, lower, upper, scale, free, xp):
    """The direct seed's steps: 0.1*scale, shortened to half the room to the nearer bound."""
    step = xp.minimum(.1*scale, .5*xp.minimum(point-lower, upper-point))[free]
    return step, step > 0


def make_seed_probe(blocks, free, *, batch_size=1):
    """``probe(inputs, arrays)``: per block, (dependence pattern, values) at the probe point.

    ``inputs`` are the seed's rows (point, lower, upper, scale). The pattern of
    a block with m terms is an (m, n) boolean array over the n ``free``
    parameters. Each free parameter with room for a step is moved by 0.25-0.75
    of its step, with a pseudo-random sign, away from points such as an Asimov
    minimum where every channel's gradient vanishes.
    """
    import jax
    import jax.numpy as jnp
    free = np.asarray(free)
    n = len(free)
    rng = np.random.default_rng(PROBE_SEED)
    offsets = rng.uniform(.25, .75, n)*rng.choice([-1., 1.], n)
    width = batch_size if batch_size > 1 else None

    def probe(inputs, arrays):
        point, lower, upper, scale = inputs
        step, usable = seed_steps(point, lower, upper, scale, free, jnp)
        anchor = point.at[free].add(jnp.where(usable, jnp.asarray(offsets)*step, 0.))
        z0 = anchor[free]
        results = []
        for _, function in blocks:
            def block(z, function=function):
                return function(anchor.at[free].set(z), arrays)
            value = block(z0)
            m = value.shape[0]
            if not m or not n:
                results.append((jnp.zeros((m, n), dtype=bool), value))
                continue
            _, pullback = jax.vjp(block, z0)

            def row(i, pullback=pullback, m=m, dtype=value.dtype):
                (cotangent,) = pullback(jnp.zeros(m, dtype=dtype).at[i].set(1.))
                return (cotangent != 0) | ~jnp.isfinite(cotangent)
            results.append((jax.lax.map(row, jnp.arange(m), batch_size=width), value))
        return results
    return probe


def colour_parameters(pattern):
    """Greedy colouring of the parameters (columns) so that no term (row) has two of one colour.

    ``pattern`` is an (m, n) boolean array. Returns ``(colours, pairs, report)``:
    the colour of each parameter, the (term, parameter) pairs that carry each
    parameter's second differences, and plan statistics. Parameters with no
    term take a colour of their own and every term.
    """
    pattern = np.asarray(pattern, dtype=bool)
    m, n = pattern.shape
    by_parameter = np.ascontiguousarray(pattern.T)
    terms_of = [np.flatnonzero(by_parameter[i]) for i in range(n)]
    support = pattern.sum(axis=1)
    weight = np.array([int(support[t].sum()) for t in terms_of])
    colours = np.full(n, -1, dtype=np.int64)
    capacity = max(8, int(support.max(initial=0))+1)
    used = np.zeros((m, capacity), dtype=bool)
    count = 0
    unknown = [i for i in range(n) if not len(terms_of[i])]
    for i in sorted((i for i in range(n) if len(terms_of[i])), key=lambda i: (-weight[i], i)):
        forbidden = used[terms_of[i]].any(axis=0)
        free_colours = np.flatnonzero(~forbidden[:count])
        if len(free_colours):
            colour = int(free_colours[0])
        else:
            colour = count
            count += 1
            if count > used.shape[1]:
                used = np.concatenate([used, np.zeros((m, used.shape[1]), dtype=bool)], axis=1)
        colours[i] = colour
        used[terms_of[i], colour] = True
    for i in unknown:
        colours[i] = count
        count += 1
    rows, columns = [], []
    for i in range(n):
        terms = terms_of[i] if len(terms_of[i]) else np.arange(m)
        rows.append(terms)
        columns.append(np.full(len(terms), i, dtype=np.int64))
    rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    columns = np.concatenate(columns) if columns else np.zeros(0, dtype=np.int64)
    report = dict(terms=int(m), free_parameters=int(n), colours=int(count),
                  unknown_support=len(unknown), pairs=int(len(rows)),
                  max_term_support=int(support.max(initial=0)),
                  max_parameter_terms=int(max((len(t) for t in terms_of), default=0)))
    return colours, (rows.astype(np.int32), columns.astype(np.int32)), report


def make_compressed_seed_scale(terms, free, colours, *, batch_size=1):
    """Migrad's seed scales as ``make_seed_scale``, from 2K+1 term-vector evaluations.

    ``evaluate((inputs, plan), arrays)``: ``inputs`` as ``make_seed_scale``'s
    rows; ``plan`` holds the parameters' ``colour`` and the (term, parameter)
    ``rows``/``columns`` pairs of ``colour_parameters``. ``colours`` (K) is
    static. Same steps, same fallbacks: a parameter without room for a step,
    with g2 <= 0 or not finite, or with a second difference within
    ``SEED_ROUNDOFF_ULPS`` units of rounding of the NLL, keeps its scale (10x
    a bound-shortened step, ``unusable_seed_scale``); if the NLL is not finite at
    the point, every parameter does, as the direct seed's g2 are then NaN.
    Returns ``(scale, stray)``: ``stray`` is the largest change of a term no
    parameter of the moving colour is known to enter, in units of
    ``STRAY_TOLERANCE*max(1, |term|)``; above 1 the plan missed a dependence.
    """
    import jax
    import jax.numpy as jnp
    free = np.asarray(free)
    n = len(free)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Seed batch size must be a positive integer')
    width = min(batch_size, max(colours, 1))
    batches = -(-colours//width)

    def evaluate(arguments, arrays):
        (point, lower, upper, scale), plan = arguments
        step, usable = seed_steps(point, lower, upper, scale, free, jnp)
        step = jnp.where(usable, step, 1.)
        center = terms(point, arrays)
        rows, columns, colour_of = plan['rows'], plan['columns'], plan['colour']

        def colour_g2(colour):
            shift = jnp.zeros_like(point).at[free].set(jnp.where(usable & (colour_of == colour), step, 0.))
            plus, minus = terms(point+shift, arrays), terms(point-shift, arrays)
            d = plus+minus-2*center
            mine = colour_of[columns] == colour
            attributed = jnp.zeros(d.shape[0], dtype=jnp.int32).at[rows].add(mine.astype(jnp.int32)) > 0
            limit = STRAY_TOLERANCE*jnp.maximum(1., jnp.abs(center))
            moved = jnp.maximum(jnp.abs(plus-center), jnp.abs(minus-center))
            stray = jnp.max(jnp.where(attributed, 0., moved/limit), initial=0.)
            return jax.ops.segment_sum(jnp.where(mine, d[rows], 0.), columns, num_segments=n), stray

        def body(state, block):
            # Padding colours (index >= K) move nothing; their pairs are masked out.
            total, stray = state
            sums, strays = jax.vmap(colour_g2)(block)
            return (total+jnp.sum(sums, axis=0), jnp.maximum(stray, jnp.max(strays))), None
        order = jnp.arange(batches*width).reshape(batches, width)
        (sums, stray), _ = jax.lax.scan(body, (jnp.zeros(n, dtype=point.dtype), jnp.zeros((), dtype=point.dtype)),
                                        order)
        g2 = sums/step**2
        # The direct seed's rounding test, on the same NLL: the terms sum to it with the offset.
        total = jnp.sum(center)+arrays['offset']
        resolved = jnp.abs(sums) > SEED_ROUNDOFF_ULPS*jnp.finfo(total.dtype).eps*jnp.maximum(1., jnp.abs(total))
        good = usable & jnp.isfinite(g2) & (g2 > 0) & jnp.isfinite(jnp.sum(center)) & resolved
        seeded = jnp.where(good, 1/jnp.sqrt(jnp.where(good, g2, 1.)), unusable_seed_scale(scale[free], step, usable))
        return scale.at[free].set(seeded), stray
    return evaluate


def direct_seed_function(driver):
    """The jitted direct seed, ``((point, inputs), arrays) -> scale``, at the driver's batch width."""
    import jax
    from .multidim_profile import make_seed_scale
    evaluate = make_seed_scale(driver._function, driver._seed_free, batch_size=driver.seed_batch_size)
    return jax.jit(lambda q, arrays: evaluate(q[1].at[0].set(q[0]), arrays))


def halve_seed_batch(driver):
    """After a guard trip: ``seed_batch_size`` evaluations at a time, halved as the Hessian columns are."""
    if driver.seed_batch_size == 1:
        return False
    driver.seed_batch_size //= 2
    return True


def seed_scale(driver, point, arrays):
    """Migrad's seed scales at ``point`` for a profile driver, compiled on first use.

    The driver supplies ``_function``, ``_seed_free``, ``_seed_inputs``,
    ``seed_batch_size``, ``executables``, ``timings``, ``_compile``,
    ``_compiler_memory_limit_gib``, ``_seed_terms`` (``make_model_terms`` or
    None) and ``seed_method`` ('compressed' or 'direct'); the outcome is
    recorded in ``driver.seed_report``. A compressed plan is made once, at the
    first seed point: probe, colouring, and a check that the terms sum to the
    driver's NLL there. Without terms, with a non-finite probe, a failed check
    or no fewer evaluations, the driver keeps the direct seed.
    """
    import jax
    report = driver.seed_report
    if report.get('method') is None:
        _plan(driver, point, arrays)
    compressed = report['method'] == 'compressed'
    name = 'seed_compressed' if compressed else 'seed_scale'
    while name not in driver.executables:
        if compressed:
            evaluate = make_compressed_seed_scale(driver._seed_terms[0], driver._seed_free, report['colours'],
                                                  batch_size=driver.seed_batch_size)
            function = jax.jit(lambda q, arrays: evaluate((q[1][0].at[0].set(q[0]), q[1][1]), arrays))
            arguments = ((point, (driver._seed_inputs, driver._seed_plan)), arrays)
        else:
            function = direct_seed_function(driver)
            arguments = ((point, driver._seed_inputs), arrays)
        try:
            driver.executables[name] = driver._compile(function, arguments, name, driver._compiler_memory_limit_gib)
        except MemoryError:
            if not halve_seed_batch(driver):
                raise
    start = time.perf_counter()
    inputs = (driver._seed_inputs, driver._seed_plan) if compressed else driver._seed_inputs
    scale = jax.block_until_ready(driver.executables[name]((point, inputs), arrays))
    driver.timings['seed_seconds'] = driver.timings.get('seed_seconds', 0.)+time.perf_counter()-start
    if compressed:
        scale, stray = scale
        stray = float(stray)
        report['stray_max'] = max(report.get('stray_max', 0.), stray)
        if not stray <= 1.:
            # A term moved with no parameter of its colour known to enter it: the probe missed a
            # dependence, and a cross term may be in another parameter's g2. Seed directly from now on.
            _direct(driver, f'a term changed {stray:.3g} times the stray tolerance with no parameter '
                    'of its colour known to enter it (a dependence the probe missed)')
            return seed_scale(driver, point, arrays)
    report['seeds'] = report.get('seeds', 0)+1
    report['batch_size'] = driver.seed_batch_size
    return scale


def common_scale(driver, point, arrays):
    """Migrad's seed scales at ``point`` for the parameters outside every RooMultiPdf, the full vector.

    A discrete search (``discrete_fit``) keeps the scales of the alternatives' own shape parameters
    (``condition_shape_scales``); every other parameter takes 1/sqrt(g2), as Migrad starts, instead of its
    stored error or a tenth of its value. A weakly constrained parameter has a small gradient: on a scale
    far below its uncertainty the estimated EDM then passes at the start (strategy 0), with the NLL still
    above the minimum. Taken once, at the first global fit's start (2 NLL evaluations a parameter); toys
    reuse them.
    """
    import jax
    import numpy as np
    if driver.common_seed is not None:
        return driver.common_seed
    from .multidim_profile import make_seed_scale
    free = np.asarray(jax.device_get(driver._seed_free))
    free = free[~np.asarray(driver.union)[free]]
    if not len(free):
        driver.common_seed = driver._seed_inputs[3]
        return driver.common_seed
    while 'seed_common' not in driver.executables:
        evaluate = make_seed_scale(driver._function, free, batch_size=driver.seed_batch_size)
        function = jax.jit(lambda q, arrays: evaluate(q[1].at[0].set(q[0]), arrays))
        try:
            driver.executables['seed_common'] = driver._compile(function, ((point, driver._seed_inputs), arrays),
                                                                'seed_common', driver._compiler_memory_limit_gib)
        except MemoryError:
            if not halve_seed_batch(driver):
                raise
    start = time.perf_counter()
    driver.common_seed = jax.block_until_ready(driver.executables['seed_common']((point, driver._seed_inputs), arrays))
    driver.timings['seed_seconds'] = driver.timings.get('seed_seconds', 0.)+time.perf_counter()-start
    return driver.common_seed


def _direct(driver, reason):
    n = len(driver._seed_free)
    driver.seed_report.update(method='direct', reason=reason, evaluations_per_seed=2*n+1, free_parameters=n)


def _plan(driver, point, arrays):
    import jax
    import jax.numpy as jnp
    if driver.seed_method == 'direct':
        return _direct(driver, 'requested')
    if driver._seed_terms is None:
        return _direct(driver, driver.seed_report.get('reason') or 'model has no term decomposition')
    start = time.perf_counter()
    terms, blocks = driver._seed_terms
    free = driver._seed_free
    while 'seed_probe' not in driver.executables:
        probe = make_seed_probe(blocks, free, batch_size=driver.seed_batch_size)

        def check(q, arrays):
            inputs = q[1].at[0].set(q[0])
            # The terms must sum to the driver's NLL at the seed point.
            return probe(inputs, arrays), driver._function(q[0], arrays), jnp.sum(terms(q[0], arrays))+arrays['offset']
        try:
            driver.executables['seed_probe'] = driver._compile(jax.jit(check), ((point, driver._seed_inputs), arrays),
                                                                'seed_probe', driver._compiler_memory_limit_gib)
        except MemoryError as exc:
            if driver.seed_batch_size == 1:
                return _direct(driver, 'probe above the memory guard: '+str(exc)[:200])
            driver.seed_batch_size //= 2
    blocks_out, total, summed = driver.executables['seed_probe']((point, driver._seed_inputs), arrays)
    probe_seconds = time.perf_counter()-start
    total, summed = float(total), float(summed)
    patterns = [np.asarray(p) for p, _ in blocks_out]
    values = [np.asarray(v) for _, v in blocks_out]
    sizes = {name: int(len(v)) for (name, _), v in zip(blocks, values, strict=True)}
    driver.seed_report.update(blocks=sizes, probe_seconds=probe_seconds)
    if not (np.isfinite(total) and abs(summed-total) <= 1e-9*max(1., abs(total))):
        return _direct(driver, f'terms sum to {summed!r}, the NLL is {total!r}')
    if not all(np.all(np.isfinite(v)) for v in values):
        return _direct(driver, 'non-finite term at the probe point')
    colours, (rows, columns), report = colour_parameters(np.concatenate(patterns, axis=0))
    n = len(free)
    plan_seconds = time.perf_counter()-start
    if 2*report['colours']+1 >= 2*n+1:
        driver.seed_report.update(report, plan_seconds=plan_seconds)
        return _direct(driver, 'no fewer evaluations than the direct seed')
    driver._seed_plan = jax.device_put(dict(colour=colours.astype(np.int32), rows=rows, columns=columns))
    driver.seed_report.update(report, method='compressed', reason=None, plan_seconds=plan_seconds,
                              evaluations_per_seed=2*report['colours']+1,
                              direct_evaluations_per_seed=2*n+1)
    driver.timings['seed_plan_seconds'] = plan_seconds
