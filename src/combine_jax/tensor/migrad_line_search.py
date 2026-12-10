"""Minuit2's MnLineSearch (Migrad's parabolic line search) as a JAX state machine.

``migrad_line_search(value, f0, gdel, ...)`` follows MnLineSearch::operator() of
Minuit2 (ROOT 6.32): a first trial at the full step, a parabola through f0, the
directional derivative ``gdel`` and that trial, then three-point parabolas
until a trial falls within tolerance of an existing point or twelve
iterations pass. It returns the best step multiple found (0 if none lowered
the NLL), its NLL and the number of NLL evaluations.

``value(slam)`` evaluates the NLL at the start plus ``slam`` times the step.
Combine-jax keeps box bounds where Minuit transforms bounded parameters, so
trials are confined to the feasible multiples ``[lowest, highest]``: the
first trial is min(1, highest), and Minuit's extrapolation limits (5 for the
first parabola, 1000 and -100 overall) are cut at the box. Without a bound
in reach the search is Minuit's.
"""

TOLER, SLAMBG, ALPHA, MAXITER = .05, 5., 2., 12

# Modes of the state machine: each pass makes at most one NLL evaluation.
FIRST, NEGATIVE, OUTER, INNER, DONE = range(5)


def migrad_line_search(value, f0, gdel, *, slamin, lowest, highest):
    import jax
    import jax.numpy as jnp
    eps = 4*jnp.finfo(jnp.float64).eps
    eps2 = 2*jnp.sqrt(eps)
    f0 = jnp.asarray(f0, jnp.float64)
    slamin = jnp.where(jnp.abs(slamin) < eps, eps, slamin)*eps2
    first = jnp.minimum(1., highest)
    f1 = value(first)
    improved = f1 < f0
    s = dict(mode=jnp.int32(FIRST), niter=jnp.int32(2), evaluations=jnp.int32(1),
             fvmin=jnp.where(improved, f1, f0), xvmin=jnp.where(improved, first, 0.),
             toler8=jnp.float64(TOLER), slamax=jnp.minimum(SLAMBG, highest),
             overall=jnp.minimum(1000., highest), undral=jnp.maximum(-100., lowest),
             flast=f1, slam=first, slam_negative=jnp.float64(0.), f2=jnp.float64(0.),
             p0=jnp.stack([0., f0]), p1=jnp.stack([first, f1]), p2=jnp.zeros(2))

    def typed(branch):
        # Branch outputs keep the state's dtypes (Python constants would widen them).
        return lambda s: {k: jnp.asarray(v, dtype=s[k].dtype) for k, v in branch(s).items()}

    def decide(s):
        """The trial multiple for this pass, or DONE (Minuit's early returns)."""
        def first_parabola(s):
            slam, flast = s['slam'], s['flast']
            denom = 2.*(flast-f0-gdel*slam)/(slam*slam)
            trial = jnp.where(denom != 0., -gdel/jnp.where(denom != 0., denom, 1.), first)
            negative = trial < 0.
            slam_negative = jnp.maximum(2*trial-1, lowest)
            trial = jnp.where(negative, s['slamax'], trial)
            trial = jnp.maximum(jnp.minimum(trial, s['slamax']), s['toler8'])
            near = jnp.abs(trial-first) < s['toler8']
            done = (trial < slamin) | (near & (s['p1'][1] < s['p0'][1]))
            trial = jnp.minimum(jnp.where(near, first+s['toler8'], trial), highest)
            return dict(s, mode=jnp.where(done, DONE, FIRST), slam=trial,
                        slam_negative=jnp.where(negative, slam_negative, jnp.nan))

        def negative(s):
            return s

        def outer(s):
            xvmin = s['xvmin']
            slamax = jnp.maximum(s['slamax'], ALPHA*jnp.abs(xvmin))
            (x1, y1), (x2, y2), (x3, y3) = s['p0'], s['p1'], s['p2']
            dx12, dx13, dx23 = x1-x2, x1-x3, x2-x3
            xm = (x1+x2+x3)/3.
            x1, x2, x3 = x1-xm, x2-xm, x3-xm
            a = y1/(dx12*dx13)-y2/(dx12*dx23)+y3/(dx13*dx23)
            b = -y1*(x2+x3)/(dx12*dx13)+y2*(x1+x3)/(dx12*dx23)-y3*(x1+x2)/(dx13*dx23)
            b = b-2.*xm*a
            flat = a < eps2
            slopem = 2.*a*xvmin+b
            trial = jnp.where(flat, jnp.where(slopem < 0., xvmin+slamax, xvmin-slamax),
                              jnp.clip(-b/(2.*jnp.where(flat, 1., a)), xvmin-slamax, xvmin+slamax))
            trial = jnp.where(trial > 0., jnp.minimum(trial, s['overall']), jnp.maximum(trial, s['undral']))
            return inner(dict(s, slamax=slamax, slam=trial))

        def inner(s):
            slam = s['slam']
            toler9 = jnp.maximum(s['toler8'], jnp.abs(s['toler8']*slam))
            near = ((jnp.abs(s['p0'][0]-slam) < toler9) | (jnp.abs(s['p1'][0]-slam) < toler9)
                    | (jnp.abs(s['p2'][0]-slam) < toler9))
            return dict(s, mode=jnp.where(near, DONE, INNER))

        def done(s):
            return s
        return jax.lax.switch(s['mode'], tuple(map(typed, (first_parabola, negative, outer, inner, done))), s)

    def trial_of(s):
        return jnp.where(s['mode'] == NEGATIVE, s['slam_negative'], s['slam'])

    def process(s, f):
        """Minuit's bookkeeping after the NLL ``f`` at this pass's trial."""
        def after_first(s):
            slam, f2 = s['slam'], f
            pending = ~jnp.isnan(s['slam_negative'])
            s = dict(s, f2=f2, niter=s['niter']+1)
            return jax.lax.cond(pending, typed(lambda s: dict(s, mode=NEGATIVE)), typed(settle_first), s)

        def after_negative(s):
            better = f < s['f2']
            slam = jnp.where(better, s['slam_negative'], s['slam'])
            s = dict(s, slam=slam, f2=jnp.where(better, f, s['f2']),
                     undral=jnp.where(better, s['undral']+slam, s['undral']), slam_negative=jnp.nan)
            return settle_first(s)

        def settle_first(s):
            slam, f2 = s['slam'], s['f2']
            lower = f2 < s['fvmin']
            fvmin, xvmin = jnp.where(lower, f2, s['fvmin']), jnp.where(lower, slam, s['xvmin'])
            stalled = jnp.abs(s['p0'][1]-fvmin) < jnp.abs(fvmin)*eps
            toler8 = jnp.where(stalled, TOLER*slam, s['toler8'])
            overall = jnp.where(stalled, slam-toler8, s['overall'])
            s = dict(s, fvmin=fvmin, xvmin=xvmin, toler8=toler8, overall=overall,
                     slamax=jnp.where(stalled, overall, s['slamax']),
                     flast=jnp.where(stalled, f2, s['flast']),
                     p1=jnp.where(stalled, jnp.stack([slam, f2]), s['p1']),
                     p2=jnp.stack([slam, f2]))
            limit = s['niter'] >= MAXITER
            mode = jnp.where(limit, DONE, jnp.where(stalled, FIRST, OUTER))
            return dict(s, mode=mode)

        def after_inner(s):
            slam = s['slam']
            worse = (f > s['p0'][1]) & (f > s['p1'][1]) & (f > s['p2'][1])

            def halve(s):
                overall = jnp.where(slam > s['xvmin'], jnp.minimum(s['overall'], slam-s['toler8']), s['overall'])
                undral = jnp.where(slam < s['xvmin'], jnp.maximum(s['undral'], slam+s['toler8']), s['undral'])
                niter = s['niter']+1
                return dict(s, overall=overall, undral=undral, niter=niter, slam=.5*(slam+s['xvmin']),
                            mode=jnp.where(niter < MAXITER, INNER, DONE))

            def accept(s):
                p3 = jnp.stack([slam, f])
                y0, y1, y2 = s['p0'][1], s['p1'][1], s['p2'][1]
                replace0 = (y0 > y1) & (y0 > y2)
                replace1 = ~replace0 & (y1 > y0) & (y1 > y2)
                replace2 = ~replace0 & ~replace1
                lower = f < s['fvmin']
                overall = jnp.where(~lower & (slam > s['xvmin']), jnp.minimum(s['overall'], slam-s['toler8']),
                                    s['overall'])
                undral = jnp.where(~lower & (slam < s['xvmin']), jnp.maximum(s['undral'], slam+s['toler8']),
                                   s['undral'])
                niter = s['niter']+1
                return dict(s, p0=jnp.where(replace0, p3, s['p0']), p1=jnp.where(replace1, p3, s['p1']),
                            p2=jnp.where(replace2, p3, s['p2']),
                            fvmin=jnp.where(lower, f, s['fvmin']), xvmin=jnp.where(lower, slam, s['xvmin']),
                            overall=overall, undral=undral, niter=niter,
                            mode=jnp.where(niter < MAXITER, OUTER, DONE))
            limit = s['niter'] >= MAXITER
            return jax.lax.cond(worse, typed(halve), typed(lambda s: jax.lax.cond(
                limit, typed(lambda s: dict(s, mode=DONE)), typed(accept), s)), s)
        branch = jnp.where(s['mode'] == NEGATIVE, 1, jnp.where(s['mode'] == INNER, 2, 0))
        return jax.lax.switch(branch, tuple(map(typed, (after_first, after_negative, after_inner))), s)

    def body(s):
        s = decide(s)

        def evaluate(s):
            f = value(trial_of(s))
            return process(dict(s, evaluations=s['evaluations']+1), f)
        return jax.lax.cond(s['mode'] == DONE, typed(lambda s: s), typed(evaluate), s)

    s = jax.lax.while_loop(lambda s: s['mode'] != DONE, body, s)
    return s['xvmin'], s['fvmin'], s['evaluations']
