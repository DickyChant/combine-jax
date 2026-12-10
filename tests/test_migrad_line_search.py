"""Migrad's parabolic line search in JAX against a line-by-line Python transcription of MnLineSearch."""
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.tensor.migrad_line_search import migrad_line_search

jax.config.update('jax_enable_x64', True)
EPS = 4*np.finfo(float).eps
EPS2 = 2*math.sqrt(EPS)


def reference(phi, f0, gdel, slamin):
    """MnLineSearch::operator() (Minuit2, ROOT 6.32), with phi(slam) the NLL along the step."""
    calls = [0]

    def f(x):
        calls[0] += 1
        return phi(x)
    overall, undral, toler, slambg, alpha, maxiter = 1000., -100., .05, 5., 2., 12
    niter = 1
    if abs(slamin) < EPS:
        slamin = EPS
    slamin *= EPS2
    f1 = f(1.)
    niter += 1
    fvmin, xvmin = f0, 0.
    if f1 < f0:
        fvmin, xvmin = f1, 1.
    toler8, slamax, flast, slam = toler, slambg, f1, 1.
    p0, p1 = (0., f0), (slam, flast)
    f2 = 0.
    while True:
        iterate = False
        denom = 2.*(flast-f0-gdel*slam)/(slam*slam)
        slam = -gdel/denom if denom != 0 else 1.
        slam_neg = None
        if slam < 0.:
            slam_neg = 2*slam-1
            slam = slamax
        slam = max(min(slam, slamax), toler8)
        if slam < slamin:
            return xvmin, fvmin, calls[0]
        if abs(slam-1.) < toler8 and p1[1] < p0[1]:
            return xvmin, fvmin, calls[0]
        if abs(slam-1.) < toler8:
            slam = 1.+toler8
        f2 = f(slam)
        niter += 1
        if slam_neg is not None:
            f2alt = f(slam_neg)
            if f2alt < f2:
                slam, f2 = slam_neg, f2alt
                undral += slam
        if f2 < fvmin:
            fvmin, xvmin = f2, slam
        if abs(p0[1]-fvmin) < abs(fvmin)*EPS:
            iterate = True
            flast = f2
            toler8 = toler*slam
            overall = slam-toler8
            slamax = overall
            p1 = (slam, flast)
        if not (iterate and niter < maxiter):
            break
    if niter >= maxiter:
        return xvmin, fvmin, calls[0]
    p2 = (slam, f2)
    while True:
        slamax = max(slamax, alpha*abs(xvmin))
        (x1, y1), (x2, y2), (x3, y3) = p0, p1, p2
        dx12, dx13, dx23 = x1-x2, x1-x3, x2-x3
        xm = (x1+x2+x3)/3.
        x1, x2, x3 = x1-xm, x2-xm, x3-xm
        a = y1/(dx12*dx13)-y2/(dx12*dx23)+y3/(dx13*dx23)
        b = -y1*(x2+x3)/(dx12*dx13)+y2*(x1+x3)/(dx12*dx23)-y3*(x1+x2)/(dx13*dx23)
        b -= 2.*xm*a
        if a < EPS2:
            slam = xvmin+slamax if 2.*a*xvmin+b < 0. else xvmin-slamax
        else:
            slam = min(max(-b/(2.*a), xvmin-slamax), xvmin+slamax)
        slam = min(slam, overall) if slam > 0. else max(slam, undral)
        f3 = 0.
        while True:
            iterate = False
            toler9 = max(toler8, abs(toler8*slam))
            if abs(p0[0]-slam) < toler9 or abs(p1[0]-slam) < toler9 or abs(p2[0]-slam) < toler9:
                return xvmin, fvmin, calls[0]
            f3 = f(slam)
            if f3 > p0[1] and f3 > p1[1] and f3 > p2[1]:
                if slam > xvmin:
                    overall = min(overall, slam-toler8)
                if slam < xvmin:
                    undral = max(undral, slam+toler8)
                slam = .5*(slam+xvmin)
                iterate = True
                niter += 1
            if not (iterate and niter < maxiter):
                break
        if niter >= maxiter:
            return xvmin, fvmin, calls[0]
        p3 = (slam, f3)
        if p0[1] > p1[1] and p0[1] > p2[1]:
            p0 = p3
        elif p1[1] > p0[1] and p1[1] > p2[1]:
            p1 = p3
        else:
            p2 = p3
        if f3 < fvmin:
            fvmin, xvmin = f3, slam
        else:
            if slam > xvmin:
                overall = min(overall, slam-toler8)
            if slam < xvmin:
                undral = max(undral, slam+toler8)
        niter += 1
        if niter >= maxiter:
            break
    return xvmin, fvmin, calls[0]


# Lines through NLL-like shapes: (phi(t), its slope at 0), with parameters c.
SHAPES = {
    'quadratic': lambda t, c: c[0]+c[1]*t+.5*c[2]*t**2,
    'quartic': lambda t, c: c[0]+c[1]*t+.5*c[2]*t**2+c[3]*t**4,
    'poisson': lambda t, c: c[0]+jnp.exp(c[2]*t)*c[3]-c[4]*c[2]*t+c[1]*t,
    'wavy': lambda t, c: c[0]+c[1]*t+.5*c[2]*t**2+.3*jnp.sin(5*t*c[3]),
}


def cases(seed=11, count=60):
    rng = np.random.default_rng(seed)
    for name, phi in SHAPES.items():
        for _ in range(count):
            c = rng.normal(size=5)
            c[0] = rng.uniform(1e2, 1e7)            # NLL offsets as large as HIG-21-012's
            c[2] = rng.choice([abs(c[2])*rng.uniform(.01, 20), -abs(c[2])]) if name != 'poisson' else rng.uniform(.1, 2)
            c[3], c[4] = abs(c[3])+.5, abs(c[4])+.5
            c[1] = -abs(c[1])*rng.uniform(.1, 10)  # a descent direction
            slope = float(jax.grad(lambda t: phi(t, c))(0.))
            if slope >= 0:
                continue
            yield name, phi, c, slope, float(rng.uniform(0, 3))


@functools.lru_cache
def searcher(name):
    return jax.jit(lambda c, f0, slope, slamin: migrad_line_search(
        lambda t: SHAPES[name](t, c), f0, slope, slamin=slamin, lowest=-jnp.inf, highest=jnp.inf))


@pytest.mark.parametrize('name,phi,c,slope,slamin', list(cases()))
def test_matches_minuits_line_search(name, phi, c, slope, slamin):
    c = jnp.asarray(c)
    line = jax.jit(phi)
    f0 = float(line(0., c))
    xref, fref, nref = reference(lambda t: float(line(t, c)), f0, slope, slamin)
    xvmin, fvmin, evaluations = jax.device_get(searcher(name)(c, f0, slope, slamin))
    # Every branch is taken as Minuit takes it, so the evaluations agree. The parabolas cancel
    # NLLs of up to 1e7 and XLA contracts multiply-adds, so steps agree to 1e-6, NLLs closer.
    assert int(evaluations) == nref
    assert float(xvmin) == pytest.approx(xref, rel=1e-6, abs=1e-300)
    assert float(fvmin) == pytest.approx(fref, rel=1e-13)


def test_trials_stay_in_the_box_and_start_at_its_edge():
    # The unconstrained minimum is at t = 3; the box allows (-0.2, 0.6].
    seen = []
    phi = lambda t: 10.+(t-3.)**2  # noqa: E731
    xvmin, fvmin, evaluations = migrad_line_search(
        lambda t: jax.debug.callback(seen.append, t) or phi(t), 19., -6., slamin=1., lowest=-.2, highest=.6)
    jax.effects_barrier()
    assert float(seen[0]) == .6 and all(-.2 <= float(t) <= .6 for t in seen)
    assert float(xvmin) == pytest.approx(.6) and int(evaluations) == len(seen)


def test_no_lower_point_returns_a_zero_step():
    # A step up the slope: every trial is worse, as when the metric is not a descent metric.
    xvmin, fvmin, evaluations = migrad_line_search(lambda t: 5.+t**2+t, 5., -1e-30, slamin=1.,
                                                   lowest=-jnp.inf, highest=jnp.inf)
    assert float(xvmin) == 0. and float(fvmin) == 5. and int(evaluations) >= 1
