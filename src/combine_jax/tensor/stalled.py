"""Fits that end on a false estimated EDM.

A quasi-Newton fit without a Hessian (strategy 0) stops on the EDM of its approximate metric. Where the
curvature changes by orders of magnitude, such as a yield multiplier with a Poisson constraint -n log(x) that a
step takes next to x = 0, that metric can be far too small along one parameter: the EDM then passes with a
steep gradient left. Moving one parameter alone lowers a convex NLL by about g^2/(2h), with the exact second
derivative h, and never by more than the true EDM: a fit with a larger decrease than ``STALLED_DROP`` is not
at the minimum. ``MultiDimProfiler._fit`` continues it from where it stopped.
"""
import numpy as np

STALLED_DROP = .01  # as methods.multidim.BELOW_GLOBAL_TOLERANCE
MAX_CONTINUATIONS = 3
CANDIDATES = 8


def steep_parameters(projected_gradient):
    """Positions of the free parameters, at most ``CANDIDATES``, whose gradient would mean a decrease above
    ``STALLED_DROP`` with the curvature of the fit's start. ``projected_gradient`` is in the fit's
    coordinates, scaled by 1/sqrt(g2) there, zero where a bound blocks the descent."""
    decrease = .5*np.nan_to_num(np.asarray(projected_gradient, dtype=float))**2
    order = np.argsort(-decrease, kind='stable')[:CANDIDATES]
    return [int(i) for i in order if decrease[i] > STALLED_DROP]


def make_second_derivatives(function):
    """``second(point, indices, arrays)``: the exact second derivative of the NLL in each parameter ``indices``."""
    import jax
    import jax.numpy as jnp

    def second(point, indices, arrays):
        gradient = jax.grad(lambda x: function(x, arrays))

        def one(i):
            direction = jnp.zeros_like(point).at[i].set(1.)
            return jax.jvp(gradient, (point,), (direction,))[1][i]
        return jax.lax.map(one, indices)
    return second


def single_parameter_drop(value, gradient, second, lower, upper):
    """The decrease of the quadratic model along one parameter, within its range; 0 without positive curvature."""
    if not (np.isfinite(second) and second > 0 and np.isfinite(gradient)):
        return 0.
    step = np.clip(value-gradient/second, lower, upper)-value
    return float(max(0., -(gradient*step+.5*second*step**2)))
