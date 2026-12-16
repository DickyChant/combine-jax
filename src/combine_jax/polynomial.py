"""RooPolynomial: sum_i c_i x^(i+L), plus the implicit constant 1 when L = lowestOrder > 0."""
import math

import jax.numpy as jnp

from .graph import UnsupportedModelError


def extract_polynomial(root):
    if root.getForceNumInt() or root.normRange():
        raise UnsupportedModelError('Polynomial forced numerical or named-range normalization')
    x = root.x()
    if x.ClassName() != 'RooRealVar':
        raise UnsupportedModelError('Polynomial requires a direct real observable')
    lowest = int(root.lowestOrder())
    low, high = float(x.getMin()), float(x.getMax())
    if lowest < 0 or not math.isfinite(low+high) or high <= low:
        raise UnsupportedModelError('Polynomial requires a non-negative lowest order and a finite range')
    coefs = tuple(str(c.GetName()) for c in root.coefList())
    axis = str(x.GetName())
    return (axis, *coefs), dict(observable_name=axis, coefs=coefs, lowest_order=lowest)


def polynomial_value(node, context):
    a = node.attrs
    x = context.value(a['observable_name'])
    result = jnp.full_like(x, 1. if a['lowest_order'] > 0 else 0.)
    for i, coefficient in enumerate(context.values(a['coefs'])):
        result = result+coefficient*x**(i+a['lowest_order'])
    return result


def polynomial_integral(node, context, axes):
    a = node.attrs
    if axes != (a['observable_name'],) or any(context.depends_on(n, axes[0]) for n in a['coefs']):
        raise UnsupportedModelError(f'{node.name}: polynomial integral requires independent coefficients and its direct axis')
    lo, hi = context.bounds(axes[0])
    result = jnp.asarray(hi-lo if a['lowest_order'] > 0 else 0.)
    for weight, name in zip(power_integrals(len(a['coefs']), a['lowest_order'], lo, hi), a['coefs'], strict=True):
        result = result+weight*context.value(name)
    return result


def power_integrals(count, lowest, lo, hi):
    """The integrals of x^(i+lowest) over [lo, hi], i = 0..count-1."""
    return [(hi**(k+1)-lo**(k+1))/(k+1) for k in range(lowest, lowest+count)]
