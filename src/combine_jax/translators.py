"""Class translations. Unsupported normalisation configurations raise explicitly."""

import math

import jax.numpy as jnp
from jax.scipy.special import erf

from .graph import UnsupportedModelError
from .registry import Registry, leaf_value


def ordered(items):
    return tuple(str(item.GetName()) for item in items)


def servers(root):
    return ordered(root.servers()), {}


def extract_leaf(root):
    attrs = {"value": float(root.getVal()), "constant": bool(root.isConstant())}
    if root.ClassName() == "RooRealVar":
        attrs.update(minimum=float(root.getMin()), maximum=float(root.getMax()))
    return (), attrs


def log_kappa(theta, low, high):
    x = 2 * theta
    alpha = x * (x*x * (3*x*x - 10) + 15) / 8
    middle = (high - low) / 2 + alpha * (high + low) / 2
    return jnp.where(jnp.abs(theta) >= .5, jnp.where(theta >= 0, high, -low), middle)


def asympow(node, context):
    low, high, theta = context.values(node.inputs)
    return jnp.exp(theta * log_kappa(theta, jnp.log(low), jnp.log(high)))


def extract_normalization(root):
    symmetric = ordered(root.thetaList())
    asymmetric = ordered(root.asymmThetaList())
    other = ordered(root.otherFactorList())
    attrs = {"nominal": float(root.nominalValue()), "symmetric": symmetric,
             "asymmetric": asymmetric, "other": other,
             "log_kappa": tuple(float(v) for v in root.logKappa()),
             "log_asymmetric": tuple((float(v.first), float(v.second)) for v in root.logAsymmKappa())}
    return symmetric + asymmetric + other, attrs


def normalization(node, context):
    a = node.attrs
    exponent = sum(context.value(n) * k for n, k in zip(a["symmetric"], a["log_kappa"], strict=True))
    for name, (low, high) in zip(a["asymmetric"], a["log_asymmetric"], strict=True):
        theta = context.value(name)
        exponent += theta * log_kappa(theta, low, high)
    result = a["nominal"] * jnp.exp(exponent)
    for name in a["other"]:
        result *= context.value(name)
    return result


def extract_product(root):
    if len(root.categoricalComponents()):
        raise UnsupportedModelError("categorical scalar products are not yet supported")
    return ordered(root.realComponents()), {}


def product(node, context):
    result = jnp.asarray(1.0)
    for value in context.values(node.inputs):
        result *= value
    return result


def extract_recursive_fraction(root):
    inputs = ordered(root.variables())
    if not inputs:
        raise UnsupportedModelError("Recursive fraction needs at least one input")
    return inputs, {}


def gaussian(node, context):
    x, mean, sigma = context.values(node.inputs)
    return jnp.exp(-.5 * ((x - mean) / sigma)**2)


def gaussian_log_value(node, context):
    x, mean, sigma = context.values(node.inputs)
    return -.5 * ((x-mean)/sigma)**2


def gaussian_integral(node, context, axes):
    if len(axes) != 1 or axes[0] not in node.inputs[:2]:
        raise UnsupportedModelError(f"{node.name}: Gaussian integral over {axes}")
    variable = axes[0]
    # x and mean are interchangeable for a constant sigma.
    other = node.inputs[1] if variable == node.inputs[0] else node.inputs[0]
    if context.depends_on(node.inputs[2], variable) or context.depends_on(other, variable):
        raise UnsupportedModelError(f"{node.name}: Gaussian parameters depend on integration variable")
    center, sigma = context.value(other), context.value(node.inputs[2])
    low, high = context.bounds(variable)
    scale = jnp.sqrt(2.0) * jnp.abs(sigma)
    return jnp.sqrt(jnp.pi / 2) * jnp.abs(sigma) * (erf((high-center)/scale) - erf((low-center)/scale))


def uniform_integral(node, context, axes):
    if not set(axes) <= set(node.inputs):
        raise UnsupportedModelError(f"{node.name}: Uniform integral over {axes}")
    return math.prod(context.bounds(name)[1] - context.bounds(name)[0] for name in axes)


def extract_add(root):
    pdfs, coefs = ordered(root.pdfList()), ordered(root.coefList())
    if len(coefs) not in (len(pdfs), len(pdfs) - 1):
        raise UnsupportedModelError("automatically extended components are not yet supported")
    if str(root.getCoefRange()) or len(root.getCoefNormalization()):
        raise UnsupportedModelError("coefficient reference ranges/normalisation are not yet supported")
    return pdfs + coefs, {"pdfs": pdfs, "coefs": coefs, "extended": len(coefs) == len(pdfs)}


def add_coefficients(node, context, axes=()):
    if any(context.depends_on(coef, axis) for coef in node.attrs["coefs"] for axis in axes):
        raise UnsupportedModelError(f"{node.name}: observable-dependent mixture coefficients")
    coefs = context.values(node.attrs["coefs"])
    if node.attrs["extended"]:
        total = sum(coefs)
        coefs = [c / total for c in coefs]
    else:
        coefs.append(1 - sum(coefs))
    return coefs


def add_value(node, context):
    # SimpleProdPdf evaluates its children with a null normalization set.
    # For a fresh RooAddPdf without a coefficient reference set this is the
    # weighted sum of raw child values, not the mixture of child densities.
    check_add_context(node, context, 'raw')
    return sum(c * context.value(pdf) for c, pdf in
               zip(add_coefficients(node, context), node.attrs['pdfs'], strict=True))


def add_integral(node, context, axes):
    check_add_context(node, context, 'raw')
    result = 0.
    for coefficient, pdf in zip(add_coefficients(node, context, axes), node.attrs['pdfs'], strict=True):
        dependent = tuple(axis for axis in axes if context.depends_on(pdf, axis))
        # RooAddPdf's supplemental normalization cancels dimensions absent
        # from a component. Preserve its advertised raw integral, including
        # this distinction from integrating an ordinary sum of functions.
        result += coefficient * context.integral(pdf, dependent)
    return result


def add_density(node, context, axes):
    check_add_context(node, context, 'density' if axes else 'raw')
    coefs = add_coefficients(node, context, axes)
    return sum(c * context.density(pdf, axes)
               for c, pdf in zip(coefs, node.attrs["pdfs"], strict=True))


def check_add_context(node, context, mode):
    # ROOT's null-nset getter reuses its last explicit normalization set.
    # Mixed usage is history-dependent: reject it until a native cache-context
    # export resolves the ambiguity, rather than assume the raw convention.
    key = ('add_context', node.name)
    previous = context.cache.setdefault(key, mode)
    if previous != mode:
        raise UnsupportedModelError(f'{node.name}: mixed raw/normalized RooAddPdf contexts require native cache resolution')


def unsupported_raw(node, context):
    raise UnsupportedModelError(f"{node.name} ({node.class_name}) requires a normalisation set")


def extract_real_sum(root):
    functions, coefs = ordered(root.funcList()), ordered(root.coefList())
    if len(functions) != len(coefs):
        raise UnsupportedModelError("RooRealSumPdf implicit last coefficient is not yet supported")
    if root.getFloor() or root.getFloorGlobal() or root.getAttribute("BinnedLikelihoodActive"):
        raise UnsupportedModelError("RooRealSumPdf floor/binned-likelihood mode is not yet supported")
    return functions + coefs, {"functions": functions, "coefs": coefs, "extended": bool(root.canBeExtended())}


def real_sum_value(node, context):
    return sum(context.value(f) * context.value(c)
               for f, c in zip(node.attrs["functions"], node.attrs["coefs"], strict=True))


def real_sum_integral(node, context, axes):
    if any(context.depends_on(c, axis) for c in node.attrs["coefs"] for axis in axes):
        raise UnsupportedModelError(f"{node.name}: observable-dependent real-sum coefficients")
    return sum(context.integral(f, axes) * context.value(c)
               for f, c in zip(node.attrs["functions"], node.attrs["coefs"], strict=True))


def default_registry(*, template_convention='native', profile_multipdf=frozenset(), cbshape_convention='native'):
    from .chebyshev import extract_chebyshev, chebyshev_value, chebyshev_integral
    from .optimized_scalars import (HGG_CLASSES, extract_hgg, hgg_value,
                                    extract_cheap_product, cheap_product_value)
    from functools import partial
    from .template_conventions import check_convention
    check_convention(template_convention)
    from .discrete import extract_category, extract_multipdf
    from .parametric_templates import (extract_step, step_value, step_integral,
                                       extract_parametric_1d, parametric_1d_value, parametric_1d_integral,
                                       extract_parametric_2d, parametric_2d_value, parametric_2d_integral)
    from .resonance import (extract_doublecb, doublecb_value, doublecb_integral,
                            extract_doublecb_fast, doublecb_fast_value, doublecb_fast_integral,
                            extract_erfexp, erfexp_value, erfexp_integral)
    from .products import (extract_pdf_product, pdf_product_value, pdf_product_integral, pdf_product_density,
                           extract_simple_product, simple_product_integral)
    from .bernstein_fast import extract_fast_bernstein, fast_bernstein_value, fast_bernstein_integral
    from .splines import extract_spline, spline_value, spline_integral
    from .analytic import (extract_exponential, exponential_value, exponential_integral,
                           extract_bernstein, bernstein_value, bernstein_integral,
                           extract_power, power_value, power_integral)
    from .vertical_nd import (extract_multidimensional, multidimensional_value,
                              multidimensional_integral, multidimensional_density)
    from .binned_pdf import extract_hist_pdf, hist_pdf_value, hist_pdf_integral
    from .vertical import (extract_vertical, vertical_value, vertical_integral,
                           extract_fast_vertical, fast_vertical_value, fast_vertical_integral, fast_vertical_density)
    from .formula import extract_formula, formula_value
    from .bin_statistics import extract_error_propagator, error_value, error_integral
    from .constraints import extract_poisson, poisson_log_value, poisson_integral, fast_poisson_log_value
    from .histograms import extract_histfunc, hist_value, hist_integral
    from .hist_sum import extract_hist_sum, sum_value, sum_integral
    from .hmumu import extract_twoexp, twoexp_value, twoexp_integral, extract_modz, modz_value, modz_integral
    from .cbshape import extract_cbshape, cbshape_value, cbshape_integral, check_convention as check_cbshape
    from .landau import extract_landau, landau_value, landau_integral
    from .generic_pdf import extract_generic, generic_value, generic_integral
    check_cbshape(cbshape_convention)
    extract_fast_vertical = partial(extract_fast_vertical, template_convention=template_convention)
    extract_multidimensional = partial(extract_multidimensional, template_convention=template_convention)
    registry = Registry()
    for cls in ("RooRealVar", "RooConstVar"):
        registry.register(cls, extract_leaf, leaf_value)
    registry.register("RooCategory", extract_category, lambda n,c: jnp.asarray(n.attrs["index"]))
    registry.register("RooMultiPdf", lambda r: extract_multipdf(r, profile=profile_multipdf),
                      lambda n,c: c.value(n.attrs["selected"]),
                      density=lambda n,c,a: c.density(n.attrs["selected"],a))
    registry.register("AsymPow", lambda r: (ordered((r.kappaLow(), r.kappaHigh(), r.theta())), {}), asympow)
    registry.register("ProcessNormalization", extract_normalization, normalization)
    registry.register("RooProduct", extract_product, product)
    registry.register("RooCheapProduct", extract_cheap_product, cheap_product_value)
    for cls in HGG_CLASSES:
        registry.register(cls, extract_hgg, hgg_value)
    registry.register("RooRecursiveFraction", extract_recursive_fraction,
                      lambda n,c: c.value(n.inputs[0])*math.prod(1-c.value(i) for i in n.inputs[1:]))
    registry.register("RooFormulaVar", extract_formula, formula_value)
    registry.register("RooSpline1D", extract_spline, spline_value, integral=spline_integral)
    registry.register("RooAddition", lambda r: (ordered(r.list()), {}),
                      lambda n, c: sum(c.values(n.inputs)))
    gaussian_inputs = lambda r: (ordered((r.getX(), r.getMean(), r.getSigma())), {})
    registry.register("RooGaussian", gaussian_inputs, gaussian, integral=gaussian_integral, log_value=gaussian_log_value)
    registry.register("SimpleGaussianConstraint", gaussian_inputs, gaussian, integral=lambda n, c, a: 1., log_value=gaussian_log_value)
    registry.register("RooPoisson", extract_poisson, lambda n, c: jnp.exp(poisson_log_value(n, c)),
                      integral=poisson_integral, log_value=poisson_log_value)
    registry.register("SimplePoissonConstraint", extract_poisson, lambda n, c: jnp.exp(poisson_log_value(n, c)),
                      integral=poisson_integral, log_value=fast_poisson_log_value)
    registry.register("RooUniform", servers, lambda n, c: jnp.asarray(1.), integral=uniform_integral)
    registry.register("RooExponential", extract_exponential, exponential_value, integral=exponential_integral)
    registry.register("RooBernstein", extract_bernstein, bernstein_value, integral=bernstein_integral)
    registry.register("RooChebychev", extract_chebyshev, chebyshev_value, integral=chebyshev_integral)
    from .polynomial import extract_polynomial, polynomial_value, polynomial_integral
    registry.register("RooPolynomial", extract_polynomial, polynomial_value, integral=polynomial_integral)
    registry.register("RooSumTwoExpPdf", extract_twoexp, twoexp_value, integral=twoexp_integral)
    registry.register("RooCBShape", partial(extract_cbshape,convention=cbshape_convention), cbshape_value, integral=cbshape_integral)
    registry.register("RooLandau", extract_landau, landau_value, integral=landau_integral)
    registry.register("RooGenericPdf", extract_generic, generic_value, integral=generic_integral)
    registry.register("RooModZPdf", extract_modz, modz_value, integral=modz_integral)
    registry.register("RooPower", extract_power, power_value, integral=power_integral)
    registry.register("RooParametricStepFunction", extract_step, step_value, integral=step_integral)
    registry.register("RooParametricHist2D", extract_parametric_2d, parametric_2d_value, integral=parametric_2d_integral)
    registry.register("RooParametricHist", extract_parametric_1d, parametric_1d_value, integral=parametric_1d_integral)
    registry.register("RooDoubleCB", extract_doublecb, doublecb_value, integral=doublecb_integral)
    registry.register("RooDoubleCBFast", extract_doublecb_fast, doublecb_fast_value, integral=doublecb_fast_integral)
    registry.register("RooErfExpPdf", extract_erfexp, erfexp_value, integral=erfexp_integral)
    for degree in range(1, 8):
        registry.register(f"RooBernsteinFast<{degree}>", extract_fast_bernstein, fast_bernstein_value,
                          integral=fast_bernstein_integral)
    registry.register("RooHistPdf", extract_hist_pdf, hist_pdf_value, integral=hist_pdf_integral)
    registry.register("RooAddPdf", extract_add, add_value, integral=add_integral, density=add_density)
    registry.register("RooProdPdf", extract_pdf_product, pdf_product_value,
                      integral=pdf_product_integral, density=pdf_product_density)
    registry.register("SimpleProdPdf", extract_simple_product, pdf_product_value, integral=simple_product_integral)
    registry.register("CMSHistFunc", extract_histfunc, hist_value, integral=hist_integral)
    registry.register("CMSHistSum", extract_hist_sum, sum_value, integral=sum_integral)
    registry.register("CMSHistErrorPropagator", extract_error_propagator, error_value, integral=error_integral)
    registry.register("RooRealSumPdf", extract_real_sum, real_sum_value, integral=real_sum_integral)
    registry.register("VerticalInterpPdf", extract_vertical, vertical_value, integral=vertical_integral)
    registry.register("FastVerticalInterpHistPdf2", extract_fast_vertical, fast_vertical_value,
                      integral=fast_vertical_integral, density=fast_vertical_density)
    registry.register("FastVerticalInterpHistPdf", extract_fast_vertical, fast_vertical_value,
                      integral=fast_vertical_integral, density=fast_vertical_density)
    for cls in ("FastVerticalInterpHistPdf2D", "FastVerticalInterpHistPdf2D2", "FastVerticalInterpHistPdf3D"):
        registry.register(cls, extract_multidimensional, multidimensional_value,
                          integral=multidimensional_integral, density=multidimensional_density)
    return registry
