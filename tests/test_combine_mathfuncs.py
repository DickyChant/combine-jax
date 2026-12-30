"""combine-jax kernels against RooFit::Detail::MathFuncs of Combine's CombineMathFuncs.h.

README section "Combine's code-generation math functions" describes the checks. Here: the inputs per function (CASES,
seeded with the crc32 of the function name), the combine-jax entry points (CHECKS), the scale per check (compare,
PER_POINT), the points left out of the gradient check (smooth) and the strict-xfail causes (REASONS).
"""
from array import array
import collections
import ctypes
import functools
import hashlib
import itertools
import os
from pathlib import Path
import re
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax import histograms, translators, vertical, vertical_nd
from combine_jax.graph import Parameter
from combine_jax.registry import Evaluation, Node
from combine_jax.root_io import load_root
from combine_jax.tensor import binned_channels, fast_histograms, templates
from combine_jax.tensor.jax_scalar import make_function
from combine_jax.tensor.scalar import import_scalars

INCLUDE = "HiggsAnalysis/CombinedLimit/interface/CombineMathFuncs.h"
K_VALUES, K_GRADIENTS = 4, 16
REGISTRY = translators.default_registry()
# A function of x whose integral is its parameter: the integrals of the VerticalInterpPdf graph check.
REGISTRY.register("Integrated", None, lambda n, c: c.value(n.inputs[0]), integral=lambda n, c, a: c.value(n.inputs[0]))
REPORT = {}  # test: result, written to COMBINE_MATHFUNCS_REPORT
REASONS = {
    "2D2-offset": "Combine's fastVerticalInterpHistPdf2D2 reads the morphs of coefficient iCoef at iCoef * nBinsY; the "
                  "class's morph tables hold one block of nBinsX * nBinsY per coefficient",
    "2D2-size": "Combine's 2D2 code generation sizes nominal, widths and morph blocks nBinsY * nBinsY",
    "two-declarators": "Clad 2.3 differentiates 'double a = 0.5 * x, b = smoothStepFunc(x, smoothRegion);' in the "
                       "morph loop of parametricMorphFunction without saving a and b per iteration",
    "zero-bin": "combine-jax computes 1/parVal for every bin before selecting x's bin, so 0 * inf gives NaN; Clad is "
                "finite there",
}


# ---- C++ side ----

@functools.lru_cache(maxsize=1)
def header():
    """(path, bytes) of COMBINE_MATHFUNCS_H, else of the header on ROOT's include path, or None."""
    import ROOT
    directories = re.findall(r'-I"([^"]+)"', str(ROOT.gInterpreter.GetIncludePath()))
    paths = [os.environ.get("COMBINE_MATHFUNCS_H", "")] + [os.path.join(d, INCLUDE) for d in directories]
    path = next((p for p in paths if p and os.path.isfile(p)), None)
    return path and (path, Path(path).read_bytes())


def combine_root():
    """ROOT with Combine's library loaded, or None."""
    try:
        return load_root()
    except (ImportError, RuntimeError):
        return None


@pytest.fixture(scope="module")
def cxx():
    """RooFit::Detail::MathFuncs, the header declared."""
    combine_root()  # Combine's dictionaries and include path first, when installed
    ROOT = pytest.importorskip("ROOT")
    path, text = header() or pytest.skip(f"{INCLUDE} not found (set COMBINE_MATHFUNCS_H)")
    REPORT["header"] = f"{path} sha256 {hashlib.sha256(text).hexdigest()}"
    assert ROOT.gInterpreter.Declare(f'#include "{path}"')
    return ROOT.RooFit.Detail.MathFuncs


def parameters(function):
    """(declaration, name) of the parameters of `function` in the header."""
    found = re.search(rf"inline \w+ {function}\(([^)]*)\)", header()[1].decode())
    return [(p.strip(), re.findall(r"\w+", p)[-1]) for p in found.group(1).split(",")]


# Arguments Clad differentiates. Without the RooParametricHist morph tables, Clad's gradient of
# parametricHistEvaluate crashes (pointers offset into them).
WRT = {"smoothStepFunc": "x", "logKappaForX": "theta, logKappaLow, logKappaHigh", "asymPow": "theta, kappaLow, kappaHigh",
       "processNormalization": "thetas, asymmThetas, otherFactors", "verticalInterpolate": "coefList, funcList",
       "verticalInterpPdfIntegral": "coefList, funcIntList", "fastVerticalInterpHistPdf2": "coefs",
       "fastVerticalInterpHistPdf2D2": "coefs", "parametricHistEvaluate": "parVals, morphCoeffs, morphDiffs, morphSums",
       "parametricHistIntegral": "parVals, morphCoeffs, morphDiffs, morphSums"}


def clad_wrappers():
    """Global combine_jax_clad_<f>(arguments, d_<argument>...); for the fastVertical* functions, of sum weights * out.
    Called from a namespace, clad::gradient gives zeros (ROOT 6.40.04)."""
    code = []
    for function, wrt in WRT.items():
        target, arguments = f"RooFit::Detail::MathFuncs::{function}", parameters(function)
        if function.startswith("fast"):
            out = arguments.pop()[1]
            # the sum reads at most 64 outputs; every case has fewer
            call = ", ".join([n for _, n in arguments] + [out])
            arguments += [("int nOut", "nOut"), ("double const *weights", "weights")]
            code.append(f"double combine_jax_sum_{function}({', '.join(d for d, _ in arguments)}) {{\n"
                        f"   double {out}[64];\n   {target}({call});\n   double s = 0.;\n"
                        f"   for (int i = 0; i < nOut; ++i)\n      s += weights[i] * {out}[i];\n   return s;\n}}")
            target = f"combine_jax_sum_{function}"
        derivatives = [f"d_{n}" for n in wrt.split(", ")]
        declarations = ", ".join([d for d, _ in arguments] + [f"double *{d}" for d in derivatives])
        call = ", ".join([n for _, n in arguments] + derivatives)
        code.append(f'void combine_jax_clad_{function}({declarations}) {{\n'
                    f'   clad::gradient({target}, "{wrt}").execute({call});\n}}')
    return "\n".join(code)


@pytest.fixture(scope="module")
def clad(cxx):
    import ROOT
    if "clad" not in str(ROOT.gROOT.GetConfigFeatures()).split():
        pytest.skip("ROOT built without Clad")
    assert ROOT.gInterpreter.Declare("#include <Math/CladDerivator.h>\n#include <clad/Differentiator/Version.inc>\n"
                                     "char const *combine_jax_clad_version = CLAD_VERSION_STRING;\n" + clad_wrappers())
    REPORT["header"] += f"; Clad {ROOT.combine_jax_clad_version}"
    return ROOT


# Per-point keys of a configuration; the other keys hold for all its points.
POINTS = {"x", "theta", "logKappaLow", "logKappaHigh", "kappaLow", "kappaHigh", "thetas", "asymmThetas", "otherFactors",
          "coefList", "funcList", "funcIntList", "coefs", "parVals", "morphCoeffs"}


def points(b):
    return next(len(v) for k, v in b.items() if k in POINTS)


def pointer(values):
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


def argument(mf, b, name, i):
    """Argument `name` of the C++ function at point i of configuration b; an empty array is nullptr."""
    if name == "bin_i":
        return mf.parametricHistFindBin(b["N_bins"], pointer(b["bins"]), float(b["x"][i]))
    value = b[name][i] if name in POINTS else b[name]
    if not isinstance(value, np.ndarray):
        return value
    import ROOT
    return pointer(value) if value.size else ROOT.nullptr


@functools.lru_cache(maxsize=None)
def run_cxx(mf, family, clad=None):
    """Per configuration {'values': (points, outputs)} of the C++ function or, with clad, {argument: Clad's gradient}."""
    names = [n for _, n in parameters(family) if n != "out"]
    names += ["nOut", "weights"] if clad and family.startswith("fast") else []
    function = getattr(clad, f"combine_jax_clad_{family}") if clad else getattr(mf, family)
    outputs, result = WRT[family].split(", ") if clad else ["values"], []
    for b in configurations(family):
        found = {n: [] for n in outputs}
        for i in range(points(b)):
            arguments = [argument(mf, b, n, i) for n in names]
            if clad:  # one derivative buffer per differentiated argument
                sizes = [np.size(b[n][i] if n in POINTS else b[n]) for n in outputs]
                buffers = [np.zeros(max(1, s)) for s in sizes]
                function(*arguments, *buffers)
                for n, d, s in zip(outputs, buffers, sizes, strict=True):
                    found[n].append(d[:s])
            elif "nOut" in b:
                out = np.zeros(b["nOut"])
                function(*arguments, out)
                found["values"].append(out)
            else:
                found["values"].append([function(*arguments)])
        result.append({n: np.array(v) for n, v in found.items()})
    return result


# ---- inputs: configurations of points, keys named as the C++ parameters; region None: drawn in [0.2, 2] ----

def coefficients(rng, shape, region):
    """Normal (sigma 1.5 * min(region or 1, 1)), 5% at +-region; the first at +-region, next to it towards 0, and 0."""
    values = rng.normal(0., 1.5*min(region or 1., 1.), shape)
    flat = values.reshape(-1)
    hit = rng.uniform(size=flat.size) < .05
    flat[hit] = region * rng.choice([-1., 1.], hit.sum())
    flat[:5] = [region, -region, np.nextafter(region, 0.), np.nextafter(-region, 0.), 0.][:flat.size]
    return values


def kappa_cases(rng, names, edges, low, high):
    """10 (low, high) pairs, each constant over 1000 thetas."""
    pairs = [*edges, *rng.uniform(low, high, (10-len(edges), 2))]
    return [{"theta": coefficients(rng, 1000, .5), names[0]: np.full(1000, a), names[1]: np.full(1000, b)} for a, b in pairs]


def normalization_cases(rng):
    return [dict(thetas=rng.normal(0., 1.5, (n, nt)), asymmThetas=coefficients(rng, (n, na), .5),
                 otherFactors=rng.uniform(.5, 1.5, (n, no)), nominalValue=float(rng.uniform(0., 10.)), nThetas=nt,
                 nAsymmThetas=na, nOtherFactors=no, logKappas=rng.uniform(-.3, .3, nt),
                 asymmLogKappasLow=rng.uniform(-.3, .3, na), asymmLogKappasHigh=rng.uniform(-.3, .3, na))
            for n, nt, na, no in ((1, 0, 0, 0), (5000, 1, 1, 1), (5000, 5, 3, 4))]


def interpolation_cases(rng, functions="funcList"):
    """Algorithms 0, 1, 2, regions 0 and drawn, 3 coefficients; functions [central, up_0, down_0, ...], 2% of the
    centrals 0."""
    result = []
    for algo, region in itertools.product((0, 1, 2), (0., None)):
        n, count, region = 1665, 3, rng.uniform(.2, 2.) if region is None else region
        central = rng.uniform(-.3, 2., (n, 1)) * (rng.uniform(size=(n, 1)) > .02)
        result.append({"coefList": coefficients(rng, (n, count), region), "nCoeffs": count, "nFuncs": 2*count+1,
                       functions: np.concatenate([central, central*rng.uniform(.5, 1.5, (n, 2*count))], axis=1),
                       "pdfFloorVal": rng.choice([0., 1e-9, 1e-3]), "integralFloorVal": rng.choice([0., 1e-9, 1e-2]),
                       "quadraticRegion": region, "quadraticAlgo": algo})
    return result


def template_cases(rng, shapes):
    """fastVertical* configurations: bins (nBinsX, nBinsY in 2D), coefficients, region; nominal in [-0.1, 1), 5% negated."""
    result = []
    for *bins, count, region in shapes:
        size, region = int(np.prod(bins)), rng.uniform(.2, 2.) if region is None else region
        assert size <= 64  # the output buffer of the Clad wrappers
        result.append({"coefs": coefficients(rng, (2000 if count else 1, count), region),
                       **dict(zip(("nBinsX", "nBinsY") if len(bins) == 2 else ("nBins",), bins)), "nCoefs": count,
                       "nominal": rng.uniform(-.1, 1., size) * rng.choice([1., -1.], size, p=[.95, .05]),
                       "binWidth": rng.uniform(.5, 2., size), "morphsSum": rng.normal(0., .3, (count, size)),
                       "morphsDiff": rng.normal(0., .3, (count, size)), "smoothRegion": region, "nOut": size,
                       "weights": rng.uniform(.5, 1.5, size)})
    return result


def parametric_cases(rng):
    """Bin parameters (2% at 0 in two configurations), morph tables, x in, around, on and one ulp below bin edges."""
    result = []
    for bins, morphs, region, zeros in ((1, 0, None, 0.), (6, 1, None, .02), (15, 2, 1., 0.), (4, 4, 0., .02)):
        n, region = 2500, rng.uniform(.2, 2.) if region is None else region
        edges = rng.uniform(-1., 1.) + np.concatenate([[0.], np.cumsum(rng.uniform(.1, 1., bins))])
        k = rng.integers(0, bins+1, n)
        x = np.select([rng.uniform(size=n) < .6, rng.uniform(size=n) < .5],
                      [rng.uniform(edges[0]-.5, edges[-1]+.5, n), edges[k]], np.nextafter(edges[k], -np.inf))
        result.append(dict(parVals=rng.uniform(0., 10., (n, bins)) * (rng.uniform(size=(n, bins)) >= zeros), bins=edges,
                           N_bins=bins, morphCoeffs=coefficients(rng, (n, morphs), region), nMorphs=morphs,
                           morphDiffs=rng.normal(0., .3, (bins, morphs)), morphSums=rng.normal(0., .3, (bins, morphs)),
                           widths=np.diff(edges), smoothRegion=region, rangeName=ctypes.c_char_p(None), xmin=-1.,
                           xmax=-1., x=x))
    return result


CASES = {
    "smoothStepFunc": lambda rng: [{"x": coefficients(rng, 832, r), "smoothRegion": r}
                                   for r in (0., 1., *rng.uniform(.05, 2., 10))],
    "logKappaForX": lambda rng: kappa_cases(rng, ("logKappaLow", "logKappaHigh"),
                                            ((.1, .2), (-.3, .05), (0., 0.), (.2, -.2)), -1., 1.),
    "asymPow": lambda rng: kappa_cases(rng, ("kappaLow", "kappaHigh"), ((.9, 1.1), (1., 1.), (1e-3, 1e3), (2., .5)), .5, 2.),
    "processNormalization": normalization_cases, "verticalInterpolate": interpolation_cases,
    "verticalInterpPdfIntegral": functools.partial(interpolation_cases, functions="funcIntList"),
    "fastVerticalInterpHistPdf2": lambda rng: template_cases(rng, ((2, 3, 1.), (7, 0, 1.), (12, 5, 0.), (9, 1, None))),
    # The last: nCoefs >= 2 and nBinsX > 1 (2D2-offset).
    "fastVerticalInterpHistPdf2D2": lambda rng: template_cases(rng, (
        (1, 4, 3, None), (3, 3, 1, None), (4, 2, 0, 1.), (5, 3, 1, 0.), (3, 2, 2, None))),
    "parametricHistEvaluate": parametric_cases, "parametricHistIntegral": parametric_cases,
}


@functools.lru_cache(maxsize=None)
def configurations(family):
    return CASES[family](np.random.default_rng([2026, zlib.crc32(family.encode())]))


def x_bin(b):
    """x's bin, clipped to the bins, and whether x is inside them, as the importer finds them."""
    index = np.clip(np.searchsorted(b["bins"], b["x"], side="right") - 1, 0, b["N_bins"] - 1)
    return index, (b["x"] >= b["bins"][0]) & (b["x"] < b["bins"][-1])


def finding(family, b, gradient=False):
    """Per point, the key of REASONS it falls under, or '' (gradient: in the gradient check)."""
    if family == "fastVerticalInterpHistPdf2D2" and b["nCoefs"] >= 2 and b["nBinsX"] > 1:
        return np.full(points(b), "2D2-offset")
    if gradient and family == "parametricHistIntegral" and b["nMorphs"] >= 2:
        return np.full(points(b), "two-declarators")
    if gradient and family == "parametricHistEvaluate" and b["nMorphs"]:  # a bin other than x's at parameter 0
        index, inside = x_bin(b)
        other = np.arange(b["N_bins"]) != np.where(inside, index, -1)[:, None]
        return np.where(((b["parVals"] == 0) & other).any(1), "zero-bin", "")
    return np.full(points(b), "")


# ---- combine-jax entry points: configuration -> values, one row per point ----

def leaves(names, observables=()):
    return {n: Node(n, "RooRealVar", (), {"value": 0., "constant": False, "minimum": -4., "maximum": 5.,
                                           **({"observable": True} if n in observables else {})}) for n in names}


def named(prefix, count):
    return tuple(f"{prefix}{i}" for i in range(count))


def batch(a, n):
    """a repeated for n points, (n, *shape)."""
    return np.broadcast_to(a, (n, *np.shape(a)))


def rows(b, keys):
    """The per-point keys side by side, (points, columns)."""
    return jnp.concatenate([jnp.reshape(jnp.asarray(b[k]), (len(b[k]), -1)) for k in keys], axis=1)


def evaluate(nodes, names, columns, function, data=None):
    """function(Evaluation) per point (vmap); data: per-point observable values."""
    data = data or {}
    def point(values, *coordinates):
        return function(Evaluation(nodes, REGISTRY, names, values, data=dict(zip(data, coordinates, strict=True))))
    return jax.vmap(point)(columns, *(jnp.asarray(v) for v in data.values()))


def scalar_program(nodes, names, roots):
    """(node records, import_scalars program of `roots`), the names as nuisance parameters."""
    records = {n: (v.class_name, v.inputs, dict(v.attrs)) for n, v in nodes.items()}
    params = [Parameter(n, 1., -1e3, 1e3, 1., "nuisance") for n in names]
    return records, import_scalars(records, params, roots, fixed_value=lambda n: nodes[n].attrs["value"])


def tensor_scalar(nodes, names, columns, root):
    """`root` through the tensor scalar program (import_scalars, make_function)."""
    program = scalar_program(nodes, names, [root])[1]
    function, arrays = make_function(program), jax.device_put(dict(program.arrays))
    return jax.vmap(lambda p: function(p, arrays)[0])(columns)


KAPPAS, LOG_KAPPAS = ("kappaLow", "kappaHigh", "theta"), ("theta", "logKappaLow", "logKappaHigh")
ASYMPOW = {**leaves(KAPPAS), "a": Node("a", "AsymPow", KAPPAS, {})}
NORMALIZATION = ("thetas", "asymmThetas", "otherFactors")


def normalization_nodes(b):
    groups = named("t", b["nThetas"]), named("a", b["nAsymmThetas"]), named("o", b["nOtherFactors"])
    attrs = dict(nominal=b["nominalValue"], symmetric=groups[0], asymmetric=groups[1], other=groups[2],
                 log_kappa=tuple(b["logKappas"]),
                 log_asymmetric=tuple(zip(b["asymmLogKappasLow"], b["asymmLogKappasHigh"], strict=True)))
    return {**leaves(sum(groups, ())), "n": Node("n", "ProcessNormalization", sum(groups, ()), attrs)}, sum(groups, ())


def vertical_attrs(b, functions=(), coefs=()):
    return dict(functions=functions, coefs=coefs, region=b["quadraticRegion"], algorithm=b["quadraticAlgo"],
                pdf_floor=b["pdfFloorVal"], integral_floor=b["integralFloorVal"])


def vertical_integral_graph(b):
    """VerticalInterpPdf of functions f<i> of x whose integrals are the parameters p<i>."""
    functions, integrals, coefs = named("f", b["nFuncs"]), named("p", b["nFuncs"]), named("c", b["nCoeffs"])
    nodes = {**leaves(("x",) + integrals + coefs, ("x",)),
             "v": Node("v", "VerticalInterpPdf", functions + coefs, vertical_attrs(b, functions, coefs))}
    nodes.update({f: Node(f, "Integrated", (p,), {}) for f, p in zip(functions, integrals, strict=True)})
    return evaluate(nodes, integrals + coefs, rows(b, ("funcIntList", "coefList")), lambda c: c.integral("v", ("x",)))


def tensor_vertical(b, functions, floor):
    """binned_channels.operation('vertical_*'), one batch row per point."""
    coefs, funcs = jnp.asarray(b["coefList"]), jnp.asarray(b[functions])
    n, count = coefs.shape
    fields = dict(children=np.arange(funcs.size, dtype=np.int32).reshape(n, -1, 1), coef_mask=np.ones((n, count), bool),
                  coefs=np.arange(coefs.size, dtype=np.int32).reshape(n, count), region=np.full(n, b["quadraticRegion"]),
                  pdf_floor=np.full(n, b["pdfFloorVal"]), second_floor=np.full(n, b[floor]))
    operation = ("vertical_0", "vertical_1", "vertical_polynomial")[b["quadraticAlgo"]]
    return binned_channels.operation(operation, funcs.reshape(-1), coefs.reshape(-1), fields, jnp)[:, 0]


def fast_nodes(b):
    """FastVerticalInterpHistPdf2 or conditional 2D2 'h' with its leaves; (nodes, coefficient names)."""
    coefs, two = named("c", b["nCoefs"]), "nBinsX" in b
    shape, axes = ((b["nBinsX"], b["nBinsY"]), ("x", "y")) if two else ((b["nBins"],), ("x",))
    attrs = dict(coefs=coefs, region=b["smoothRegion"], logarithmic=False, template_convention="native",
                 nominal=b["nominal"].reshape(shape), widths=b["binWidth"].reshape(shape),
                 sums=b["morphsSum"].reshape(-1, *shape), diffs=b["morphsDiff"].reshape(-1, *shape))
    if two:
        attrs.update(axes=axes, edges=tuple(np.arange(n+1.) for n in shape), shape=shape, conditional=True)
    else:
        attrs.update(observable_name="x", active=b["nBins"], tail=np.zeros(0), edges=np.arange(b["nBins"]+1.))
    node = Node("h", "FastVerticalInterpHistPdf2D2" if two else "FastVerticalInterpHistPdf2", axes + coefs, attrs)
    return {**leaves(axes + coefs, axes), "h": node}, coefs


def fast_graph(b):
    nodes, coefs = fast_nodes(b)
    kernel = vertical_nd.multidimensional_bins if "nBinsX" in b else vertical.fast_vertical_bins
    return evaluate(nodes, coefs, rows(b, ("coefs",)), lambda c: jnp.reshape(kernel(nodes["h"], c), -1))


def fast_tensor(b):
    """The tensor path as the importer packs it (pack_fast_histograms, make_fast_function), one call per point."""
    nodes, coefs = fast_nodes(b)
    records, scalars = scalar_program(nodes, coefs, coefs)
    bundle = fast_histograms.pack_fast_histograms(records, ["h"], scalars)
    function, arrays = fast_histograms.make_fast_function(bundle), jax.device_put(dict(bundle.arrays))
    return jax.vmap(lambda c: function(c, arrays))(jnp.asarray(b["coefs"]))


def parametric_graph(b, integral):
    bins, morphs = named("p", b["N_bins"]), named("k", b["nMorphs"])
    attrs = dict(axes=("x",), coefs=bins, morphs=morphs, edges=(b["bins"],), widths=(b["widths"],), shape=(b["N_bins"],),
                 diffs=b["morphDiffs"], sums=b["morphSums"], region=b["smoothRegion"] if morphs else 0.)
    nodes = {**leaves(("x",) + bins + morphs, ("x",)), "p": Node("p", "RooParametricHist", ("x",) + bins + morphs, attrs)}
    columns = rows(b, ("parVals", "morphCoeffs"))
    if integral:
        return evaluate(nodes, bins + morphs, columns, lambda c: c.integral("p", ("x",)))
    return evaluate(nodes, bins + morphs, columns, lambda c: c.value("p"), {"x": b["x"]})


def parametric_tensor(b, integral):
    """binned_channels.operation('parametric1d_*'), fields as the importer builds them; one row per point."""
    values = rows(b, ("parVals", "morphCoeffs"))
    n, bins, morphs = len(values), b["N_bins"], b["nMorphs"]
    fields = dict(coefs=np.arange(n*(bins+morphs), dtype=np.int32).reshape(n, -1), coef_mask=np.ones(values.shape, bool),
                  bin_indices=batch(np.arange(bins, dtype=np.int32), n), bin_mask=np.ones((n, bins), bool),
                  morph_indices=batch(np.arange(bins, bins+morphs, dtype=np.int32), n),
                  morph_mask=np.ones((n, morphs), bool), diffs=batch(b["morphDiffs"], n), sums=batch(b["morphSums"], n),
                  region=np.full(n, b["smoothRegion"]), broadcast=np.zeros(1))
    if not integral:
        index, inside = x_bin(b)
        fields.update(data_bins=index[:, None].astype(np.int32), volume=b["widths"][index][:, None],
                      data_valid=inside[:, None])
    operation = "parametric1d_sum" if integral else "parametric1d_bins"
    return binned_channels.operation(operation, None, values.reshape(-1), fields, jnp)[:, 0]


# A combine-jax entry point for a CombineMathFuncs function: value(configuration) -> values per point; inputs: the
# per-point keys differentiated; applies(configuration).
Check = collections.namedtuple("Check", "family entry value inputs applies", defaults=(lambda b: True,))
CHECKS = [
    Check("smoothStepFunc", "histograms.smooth_step", lambda b: histograms.smooth_step(b["x"], b["smoothRegion"]), ("x",),
          lambda b: b["smoothRegion"] > 0),  # its callers branch on region 0
    Check("smoothStepFunc", "tensor.templates.smooth_step",
          lambda b: templates.smooth_step(b["x"][:, None], np.full((len(b["x"]), 1), b["smoothRegion"]), jnp), ("x",)),
    Check("smoothStepFunc", "tensor.fast_histograms.morph_weights",
          lambda b: fast_histograms.morph_weights(b["x"][:, None], np.full(len(b["x"]), b["smoothRegion"]), jnp), ("x",)),
    Check("logKappaForX", "translators.log_kappa", lambda b: translators.log_kappa(*(b[k] for k in LOG_KAPPAS)), LOG_KAPPAS),
    Check("asymPow", "AsymPow node", lambda b: evaluate(ASYMPOW, KAPPAS, rows(b, KAPPAS), lambda c: c.value("a")), KAPPAS),
    Check("asymPow", "tensor scalar program", lambda b: tensor_scalar(ASYMPOW, KAPPAS, rows(b, KAPPAS), "a"), KAPPAS),
    Check("processNormalization", "ProcessNormalization node",
          lambda b: evaluate(*normalization_nodes(b), rows(b, NORMALIZATION), lambda c: c.value("n")), NORMALIZATION),
    Check("processNormalization", "tensor scalar program",
          lambda b: tensor_scalar(*normalization_nodes(b), rows(b, NORMALIZATION), "n"), NORMALIZATION,
          lambda b: b["nThetas"] + b["nAsymmThetas"] + b["nOtherFactors"] > 0),
    Check("verticalInterpolate", "vertical.vertical_interpolate",
          lambda b: vertical.vertical_interpolate(list(jnp.asarray(b["funcList"]).T), list(jnp.asarray(b["coefList"]).T),
                                                  vertical_attrs(b)), ("coefList", "funcList")),
    Check("verticalInterpolate", "tensor binned_channels vertical_*", lambda b: tensor_vertical(b, "funcList", "pdfFloorVal"),
          ("coefList", "funcList")),
    Check("verticalInterpPdfIntegral", "vertical.vertical_integral", vertical_integral_graph, ("coefList", "funcIntList")),
    Check("verticalInterpPdfIntegral", "tensor binned_channels vertical_*",
          lambda b: tensor_vertical(b, "funcIntList", "integralFloorVal"), ("coefList", "funcIntList")),
    *(Check(f"fastVerticalInterpHistPdf2{d}", entry, kernel, ("coefs",)) for d in ("", "D2") for entry, kernel in (
        ("vertical_nd.multidimensional_bins" if d else "vertical.fast_vertical_bins", fast_graph),
        ("tensor pack_fast_histograms", fast_tensor))),
    *(Check(f"parametricHist{f}", entry, functools.partial(kernel, integral=f == "Integral"), ("parVals", "morphCoeffs"))
      for f in ("Evaluate", "Integral") for entry, kernel in (
          ("RooParametricHist node", parametric_graph), ("tensor binned_channels parametric1d_*", parametric_tensor))),
]


# ---- comparisons ----

# Scalar functions without cancellation in their output; the other scalar functions: scale over the configuration.
PER_POINT = {"asymPow", "parametricHistEvaluate", "parametricHistIntegral"}


def compare(actual, expected, axis=None):
    """Largest |actual - expected| / (eps * max |expected| along axis); NaN against NaN counts 0, NaN propagates."""
    actual, expected = np.broadcast_arrays(np.asarray(actual, dtype=np.float64), expected)
    difference = np.where((actual == expected) | (np.isnan(actual) & np.isnan(expected)), 0., np.abs(actual - expected))
    scale = np.max(np.abs(np.where(np.isfinite(expected), expected, 0.)), axis=axis, keepdims=True, initial=0.)
    with np.errstate(over="ignore"):
        return np.max(difference / (np.finfo(np.float64).eps * np.maximum(scale, np.finfo(np.float64).tiny)), initial=0.)


@pytest.mark.parametrize("check,subset", [pytest.param(c, "", id=f"{c.family}-{c.entry}") for c in CHECKS] + [
    pytest.param(c, "2D2-offset", id=f"{c.family}-{c.entry}-2D2-offset",
                 marks=pytest.mark.xfail(strict=True, reason=REASONS["2D2-offset"]))
    for c in CHECKS if c.family == "fastVerticalInterpHistPdf2D2"])
def test_values(cxx, request, check, subset):
    found, count = [], 0
    for b, expected in zip(configurations(check.family), run_cxx(cxx, check.family), strict=True):
        selected = finding(check.family, b) == subset
        if check.applies(b) and selected.any():
            actual = np.reshape(check.value(b), expected["values"].shape)[selected]
            per_point = "nOut" in b or check.family in PER_POINT
            found.append(compare(actual, expected["values"][selected], 1 if per_point else None))
            count += len(actual)
    ratio = np.max(found, initial=0.)
    REPORT[request.node.name] = f"points {count}, max ratio {ratio:.3g}"
    assert count and ratio <= K_VALUES


def jax_gradients(check, b):
    """jax.grad of sum(weights * values) over the points: {input: (points, size)}."""
    def total(*values):
        found = check.value({**b, **dict(zip(check.inputs, values, strict=True))})
        return jnp.sum(jnp.reshape(found, (points(b), -1)) * b.get("weights", 1.))
    gradients = jax.grad(total, range(len(check.inputs)))(*(jnp.asarray(b[k]) for k in check.inputs))
    return {k: np.reshape(g, (points(b), -1)) for k, g in zip(check.inputs, gradients, strict=True)}


def smooth(b, values):
    """Points compared for gradients: finite values, except two cancellations beyond K_GRADIENTS:
    - the asymPow configuration (kappaLow, kappaHigh) = (1e-3, 1e3): 1/kappaLow amplifies a cancellation in the
      kappaLow gradient; Clad and JAX agree to 1.5e-12 relative;
    - fastVerticalInterpHistPdf2 points with a normalisation sum below 0.05: the difference grows as 1/sum."""
    result = np.isfinite(values).all(1)
    if "kappaLow" in b and (b["kappaLow"][0], b["kappaHigh"][0]) == (1e-3, 1e3):
        return np.zeros_like(result)
    if "nBins" in b:
        x = b["coefs"]
        alpha = templates.smooth_step(x, b["smoothRegion"], np)
        shifted = b["nominal"] + .5 * (x @ b["morphsDiff"] + (x * alpha) @ b["morphsSum"])
        return result & (np.maximum(shifted, 1e-9) @ b["binWidth"] >= .05)
    return result


@pytest.mark.parametrize("check,subset", [pytest.param(c, "", id=f"{c.family}-{c.entry}") for c in CHECKS] + [
    pytest.param(c, key, id=f"{c.family}-{c.entry}-{key}", marks=marks) for c in CHECKS for key, family, marks in (
        ("two-declarators", "parametricHistIntegral", ()),
        ("zero-bin", "parametricHistEvaluate", pytest.mark.xfail(strict=True, reason=REASONS["zero-bin"])))
    if c.family == family])
def test_gradients(cxx, clad, request, check, subset):
    if subset == "two-declarators" and str(clad.combine_jax_clad_version).startswith("2.3."):
        request.applymarker(pytest.mark.xfail(strict=True, reason=REASONS["two-declarators"]))
    found, count = [], 0
    for b, values, expected in zip(configurations(check.family), run_cxx(cxx, check.family),
                                   run_cxx(cxx, check.family, clad), strict=True):
        mask = smooth(b, values["values"]) & (finding(check.family, b, True) == subset)
        if check.applies(b) and mask.any() and any(b[k].size for k in check.inputs):
            actual = jax_gradients(check, b)
            found += [compare(actual[k][mask], expected[k][mask]) for k in check.inputs]
            count += int(mask.sum())
    ratio = np.max(found, initial=0.)
    REPORT[request.node.name] = f"points {count}, max ratio {ratio:.3g}"
    assert count and ratio <= K_GRADIENTS


# ---- imported RooFit objects ----

@pytest.fixture(scope="module")
def combine(cxx):
    return combine_root() or pytest.skip("Combine's library (libHiggsAnalysisCombinedLimit) not available")


def scan(variables, coordinates, function):
    """function() with the variables at each row of coordinates."""
    result = []
    for row in coordinates:
        for v, value in zip(variables, row, strict=True):
            v.setVal(float(value))
        result.append(function())
    return result


def caller_layout(values, blocks, nx, ny):
    """The 2D2 tables as Combine's code generation sizes them (2D2-size); entries past the cache or the vector are NaN."""
    table = np.full((blocks, ny*ny), np.nan)
    table[:, :min(nx, ny)*ny] = np.reshape(values, (blocks, nx*ny))[:, :min(nx, ny)*ny]
    return np.concatenate([table.reshape(-1), np.full(nx*ny + blocks*ny, np.nan)])


def imported(root, mf, rng, nx, ny, coefs, count=25):
    """FastVerticalInterpHistPdf2 (ny 0) or conditional 2D2 at `count` parameter points uniform in range: (count, bins)
    of 'jax' (the imported object), 'class' (getVal at the bin centres), 'cxx' (the C++ function on the code-generation
    inputs)."""
    axes, edges = [], []
    for name, n, start in (("ix", nx, 0.), ("iy", ny, -1.))[:1 + bool(ny)]:
        edges.append(start + np.concatenate([[0.], np.cumsum(rng.uniform(.5, 2., n))]))
        axes.append(root.RooRealVar(name, "", edges[-1][0], edges[-1][0], edges[-1][-1]))
        axes[-1].setBinning(root.RooBinning(n, array("d", edges[-1])))
    variables, hists, template_list = [root.RooRealVar(f"ic{i}", "", 0., -3., 3.) for i in range(coefs)], [], root.TList()
    for k in range(1 + 2*coefs):
        h = (root.TH2D if ny else root.TH1D)(f"ih{k}", "", *[a for e in edges for a in (len(e)-1, array("d", e))])
        h.SetDirectory(0)
        hists.append(h)
        content = rng.uniform(.5, 5., [len(e)-1 for e in edges]) * (1. if k == 0 else rng.uniform(.7, 1.3))
        for index in np.ndindex(content.shape):
            h.SetBinContent(*(j+1 for j in index), float(content[index]))
        template_list.Add(h)
    thetas, region = root.RooArgList(*variables), float(rng.uniform(.2, 2.))
    if ny:
        pdf = root.FastVerticalInterpHistPdf2D2("io", "", *axes, True, template_list, thetas, region, 1)
    else:
        pdf = root.FastVerticalInterpHistPdf2("io", "", *axes, template_list, thetas, region, 1)
    del template_list  # before the histograms it lists, which Python owns
    nominal, size = pdf.cacheNominal(), nx * max(ny, 1)
    layout = functools.partial(caller_layout, nx=nx, ny=ny) if ny else lambda values, blocks: pointer(values or [0.])
    inputs = [layout([nominal.GetBinContent(i) for i in range(size)], 1), layout([nominal.GetWidth(i) for i in range(size)], 1),
              *(layout([getattr(m, part)[i] for m in pdf.morphs() for i in range(size)], coefs) for part in ("sum", "diff"))]
    nodes, names = REGISTRY.export([pdf], [str(a.GetName()) for a in axes]), [str(v.GetName()) for v in variables]
    kernel = vertical_nd.multidimensional_bins if ny else vertical.fast_vertical_bins
    function = mf.fastVerticalInterpHistPdf2D2 if ny else mf.fastVerticalInterpHistPdf2
    centres = list(itertools.product(*((e[1:] + e[:-1])/2 for e in edges)))
    found = {"jax": [], "class": [], "cxx": []}
    for _ in range(count):
        values = [rng.uniform(v.getMin(), v.getMax()) for v in variables]
        found["jax"].append(np.reshape(kernel(nodes["io"], Evaluation(nodes, REGISTRY, names, values)), -1))
        found["class"].append(scan(variables + axes, [(*values, *c) for c in centres], pdf.getVal))
        found["cxx"].append(np.zeros(size))
        function(*([nx, ny] if ny else [nx]), coefs, pointer(values or [0.]), *inputs, region, found["cxx"][-1])
    return {k: np.array(v, dtype=np.float64) for k, v in found.items()}


@pytest.mark.parametrize("kind,reason", [pytest.param(k, r, id="Fast-{}x{}-{}".format(*k)) for k, r in (
    ((5, 0, 2), None), ((1, 0, 3), None), ((7, 0, 0), None), ((3, 3, 1), None), ((4, 4, 0), None), ((2, 4, 1), None),
    ((3, 3, 2), "2D2-offset"), ((4, 2, 1), "2D2-size"), ((1, 4, 3), "2D2-size"))])
def test_imported(combine, cxx, request, kind, reason):
    """Fast templates (nBinsX, nBinsY, nCoefs): JAX on the imported object against the class's getVal; the C++
    function on the code-generation inputs against both."""
    rng = np.random.default_rng([2026, zlib.crc32(str(kind).encode())])
    found = imported(combine, cxx, rng, *kind)
    results = {f"{a} vs {b}": compare(found[a], found[b], 1) for a, b in itertools.combinations(found, 2)}
    REPORT[request.node.name] = "points 25, " + ", ".join(f"{k} max ratio {r:.3g}" for k, r in results.items())
    assert results["jax vs class"] <= K_VALUES
    if reason:
        request.applymarker(pytest.mark.xfail(strict=True, reason=REASONS[reason]))
    assert np.max([*results.values()]) <= K_VALUES


@pytest.fixture(scope="module", autouse=True)
def report():
    yield
    if os.environ.get("COMBINE_MATHFUNCS_REPORT"):
        Path(os.environ["COMBINE_MATHFUNCS_REPORT"]).write_text("".join(f"{k}: {v}\n" for k, v in REPORT.items()))
