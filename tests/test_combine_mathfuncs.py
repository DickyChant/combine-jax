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
