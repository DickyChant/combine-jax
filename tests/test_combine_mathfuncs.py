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
