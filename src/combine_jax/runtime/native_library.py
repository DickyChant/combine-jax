"""The native Combine library of a runtime, shared by the runtime/native_*.py scripts.

CMSSW Python 3.9 compatible. Native Combine is a CMSSW release (``CMSSW_NATIVE``), or in pip mode the
higgs-combine-tool wheel installed beside combine-jax (``PIP_NATIVE``). Each native stage loads the library
whose SHA256 the runtime recorded.
"""
import hashlib
import os
from pathlib import Path
import re


# Pip mode's native Combine: the higgs-combine-tool wheel version and its ROOT. 11.0.0.post1
# is Combine v11.0.0 with the createHistogram fix (cms-analysis/HiggsAnalysis-CombinedLimit#1345):
# without it ROOT 6.36+ scales the pre-fit Asimov of variable-width RooHistPdf shapes, and the
# vertical-morphing template caches, by the bin width. With it they follow v10.3.3. 11.0.0.post2
# adds Python-only fixes for ROOT 6.40's null-pointer comparisons: text2workspace.py no longer stops
# on formula rateParams that name a later parameter, nor combineTool.py -M Impacts on parameters
# without a constraint pdf. Its native library is post1's. 11.1.0.post1 is Combine v11.1.0 with the same
# three fixes; it also reads workspaces written by Combine v11.1.0, whose RooBernsteinFast<N> layout the
# 11.0 library reads with empty object names.
PIP_NATIVE = {'11.0.0.post1': '6.40', '11.0.0.post2': '6.40', '11.1.0.post1': '6.40'}
# The CMSSW runtime's native Combine: the release scripts/setup_runtime.py declares and its ROOT
# (CMSSW_14_1_0_pre4 and CMSSW_16_0_0).
CMSSW_NATIVE = {'10.3.3': '6.30', '11.1.0': '6.36'}
# CMSSW releases on ROOT 6.36 or later without the createHistogram fix (#1345): native_asimov.density_asimov
# applies it to their pre-fit Asimov, a stated deviation.
WITHOUT_1345 = ('11.1.0',)
# The importer's Combine, on ROOT 6.40: the CMSSW runtime's venv (11.1.0.post1 from scripts/setup_runtime.py,
# 11.0.0 in older runtimes) or pip mode's native wheel.
IMPORTER = ('11.0.0', *PIP_NATIVE)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            result.update(block)
    return result.hexdigest()


def cmssw_combine_version(base):
    """The Combine release built in the CMSSW area ``base``: its bin/combine.cpp tag (v11 and later), else None."""
    source = Path(base)/'src'/'HiggsAnalysis'/'CombinedLimit'/'bin'/'combine.cpp'
    match = re.search(r'combineTagString\s*=\s*"v([^"]+)"', source.read_text()) if source.is_file() else None
    return match.group(1) if match else None


def load_library(R, version, mode, sha256):
    """Load the native Combine library: ``version`` on its ROOT, at the recorded ``sha256``.

    ``mode`` 'pip' takes the higgs-combine-tool wheel of this interpreter, whose version is the
    wheel's own; otherwise the CMSSW release of the environment. Combine v10 has no --version
    switch: the installer's declaration is bound to the library by its SHA256, worker copies
    included. Returns the library and the include directory.
    """
    if mode == 'pip':
        import cms_combine
        package = Path(cms_combine.__file__).resolve().parent
        library, include = package/'lib'/'libHiggsAnalysisCombinedLimit.so', package/'cmssw'/'src'
        found, supported = cms_combine.__version__, PIP_NATIVE
    else:
        base = Path(os.environ['CMSSW_BASE'])
        library, include = base/'lib'/os.environ['SCRAM_ARCH']/'libHiggsAnalysisCombinedLimit.so', base/'src'
        found, supported = version, CMSSW_NATIVE
    if found != version or version not in supported or not R.gROOT.GetVersion().startswith(supported[version]):
        raise RuntimeError('Native Combine '+', '.join(v+' / ROOT '+r for v, r in supported.items())
                           +' required; got '+found+' / ROOT '+R.gROOT.GetVersion())
    if digest(library) != sha256:
        raise RuntimeError('Native library differs from the runtime reference')
    if R.gSystem.Load(str(library)) < 0:
        raise RuntimeError('Cannot load the configured native Combine library')
    return library, include
