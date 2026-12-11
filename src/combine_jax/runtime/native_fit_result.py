"""Native --saveFitResult: RooFitResult fit_mdf from the exact-Hessian covariance.

Runs in the native stack (CMSSW Python 3.9 compatible), after the fit. Like Combine's
``MultiDimFit --saveFitResult``, the file multidimfit<name>.root holds RooFitResult ``fit_mdf``:
the floating parameters at the combine-jax global minimum with their Hesse errors and covariance,
the parameters held constant, the minimum NLL, the EDM and the covariance quality. Readers of
Combine's fit result (e.g. CWS PullsAndImpacts --method hesse) take it unchanged.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

NAME = 'fit_mdf'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            result.update(block)
    return result.hexdigest()


def fit_result(R, generation, summary, matrices, output):
    import numpy as np
    if digest(generation['workspace']) != generation['workspace_sha256']:
        raise ValueError('Generated workspace changed after generation')
    if digest(summary['npz']) != summary['npz_sha256']:
        raise ValueError('Fit-result matrices changed after the fit')
    names = [str(n) for n in matrices['names']]
    values, covariance = matrices['values'], np.asarray(matrices['covariance'], dtype=np.float64)
    if covariance.shape != (len(names), len(names)) or not np.all(np.isfinite(covariance)):
        raise ValueError('Invalid fit-result covariance')
    source = R.TFile.Open(generation['workspace'], 'READ')
    if not source or source.IsZombie():
        raise OSError(generation['workspace'])
    keep = []
    try:
        ws = source.Get('w')
        floating, constant, initial = R.RooArgList(), R.RooArgList(), R.RooArgList()
        for name, value, error in zip(names, values, np.sqrt(np.diag(covariance))):
            variable = ws.var(name)
            if not variable:
                raise ValueError('Fitted parameter is not a workspace variable: '+name)
            start, final = variable.clone(name), variable.clone(name)
            keep += [start, final]
            final.setConstant(False)
            final.setVal(float(value))
            final.setError(float(error))
            initial.add(start)
            floating.add(final)
        for name, value in zip(matrices['constant_names'], matrices['constant_values']):
            variable = ws.var(str(name))
            if variable:
                held = variable.clone(str(name))
                held.setVal(float(value))
                held.setConstant(True)
                keep.append(held)
                constant.add(held)
        matrix = R.TMatrixDSym(len(names), np.ascontiguousarray(covariance).ravel())
        result = R.RooFitResult(NAME, NAME)
        result.setConstParList(constant)
        result.setInitParList(initial)
        result.setFinalParList(floating)
        result.setCovarianceMatrix(matrix)
        result.setCovQual(int(summary['covariance_quality']))
        result.setMinNLL(float(summary['nll']))
        result.setEDM(float(summary['edm']))
        result.setStatus(0)
        target = R.TFile.Open(str(output), 'CREATE')
        if not target or target.IsZombie():
            raise OSError('Cannot create '+str(output))
        try:
            if target.WriteTObject(result, NAME) <= 0:
                raise RuntimeError('Fit result write failed')
        finally:
            target.Close()
    finally:
        source.Close()
    check = R.TFile.Open(str(output), 'READ')
    try:
        saved = check.Get(NAME)
        final = saved.floatParsFinal()
        if final.getSize() != len(names) or saved.covQual() != int(summary['covariance_quality']):
            raise RuntimeError('Fit result differs on reopen')
        for k in sorted({0, len(names)//2, len(names)-1}):
            if not math.isclose(saved.covarianceMatrix()[k][k], float(covariance[k, k]), rel_tol=1e-12):
                raise RuntimeError('Covariance differs on reopen')
            if final.at(k).getVal() != float(values[k]):
                raise RuntimeError('Fitted value differs on reopen: '+names[k])
    finally:
        check.Close()
    return dict(status='saved', file=str(output), object=NAME, floating_parameters=len(names),
                constant_parameters=int(constant.getSize()), covariance_quality=int(summary['covariance_quality']),
                reopen_verified=True)


def main(generation_path, fit_path, output, report_path):
    import numpy as np
    import ROOT as R
    R.gROOT.SetBatch(True)
    generation = json.loads(Path(generation_path).read_text())
    if generation.get('native_mode') == 'pip':
        import cms_combine
        library = Path(cms_combine.__file__).resolve().parent/'lib'/'libHiggsAnalysisCombinedLimit.so'
    else:
        base = Path(os.environ['CMSSW_BASE'])
        library = base/'lib'/os.environ['SCRAM_ARCH']/'libHiggsAnalysisCombinedLimit.so'
    if digest(library) != generation['library_sha256']:
        raise RuntimeError('Native library differs from the one that generated the Asimov')
    if R.gSystem.Load(str(library)) < 0:
        raise RuntimeError('Cannot load the configured native Combine library')
    summary = json.loads(Path(fit_path).read_text())['fit_result']
    with np.load(summary['npz']) as matrices:
        report = fit_result(R, generation, summary, matrices, output)
    report.update(root_version=R.gROOT.GetVersion(), combine_version=generation['combine_version'])
    Path(report_path).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
