"""Native --saveFitResult: RooFitResult fit_mdf from the exact-Hessian covariance.

Runs in the native stack (CMSSW Python 3.9 compatible), after the fit. Like Combine's
``MultiDimFit --saveFitResult``, the file multidimfit<name>.root holds RooFitResult ``fit_mdf``:
the floating parameters at the combine-jax global minimum with their Hesse errors and covariance,
the constant parameters and RooCategory indices of the NLL, the minimum NLL, the EDM and the
covariance quality. Readers of Combine's fit result (e.g. CWS PullsAndImpacts --method hesse) take
it unchanged.
"""
import json
from pathlib import Path
import sys

if __package__:
    from .native_library import digest, load_library
    from .native_save_workspace import assign
else:  # Run by the native stack's Python, beside native_library.py and native_save_workspace.py.
    from native_library import digest, load_library
    from native_save_workspace import assign

NAME = 'fit_mdf'


def reported_errors(values, sigmas, lower, upper):
    """The errors Minuit reports (``tensor/reported_errors.py``, loaded by path: this script runs without
    the package): in a finite range, half the change of the parameter over +-sigma of Minuit's internal
    sine coordinate, so 0.9896 for a unit Gaussian in [-4, 4]. At a range's edge, the covariance's."""
    import importlib.util
    import numpy as np
    path = Path(__file__).resolve().parents[1]/'tensor'/'reported_errors.py'
    spec = importlib.util.spec_from_file_location('combine_jax_reported_errors', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    errors, status = module.minuit_reported_errors(*(np.asarray(a, dtype=np.float64)
                                                     for a in (values, sigmas, lower, upper)))
    return np.where((status == 0) & (np.asarray(sigmas) > 0), errors, sigmas)


def fit_result(R, generation, summary, matrices, output):
    import numpy as np
    if digest(generation['workspace']) != generation['workspace_sha256']:
        raise ValueError('Generated workspace changed after generation')
    if digest(summary['npz']) != summary['npz_sha256']:
        raise ValueError('Fit-result matrices changed after the fit')
    names = [str(n) for n in matrices['names']]
    values, covariance = matrices['values'], np.asarray(matrices['covariance'], dtype=np.float64)
    # A TMatrixDSym keeps the upper triangle on file.
    if (covariance.shape != (len(names), len(names)) or not np.all(np.isfinite(covariance))
            or not np.array_equal(covariance, covariance.T)):
        raise ValueError('Invalid fit-result covariance')
    source = R.TFile.Open(generation['workspace'], 'READ')
    if not source or source.IsZombie():
        raise OSError(generation['workspace'])
    keep = []
    # Combine fits the optimizeBounds nuisances without their ranges (FitterAlgoBase.cc:700-711) and saves
    # them so in fit_mdf: their values may lie outside the stored range. Frozen parameters have left the
    # nuisances by then (Combine.cc:693-697) and keep theirs.
    unbounded = set(generation['optimized_nuisance_bounds'])-set(generation['frozen_parameters'])

    def clone(variable, name, value=None):
        copy = variable.clone(name)
        keep.append(copy)
        if name in unbounded:
            copy.removeMin()
            copy.removeMax()
        if value is not None:
            assign(copy, float(value), name)
        return copy
    try:
        ws = source.Get('w')
        floating, constant, finals = R.RooArgList(), R.RooArgList(), []
        for name, value, error in zip(names, values, np.sqrt(np.diag(covariance))):
            variable = ws.var(name)
            if not variable:
                raise ValueError('Fitted parameter is not a workspace variable: '+name)
            final = clone(variable, name, value)
            final.setConstant(False)
            floating.add(final)
            finals.append((final, float(error)))
        lower, upper = ([(b if b is not None else edge) for b in bounds] for edge, bounds in (
            (-np.inf, [f.getMin() if f.hasMin() else None for f, _ in finals]),
            (np.inf, [f.getMax() if f.hasMax() else None for f, _ in finals])))
        for (final, _), error in zip(finals, reported_errors(values, [e for _, e in finals], lower, upper)):
            final.setError(float(error))
        for name, value in zip(matrices['constant_names'], matrices['constant_values']):
            variable = ws.var(str(name))
            if variable:
                held = clone(variable, str(name), value)
                held.setConstant(True)
                constant.add(held)
        # The rest of RooMinimizer's constant list (CascadeMinimizer.cc:56-73): the NLL's constant RooRealVars
        # and its RooCategories, constant while the minimizer is made. The NLL's parameters are its channels'
        # and constraints', not RooSimultaneousOpt's channel masks (CachingNLL.cc:565-566, 936).
        pdf = ws.obj('ModelConfig').GetPdf()
        parameters = pdf.getParameters(ws.data(generation['dataset']['name']))
        if pdf.InheritsFrom('RooSimultaneousOpt'):
            parameters.remove(pdf.channelMasks())
        chosen = dict(zip(matrices['category_names'].tolist(), matrices['category_indices'].tolist()))
        listed = set(names) | {held.GetName() for held in constant}
        for parameter in parameters:
            name = parameter.GetName()
            if name in listed:
                continue
            if parameter.InheritsFrom('RooCategory'):
                held = parameter.clone(name)
                keep.append(held)
                if name in chosen:
                    index = chosen.pop(name)
                    held.setIndex(index)
                    if held.getIndex() != index:
                        raise ValueError('Invalid chosen index for '+name)
                constant.add(held)
            elif parameter.InheritsFrom('RooRealVar') and parameter.isConstant():
                constant.add(clone(parameter, name))
        if chosen:
            raise ValueError('Profiled categories not in the likelihood: '+', '.join(chosen))
        # As RooMinimizer::save: covariance, correlations (zero for a parameter without variance, as after
        # a failed Hesse) and global correlations.
        scale = np.outer(np.sqrt(np.diag(covariance)), np.sqrt(np.diag(covariance)))
        correlation = np.divide(covariance, scale, out=np.zeros_like(covariance), where=scale > 0)
        result = R.RooFitResult(NAME, NAME)
        result.setConstParList(constant)
        # Combine remakes its minimizer at the best fit before Hesse (CascadeMinimizer.cc:311-318): the initial
        # values are the fitted ones (with Migrad's errors there, the Hesse errors here).
        result.setInitParList(floating)
        result.setFinalParList(floating)
        for name, (low, high) in summary['minos'].items():
            # Combine sets them on its fit result's POI after Minos or the --robustFit search
            # (FitterAlgoBase.cc:356-360, 390-391); a range set before would not survive setFinalParList.
            parameter = result.floatParsFinal().find(name)
            if not parameter:
                raise ValueError('Interval of a parameter not floating: '+name)
            parameter.setAsymError(low-parameter.getVal(), high-parameter.getVal())
            parameter.setRange('err68', low, high)
        result.fillCorrMatrix(R.std.vector['double'](matrices['global_correlations'].tolist()),
                              R.TMatrixDSym(len(names), np.ascontiguousarray(correlation).ravel()),
                              R.TMatrixDSym(len(names), np.ascontiguousarray(covariance).ravel()))
        result.setCovQual(int(summary['covariance_quality']))
        # Combine's NLL is offset to zero at the best fit before Hesse (CascadeMinimizer.cc:324-329): its
        # fit_mdf holds a minimum NLL of 0 up to rounding. The summary keeps combine-jax's NLL.
        result.setMinNLL(0.)
        result.setEDM(float(summary['edm']))
        result.setStatus(int(summary['status']))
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
        if ([p.GetName() for p in final] != names or [p.getVal() for p in final] != [float(v) for v in values]
                or [p.GetName() for p in saved.constPars()] != [p.GetName() for p in constant]
                or saved.covQual() != int(summary['covariance_quality']) or saved.status() != int(summary['status'])):
            raise RuntimeError('Fitted values differ on reopen')
        if any([final.find(n).getMin('err68'), final.find(n).getMax('err68')] != ends
               for n, ends in summary['minos'].items()):
            raise RuntimeError('Intervals differ on reopen')
        stored = np.frombuffer(saved.covarianceMatrix().GetMatrixArray(), dtype=np.float64, count=covariance.size)
        if not np.array_equal(stored.reshape(covariance.shape), covariance):
            raise RuntimeError('Covariance differs on reopen')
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
    load_library(R, generation['combine_version'], generation.get('native_mode'), generation['library_sha256'])
    summary = json.loads(Path(fit_path).read_text())['fit_result']
    with np.load(summary['npz']) as matrices:
        report = fit_result(R, generation, summary, matrices, output)
    report.update(root_version=R.gROOT.GetVersion(), combine_version=generation['combine_version'])
    Path(report_path).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
