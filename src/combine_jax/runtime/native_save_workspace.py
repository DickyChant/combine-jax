"""Native --saveWorkspace: the fitted workspace, with its dataset, plus a MultiDimFit snapshot.

Runs in the native stack (CMSSW Python 3.9 compatible), after the fit. Like
Combine's MultiDimFit --saveWorkspace, the snapshot holds every workspace
variable and category: fitted values for the floating parameters, the solved
autoMCStats parameters and the chosen RooMultiPdf indices, unchanged values
(global observables, frozen parameters) for the rest. Combine
can then start from the combine-jax best fit:

    combine -M MultiDimFit -d <output> -w w --snapshotName MultiDimFit -D <dataset> ...
"""
import json
import math
from pathlib import Path
import sys

if __package__:
    from .native_library import digest, load_library
else:  # Run by the native stack's Python, beside native_library.py.
    from native_library import digest, load_library


SNAPSHOT = 'MultiDimFit'


def assign(variable, value, name):
    """Give a workspace variable, or a clone of it, a fitted value: finite, in its range, taken exactly."""
    if not math.isfinite(value) or not variable.getMin() <= value <= variable.getMax():
        raise ValueError('Fitted value outside the workspace range: '+name)
    variable.setVal(value)
    if variable.getVal() != value:
        raise ValueError('Workspace variable did not take the fitted value: '+name)


def save_workspace(R, generation, fit, output):
    """Add workspace `w` with the fitted snapshot to an existing output ROOT file."""
    if digest(generation['workspace']) != generation['workspace_sha256']:
        raise ValueError('Generated Asimov workspace changed after generation')
    values = {**fit['global_values'], **fit.get('global_profiles', {})}
    indices = fit.get('global_indices', {})
    # Combine fits the optimizeBounds nuisances without their ranges (FitterAlgoBase.cc:700-711): their
    # values may lie outside, in its snapshot too.
    unbounded = set(generation.get('optimized_nuisance_bounds', ()))-set(generation.get('frozen_parameters', ()))
    source = R.TFile.Open(generation['workspace'], 'READ')
    if not source or source.IsZombie():
        raise OSError(generation['workspace'])
    try:
        ws = source.Get('w')
        if not ws or not ws.data(generation['dataset']['name']):
            raise ValueError('Generated workspace lacks its dataset')
        unchanged = {v.GetName(): float(v.getVal()) for v in ws.allVars() if v.GetName() not in values}
        for name, value in values.items():
            variable = ws.var(name)
            if not variable:
                raise ValueError('Fitted parameter is not a workspace variable: '+name)
            if name in unbounded:
                variable.removeMin()
                variable.removeMax()
            assign(variable, value, name)
        for name, index in indices.items():
            category = ws.cat(name)
            if not category or not category.hasIndex(index):
                raise ValueError('Invalid chosen index for '+name)
            category.setIndex(index)
        state = R.RooArgSet(ws.allVars())
        state.add(ws.allCats())
        ws.saveSnapshot(SNAPSHOT, state)  # replaces the one of an earlier fit, as Combine
        target = R.TFile.Open(str(output), 'UPDATE')
        if not target or target.IsZombie():
            raise OSError(output)
        try:
            if target.Get('w'):
                raise ValueError('Output already holds a workspace')
            if target.WriteTObject(ws, 'w') <= 0:
                raise RuntimeError('Workspace write failed')
        finally:
            target.Close()
    finally:
        source.Close()
    check = R.TFile.Open(str(output), 'READ')
    try:
        saved = check.Get('w')
        if not saved or not check.Get('limit') or not saved.loadSnapshot(SNAPSHOT):
            raise RuntimeError('Saved workspace, snapshot or limit tree missing on reopen')
        for name, value in values.items():
            if saved.var(name).getVal() != value:
                raise RuntimeError('Snapshot value differs on reopen: '+name)
        for name, value in unchanged.items():
            if saved.var(name).getVal() != value:
                raise RuntimeError('Unfitted value differs on reopen: '+name)
        for name, index in indices.items():
            if saved.cat(name).getIndex() != index:
                raise RuntimeError('Chosen index differs on reopen: '+name)
        categories = {c.GetName(): int(c.getIndex()) for c in saved.allCats()}
    finally:
        check.Close()
    return dict(status='saved', snapshot=SNAPSHOT, workspace='w', dataset=generation['dataset']['name'],
        fitted_parameters=len(values), snapshot_variables=len(values)+len(unchanged),
        categories=categories, reopen_verified=True)


def main(generation_path, fit_path, output, report_path):
    import ROOT as R
    R.gROOT.SetBatch(True)
    generation = json.loads(Path(generation_path).read_text())
    load_library(R, generation['combine_version'], generation.get('native_mode'), generation['library_sha256'])
    report = save_workspace(R, generation, json.loads(Path(fit_path).read_text()), output)
    report.update(root_version=R.gROOT.GetVersion(), combine_version=generation['combine_version'])
    Path(report_path).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
