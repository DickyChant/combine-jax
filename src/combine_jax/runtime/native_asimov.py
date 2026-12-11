"""Standalone native Combine data preparation (CMSSW Python 3.9 compatible).

Native Combine is a CMSSW release (v10.3.3 on ROOT 6.30), or in pip mode the
higgs-combine-tool wheel installed beside combine-jax (``PIP_NATIVE``).

Generates the pre-fit Asimov dataset (-t -1), or selects an existing dataset
(-D, e.g. toys/toy_asimov), after the same snapshot, range, parameter and
freeze handling as Combine, and records the native initial NLL.
"""
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time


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


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            result.update(block)
    return result.hexdigest()


def regex(text, prefix='rgx'):
    """The regex of Combine's rgx{regex} (or var{regex}) syntax, else None."""
    if text.startswith(prefix+'{') and text.endswith('}'):
        return re.compile(text[4:-1])
    return None


def freeze_targets(pattern, variables, nuisances, categories=()):
    """The names one --freezeParameters entry freezes, as Combine.cc's parseRegex.

    allConstrainedNuisances: the ModelConfig nuisance parameters (after
    --redefineSignalPOIs). rgx{regex}: those it matches in full. var{regex}:
    the workspace RooRealVars and RooCategory indices it matches in full. An
    expression matching nothing freezes nothing, as in Combine. Any other entry
    is an fnmatch pattern over the RooRealVars and RooCategory indices that
    must match one (Combine reads it literally and only warns when it is missing).
    """
    if pattern == 'allConstrainedNuisances':
        return list(nuisances)
    expression = regex(pattern)
    if expression:
        return [name for name in nuisances if expression.fullmatch(name)]
    names = list(variables)+list(categories)
    expression = regex(pattern, 'var')
    if expression:
        return [name for name in names if expression.fullmatch(name)]
    found = [name for name in names if fnmatch.fnmatchcase(name, pattern)]
    if not found:
        raise ValueError('Freeze pattern matches no variable: '+pattern)
    return found


def freeze_parameters(ws, config, nuisances, pois):
    """Set constant what --freezeParameters, --freezeNuisanceGroups and --freezeWithAttributes name.

    RooRealVars and RooCategory indices, as Combine's utils::setAllConstant: a
    frozen RooMultiPdf index keeps its value (--setParameters or the
    workspace's) and is not profiled. Returns the frozen names.
    """
    variables = {v.GetName(): v for v in ws.allVars()}
    categories = [c.GetName() for c in ws.allCats()]
    frozen = set()
    for pattern in config['freeze']:
        frozen.update(freeze_targets(pattern, variables, nuisances, categories))
    for group in config['freeze_groups']:
        members = ws.set('group_'+group)
        if not members:
            raise ValueError('Unknown nuisance group '+group)
        frozen.update(v.GetName() for v in members)
    for attribute in config.get('freeze_attributes', []):
        frozen.update(name for name, variable in variables.items() if variable.getAttribute(attribute))
    if set(pois) & frozen:
        raise ValueError('Cannot freeze a requested POI')
    for name in frozen:
        (variables[name] if name in variables else ws.cat(name)).setConstant(True)
    return frozen


def assignment_targets(name, variables, categories):
    """The (variables, categories) one --setParameters NAME sets, as utils::setModelParameters.

    rgx{regex} sets every RooRealVar and RooCategory it matches in full, and
    may match none; a plain name must exist.
    """
    expression = regex(name)
    if expression:
        return ([n for n in variables if expression.fullmatch(n)],
                [n for n in categories if expression.fullmatch(n)])
    if name in variables:
        return [name], []
    if name in categories:
        return [], [name]
    raise ValueError('Unknown assigned parameter '+name)


def fix_pois(ws, names):
    """--floatOtherPOIs 0: these POIs stay constant at their current values in every fit; returns them."""
    values = {}
    for name in names:
        variable = ws.var(name)
        variable.setConstant(True)
        values[name] = float(variable.getVal())
    return values


def saved_outputs(ws, config, nuisances, pois):
    """--saveSpecifiedNuis and --saveSpecifiedIndex as MultiDimFit::initOnce, with start values.

    'all' (or allConstrainedNuisances, Combine's --freezeParameters keyword for
    the same set) names every ModelConfig nuisance parameter in ``nuisances``
    (frozen ones are not: Combine removes them); otherwise each comma-separated
    entry is a group (its group_<name> set) or a nuisance parameter, and a POI
    is skipped. Returns ({nuisance: value}, {category: index}); the fit stage
    writes the values of those its model does not fit.
    """
    text = config.get('save_specified_nuisances') or ''
    if text in ('all', 'allConstrainedNuisances'):
        names = list(nuisances)
    else:
        names = []
        for token in filter(None, text.split(',')):
            group = ws.set('group_'+token)
            names += [v.GetName() for v in group] if group else [token]
    values = {}
    for name in names:
        if name in pois or name in values:
            continue
        if name not in nuisances:
            raise ValueError('Nuisance parameter '+name+' not in model.')
        values[name] = float(ws.var(name).getVal())
    indices = {}
    for name in config.get('save_specified_index') or ():
        category = ws.cat(name)
        if not category:
            raise ValueError(name+' not a RooCategory.')
        indices[name] = int(category.getIndex())
    return values, indices


def apply_expect_signal(ws, value):
    """--expectSignal X with -t -1: Combine.cc generates the Asimov at r = X, over --setParameters."""
    r = ws.var('r')
    if not r.getMin() <= value <= r.getMax():
        raise ValueError('--expectSignal outside the range of r')
    r.setVal(value)


def discrete_snapshot(workspace):
    """Export native stored penalties and active names, without fitting data.

    ROOT 6.30's Combine RooMultiPdf has no public indexCategory accessor, so
    locate its category among its variables. Restore the index after inspection.
    """
    mc=workspace.obj('ModelConfig')
    result={}
    components=mc.GetPdf().getComponents()
    for pdf in components:
        if pdf.ClassName()!='RooMultiPdf':
            continue
        variables=pdf.getVariables()
        categories=[v for v in variables if v.InheritsFrom('RooAbsCategory')]
        if len(categories)!=1:
            raise ValueError('RooMultiPdf must have one index category: '+pdf.GetName())
        category=categories[0]
        initial=int(category.getIndex())
        alternatives=[]
        try:
            for index in range(pdf.getNumPdfs()):
                category.setIndex(index)
                alternative=pdf.getPdf(index)
                penalty=float(pdf.getCorrection())
                if not math.isfinite(penalty):
                    raise ValueError('Nonfinite native discrete penalty')
                parameters=alternative.getParameters(mc.GetObservables())
                alternatives.append(dict(index=index,name=str(alternative.GetName()),
                    pdf_class=str(alternative.ClassName()),correction=penalty,
                    parameters=sorted(str(v.GetName()) for v in parameters
                        if v.InheritsFrom('RooRealVar') and not v.isConstant())))
        finally:
            category.setIndex(initial)
        result[str(pdf.GetName())]=dict(category=str(category.GetName()),
            initial_index=initial,category_constant=bool(category.isConstant()),alternatives=alternatives)
    return result


def generate(request_path, directory):
    config = json.loads(Path(request_path).read_text())
    multidim = config.get('method') == 'MultiDimFit'
    selected = config.get('dataset') is not None
    if selected:
        if not multidim or config['run'] != 'selected' or config['no_fit_asimov']:
            raise ValueError('A selected dataset is a MultiDimFit request')
        if (config['dataset']['kind'] == 'observed'
                and config['dataset']['analysis'] not in ('hig23006', 'hig21012', 'synthetic', 'unblinded')):
            raise ValueError('Observed data are not authorized for this analysis')
    elif config['run'] not in ('blind','expected') or not config['no_fit_asimov']:
        raise ValueError('Native generation is blinded, pre-fit background-only')
    if not multidim and config['signal_strength'] != 0.:
        raise ValueError('Background-only Asimov is required')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stack = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (stack[1], stack[1]))
    os.sched_setaffinity(0, [min(os.sched_getaffinity(0))])
    import ROOT as R
    version = config['native_version']
    if config.get('native_mode') == 'pip':
        # The higgs-combine-tool wheel in this interpreter (pip mode). Its version
        # is the wheel's own, bound to its shared library below.
        import cms_combine
        package = Path(cms_combine.__file__).resolve().parent
        library = package/'lib'/'libHiggsAnalysisCombinedLimit.so'
        include = package/'cmssw'/'src'
        expected = PIP_NATIVE.get(version)
        if (cms_combine.__version__ != version or expected is None
                or not R.gROOT.GetVersion().startswith(expected)):
            raise RuntimeError('Native pip Combine '+'/'.join(PIP_NATIVE)+' required; got '
                               +cms_combine.__version__+' / ROOT '+R.gROOT.GetVersion())
    else:
        base = Path(os.environ['CMSSW_BASE'])
        library = base/'lib'/os.environ['SCRAM_ARCH']/'libHiggsAnalysisCombinedLimit.so'
        include = base/'src'
        # Combine v10 has no --version CLI switch. Bind the installer's explicit
        # release declaration to the actual shared library, including worker copies.
        if version != '10.3.3' or not R.gROOT.GetVersion().startswith('6.30'):
            raise RuntimeError('Native v10.3.3 / ROOT 6.30 required; got '+version+' / '+R.gROOT.GetVersion())
    if digest(library) != config['native_library_sha256']:
        raise RuntimeError('Native library differs from the configured runtime reference')
    if R.gSystem.Load(str(library)) < 0:
        raise RuntimeError('Cannot load the configured native Combine library')
    R.gInterpreter.AddIncludePath(str(include))
    if not R.gInterpreter.Declare('#include "HiggsAnalysis/CombinedLimit/interface/AsimovUtils.h"\n'
                                 '#include "HiggsAnalysis/CombinedLimit/interface/ProfilingTools.h"'):
        raise RuntimeError('Cannot load native Asimov declarations')
    R.gROOT.SetBatch(True)
    handle = R.TFile.Open(config['workspace'], 'READ')
    if not handle or handle.IsZombie():
        raise OSError(config['workspace'])
    ws = handle.Get('w')
    if config.get('snapshot'):
        # Combine loads --snapshotName before any range, value or freeze option.
        if not ws.getSnapshot(config['snapshot']):
            raise ValueError('Snapshot not found: '+config['snapshot'])
        ws.loadSnapshot(config['snapshot'])
    mc = ws.obj('ModelConfig')
    requested_pois = config.get('pois', [config['poi']])
    poi = ws.var(requested_pois[0])
    if not poi:
        raise ValueError('Unknown POI '+config['poi'])
    current_pois = [p.GetName() for p in mc.GetParametersOfInterest()]
    # As --redefineSignalPOIs in Combine: the requested POIs replace the workspace's; the other
    # former POIs stay ordinary parameters (frozen if --freezeParameters names them).
    if multidim or (config['poi'] in current_pois and len(current_pois) > 1):
        new_pois = R.RooArgSet()
        for poi_name in requested_pois:
            variable = ws.var(poi_name)
            if not variable:
                raise ValueError('Unknown POI '+poi_name)
            new_pois.add(variable)
            variable.setConstant(False)
            constraint = ws.pdf(poi_name+'_Pdf')
            if constraint:
                constraint.setAttribute('ignoreConstraint')
        mc.SetParametersOfInterest(new_pois)
        if mc.GetNuisanceParameters():
            nuisances = R.RooArgSet(mc.GetNuisanceParameters())
            nuisances.remove(new_pois)
            mc.SetNuisanceParameters(nuisances)
    elif current_pois != [config['poi']]:
        raise ValueError('Requested POI is not a workspace POI: '+repr(current_pois))
    for name, limits in config['ranges'].items():
        variable = ws.var(name)
        if not variable:
            raise ValueError('Unknown ranged parameter '+name)
        variable.setRange(*limits)
    variables = {v.GetName(): v for v in ws.allVars()}
    categories = [c.GetName() for c in ws.allCats()]
    for key, value in config['parameters'].items():
        reals, indices = assignment_targets(key, variables, categories)
        for name in indices:
            # --setParameters also selects RooCategory states, such as RooMultiPdf indices.
            category = ws.cat(name)
            if value != int(value) or not category.hasIndex(int(value)):
                raise ValueError('Invalid category index for '+name)
            category.setIndex(int(value))
        for name in reals:
            variable = variables[name]
            if not variable.getMin() <= value <= variable.getMax():
                raise ValueError('Assigned value outside range for '+name)
            variable.setVal(value)
    nuisances = [v.GetName() for v in (mc.GetNuisanceParameters() or ())]
    frozen = freeze_parameters(ws, config, nuisances, requested_pois)
    if multidim and config.get('expect_signal') is not None:
        apply_expect_signal(ws, config['expect_signal'])
    if ws.var('MH'):
        ws.var('MH').setVal(config['mass'])
        ws.var('MH').setConstant(True)
    poi.setConstant(False)
    if not multidim:
        poi.setMin(0.)
    if not multidim and config['r_max'] is not None:
        poi.setMax(config['r_max'])
    flags = {'TMCSO_AdaptivePseudoAsimov': 0, 'TMCSO_PseudoAsimov': 0}
    # --X-rtd of both methods; AsymptoticLimits' native stage builds no NLL, so they change nothing there.
    definitions = config.get('runtime_definitions', {})
    if set(definitions)-{'REMOVE_CONSTANT_ZERO_POINT'} or any(v not in (0, 1) for v in definitions.values()):
        raise ValueError('Unsupported native runtime definitions')
    flags.update(definitions)
    flags.update(config.get('native_definitions', {}))
    flags.update(config.get('discrete_definitions', {}))
    if flags['TMCSO_AdaptivePseudoAsimov'] or flags['TMCSO_PseudoAsimov']:
        raise ValueError('The native Asimov dataset is generated with TMCSO_*PseudoAsimov=0 only')
    for name, value in flags.items():
        R.runtimedef.set(name, value)
    discrete=discrete_snapshot(ws)
    nominal = {v.GetName(): float(v.getVal()) for collection in
               (mc.GetNuisanceParameters(), mc.GetGlobalObservables()) for v in (collection or ())
               if v.InheritsFrom('RooAbsReal')}
    start = time.perf_counter()
    generation_values = {n: float(ws.var(n).getVal()) for n in requested_pois}
    signal_strength = generation_values[requested_pois[0]] if multidim else 0.
    generation_values[requested_pois[0]] = signal_strength
    if selected:
        name = config['dataset']['name']
        data = ws.data(name)
        if not data:
            data = handle.Get(name)
            if not data or not data.InheritsFrom('RooAbsData'):
                raise ValueError('Dataset not found in the workspace or the input file: '+name)
            name = 'combine_jax_selected_data'
            if ws.data(name):
                raise ValueError('Reserved dataset name already exists')
            if getattr(ws, 'import')(data, R.RooFit.Rename(name)):
                raise RuntimeError('Selected dataset import failed')
            data = ws.data(name)
        if data.numEntries() <= 0 or data.sumEntries() <= 0:
            raise RuntimeError('Empty selected dataset')
    else:
        data = R.asimovutils.asimovDatasetNominal(mc, signal_strength, -1)
        if not data or data.sumEntries() <= 0:
            raise RuntimeError('Empty native Asimov dataset')
        for name, value in nominal.items():
            if ws.var(name).getVal() != value:
                raise RuntimeError('Generation changed nominal '+name)
        if discrete_snapshot(ws)!=discrete:
            raise RuntimeError('Generation changed nominal discrete configuration')
        name = 'combine_jax_asimov_nominal' if multidim else 'combine_jax_asimov_bonly'
        if ws.data(name):
            raise ValueError('Reserved Asimov name already exists')
        data.convertToTreeStore()
        if getattr(ws, 'import')(data, R.RooFit.Rename(name)):
            raise RuntimeError('Asimov workspace import failed')
    poi.setVal(signal_strength); poi.setConstant(False)
    fixed_pois = fix_pois(ws, config.get('fixed_pois', []))
    saved_nuisances, saved_indices = saved_outputs(ws, config, [n for n in nuisances if n not in frozen],
                                                   requested_pois)
    nll0 = None
    removed_bounds = {}
    if multidim:
        # FitterAlgoBase applies OPTIMIZE_BOUNDS (default 1) before constructing its NLL.
        for variable in (mc.GetNuisanceParameters() or ()) if config.get('optimize_bounds', True) else ():
            if variable.InheritsFrom('RooRealVar') and variable.getAttribute('optimizeBounds'):
                removed_bounds[variable.GetName()] = (variable.getMin(), variable.getMax())
                variable.removeMin(); variable.removeMax()
        # combineCreateNLL is declared in CombineUtils.h (v10.3.3 and v11). Combine.h would also do, but it
        # includes boost/program_options.hpp, whose headers a pip installation does not have.
        if not R.gInterpreter.Declare('''
            #include "RooAbsData.h"
            #include "RooAbsPdf.h"
            #include "RooStats/ModelConfig.h"
            #include "HiggsAnalysis/CombinedLimit/interface/CombineUtils.h"
            double combine_jax_initial_nll(RooStats::ModelConfig &mc, RooAbsData &data) {
                auto nll = combineCreateNLL(*mc.GetPdf(), data, mc.GetNuisanceParameters(), true);
                return nll->getVal();
            }
        '''):
            raise RuntimeError('Cannot declare the native initial-NLL helper')
        nll0 = float(R.combine_jax_initial_nll(mc, data))
        if not math.isfinite(nll0):
            raise RuntimeError('Nonfinite native initial offset NLL')
        for variable_name, bounds in removed_bounds.items():
            variable = ws.var(variable_name)
            if math.isfinite(bounds[0]): variable.setMin(bounds[0])
            if math.isfinite(bounds[1]): variable.setMax(bounds[1])
    target = directory/'workspace.root'
    # RooWorkspace::writeToFile returns false on success in ROOT 6.30 and true in 6.40; the reopen below checks the content.
    if bool(ws.writeToFile(str(target))) == R.gROOT.GetVersion().startswith('6.30'):
        raise RuntimeError('Asimov workspace write failed')
    check = R.TFile.Open(str(target), 'READ')
    saved = check.Get('w').data(name)
    if saved.numEntries() != data.numEntries() or saved.sumEntries() != data.sumEntries():
        raise RuntimeError('Saved Asimov differs on reopen')
    report = dict(status='selected_native_v10_dataset' if selected else
        'generated_native_v10_nominal_asimov' if multidim else 'generated_native_v10_background_asimov',
        generation_kind='combine_selected_dataset' if selected else
        'combine_prefit_nominal_asimov' if multidim else 'combine_prefit_background_asimov',
        selected_dataset=config['dataset'] if selected else None, snapshot=config.get('snapshot'),
        config=config, workspace=str(target), workspace_sha256=digest(target),
        source_workspace_sha256=digest(config['workspace']),
        dataset=dict(name=name, entries=data.numEntries(), sum_weights=data.sumEntries()),
        poi=config['poi'], pois=requested_pois, generation_poi_values=generation_values,
        signal_strength=signal_strength, mode='prefit', frozen_parameters=sorted(frozen), fixed_pois=fixed_pois,
        saved_nuisances=saved_nuisances, saved_indices=saved_indices,
        native_initial_offset_nll=nll0, optimized_nuisance_bounds=sorted(removed_bounds),
        minos_delta_nll=.5 if mc.GetPdf().InheritsFrom('RooSimultaneousOpt') else None,
        root_version=R.gROOT.GetVersion(), combine_version=version,
        version_source=('higgs-combine-tool wheel' if config.get('native_mode') == 'pip' else 'installer declaration')
                       +', bound to native library SHA256', library_sha256=digest(library),
        native_mode=config.get('native_mode', 'cmssw'), cmssw=str(include.parent), runtime_flags=flags,discrete=discrete,
        globals={v.GetName(): float(v.getVal()) for v in (mc.GetGlobalObservables() or ())},
        generation_seconds=time.perf_counter()-start, reopen_verified=True,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (directory/'generation.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    generate(*sys.argv[1:])
