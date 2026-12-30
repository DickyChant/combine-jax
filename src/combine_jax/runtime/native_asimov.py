"""Standalone native Combine data preparation (CMSSW Python 3.9 compatible).

Native Combine is a CMSSW release, or in pip mode the higgs-combine-tool wheel
installed beside combine-jax (``native_library``).

Generates the pre-fit Asimov dataset (-t -1), or selects an existing dataset
(-D, e.g. toys/toy_asimov), after the same snapshot, range, parameter and
freeze handling as Combine, and records the native initial NLL.

AsymptoticLimits runs it in up to three phases: prefit (the pre-fit background
Asimov), observed (the data, data_obs) and postfit (the post-fit background
Asimov at the values of the r = 0 fit to the data, with its global observables,
as AsymptoticLimits::asimovDataset without --noFitAsimov).
"""
import fnmatch
import itertools
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

if __package__:
    from .cpu_threads import idle_cpus
    from .native_library import CMSSW_NATIVE, digest, load_library
else:  # Run by the native stack's Python, beside native_library.py.
    from cpu_threads import idle_cpus
    from native_library import CMSSW_NATIVE, digest, load_library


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


def likelihood_parameters(mc, names):
    """Stop on a POI of ``names`` the likelihood does not depend on, before the import.

    Its profile would be flat. Combine cannot scan it either: with --saveFitResult MultiDimFit reads
    it from the initial fit's result, where it is missing, and crashes (MultiDimFit.cc:226-233).
    """
    parameters = mc.GetPdf().getParameters(mc.GetObservables())
    missing = [n for n in names if not parameters.find(n)]
    if missing:
        raise ValueError('The likelihood does not depend on '+', '.join(missing)+': no yield or shape of this '
                         'workspace changes with it, so its profile is flat (DeltaNLL 0 everywhere) and there is '
                         'nothing to fit. Combine crashes on such a scan')


def background_only_model(R, ws, mc, poi):
    """The ModelConfig Combine.cc generates from without --setParameters and --expectSignal:
    ModelConfig_bonly's pdf, or the signal model's with the workspace's first POI at 0 when there is none."""
    background = ws.genobj('ModelConfig_bonly')
    model = R.RooStats.ModelConfig(mc)
    if background:
        model.SetPdf(background.GetPdf())
        return model, 'ModelConfig_bonly'
    zero = R.RooRealVar('_zero_', '', 0.)
    customizer = R.RooCustomizer(mc.GetPdf(), '_model_bonly_')
    customizer.replaceArg(ws.var(poi), zero)
    pdf = customizer.build()
    pdf.SetName('_model_bonly_')
    model.SetPdf(pdf)
    # Combine imports the copy in the workspace; here it stays outside what the import stage reads.
    model._combine_jax_owned = (zero, customizer, pdf)
    return model, 'ModelConfig with '+poi+' = 0'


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


# Flat pdfs on bins of width 1, 1, 2, 2, 4 through the two code paths of native Combine that take a
# histogram of a pdf (cms-analysis/HiggsAnalysis-CombinedLimit#1345): the pre-fit Asimov and the
# vertical-morphing template cache. Each gives its largest over its smallest value per unit width.
CREATEHISTOGRAM_PROBE = r'''
#include "HiggsAnalysis/CombinedLimit/interface/ToyMCSamplerOpt.h"
#include "HiggsAnalysis/CombinedLimit/interface/VerticalInterpHistPdf.h"
#include "RooBinning.h"
#include "RooDataSet.h"
#include "RooExtendPdf.h"
#include "RooRealVar.h"
#include "RooUniform.h"
#include <algorithm>
#include <memory>
#include <vector>
std::vector<double> combine_jax_createhistogram_probe() {
    RooRealVar x("combine_jax_probe_x", "", 0., 10.);
    const double edges[] = {0., 1., 2., 4., 6., 10.};
    x.setBinning(RooBinning(5, edges));
    RooUniform flat("combine_jax_probe_flat", "", RooArgSet(x));
    RooRealVar events("combine_jax_probe_events", "", 10.);
    RooExtendPdf extended("combine_jax_probe_extended", "", flat, events);
    toymcoptutils::SinglePdfGenInfo info(extended, RooArgSet(x), true);
    RooRealVar *weight = nullptr;
    std::unique_ptr<RooDataSet> data(info.generateAsimov(weight, 1., 0));
    delete weight;
    std::vector<double> asimov, morphing;
    for (int i = 0; i < data->numEntries(); ++i) {
        double value = data->get(i)->getRealValue("combine_jax_probe_x");
        asimov.push_back(data->weight() / x.getBinning().binWidth(x.getBinning().binNumber(value)));
    }
    FastVerticalInterpHistPdf morph("combine_jax_probe_morph", "", x, RooArgList(flat), RooArgList());
    RooArgSet norm(x);
    for (double value : {.5, 1.5, 3., 5., 8.}) {
        x.setVal(value);
        morphing.push_back(morph.getVal(&norm));
    }
    auto spread = [](const std::vector<double> &v) {
        auto range = std::minmax_element(v.begin(), v.end());
        return v.size() == 5 && *range.first > 0 ? *range.second / *range.first : -1.;
    };
    return {spread(asimov), spread(morphing)};
}
'''


def createhistogram_probe(R):
    """Whether native Combine applies the bin volume twice where it takes a histogram of a pdf.

    Since ROOT 6.36 RooAbsReal::createHistogram returns bin yields; Combine without
    cms-analysis/HiggsAnalysis-CombinedLimit#1345 multiplies them by the bin volume again in the
    pre-fit Asimov (SinglePdfGenInfo::generateWithHisto) and in the vertical-morphing template caches.
    The library is asked, not its version: a release built with the fix needs no deviation. A flat pdf
    gives a ratio of 1 with the fix and 4, the widest over the narrowest bin, without.
    """
    if not hasattr(R, 'combine_jax_createhistogram_probe') and not R.gInterpreter.Declare(CREATEHISTOGRAM_PROBE):
        raise RuntimeError('Cannot compile the createHistogram probe against native Combine')
    result = {}
    for path, ratio in zip(('asimov', 'morphing'), R.combine_jax_createhistogram_probe()):
        if abs(ratio-1.) > 1e-9 and abs(ratio-4.) > 1e-9:
            raise RuntimeError(f'createHistogram probe of the {path} path gives {ratio}, neither 1 nor 4')
        result.update({path+'_width_ratio': float(ratio), path+'_bin_volume_twice': abs(ratio-4.) <= 1e-9})
    return result


def variable_width_channels(mc, refuse_morphing=True):
    """{channel: its observables of variable bin widths}, refusing vertical morphing on them.

    Native Combine whose createHistogram probe (``createhistogram_probe``) finds the bin volume applied
    twice does so wherever it takes a histogram of a pdf: the pre-fit Asimov rows of these channels
    (SinglePdfGenInfo::generateWithHisto; density_asimov corrects them) and, with ``refuse_morphing``,
    the templates of the vertical-morphing pdfs, built at evaluation or, for FastVerticalInterpHistPdf2
    and 2D2, stored by text2workspace (not corrected).
    """
    pdf, observables = mc.GetPdf(), mc.GetObservables()
    channels = ({str(label): pdf.getPdf(label) for label, _ in pdf.indexCat().states()}
                if pdf.InheritsFrom('RooSimultaneous') else {'': pdf})
    def uniform(channel, variable):
        # createHistogram takes a binned pdf's own bin boundaries, else the observable's binning.
        binning = variable.getBinning()
        edges = channel.binBoundaries(variable, variable.getMin(), variable.getMax())
        for widths in ([binning.binWidth(i) for i in range(binning.numBins())],
                       [high-low for low, high in zip(list(edges), list(edges)[1:])] if edges else [1.]):
            if max(widths)-min(widths) > 1e-12*max(widths):
                return False
        return True
    result = {}
    for label, channel in channels.items():
        names = [str(v.GetName()) for v in channel.getObservables(observables)
                 if v.InheritsFrom('RooRealVar') and not uniform(channel, v)]
        if not names:
            continue
        if not label:
            raise NotImplementedError('Variable bin widths need a RooSimultaneous model')
        for component in (channel.getComponents() if refuse_morphing else ()):
            if ('VerticalInterpHistPdf' in component.ClassName()
                    and any(v.GetName() in names for v in component.getObservables(observables))):
                raise NotImplementedError(
                    component.ClassName()+' '+component.GetName()+' morphs templates on the variable-width axis '
                    +', '.join(names)+': native Combine without cms-analysis/HiggsAnalysis-CombinedLimit#1345 '
                    'applies the bin volume twice to them (text2workspace stores those of '
                    'FastVerticalInterpHistPdf2), which combine-jax does not correct. Use a Combine build '
                    'with the fix (see the README), pip mode (higgs-combine-tool 11.1.0.post1) or native v10.3.3.')
        result[label] = names
    return result


def density_asimov(R, mc, data, channels):
    """The pre-fit Asimov with the createHistogram fix (#1345) for ``channels``: a stated deviation.

    The rows of those channels are recomputed as Combine's generateWithHisto with
    createHistogram(..., RooFit::Scaling(false)), the upstream fix; the other rows are kept.
    Returns the dataset and, per channel, rows, native and corrected sums and weight ratios.
    """
    if not R.gInterpreter.Declare('#include "HiggsAnalysis/CombinedLimit/interface/utils.h"'):
        raise RuntimeError('Cannot load native factorizePdf declarations')
    simultaneous, observables = mc.GetPdf(), mc.GetObservables()
    rows = {}
    for label in channels:
        # As SimPdfGenInfo: the channel without its constraint terms, its observables in their order.
        pdf = R.utils.factorizePdf(observables, simultaneous.getPdf(label), R.RooArgList())
        axes = list(pdf.getObservables(observables))
        if not 1 <= len(axes) <= 3:
            raise NotImplementedError('Asimov histogram of '+label+' needs 1-3 observables')
        options = [R.RooFit.YVar(axes[1])] if len(axes) > 1 else []
        options += [R.RooFit.ZVar(axes[2])] if len(axes) > 2 else []
        histogram = pdf.createHistogram('htemp', axes[0], *options, R.RooFit.Scaling(False))
        R.SetOwnership(histogram, True)
        histogram.SetDirectory(R.nullptr)
        histogram.Scale(pdf.expectedEvents(R.RooArgSet(*axes))/histogram.Integral('width'))
        taxes = (histogram.GetXaxis(), histogram.GetYaxis(), histogram.GetZaxis())[:len(axes)]
        rows[label] = ([str(a.GetName()) for a in axes], [])
        # x outer, z inner, each row at its bin centers with weight volume * content.
        for bins in itertools.product(*(range(1, axis.GetNbins()+1) for axis in taxes)):
            width = 1.
            for axis, index in zip(taxes, bins):
                width *= axis.GetBinWidth(index)
            rows[label][1].append(([axis.GetBinCenter(index) for axis, index in zip(taxes, bins)],
                                   width*histogram.GetBinContent(*bins)))
    category = simultaneous.indexCat().GetName()
    corrected = data.emptyClone()
    R.SetOwnership(corrected, True)
    report = {label: dict(rows=0, native_sum_weights=0., corrected_sum_weights=0.) for label in channels}
    ratios = {label: [] for label in channels}
    for i in range(data.numEntries()):
        row = data.get(i)
        weight = data.weight()
        label = str(row.find(category).getCurrentLabel())
        if label in rows:
            record, (names, cells) = report[label], rows[label]
            centers, value = cells[record['rows']] if record['rows'] < len(cells) else (None, None)
            if centers is None or not all(math.isclose(row.find(n).getVal(), c, rel_tol=1e-12, abs_tol=1e-12)
                                          for n, c in zip(names, centers)):
                raise RuntimeError('Native Asimov rows of '+label+' are not its histogram bins in order')
            record['rows'] += 1
            record['native_sum_weights'] += weight
            record['corrected_sum_weights'] += value
            ratios[label] += [value/weight] if weight > 0 else []
            weight = value
        corrected.add(row, weight)
    for label, record in report.items():
        if record['rows'] != len(rows[label][1]):
            raise RuntimeError('Native Asimov rows and corrected bins differ in number')
        record.update(min_weight_ratio=min(ratios[label], default=None),
                      max_weight_ratio=max(ratios[label], default=None))
    return corrected, report


def minos_error_level(R, pdf):
    """The NLL rise at Combine's Minos crossing. FitterAlgoBase::doFit sets 0.5 chi2_1(68%) on the
    minimizer, which Minos keeps; for a RooSimultaneousOpt pdf (a CachingSimNLL), however,
    CascadeMinimizer::minos rebuilds the minimizer, which takes the NLL's default level, 0.5."""
    if pdf.InheritsFrom('RooSimultaneousOpt'):
        return .5
    return .5*R.Math.chisquared_quantile_c(1-.68, 1)


def same_sum(a, b):
    """Equal sums of weights; a NaN sum equals a NaN sum (rows of NaN weight, which the NLL drops)."""
    return a == b or (math.isnan(a) and math.isnan(b))


# combine.cpp's runtime defaults for the NLL (combine.cpp:317-333).
NLL_DEFAULTS = ('ADDNLL_RECURSIVE', 'ADDNLL_GAUSSNLL', 'ADDNLL_HISTNLL', 'ADDNLL_CBNLL', 'ADDNLL_ROOREALSUM_FACTOR',
                'ADDNLL_ROOREALSUM_NONORM', 'ADDNLL_ROOREALSUM_BASICINT', 'ADDNLL_ROOREALSUM_KEEPZEROS',
                'ADDNLL_PRODNLL', 'ADDNLL_HFNLL', 'ADDNLL_HISTFUNCNLL', 'ADDNLL_ROOREALSUM_CHEAPPROD')
# Largest native minus JAX NLL at the fitted point: beyond it the native state is not the fitted one.
SAME_POINT_NLL_TOLERANCE = 1e-3


def postfit_asimov(R, ws, mc, data, fit, frozen):
    """AsimovUtils::asimovDatasetWithFit(mc, data, snapshot, needsFit=false, 0) at the r = 0 fit to the data.

    ``fit`` holds the fitted values of the JAX fit (fit_bonly_data): the floating parameters and the
    profiled RooMultiPdf indices, set after the setup (Combine's clean state). The analytic
    Barlow-Beeston parameters of autoMCStats take the native solution at that point, which Combine's
    NLL sets when evaluated with the analytic minimization on, as at the end of its fit; that NLL,
    without zero points, is checked against the JAX one there. As in Combine.cc, the frozen
    parameters are not nuisances while the Asimov is generated at these values; its snapshot of
    global observables (the fitted nuisances) goes to the workspace.
    Returns (dataset, record).
    """
    variables = {v.GetName(): v for v in ws.allVars()}
    for name, value in fit['values'].items():
        variable = variables.get(name)
        if variable is None or variable.isConstant():
            raise ValueError('Fitted parameter is not a floating workspace variable: '+name)
        if not math.isfinite(value) or not variable.getMin() <= value <= variable.getMax():
            raise ValueError('Fitted value outside the workspace range: '+name)
        variable.setVal(value)
    for name, index in fit['indices'].items():
        category = ws.cat(name)
        if not category or not category.hasIndex(int(index)):
            raise ValueError('Invalid fitted index for '+name)
        category.setIndex(int(index))
    original = R.RooArgSet(mc.GetNuisanceParameters()) if mc.GetNuisanceParameters() else None
    if original and frozen:
        nuisances = R.RooArgSet(original)
        for name in sorted(frozen):
            found = nuisances.find(name)
            if found:
                nuisances.remove(found)
        mc.SetNuisanceParameters(nuisances)
    if not R.gInterpreter.Declare('#include "HiggsAnalysis/CombinedLimit/interface/CachingNLL.h"'):
        raise RuntimeError('Cannot declare the native CachingSimNLL')
    definitions = {name: R.runtimedef.get(name) for name in NLL_DEFAULTS}
    for name in NLL_DEFAULTS:
        R.runtimedef.set(name, 1)
    nll = R.cacheutils.CachingSimNLL(mc.GetPdf(), data, mc.GetNuisanceParameters())
    if mc.GetPdf().ClassName() == 'RooSimultaneousOpt':
        nll.setChannelMasks(mc.GetPdf().channelMasks())
    nll.setAnalyticBarlowBeeston(True)
    nll.clearConstantZeroPoint()
    nll.clearZeroPoint()
    native_nll = float(nll.getVal())
    nll.setAnalyticBarlowBeeston(False)
    del nll
    for name, value in definitions.items():
        R.runtimedef.set(name, value)
    if not abs(native_nll-fit['nll']) <= SAME_POINT_NLL_TOLERANCE:
        raise RuntimeError(f'Native NLL {native_nll} at the fitted point, JAX {fit["nll"]}')
    profiles = {name: float(ws.var(name).getVal()) for name in fit.get('profiles', {})}
    data_globals = {v.GetName(): float(v.getVal()) for v in (mc.GetGlobalObservables() or ())}
    snapshot = R.RooArgSet()
    asimov = R.asimovutils.asimovDatasetWithFit(mc, data, snapshot, False, 0., -1)
    if not asimov or asimov.sumEntries() <= 0:
        raise RuntimeError('Empty native post-fit Asimov dataset')
    if original and frozen:
        # The saved workspace keeps its ModelConfig, as the data model's import reads it.
        mc.SetNuisanceParameters(original)
    for name, value in data_globals.items():
        if ws.var(name).getVal() != value:
            raise RuntimeError('Post-fit generation left the data global observables changed: '+name)
    record = dict(fit_nll=fit['nll'], native_nll=native_nll, data_globals=data_globals,
        same_point_nll_difference=native_nll-fit['nll'],
        asimov_globals={v.GetName(): float(v.getVal()) for v in snapshot},
        native_profiles=profiles, max_profile_difference=max(
            (abs(profiles[n]-v) for n, v in fit.get('profiles', {}).items()), default=None))
    return asimov, record


PHASES = ('prefit', 'observed', 'postfit')


def toy_state(R, ws, mc, handle, frequentist, generated, name='toys/toy_1'):
    """Combine's state at the start of the fit of toy 1, or of the Asimov (``name``): the 'clean' snapshot,
    with its global observables.

    With --toysFrequentist the toys come from a fit to data (or, with --bypassFrequentistFit, from the values
    at hand), and every toy fit starts from its nuisance parameters. ``generated`` files (written by the
    toys stage) hold that state as snapshot 'clean' of their workspace w. As in Combine, a --toysFile brings
    the global observables only.
    """
    if not frequentist:
        return
    snapshot = handle.Get(name+'_snapshot')
    if not snapshot:
        raise ValueError(f"Snapshot of global observables {name.split('/')[-1]}_snapshot not found in "+handle.GetName())
    observed = {v.GetName(): float(v.getVal()) for v in snapshot}
    if generated:
        source = handle.Get('w')
        if not source or not source.loadSnapshot('clean'):
            raise RuntimeError('The generated toy file has no clean snapshot')
        for variable in source.allVars():
            target = ws.var(variable.GetName())
            if target and not target.isConstant() and variable.GetName() not in observed:
                target.setVal(variable.getVal())
        for category in source.allCats():
            target = ws.cat(category.GetName())
            if target and not mc.GetObservables().find(category.GetName()):
                target.setIndex(category.getIndex())
    for name, value in observed.items():
        ws.var(name).setVal(value)


def tracked_parameters(ws, text):
    """--trackParameters as Combine.cc: names, or rgx{regex} over the workspace's RooRealVars; name -> value."""
    result = {}
    for pattern in filter(None, freeze_tokens(text)):
        expression = regex(pattern)
        names = ([v.GetName() for v in ws.allVars() if expression.fullmatch(v.GetName())] if expression else [pattern])
        for name in names:
            variable = ws.var(name)
            if not variable:
                raise ValueError('--trackParameters: no RooRealVar '+name)
            result[name] = float(variable.getVal())
    return result


def freeze_tokens(text):
    """Split a comma-separated list whose rgx{...} entries may contain commas."""
    return re.findall(r'rgx\{[^}]*\}|[^,]+', text or '')


def generate(request_path, directory, phase='prefit', fit_path=None):
    config = json.loads(Path(request_path).read_text())
    multidim = config.get('method') == 'MultiDimFit'
    if phase not in PHASES or (multidim and phase != 'prefit'):
        raise ValueError('Unknown native phase '+phase)
    observed, postfit = phase == 'observed', phase == 'postfit'
    selected = config.get('dataset') is not None
    if selected:
        if not multidim or config['run'] != 'selected' or config['no_fit_asimov']:
            raise ValueError('A selected dataset is a MultiDimFit request')
    elif observed or postfit:
        if not config.get('observed_dataset') or (postfit and (config['no_fit_asimov'] or fit_path is None)):
            raise ValueError('The observed data and the post-fit Asimov are AsymptoticLimits requests with '
                             'the data, the post-fit Asimov with the background-only fit')
    elif not config['no_fit_asimov']:
        raise ValueError('The pre-fit background-only Asimov is generated for --run blind or --noFitAsimov')
    if not multidim and config['signal_strength'] != 0.:
        raise ValueError('Background-only Asimov is required')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stack = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (stack[1], stack[1]))
    os.sched_setaffinity(0, idle_cpus(1))
    import ROOT as R
    version = config['native_version']
    library, include = load_library(R, version, config.get('native_mode'), config['native_library_sha256'])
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
    if mc and mc.GetPdf() and not mc.GetPdf().InheritsFrom('RooSimultaneous'):
        # As root_io.require_simultaneous, which this stage (native Python) does not import.
        raise ValueError(f"{config['workspace']}: the model {mc.GetPdf().GetName()} is a {mc.GetPdf().ClassName()}, "
                         "not a RooSimultaneous over channels (a counting card with one bin). Add the line "
                         "'shapes * * FAKE' to the card and run text2workspace again: the model is then the "
                         'same likelihood as a RooSimultaneous')
    requested_pois = config.get('pois', [config['poi']])
    poi = ws.var(requested_pois[0])
    if not poi:
        raise ValueError('Unknown POI '+config['poi'])
    current_pois = [p.GetName() for p in mc.GetParametersOfInterest()]
    first_poi = current_pois[0] if current_pois else requested_pois[0]
    goodness = config.get('goodness_of_fit')
    if config.get('workspace_pois') and current_pois:
        # GoodnessOfFit without --redefineSignalPOIs: every POI of the workspace floats (Combine.cc:625-628).
        requested_pois = current_pois
        poi = ws.var(first_poi)
        for name in current_pois:
            ws.var(name).setConstant(False)
    # As --redefineSignalPOIs in Combine: the requested POIs replace the workspace's; the other
    # former POIs stay ordinary parameters (frozen if --freezeParameters names them).
    if config.get('workspace_pois') and current_pois:
        pass
    elif multidim or (config['poi'] in current_pois and len(current_pois) > 1):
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
    # GoodnessOfFit and --algo none have no scan: a frozen POI is just a constant there, as in Combine.
    frozen = freeze_parameters(ws, config, nuisances, [] if goodness or config.get('freeze_pois') else requested_pois)
    if multidim and config.get('expect_signal') is not None:
        apply_expect_signal(ws, config['expect_signal'])
    toys = config.get('toys_file')
    if toys:
        toys_handle = R.TFile.Open(toys, 'READ')
        if not toys_handle or toys_handle.IsZombie():
            raise OSError(toys)
        toy_state(R, ws, mc, toys_handle, config.get('toys_frequentist'), config.get('toys_generated'),
                  config['dataset']['name'])
    if ws.var('MH'):
        ws.var('MH').setVal(config['mass'])
        ws.var('MH').setConstant(True)
    poi.setConstant(poi.GetName() in frozen)
    if not multidim:
        poi.setMin(0.)
    if not multidim and config['r_max'] is not None:
        poi.setMax(config['r_max'])
    if multidim and not goodness:
        likelihood_parameters(mc, config.get('scan_pois') or requested_pois[:1])
    flags = {'TMCSO_AdaptivePseudoAsimov': 0, 'TMCSO_PseudoAsimov': 0}
    # --X-rtd of both methods. AsymptoticLimits' native phases build no NLL but the post-fit one's, evaluated
    # without zero points, so they change nothing there.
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
    # A CMSSW build of Combine on ROOT 6.36+ may lack the createHistogram fix (#1345): the library is asked.
    # The pip wheels (PIP_NATIVE) carry it.
    probe = createhistogram_probe(R) if version in CMSSW_NATIVE and R.gROOT.GetVersionInt() >= 63600 else None
    deviation = None
    if probe and (probe['asimov_bin_volume_twice'] or probe['morphing_bin_volume_twice']):
        channels = variable_width_channels(mc, refuse_morphing=probe['morphing_bin_volume_twice'])
        deviation = dict(native_combine=version, root_version=R.gROOT.GetVersion(), createhistogram_probe=probe,
            issue='ROOT 6.36+ RooAbsReal::createHistogram returns bin yields; this Combine build multiplies '
                  'them by the bin volume again (SinglePdfGenInfo::generateWithHisto)',
            fix='cms-analysis/HiggsAnalysis-CombinedLimit#1345, createHistogram(..., RooFit::Scaling(false)), '
                'for the pre-fit Asimov rows of the channels with variable bin widths',
            variable_width_channels=channels if probe['asimov_bin_volume_twice'] else {}, corrected_channels={})
    nominal = {v.GetName(): float(v.getVal()) for collection in
               (mc.GetNuisanceParameters(), mc.GetGlobalObservables()) for v in (collection or ())
               if v.InheritsFrom('RooAbsReal')}
    start = time.perf_counter()
    generation_model = None if selected or observed else 'ModelConfig'
    generation_values = {n: float(ws.var(n).getVal()) for n in requested_pois}
    signal_strength = generation_values[requested_pois[0]] if multidim else 0.
    generation_values[requested_pois[0]] = signal_strength
    background = None
    if selected or observed:
        name = (config['dataset'] if selected else config['observed_dataset'])['name']
        data = ws.data(name)
        if not data:
            data = (toys_handle if toys else handle).Get(name)
            if not data or not data.InheritsFrom('RooAbsData'):
                raise ValueError('Dataset not found in the workspace or the input file: '+name)
            if (config.get('toys') == -1 and config.get('toys_generated') and deviation
                    and deviation['variable_width_channels']):
                # The state is the one the post-fit Asimov was generated at (toy_state).
                data, deviation['corrected_channels'] = density_asimov(R, mc, data, deviation['variable_width_channels'])
            # A workspace that an earlier run saved (--saveWorkspace) may hold its own selected dataset.
            name = next(n for n in itertools.chain(['combine_jax_selected_data'], (
                f'combine_jax_selected_data_{i}' for i in itertools.count(2))) if not ws.data(n))
            if getattr(ws, 'import')(data, R.RooFit.Rename(name)):
                raise RuntimeError('Selected dataset import failed')
            data = ws.data(name)
        if data.numEntries() <= 0 or data.sumEntries() <= 0:
            raise RuntimeError('Empty selected dataset')
    elif postfit:
        observed_data = ws.data(config['observed_dataset']['name'])
        if not observed_data:
            raise ValueError('Dataset not found in the workspace: '+config['observed_dataset']['name'])
        fit = json.loads(Path(fit_path).read_text())
        data, background = postfit_asimov(R, ws, mc, observed_data, fit, frozen)
        if deviation and deviation['variable_width_channels']:
            # The parameters are still at the fitted values: the corrected rows are the post-fit ones.
            data, deviation['corrected_channels'] = density_asimov(R, mc, data, deviation['variable_width_channels'])
        # The workspace takes the Asimov's global observables; the parameters stay at the fitted values,
        # where AsymptoticLimits' expected global fit starts.
        for gname, value in background['asimov_globals'].items():
            ws.var(gname).setVal(value)
        discrete = discrete_snapshot(ws)
        background.update(source=str(fit_path), status=fit.get('status'), record=fit.get('profile_fits', [None])[-1])
        name = 'combine_jax_asimov_postfit'
        if ws.data(name):
            raise ValueError('Reserved Asimov name already exists')
        data.convertToTreeStore()
        if getattr(ws, 'import')(data, R.RooFit.Rename(name)):
            raise RuntimeError('Asimov workspace import failed')
    else:
        model = mc
        if config.get('background_only'):
            model, generation_model = background_only_model(R, ws, mc, first_poi)
        data = R.asimovutils.asimovDatasetNominal(model, signal_strength, -1)
        if not data or data.sumEntries() <= 0:
            raise RuntimeError('Empty native Asimov dataset')
        if deviation and deviation['variable_width_channels']:
            data, deviation['corrected_channels'] = density_asimov(R, model, data, deviation['variable_width_channels'])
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
    poi.setVal(signal_strength); poi.setConstant(poi.GetName() in frozen)
    if config.get('gof_fixed_poi') is not None:
        poi.setVal(config['gof_fixed_poi'])  # after the generation, which has its own signal strength
    fixed_pois = fix_pois(ws, [poi.GetName()] if config.get('gof_fixed_poi') is not None
                          else [*config.get('fixed_pois', []), *(p for p in requested_pois if p in frozen
                                                                and config.get('freeze_pois'))])
    saved_nuisances, saved_indices = saved_outputs(ws, config, [n for n in nuisances if n not in frozen],
                                                   requested_pois)
    nll0 = toy_nll0 = None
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
        toy_nll0 = [nll0]
        for i in range(2, config['toys']+1 if toys else 2):
            for v in toys_handle.Get(f'toys/toy_{i}_snapshot') if config.get('toys_frequentist') else ():
                ws.var(v.GetName()).setVal(v.getVal())
            toy_nll0.append(float(R.combine_jax_initial_nll(mc, toys_handle.Get(f'toys/toy_{i}'))))
            if not math.isfinite(toy_nll0[-1]):
                raise RuntimeError(f'Nonfinite native initial NLL of toy {i}')
        if toys and config.get('toys_frequentist'):
            for v in toys_handle.Get(config['dataset']['name']+'_snapshot'):
                ws.var(v.GetName()).setVal(v.getVal())
        for variable_name, bounds in removed_bounds.items():
            variable = ws.var(variable_name)
            if math.isfinite(bounds[0]): variable.setMin(bounds[0])
            if math.isfinite(bounds[1]): variable.setMax(bounds[1])
    target = directory/'workspace.root'
    # RooWorkspace::writeToFile returns false on success in ROOT 6.30 and 6.36, true in 6.40: the reopen checks it.
    ws.writeToFile(str(target))
    check = R.TFile.Open(str(target), 'READ')
    if not check or check.IsZombie() or not check.Get('w'):
        raise RuntimeError('Asimov workspace write failed')
    saved = check.Get('w').data(name)
    if saved.numEntries() != data.numEntries() or not same_sum(saved.sumEntries(), data.sumEntries()):
        raise RuntimeError('Saved Asimov differs on reopen')
    report = dict(status='selected_dataset' if selected or observed else
        'generated_nominal_asimov' if multidim else 'generated_postfit_asimov' if postfit
        else 'generated_background_asimov',
        generation_kind='combine_selected_dataset' if selected or observed else
        'combine_prefit_nominal_asimov' if multidim else 'combine_postfit_background_asimov' if postfit
        else 'combine_prefit_background_asimov',
        selected_dataset=config['dataset'] if selected else config['observed_dataset'] if observed else None,
        phase=phase, background_fit=background, snapshot=config.get('snapshot'),
        config=config, workspace=str(target), workspace_sha256=digest(target),
        source_workspace_sha256=digest(config['workspace']),
        dataset=dict(name=name, entries=data.numEntries(), sum_weights=data.sumEntries()),
        poi=config['poi'], pois=requested_pois, generation_poi_values=generation_values,
        signal_strength=signal_strength, generation_model=generation_model, mode='postfit' if postfit else 'prefit',
        frozen_parameters=sorted(frozen), fixed_pois=fixed_pois,
        saved_nuisances=saved_nuisances, saved_indices=saved_indices,
        tracked_parameters=tracked_parameters(ws, config.get('track_parameters')),
        native_initial_offset_nll=nll0, toy_initial_offset_nll=toy_nll0 if toys else None,
        start_nuisances={n: float(ws.var(n).getVal()) for n in nuisances if ws.var(n)}, optimized_nuisance_bounds=sorted(removed_bounds),
        minos_delta_nll=minos_error_level(R, mc.GetPdf()),
        root_version=R.gROOT.GetVersion(), combine_version=version,
        version_source=('higgs-combine-tool wheel' if config.get('native_mode') == 'pip' else 'CMSSW declaration')
                       +', bound to native library SHA256', library_sha256=digest(library),
        native_mode=config.get('native_mode', 'cmssw'), cmssw=str(include.parent), runtime_flags=flags,discrete=discrete,
        createhistogram_probe=probe, native_deviation=deviation,
        globals={v.GetName(): float(v.getVal()) for v in (mc.GetGlobalObservables() or ())},
        generation_seconds=time.perf_counter()-start, reopen_verified=True,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (directory/'generation.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    generate(*sys.argv[1:])
