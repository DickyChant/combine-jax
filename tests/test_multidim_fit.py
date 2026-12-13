"""The MultiDimFit fit stage after a stand-in native stage and the importer, each in its own process.

The native stage needs a CMSSW or pip Combine runtime; its stand-in applies --setParameters, the freezes
and --floatOtherPOIs 0 with the native stage's own functions and selects data_obs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_bin_statistics import template_path  # noqa: F401  (fixture)
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_import_model import SOURCE, import_stage


def native_stand_in(config, source, target):
    """The native stage's workspace changes, without Asimov generation; returns its generation fields."""
    from combine_jax.root_io import load_root
    from combine_jax.runtime.native_asimov import (apply_expect_signal, assignment_targets, fix_pois,
                                                   freeze_parameters, saved_outputs)
    R = load_root()
    handle = R.TFile.Open(str(source))
    ws = handle.Get('w')
    variables = {v.GetName(): v for v in ws.allVars()}
    categories = [c.GetName() for c in ws.allCats()]
    for key, value in config['parameters'].items():
        reals, indices = assignment_targets(key, variables, categories)
        for name in reals:
            variables[name].setVal(value)
        for name in indices:
            ws.cat(name).setIndex(int(value))
    for name, (low, high) in config['ranges'].items():
        variables[name].setRange(low, high)
    nuisances = [v.GetName() for v in ws.obj('ModelConfig').GetNuisanceParameters()
                 if v.GetName() not in config['pois']]
    frozen = freeze_parameters(ws, config, nuisances, config['pois'])
    if config['expect_signal'] is not None:
        apply_expect_signal(ws, config['expect_signal'])
    fixed = fix_pois(ws, config['fixed_pois'])
    saved_nuisances, saved_indices = saved_outputs(ws, config, [n for n in nuisances if n not in frozen],
                                                   config['pois'])
    ws.writeToFile(str(target))
    handle.Close()
    return dict(frozen_parameters=sorted(frozen), fixed_pois=fixed, saved_nuisances=saved_nuisances,
                saved_indices=saved_indices, native_initial_offset_nll=0., minos_delta_nll=.5)


def stages(tmp_path, source, *words):
    """A MultiDimFit command on ``source`` with -D data_obs through every stage; returns (config, fit report)."""
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    config = request(parser.parse_args(['multidim', str(source), '-D', 'data_obs', '--jax-analysis', 'synthetic',
                                        '--backend', 'cpu', *words]))
    config = json.loads(json.dumps(config))  # as the controller writes it
    tmp_path.mkdir(parents=True, exist_ok=True)
    generation = native_stand_in(config, source, tmp_path/'native.root')
    code, output, preparation = import_stage(tmp_path/'import', tmp_path/'native.root', config=config,
                                             generation=generation)
    assert code == 0, output[-3000:]
    env = dict(os.environ, PYTHONPATH=str(SOURCE), JAX_PLATFORMS='cpu', JAX_ENABLE_X64='true')
    result = subprocess.run([sys.executable, '-m', 'combine_jax.runtime.multidim_fit',
                             str(tmp_path/'import'/'request.json'), str(tmp_path/'import'/'import'/'preparation.json'),
                             str(tmp_path/'fit.json')], env=env, capture_output=True, text=True, timeout=600)
    report = json.loads((tmp_path/'fit.json').read_text()) if (tmp_path/'fit.json').exists() else None
    assert result.returncode == 0, (result.stdout+result.stderr)[-3000:]
    return config, report


def test_float_other_pois_0_fixes_the_poi_in_every_impact_fit(counting_path, tmp_path):
    config, fit = stages(tmp_path, counting_path, '--redefineSignalPOIs', 'r', '--algo', 'impact', '-P', 'lumi',
                         '--floatOtherPOIs', '0', '--setParameters', 'r=1.3')
    assert config['fixed_pois'] == ['r'] and fit['status'] == 'complete'
    # r is constant in the global fit and both interval fits, and written at its value.
    assert 'r' not in fit['global_values']
    assert [row['parameters']['r'] for row in fit['rows']] == [1.3]*3
    lumi = [row['parameters']['lumi'] for row in fit['rows']]
    assert lumi[1] < lumi[0] < lumi[2]


def test_batch_impacts_without_p_skip_the_alternative_shape_parameters(multipdf_path, tmp_path):  # noqa: F811
    _, fit = stages(tmp_path, multipdf_path, '--redefineSignalPOIs', 'r', '--algo', 'batch-impacts')
    assert fit['status'] == 'complete' and fit['impact_parameters'][0] == 'r'
    skipped = {s['parameter'] for s in fit['impact_parameters_skipped']}
    assert skipped == {'multi_slope', 'multi_c1', 'multi_c2'} and not skipped & set(fit['impact_parameters'])
    assert fit['impact_results'].keys() == set(fit['impact_parameters'])


@pytest.fixture(scope='module')
def two_pois_path(tmp_path_factory):
    """The counting card with a background rate parameter, a second POI for --redefineSignalPOIs r,bscale."""
    directory = tmp_path_factory.mktemp('two_pois')
    card = (Path(__file__).parent/'cards'/'counting.txt').read_text()+'bscale rateParam * background 1 [0.5,1.5]\n'
    (directory/'card.txt').write_text(card)
    subprocess.run(['text2workspace.py', 'card.txt', '-o', 'workspace.root'], cwd=directory, check=True,
                   capture_output=True)
    return directory/'workspace.root'


@pytest.mark.parametrize('float_other', ['0', '1'])
def test_a_grid_over_a_subset_of_the_pois(two_pois_path, tmp_path, float_other):
    config, fit = stages(tmp_path, two_pois_path, '--redefineSignalPOIs', 'r,bscale', '-P', 'r', '--algo', 'grid',
                         '--points', '4', '--setParameterRanges', 'r=0,2', '--setParameters', 'r=1,bscale=1.1',
                         '--floatOtherPOIs', float_other, '--saveInactivePOI', '1')
    assert config['scan_pois'] == ['r'] and fit['status'] == 'complete'
    rows = fit['rows']
    assert [row['parameters']['r'] for row in rows[1:]] == [.25, .75, 1.25, 1.75]
    assert min(row['deltaNLL'] for row in rows) > -1e-6 and rows[0]['deltaNLL'] == 0.
    # quantileExpected counts the floating POIs that are not scanned (MultiDimFit: n + nOtherFloatingPoi_).
    from scipy.special import chdtrc
    dof = 1 + (float_other == '1')
    assert [row['quantile'] for row in rows[1:]] == pytest.approx([chdtrc(dof, 2*max(0., row['deltaNLL']))
                                                                   for row in rows[1:]], rel=1e-12)
    bscale = [row['parameters']['bscale'] for row in rows]
    if float_other == '1':
        # Profiled at every point: the conditional fits move it.
        assert len(set(bscale)) == len(rows) and 'bscale' in fit['global_values']
    else:
        assert bscale == [1.1]*len(rows) and 'bscale' not in fit['global_values']


def test_a_grid_saves_the_specified_nuisances_and_indices(multipdf_path, tmp_path):  # noqa: F811
    import uproot
    from combine_jax.methods.multidim_output import write_multidim_tree
    _, fit = stages(tmp_path, multipdf_path, '--redefineSignalPOIs', 'r', '--algo', 'grid', '--points', '3',
                    '--setParameterRanges', 'r=0,6', '--saveSpecifiedNuis', 'all', '--saveSpecifiedIndex', 'pdf_index')
    rows = fit['rows']
    assert fit['status'] == 'complete' and len(rows) == 4
    # The nuisances at each point's own fit; the index the profiled fit chose there.
    assert list(rows[0]['parameters']) == ['r', 'lumi', 'background_norm']
    assert rows[0]['parameters']['lumi'] == fit['global_values']['lumi']
    assert len({row['parameters']['lumi'] for row in rows}) == len(rows)
    records = [p for p in fit['profiles'] if p['kind'] != 'global']
    assert [row['indices'] for row in rows[1:]] == [dict(pdf_index=p['discrete_indices'][0]) for p in records]
    # Written as Combine writes them: float branches for the nuisances, an int branch for the index.
    write_multidim_tree(tmp_path/'scan.root', rows)
    with uproot.open(tmp_path/'scan.root') as handle:
        tree = handle['limit'].arrays(library='np')
    assert tree['pdf_index'].dtype.kind == 'i' and list(tree['pdf_index']) == [r['indices']['pdf_index'] for r in rows]
    assert tree['lumi'].dtype == 'float32'


def test_saved_autoMCStats_parameters_are_their_solution_at_each_fit(template_path, tmp_path):  # noqa: F811
    # The analytic Barlow-Beeston parameters are not in the fit vector: each row writes their solution at
    # that row's fit, as Combine (CMSHistErrorPropagator.cc:212, MultiDimFit.cc:238), not the start value.
    from combine_jax.root_io import load_caching_nll, open_workspace
    _, fit = stages(tmp_path, template_path, '--redefineSignalPOIs', 'r', '--algo', 'grid', '--points', '2',
                    '--setParameterRanges', 'r=0,2', '--saveSpecifiedNuis', 'all')
    rows = fit['rows']
    # The per-process bin parameters are fitted; the others are solved analytically.
    names = [n for n in rows[0]['parameters'] if n.startswith('prop_binch_bin') and n not in fit['global_values']]
    assert fit['status'] == 'complete' and names
    root = load_caching_nll()
    with open_workspace(template_path) as w:
        config = w.obj('ModelConfig')
        nll = root.cacheutils.CachingSimNLL(config.GetPdf(), w.data('data_obs'), config.GetNuisanceParameters())
        nll.setAnalyticBarlowBeeston(True)
        try:
            for row in rows:
                for name, value in row['parameters'].items():
                    if name not in names:
                        w.var(name).setVal(value)
                nll.getVal()
                assert [row['parameters'][n] for n in names] == pytest.approx([w.var(n).getVal() for n in names],
                                                                              rel=0., abs=1e-9)
        finally:
            nll.setAnalyticBarlowBeeston(False)
    assert len({row['parameters'][names[0]] for row in rows}) == len(rows)


@pytest.mark.parametrize('robust', ['0', '1'])
def test_robust_fit_decides_which_impact_fits_search(multipdf_path, tmp_path, robust):  # noqa: F811
    # Through the fit stage: without --robustFit the crossing fits keep the global RooMultiPdf choices (Minos,
    # CascadeMinimizer.cc:257-291) and only the two edge fits search (MultiDimFit.cc:548-575); with
    # --robustFit 1 every fit searches (FitterAlgoBase.cc:361-388).
    _, fit = stages(tmp_path, multipdf_path, '--redefineSignalPOIs', 'r', '--algo', 'impact', '-P', 'lumi',
                    '--impact-method', 'profile', '--robustFit', robust, '--setParameters', 'r=1')
    # The default policy profiles the index the card's discrete line lists, in every fit.
    assert all('discrete_indices' in p for p in fit['profiles'])
    kinds = [p['kind'] for p in fit['profiles'] if p['kind'] != 'global']
    if robust == '1':
        assert set(kinds) == {'conditional_1'} and 'conditional_1_fixed_choice' not in fit['compiler_memory']
    else:
        assert kinds.count('conditional_1') == 2 and kinds.count('conditional_1_fixed_choice') > 2
