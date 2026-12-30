"""Toys (-t N) and GoodnessOfFit: Combine's own toys, one import and one compiled fit, Combine's results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from combine_jax.runtime import multidim_options
from combine_jax.runtime.multidim_options import request
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)

CARD = '''imax * number of bins
jmax * number of processes minus 1
kmax * number of nuisance parameters
----
shapes * tmpl shapes.root $PROCESS $PROCESS_$SYSTEMATIC
shapes sig par par.root w_par:sigp
shapes bkg par par.root w_par:bkgp
shapes data_obs par par.root w_par:data_obs
shapes * cnt FAKE
----
bin tmpl par cnt
observation -1 -1 23
----
bin tmpl tmpl par par cnt cnt
process sig bkg sig bkg sig bkg
process 0 1 0 1 0 1
rate -1 -1 15 1 4 20
----
lumi lnN 1.025 1.025 1.025 - 1.025 1.025
tilt shape - 1 - - - -
bnorm lnN - 1.10 - - - 1.15
scale param 0 1
ctl gmN 20 - - - - - 1.0
tmpl autoMCStats 0
'''


@pytest.fixture(scope='module')
def mixed(root, tmp_path_factory):
    """One card with a template channel with autoMCStats, a parametric channel of unbinned data and a counting one."""
    path = tmp_path_factory.mktemp('mixed')
    rng = np.random.default_rng(3)
    shapes = root.TFile(str(path/'shapes.root'), 'RECREATE')

    def write(name, values, errors=None):
        histogram = root.TH1D(name, '', len(values), 0, 10)
        for i, value in enumerate(values):
            histogram.SetBinContent(i+1, float(value))
            histogram.SetBinError(i+1, float(errors[i]) if errors is not None else .1*float(value))
        histogram.Write()
    x = np.arange(10)+.5
    background, signal = 80*np.exp(-x/4), 12*np.exp(-.5*((x-5)/1.2)**2)
    write('bkg', background, .12*background)
    write('sig', signal, .05*signal)
    write('bkg_tiltUp', background*(1+.03*(x-5)))
    write('bkg_tiltDown', background*(1-.03*(x-5)))
    write('data_obs', rng.poisson(background+signal))
    shapes.Close()
    w = root.RooWorkspace('w_par')
    w.factory('m[100,180]')
    w.var('m').setBins(80)
    for text in ('Exponential::bkgp(m,lam[-0.03,-0.2,0])', 'expr::mean("125+0.3*@0",scale[0,-5,5])',
                 'Gaussian::sigp(m,mean,1.6)', 'bkgp_norm[200,0,1000]'):
        w.factory(text)
    data = w.pdf('bkgp').generate(root.RooArgSet(w.var('m')), 203)
    data.SetName('data_obs')
    getattr(w, 'import')(data)
    w.writeToFile(str(path/'par.root'))
    (path/'card.txt').write_text(CARD)
    subprocess.run(['text2workspace.py', 'card.txt', '-o', 'ws.root', '-m', '125'], cwd=path, check=True,
                   capture_output=True)
    return path


def parse(*words, goodness=False):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    multidim_options.add_multidim_command(commands)
    multidim_options.add_goodness_command(commands)
    return request(parser.parse_args(['goodness' if goodness else 'multidim', 'ws.root', *words]))


def test_toy_options():
    base = ['--redefineSignalPOIs', 'r', '--setParameters', 'r=1']
    config = parse(*base, '-t', '5', '--toysFrequentist')
    assert (config['toys'], config['toys_frequentist'], config['toys_generated']) == (5, True, True)
    assert config['dataset'] == dict(name='toys/toy_1', kind='toys', observed_data_accessed=False)
    asimov = parse(*base, '-t', '-1')
    assert asimov['toys'] == -1 and asimov['dataset'] is None and asimov['run'] == 'expected'
    assert parse(*base, '-t', '0')['dataset']['name'] == 'data_obs'
    # Combine.cc: r not given is generated at --expectSignal's default, 0, for toys too.
    assert parse('--redefineSignalPOIs', 'r', '-t', '2')['expect_signal'] == 0.
    assert not parse('--redefineSignalPOIs', 'r', '-t', '2', '--toysFile', 'toys.root')['toys_generated']
    for words, message in ((['-t', '-1', '--saveToys'], 'need --toysFrequentist'), (['--saveToys'], 'needs -t N'),
                           (['-t', '-1', '--toysNoSystematics'], 'needs -t N'),
                           (['-t', '-1', '-D', 'data_obs'], 'at most one'),
                           (['-t', '2', '--toysFrequentist', '--toysNoSystematics'], 'same time'),
                           (['-t', '2', '--algo', 'impact', '-P', 'lumi'], 'none, grid and singles'),
                           (['-t', '2', '--saveFitResult'], 'one fit'), (['-t', '-3'], 'number of toys')):
        with pytest.raises(ValueError, match=message):
            parse(*base, *words)
    postfit = parse(*base, '-t', '-1', '--toysFrequentist', '--algo', 'batch-impacts')
    assert (postfit['toys'], postfit['toys_generated'], postfit['background_only']) == (-1, True, False)
    assert postfit['dataset'] == dict(name='toys/toy_asimov', kind='asimov', observed_data_accessed=True)
    bypass = parse('--redefineSignalPOIs', 'r', '-t', '-1', '--toysFrequentist', '--bypassFrequentistFit')
    assert bypass['expect_signal'] == 0. and not bypass['dataset']['observed_data_accessed']
    fit = parse('--algo', 'saturated', '--fixedSignalStrength', '0.5', goodness=True)
    assert fit['goodness_of_fit'] == 'saturated' and fit['pois'] == ['r']
    assert fit['workspace_pois'] and fit['gof_fixed_poi'] == .5 and not fit['optimize_bounds']


def test_saturated_channel_bins_unbinned_data():
    from combine_jax.toys import saturated_channel_nll
    edges = dict(x=np.array([0., 1., 3.]))
    # Bin contents 2 and 3 of widths 1 and 2: density W/(N V) at every event.
    values = np.array([.2, .7, 1.5, 2., 2.9])
    expected = -2*np.log(2/5)-3*np.log(3/(5*2))
    assert saturated_channel_nll(dict(x=values), np.ones(5), edges) == pytest.approx(expected, rel=1e-14)
    assert saturated_channel_nll(dict(x=np.array([.5, 2.])), np.array([2., 3.]), edges) == pytest.approx(expected, rel=1e-14)
    assert saturated_channel_nll(dict(x=np.array([.5])), np.zeros(1), edges) == 0.


def combine(path, *words):
    subprocess.run(['combine', *words], cwd=path, check=True, capture_output=True, text=True)


def combine_jax(path, *words):
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    result = subprocess.run([sys.executable, '-m', 'combine_jax.cli', *words, '--threads', '1'], cwd=path,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr


def tree(path, name):
    """The limit tree without the -2 rows Combine adds per saved toy; branches it adds later are shorter."""
    import uproot
    (file,) = path.glob(f'higgsCombine{name}.*.root')
    with uproot.open(file) as handle:
        rows = handle['limit'].arrays(library='np')
    keep = rows['quantileExpected'] > -1.5
    return {n: np.concatenate((np.zeros(len(keep)-len(v)), v))[keep] for n, v in rows.items()}


def test_toys_are_lowered_from_one_export(root, mixed, tmp_path):
    """Each toy's arrays are those of its own full import, padded to the common layout."""
    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.model import from_workspace
    from combine_jax.toys import array_changes, minimum_rows, read_toys
    combine(mixed, '-M', 'GenerateOnly', 'ws.root', '-t', '3', '--toysFrequentist', '--bypassFrequentistFit',
            '--saveToys', '-n', 'One', '-m', '125', '-s', '4', '--setParameters', 'r=1')
    handle = root.TFile.Open(str(next(mixed.glob('higgsCombineOne.*.root'))))
    with open_workspace(mixed/'ws.root') as workspace:
        toys = read_toys(handle, workspace, 3, frequentist=True)
        assert len({t.constants['lumi_In'] for t in toys}) == 3
        for i in range(1, 4):
            getattr(workspace, 'import')(handle.Get(f'toys/toy_{i}'), root.RooFit.Rename(f'toy{i}'))
        rows, models = minimum_rows(toys), []
        toys[0].set_constants(workspace)
        from_workspace(workspace, data='toy1', minimum_rows=rows, toys=toys[1:], on_toy=lambda i, m: models.append(m))
        for i, toy in enumerate(toys):
            toy.set_constants(workspace)
            alone = from_workspace(workspace, data=f'toy{i+1}', minimum_rows=rows)
            assert alone.arrays.keys() == models[i].arrays.keys()
            for name, array in alone.arrays.items():
                np.testing.assert_array_equal(models[i].arrays[name], array, err_msg=name)
    changes = array_changes(models[0], models[1])
    assert changes and len(changes) < len(models[0].arrays)
    handle.Close()


@pytest.mark.parametrize('mode', [['--toysFrequentist'], ['--toysNoSystematics'], []])
def test_toy_fits_match_combine(mixed, mode):
    name = 'M'+str(len(''.join(mode)))
    words = ['-M', 'MultiDimFit', 'ws.root', '-t', '3', *mode, '--redefineSignalPOIs', 'r', '--setParameterRanges',
             'r=0,3', '--setParameters', 'r=1', '-m', '125', '-s', '11', '--algo', 'grid', '--points', '2',
             '--alignEdges', '1', '--saveNLL', '--trackParameters', 'rgx{.*}']
    combine(mixed, *words, '-n', 'Native'+name)
    combine_jax(mixed, *words, '-n', 'Jax'+name)
    native, jax = tree(mixed, 'Native'+name), tree(mixed, 'Jax'+name)
    assert jax['iToy'].tolist() == native['iToy'].tolist() == [1]*3+[2]*3+[3]*3
    np.testing.assert_allclose(jax['deltaNLL'], native['deltaNLL'], rtol=0, atol=2e-4)
    # nll: the fit relative to its start, with the autoMCStats parameters at their start values there.
    np.testing.assert_allclose(jax['nll'], native['nll'], rtol=0, atol=2e-4)
    np.testing.assert_allclose(jax['r'], native['r'], rtol=0, atol=.01)
    tracked = [n for n in native if n.startswith('trackedParam_')]
    assert set(tracked) <= set(jax)
    for n in tracked:
        scale = 10. if n.endswith('_norm') or n == 'trackedParam_ctl' else 1.  # near a hundredth of its error
        np.testing.assert_allclose(jax[n], native[n], rtol=0, atol=.03*scale, err_msg=n)


@pytest.mark.parametrize('mode', [[], ['-t', '-1', '--expectSignal', '1'],
                                  ['-t', '3', '--toysFrequentist', '-s', '3', '--expectSignal', '1'],
                                  ['--fixedSignalStrength', '0.5'], ['--freezeParameters', 'r']])
def test_saturated_goodness_of_fit_matches_combine(mixed, mode):
    name = 'G'+str(len(''.join(mode)))
    words = ['-M', 'GoodnessOfFit', 'ws.root', '--algo', 'saturated', '-m', '125', *mode]
    combine(mixed, *words, '-n', 'Native'+name)
    combine_jax(mixed, *words, '-n', 'Jax'+name)
    native, jax = tree(mixed, 'Native'+name), tree(mixed, 'Jax'+name)
    assert jax['iToy'].tolist() == native['iToy'].tolist()
    np.testing.assert_allclose(jax['limit'], native['limit'], rtol=0, atol=5e-4)


GRID = ['--redefineSignalPOIs', 'r', '--setParameterRanges', 'r=0,3', '-m', '125', '--algo', 'grid', '--points', '3',
        '--alignEdges', '1', '--saveNLL', '--trackParameters', 'rgx{.*}']


def assert_same_fits(jax, native, tolerance=2e-4, relative=0.):
    assert jax['iToy'].tolist() == native['iToy'].tolist() and len(jax['r']) == len(native['r'])
    for n in ('deltaNLL', 'nll'):
        np.testing.assert_allclose(jax[n], native[n], rtol=relative, atol=tolerance, err_msg=n)
    np.testing.assert_allclose(jax['r'], native['r'], rtol=0, atol=.01)
    for n in (n for n in native if n.startswith('trackedParam_')):
        scale = 10. if n.endswith('_norm') or n == 'trackedParam_ctl' else 1.
        np.testing.assert_allclose(jax[n], native[n], rtol=0, atol=.03*scale, err_msg=n)


@pytest.mark.parametrize('mode', [['--setParameters', 'r=1'], ['--expectSignal', '0.5'], [],
                                  ['--setParameters', 'r=1', '--cminDefaultMinimizerStrategy', '0'],
                                  ['--setParameters', 'r=1.0', '--cminDefaultMinimizerStrategy', '2'],
                                  ['--setParameters', 'r=1,tilt=0.7,scale=-0.5', '--bypassFrequentistFit']])
def test_postfit_asimov_matches_combine(root, mixed, mode):
    """-t -1 --toysFrequentist: Combine's Asimov at its fit to data, its global observables, its fits."""
    name = 'P'+str(len(''.join(mode)))
    words = ['-M', 'MultiDimFit', 'ws.root', '-t', '-1', '--toysFrequentist', *mode, *GRID]
    combine(mixed, *words, '-n', 'Native'+name, '--saveToys')
    combine_jax(mixed, *words, '-n', 'Jax'+name)
    native, jax = tree(mixed, 'Native'+name), tree(mixed, 'Jax'+name)
    assert native['iToy'].tolist() == [-1]*4
    (path,), (report,) = mixed.glob(f'higgsCombineNative{name}.*.root'), mixed.glob(f'higgsCombineJax{name}.*.json')
    generation = json.loads(report.read_text())['fit']['preparation']['generation']
    handle = root.TFile.Open(str(path))
    moved = {v.GetName(): v.getVal() for v in handle.Get('toys/toy_asimov_snapshot')}
    assert any(abs(moved[n]) > .01 for n in ('tilt_In', 'scale_In'))
    assert generation['globals'].keys() == moved.keys()
    # The fit to data is combine-jax's own, unless bypassed: native Combine then only generates.
    bypass = '--bypassFrequentistFit' in mode
    written = json.loads(report.read_text())
    assert ('fit_to_data' in written) != bypass
    for n, value in moved.items():
        np.testing.assert_allclose(generation['globals'][n], value, rtol=0, atol=1e-6 if bypass else .03, err_msg=n)
    np.testing.assert_allclose(generation['dataset']['sum_weights'], handle.Get('toys/toy_asimov').sumEntries(),
                               rtol=1e-9 if bypass else 1e-3)
    handle.Close()
    # nll0 is the Asimov's own offset; the two fits to data agree within their EDM.
    assert_same_fits(jax, native, *((2e-4,) if bypass else (1e-3, 1e-4)))


def test_postfit_fit_arguments():
    """The fit to data: POIs frozen at the generation's values, the command's strategy, the workspace's ranges,
    nothing of the method kept."""
    from combine_jax.runtime.controller import postfit_arguments, toy_command
    parser = argparse.ArgumentParser()
    multidim_options.add_multidim_command(parser.add_subparsers())
    args = parser.parse_args(['multidim', 'ws.root', '--redefineSignalPOIs', 'r,kl', '-t', '-1', '--toysFrequentist',
                              '--setParameters', 'kl=2', '--freezeParameters', 'kt', '--algo', 'grid', '-P', 'kl', '--points', '4',
                              '--setParameterRanges', 'kl=0,3', '--cminDefaultMinimizerStrategy', '0', '--saveToys'])
    config = request(argparse.Namespace(**vars(args)))
    fit = request(postfit_arguments(args, config, 'ws.root', Path('work')))
    assert fit['parameters'] == {'kl': 2., 'r': 0.} and fit['freeze'] == ['kt', 'r', 'kl'] and fit['freeze_pois']
    assert fit['algo'] == 'none' and fit['save_workspace'] and fit['edm_validation'] == config['edm_validation'] and not fit['toys']
    assert config['optimize_bounds'] and not fit['optimize_bounds']
    assert fit['dataset']['name'] == 'data_obs'
    args.poi_given = True
    args.cminDefaultMinimizerTolerance = .1
    command = toy_command(args, config, 'postfit.root', postfit=True)
    assert command[command.index('--snapshotName')+1] == 'MultiDimFit' and '--bypassFrequentistFit' in command
    assert '--setParameters' not in command and '--expectSignal' not in command


def snapshot(root, path, name='MultiDimFit'):
    handle = root.TFile.Open(str(path))
    ws = handle.Get('w')
    assert ws.loadSnapshot(name)
    values = {v.GetName(): v.getVal() for v in ws.allVars()}
    values.update({c.GetName(): c.getIndex() for c in ws.allCats()})
    handle.Close()
    return values


def test_postfit_asimov_from_a_saved_fit_to_data(root, mixed):
    """The fit to data in combine-jax with r fixed, its snapshot, then the Asimov at it: Combine's in one command."""
    fit = ['-M', 'MultiDimFit', 'ws.root', '--redefineSignalPOIs', 'r', '--setParameters', 'r=1', '--freezeParameters',
           'r', '-m', '125', '--algo', 'none', '--saveWorkspace']
    combine(mixed, *fit, '-n', 'NativeData')
    combine_jax(mixed, *fit, '-n', 'JaxData')
    native, jax = (snapshot(root, mixed/f'higgsCombine{n}Data.MultiDimFit.mH125.root') for n in ('Native', 'Jax'))
    assert jax['r'] == native['r'] == 1. and set(native) <= set(jax)
    assert any(n.startswith('prop_bin') and abs(v) > .05 for n, v in native.items())
    for n, value in native.items():
        scale = 10. if n.endswith('_norm') or n == 'ctl' else 1.
        if n not in ('m', 'CMS_channel', 'CMS_th1x'):
            np.testing.assert_allclose(jax[n], value, rtol=0, atol=.03*scale, err_msg=n)
    generation = ['-t', '-1', '--toysFrequentist', '--setParameters', 'r=1', *GRID]
    combine_jax(mixed, '-M', 'MultiDimFit', 'higgsCombineJaxData.MultiDimFit.mH125.root', '--snapshotName', 'MultiDimFit',
                '--bypassFrequentistFit', *generation, '--saveWorkspace', '-n', 'JaxTwo')
    combine(mixed, '-M', 'MultiDimFit', 'ws.root', *generation, '-n', 'NativeOne')
    assert_same_fits(tree(mixed, 'JaxTwo'), tree(mixed, 'NativeOne'), 1e-3)
    # An earlier snapshot and dataset in the file are no obstacle, and Combine reads the saved file.
    combine_jax(mixed, '-M', 'MultiDimFit', 'higgsCombineJaxTwo.MultiDimFit.mH125.root', '--snapshotName', 'MultiDimFit',
                '--bypassFrequentistFit', *generation, '--saveWorkspace', '-n', 'JaxThree')
    combine(mixed, '-M', 'MultiDimFit', 'higgsCombineJaxData.MultiDimFit.mH125.root', '-w', 'w', '--snapshotName',
            'MultiDimFit', '--bypassFrequentistFit', *generation, '-n', 'NativeTwo')
    assert_same_fits(tree(mixed, 'JaxTwo'), tree(mixed, 'NativeTwo'))


@pytest.fixture(scope='module')
def two_pois(mixed):
    """The mixed card with the background of every channel scaled by a second POI, ``kb``."""
    (mixed/'two.txt').write_text(CARD+'kb rateParam * bkg* 1 [0.2,3]\n')
    subprocess.run(['text2workspace.py', 'two.txt', '-o', 'two.root', '-m', '125'], cwd=mixed, check=True,
                   capture_output=True)
    return mixed


def test_postfit_asimov_with_an_unscanned_poi_fixed(two_pois):
    """--floatOtherPOIs 0 without --freezeParameters: every POI is fixed in the fit to data, as in Combine.cc."""
    scan = ['-t', '-1', '--toysFrequentist', '--setParameters', 'r=1,kb=1.1', '--redefineSignalPOIs', 'r,kb', '-P', 'r',
            '--floatOtherPOIs', '0', *GRID[2:]]
    for engine, name in ((combine, 'NativeCws'), (combine_jax, 'JaxCws')):
        engine(two_pois, '-M', 'MultiDimFit', 'two.root', *scan, '-n', name+'One')
        # A first fit with floating POIs, and the scan from its snapshot, with and without its own fit to data.
        engine(two_pois, '-M', 'MultiDimFit', 'two.root', '--redefineSignalPOIs', 'r,kb', '-m', '125', '--algo', 'none',
               '--setParameterRanges', 'r=0,3', '--saveWorkspace', '-n', name+'Fit')
        for suffix, option in (('Two', []), ('Bypass', ['--bypassFrequentistFit'])):
            engine(two_pois, '-M', 'MultiDimFit', f'higgsCombine{name}Fit.MultiDimFit.mH125.root', '--snapshotName',
                   'MultiDimFit', *option, *scan, '-n', name+suffix)
    for suffix in ('One', 'Two', 'Bypass'):
        jax, native = tree(two_pois, 'JaxCws'+suffix), tree(two_pois, 'NativeCws'+suffix)
        for rows in (native, jax):
            np.testing.assert_allclose(rows['trackedParam_kb'], 1.1, rtol=1e-6)  # single precision in Combine's tree
        assert_same_fits(jax, native, 1e-3, 1e-4)


def test_saved_snapshot_holds_the_profiled_indices(root, multipdf_path, tmp_path):  # noqa: F811
    words = ['-M', 'MultiDimFit', str(multipdf_path), '--redefineSignalPOIs', 'r', '-m', '125', '--algo', 'none',
             '--saveWorkspace', '--saveNLL', '--cminDefaultMinimizerStrategy', '0', '--setParameters']
    combine(tmp_path, *words, 'pdf_index=0', '-n', 'NativeZero')
    combine(tmp_path, *words, 'pdf_index=1', '-n', 'NativeOne')
    combine_jax(tmp_path, *words, 'pdf_index=1', '-n', 'Jax')
    zero, one, jax = (snapshot(root, tmp_path/f'higgsCombine{n}.MultiDimFit.mH125.root')
                      for n in ('NativeZero', 'NativeOne', 'Jax'))
    # The fit moves the index from its start, 1.
    assert jax['pdf_index'] == one['pdf_index'] == zero['pdf_index'] == 0
    # From index 1 Combine stops .18 above the minimum, with the slope of the exponential it chose at its start
    # value; combine-jax's snapshot is the minimum Combine finds from index 0.
    assert tree(tmp_path, 'Jax')['nll'][0] < tree(tmp_path, 'NativeOne')['nll'][0]+1e-4
    for n in ('r', 'multi_slope', 'lumi', 'background_norm'):
        np.testing.assert_allclose(jax[n], zero[n], rtol=0, atol=.01, err_msg=n)
