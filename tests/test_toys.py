"""Toys (-t N) and GoodnessOfFit: Combine's own toys, one import and one compiled fit, Combine's results."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from combine_jax.runtime import multidim_options
from combine_jax.runtime.multidim_options import request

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
    for words, message in ((['-t', '-1', '--toysFrequentist'], 'post-fit Asimov'), (['--saveToys'], 'needs -t N'),
                           (['-t', '2', '--toysFrequentist', '--toysNoSystematics'], 'same time'),
                           (['-t', '2', '--algo', 'impact', '-P', 'lumi'], 'none, grid and singles'),
                           (['-t', '2', '--saveFitResult'], 'one fit'), (['-t', '-3'], 'number of toys')):
        with pytest.raises(ValueError, match=message):
            parse(*base, *words)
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
