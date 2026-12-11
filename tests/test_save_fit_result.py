"""--saveFitResult: RooFitResult fit_mdf from the exact Hessian, against Combine's own fit_mdf."""
import json
import subprocess

import numpy as np
import pytest

from combine_jax.root_io import load_root, open_workspace
from combine_jax.runtime.multidim_options import request
from combine_jax.runtime.native_fit_result import NAME, digest, fit_result
from test_save_workspace import DATASET, generated, parse


def test_save_fit_result_option():
    assert request(parse('--algo', 'none', '--saveFitResult'))['save_fit_result']
    assert not request(parse('--algo', 'none'))['save_fit_result']


def combine_fit_mdf(R, tmp_path, workspace):
    subprocess.run(['combine', '-M', 'MultiDimFit', '-n', 'Reference', '--algo', 'none', '--saveFitResult',
                    '-d', workspace, '-D', DATASET, '--cminDefaultMinimizerStrategy', '1'],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    handle = R.TFile.Open(str(tmp_path/'multidimfitReference.root'))
    saved = handle.Get(NAME)
    names = [p.GetName() for p in saved.floatParsFinal()]
    values = np.array([p.getVal() for p in saved.floatParsFinal()])
    covariance = np.array([[saved.covarianceMatrix()[i][j] for j in range(len(names))] for i in range(len(names))])
    handle.Close()
    return names, values, covariance


def test_fit_mdf_matches_combine(counting_path, tmp_path):
    import jax
    jax.config.update('jax_enable_x64', True)
    from combine_jax.runtime.multidim_fit import save_fit_result
    from combine_jax.tensor.model import from_workspace
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    R = load_root()
    generation = generated(R, counting_path, tmp_path)
    names, values, covariance = combine_fit_mdf(R, tmp_path, generation['workspace'])
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    driver = MultiDimProfiler(model, conditional_parameters=[])
    driver.global_minimum()
    summary = save_fit_result(driver, tmp_path/'fit_result.npz')
    assert summary['covariance_quality'] == 3 and summary['floating_parameters'] == len(names)
    with np.load(summary['npz']) as matrices:
        order = [list(matrices['names']).index(n) for n in names]
        np.testing.assert_allclose(matrices['values'][order], values, rtol=0, atol=2e-3)
        # Minuit's HESSE (finite differences, at its own stopping point) against the exact Hessian:
        # each element relative to its error scale sqrt(V_ii V_jj).
        ours = matrices['covariance'][np.ix_(order, order)]
        scale = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
        assert np.max(np.abs(ours-covariance)/scale) < 5e-3
        output = tmp_path/'multidimfitJax.root'
        report = fit_result(R, generation, summary, matrices, output)
        assert report['reopen_verified'] and report['floating_parameters'] == len(names)
        handle = R.TFile.Open(str(output))
        saved = handle.Get(NAME)
        # What readers of fit_mdf use: the parameters by name, their errors, the covariance quality.
        for k, name in enumerate(matrices['names']):
            parameter = saved.floatParsFinal().find(str(name))
            assert parameter.getVal() == matrices['values'][k]
            assert parameter.getError() == pytest.approx(np.sqrt(matrices['covariance'][k, k]), rel=1e-12)
        assert saved.covQual() == 3 and saved.status() == 0
        handle.Close()


def test_fit_mdf_refuses_changed_inputs(counting_path, tmp_path):
    R = load_root()
    generation = generated(R, counting_path, tmp_path)
    path = tmp_path/'fit_result.npz'
    np.savez(path, names=np.array(['r']), values=np.array([1.]), covariance=np.array([[.04]]),
             constant_names=np.array([], dtype=str), constant_values=np.array([]))
    summary = dict(npz=str(path), npz_sha256=digest(path), covariance_quality=3, nll=0., edm=0.)
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='changed after generation'):
            fit_result(R, dict(generation, workspace_sha256='0'*64), summary, matrices, tmp_path/'a.root')
        with pytest.raises(ValueError, match='changed after the fit'):
            fit_result(R, generation, dict(summary, npz_sha256='0'*64), matrices, tmp_path/'b.root')
    np.savez(path, names=np.array(['nonexistent']), values=np.array([1.]), covariance=np.array([[.04]]),
             constant_names=np.array([], dtype=str), constant_values=np.array([]))
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='not a workspace variable'):
            fit_result(R, generation, dict(summary, npz_sha256=digest(path)), matrices, tmp_path/'c.root')


def test_controller_writes_fit_mdf_beside_the_output(tmp_path, monkeypatch):
    import argparse
    from combine_jax.runtime import controller
    from combine_jax.runtime.multidim_options import add_multidim_command
    prefix = tmp_path/'runtime'
    prefix.mkdir()
    (prefix/'runtime.json').write_text(json.dumps(dict(files={}, native_version='10.3.3',
        native_library_sha256='test', native_cmssw='/unused', lcg_view='/unused')))
    output = tmp_path/'out'/'higgsCombine.hesse.MultiDimFit.mH125.0.root'
    stages = []

    def stage(command, environment, log, *, rss_limit_mib):
        stages.append(log.stem)
        if log.stem == 'fit':
            (log.parent/'fit.json').write_text(json.dumps(dict(status='complete', all_fits_converged=True,
                global_values=dict(r=1.), rows=[dict(parameters=dict(r=1.), deltaNLL=0., quantile=-1.,
                                                     nll0=0., nll=0.)])))
        if log.stem == 'save_fit_result':
            assert command[-4:] == [str(log.parent/'native/generation.json'), str(log.parent/'fit.json'),
                                    str(log.parent/'multidimfit.hesse.root'), str(log.parent/'fit_result.json')]
            (log.parent/'multidimfit.hesse.root').write_bytes(b'stand-in')
            (log.parent/'fit_result.json').write_text(json.dumps(dict(status='saved', object=NAME)))
        return dict(wall_seconds=0.)

    monkeypatch.setattr(controller, 'stage', stage)
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    args = parser.parse_args(['multidim', '-d', str(tmp_path/'workspace.root'), '--poi', 'r', '-t', '-1',
        '--setParameters', 'r=1', '--algo', 'none', '--saveFitResult', '--backend', 'cpu', '-n', '.hesse',
        '--runtime', str(prefix), '--workdir', str(tmp_path/'work'), '--output', str(output)])
    (tmp_path/'workspace.root').write_bytes(b'stand-in')
    controller.run_limits(args, method='MultiDimFit')
    assert stages == ['device_check', 'native_asimov', 'import', 'fit', 'save_fit_result']
    receipt = json.loads(output.with_suffix('.json').read_text())
    target = output.parent/'multidimfit.hesse.root'
    assert receipt['saved_fit_result']['file'] == str(target) and target.read_bytes() == b'stand-in'
    assert receipt['saved_fit_result']['sha256'] == digest(target) and output.exists()
