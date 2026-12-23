"""--saveFitResult: RooFitResult fit_mdf from the exact Hessian, against Combine's own fit_mdf."""
import json
import os
import subprocess
import sys

import jax
import numpy as np
import pytest

from combine_jax.root_io import load_root, open_workspace
from combine_jax.runtime.multidim_fit import HESSE_FAILED_STATUS, minuit_hesse, save_fit_result
from combine_jax.runtime.multidim_options import request
from combine_jax.runtime.native_fit_result import NAME, digest, fit_result
from test_bin_statistics import template_path  # noqa: F401  (fixture)
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_save_workspace import DATASET, generated, parse

jax.config.update('jax_enable_x64', True)


def test_save_fit_result_option():
    assert not request(parse('--algo', 'none'))['save_fit_result']
    # As Combine (MultiDimFit.cc:306, 308): fit_mdf for none and singles; the other algorithms write none.
    for algo, written in (('none', True), ('singles', True), ('grid', False), ('impact', False),
                          ('batch-impacts', False)):
        extra = dict(impact=('--parameters', 'lumi'), grid=('--setParameterRanges', 'r=0,2')).get(algo, ())
        assert request(parse('--algo', algo, '--saveFitResult', *extra))['save_fit_result'] is written


# text2workspace gives the lnN nuisances of the counting card the optimizeBounds attribute.
OPTIMIZED = ['bkg', 'lumi']


def read_fit_mdf(R, path):
    """What readers take from fit_mdf."""
    handle = R.TFile.Open(str(path))
    saved = handle.Get(NAME)
    final = saved.floatParsFinal()
    names = [p.GetName() for p in final]

    def matrix(m):
        return np.array([[m[i][j] for j in range(len(names))] for i in range(len(names))])
    content = dict(names=names, values=np.array([p.getVal() for p in final]),
                   initial=np.array([saved.floatParsInit().find(n).getVal() for n in names]),
                   min_nll=saved.minNll(), edm=saved.edm(),
                   errors=np.array([p.getError() for p in final]),
                   ranges={p.GetName(): (p.getMin(), p.getMax()) for p in final},
                   covariance=matrix(saved.covarianceMatrix()), correlation=matrix(saved.correlationMatrix()),
                   global_correlations=np.array([saved.globalCorr(p) for p in final]),
                   quality=saved.covQual(), status=saved.status(),
                   constant={p.GetName(): p.getIndex() if p.InheritsFrom('RooCategory') else
                             (p.getVal(), p.getMin(), p.getMax()) for p in saved.constPars()},
                   err68={p.GetName(): (p.getMin('err68'), p.getMax('err68')) for p in final if p.hasRange('err68')},
                   asymmetric={p.GetName(): (p.getAsymErrorLo(), p.getAsymErrorHi())
                               for p in final if p.hasAsymError()},
                   initial_intervals=[p.GetName() for p in saved.floatParsInit()
                                      if p.hasAsymError() or p.hasRange('err68')])
    handle.Close()
    return content


def combine_fit_mdf(R, tmp_path, workspace, *options, algo='none'):
    subprocess.run(['combine', '-M', 'MultiDimFit', '-n', 'Reference', '--algo', algo, '--saveFitResult',
                    '-d', workspace, '-D', DATASET, '--cminDefaultMinimizerStrategy', '1', *options],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    return read_fit_mdf(R, tmp_path/'multidimfitReference.root')


def stand_in(path, names, values, covariance, constant_names=(), constant_values=(), *, quality=3, status=0,
             categories=(), minos=None):
    """Fit-stage matrices and summary written by hand; ``categories``: (name, chosen index) pairs."""
    np.savez(path, names=np.array(names), values=np.array(values, dtype=float), covariance=np.array(covariance),
             global_correlations=np.zeros(len(names)), constant_names=np.array(constant_names, dtype=str),
             constant_values=np.array(constant_values, dtype=float),
             category_names=np.array([c for c, _ in categories], dtype=str),
             category_indices=np.array([i for _, i in categories], dtype=int))
    return dict(npz=str(path), npz_sha256=digest(path), covariance_quality=quality, status=status, nll=0., edm=0.,
                minos=minos or {})


def native_generation(R, source, tmp_path, optimized, frozen=()):
    """The native stage's generation record: optimizeBounds nuisances listed, frozen parameters constant."""
    generation = dict(generated(R, source, tmp_path), optimized_nuisance_bounds=optimized,
                      frozen_parameters=sorted(frozen))
    if frozen:
        handle = R.TFile.Open(generation['workspace'])
        ws = handle.Get('w')
        for name in frozen:
            ws.var(name).setConstant(True)
        path = tmp_path/'frozen.root'
        ws.writeToFile(str(path))
        handle.Close()
        generation.update(workspace=str(path), workspace_sha256=digest(path))
    return generation


def fit_mdf_and_combine(R, tmp_path, source, model, optimized, frozen=(), algo='none', robust=0):
    """The combine-jax global fit of ``model`` written as fit_mdf, and Combine's on the same dataset, with
    --algo ``algo`` (none or singles) and --robustFit ``robust``. With --saveFitResult Combine's initial
    fit runs Minos, or the robust search, on the POI r (MultiDimFit.cc:201-203): both hold its interval."""
    from combine_jax.methods.multidim import DELTA68, impacts
    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    generation = native_generation(R, source, tmp_path, optimized, frozen)
    reference = combine_fit_mdf(R, tmp_path, str(tmp_path/'generated.root'),
                                *(('--freezeParameters', ','.join(frozen)) if frozen else ()),
                                '--robustFit', str(robust), algo=algo)
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)])
    driver.global_minimum()
    # Combine's error definitions on these RooSimultaneousOpt cards: Minos's 0.5, the robust search's delta68.
    result = impacts(driver, 'r', ['r'], nll0=0., delta_nll=DELTA68 if robust else .5, search=bool(robust))
    summary = save_fit_result(driver, tmp_path/'fit_result.npz', {'r': result['r']['interval']},
                              robust=bool(robust))
    with np.load(summary['npz']) as matrices:
        report = fit_result(R, generation, summary, matrices, tmp_path/'multidimfitJax.root')
    assert report['reopen_verified'] and report['floating_parameters'] == summary['floating_parameters']
    return summary, read_fit_mdf(R, tmp_path/'multidimfitJax.root'), reference


def assert_as_combine(ours, reference, tolerance=5e-3):
    """The floating parameters, their ranges, covariance quality and status of Combine's fit_mdf; the values
    within 0.02 of each error; Minuit's HESSE (finite differences, at its own stopping point) against the
    exact Hessian, each element within ``tolerance`` of its error scale sqrt(V_ii V_jj)."""
    assert sorted(ours['names']) == sorted(reference['names']) and ours['ranges'] == reference['ranges']
    assert {n: c for n, c in ours['constant'].items() if n in reference['constant']} == reference['constant']
    assert (ours['quality'], ours['status']) == (reference['quality'], reference['status'])
    order = [ours['names'].index(n) for n in reference['names']]
    assert np.all(np.abs(ours['values'][order]-reference['values']) < .02*reference['errors'])
    # Combine's minimizer is remade at the best fit before Hesse: its initial values are the fitted ones.
    np.testing.assert_array_equal(ours['initial'], ours['values'])
    assert np.all(np.abs(ours['initial'][order]-reference['initial']) < .02*reference['errors'])
    # Its NLL is offset to zero there: minNll 0, up to what Hesse's own Migrad still gains (on the autoMCStats
    # card, with the analytic minimization off, 2e-5), below Migrad's EDM goal 0.002 x tolerance 0.1 x up 0.5.
    # Both EDMs below it too.
    assert ours['min_nll'] == 0. and abs(reference['min_nll']) < 1e-4
    assert 0 <= ours['edm'] < 1e-4 and 0 <= reference['edm'] < 1e-4
    scale = np.outer(reference['errors'], reference['errors'])
    assert np.max(np.abs(ours['covariance'][np.ix_(order, order)]-reference['covariance'])/scale) < tolerance
    np.testing.assert_allclose(ours['correlation'][np.ix_(order, order)], reference['correlation'], atol=tolerance)
    np.testing.assert_allclose(ours['global_correlations'][order], reference['global_correlations'], atol=tolerance)
    # Errors in a finite range are Minuit's, below the covariance's (native_fit_result.reported_errors).
    assert np.all(ours['errors'] <= np.sqrt(np.diag(ours['covariance']))*(1+1e-12))
    np.testing.assert_allclose(ours['errors'][order], reference['errors'], rtol=2*tolerance)
    # The POI's interval, from Minos or the robust search, on the final values only: range err68 within
    # 0.01 of its error; the asymmetric errors, taken from each fit's own best fit, within 0.02 as the values.
    assert set(ours['err68']) == set(ours['asymmetric']) == set(reference['err68']) == set(reference['asymmetric'])
    for name in reference['err68']:
        sigma = reference['errors'][reference['names'].index(name)]
        np.testing.assert_allclose(ours['err68'][name], reference['err68'][name], atol=.01*sigma)
        np.testing.assert_allclose(ours['asymmetric'][name], reference['asymmetric'][name], atol=.02*sigma)
    assert not ours['initial_intervals']


def test_fit_mdf_matches_combine(counting_path, tmp_path):
    from combine_jax.tensor.model import from_workspace
    R = load_root()
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    summary, ours, reference = fit_mdf_and_combine(R, tmp_path, counting_path, model, OPTIMIZED)
    # Quality 3; the optimizeBounds nuisances without a range, r with its own, as in Combine's; with
    # --algo none too, r's Minos interval.
    assert summary['covariance_quality'] == 3
    assert_as_combine(ours, reference)
    assert set(reference['err68']) == {'r'}
    # The constant parameters of the NLL: the global observables.
    assert ours['constant'] == reference['constant'] and set(reference['constant']) == {'lumi_In', 'bkg_In'}


@pytest.mark.parametrize('robust', [0, 1])
def test_singles_fit_mdf_holds_the_poi_interval_as_combine(counting_path, tmp_path, robust):
    from combine_jax.tensor.model import from_workspace
    R = load_root()
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    _, ours, reference = fit_mdf_and_combine(R, tmp_path, counting_path, model, OPTIMIZED, algo='singles',
                                             robust=robust)
    assert_as_combine(ours, reference)
    assert set(reference['err68']) == {'r'}


def test_an_interval_side_not_found_follows_combines_rules(tmp_path):
    # Minos sets both ends or, failing, neither; the robust search puts a side it did not find at the best fit.
    driver = SaddleDriver([[4., 1.], [1., 2.]])
    found = dict(center=1., lower=dict(value=.4, status='crossing'), upper=dict(value=20., status='bound_truncated'))
    lost = dict(found, upper=dict(value=20., status='unresolved'))
    for interval, robust, ends in ((found, False, [.4, 20.]), (found, True, [.4, 20.]), (lost, False, None),
                                   (lost, True, [.4, 1.])):
        summary = save_fit_result(driver, tmp_path/'a.npz', dict(r=interval), robust=robust)
        assert summary['minos'] == ({} if ends is None else dict(r=ends))


def test_fit_mdf_lists_a_frozen_parameter_as_combine(counting_path, tmp_path):
    from combine_jax.tensor.model import from_workspace
    R = load_root()
    with open_workspace(counting_path) as workspace:
        workspace.var('lumi').setConstant(True)
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    # --freezeParameters lumi: constant at its value, with its stored range (it is no longer a nuisance
    # when Combine removes the optimizeBounds ranges).
    _, ours, reference = fit_mdf_and_combine(R, tmp_path, counting_path, model, OPTIMIZED, frozen=['lumi'])
    assert sorted(ours['names']) == ['bkg', 'r']
    # Both fits stop within Migrad's EDM tolerance, 0.01 of an error apart: their Hessians differ by 7e-3.
    assert_as_combine(ours, reference, tolerance=1e-2)
    assert ours['constant'] == reference['constant'] and reference['constant']['lumi'] == (0., -7., 7.)


def test_fit_mdf_floats_the_analytic_barlow_beeston_parameters_as_combine(template_path, tmp_path):  # noqa: F811
    # Combine's Hesse turns the analytic minimization off (CascadeMinimizer::hesse): the autoMCStats
    # parameters it solves float in fit_mdf, at their solution, with Hesse errors from the full likelihood.
    from combine_jax.tensor.model import from_workspace, make_profile_values
    R = load_root()
    with open_workspace(template_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
        optimized = sorted(v.GetName() for v in workspace.allVars() if v.getAttribute('optimizeBounds'))
    analytic = make_profile_values(model)[0]
    summary, ours, reference = fit_mdf_and_combine(R, tmp_path, template_path, model, optimized)
    assert analytic and set(analytic) <= set(ours['names']) and sorted(ours['names']) == sorted(reference['names'])
    assert summary['floating_parameters'] == len(reference['names'])
    assert_as_combine(ours, reference)


def test_discrete_fit_mdf_floats_the_chosen_alternative(multipdf_path, tmp_path):  # noqa: F811
    from test_impact_methods_discrete import multipdf_model
    R = load_root()
    summary, ours, reference = fit_mdf_and_combine(R, tmp_path, multipdf_path, multipdf_model(multipdf_path),
                                                   ['background_norm', 'lumi'])
    # Both choose the exponential (index 0): multi_slope floats; the Bernstein's flat coefficients do not.
    assert sorted(ours['names']) == ['background_norm', 'lumi', 'multi_slope', 'r']
    assert_as_combine(ours, reference)
    # Combine's constant parameters, the chosen index included, and no channel masks; the coefficients of
    # the alternative not chosen are constant here, where Combine lists them only if it started there.
    assert set(reference['constant']) == {'lumi_In', 'background_norm_In', 'pdf_index'}
    assert reference['constant']['pdf_index'] == 0
    assert set(ours['constant']) == set(reference['constant']) | {'multi_c1', 'multi_c2'}
    with np.load(summary['npz']) as matrices:
        assert sorted(matrices['constant_names']) == ['multi_c1', 'multi_c2']
        assert list(matrices['category_names']) == ['pdf_index'] and list(matrices['category_indices']) == [0]


def test_fit_mdf_writes_the_chosen_index(multipdf_path, tmp_path):  # noqa: F811
    R = load_root()
    generation = native_generation(R, multipdf_path, tmp_path, ['background_norm', 'lumi'])
    path = tmp_path/'fit_result.npz'
    # Stored index 0, chosen 1: the Bernstein's coefficients float, the slope is constant.
    summary = stand_in(path, ['r', 'multi_c1', 'multi_c2'], [1., 1.1, .9], np.diag([.04, .01, .01]),
                       ['multi_slope'], [-.02], categories=[('pdf_index', 1)])
    with np.load(path) as matrices:
        fit_result(R, generation, summary, matrices, tmp_path/'a.root')
    saved = read_fit_mdf(R, tmp_path/'a.root')
    assert saved['constant']['pdf_index'] == 1 and saved['constant']['multi_slope'][0] == -.02
    assert not any(name.startswith('mask_') for name in saved['constant'])
    summary = stand_in(path, ['r'], [1.], [[.04]], categories=[('other_index', 0)])
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='not in the likelihood: other_index'):
            fit_result(R, generation, summary, matrices, tmp_path/'b.root')


def test_minuit_hesse_is_minuits_on_the_exact_hessian():
    # Minuit2's own Migrad and Hesse (RooMinimizer, strategy 1, as Combine) on functions with known Hessians.
    R = load_root()
    cases = [('(x-y)*(x-y)+1e-9*(x+y)*(x+y)', [[2+2e-9, -2+2e-9], [-2+2e-9, 2+2e-9]], 2),  # MnPosDef
             ('x*x+y*y+0.5*x*y', [[2., .5], [.5, 2.]], 3),
             ('x*x+0*y', [[2., 0.], [0., 0.]], 0)]  # Hesse fails: "2nd derivative zero"
    for formula, hessian, quality in cases:
        x, y = R.RooRealVar('x', '', .3, -10, 10), R.RooRealVar('y', '', -.2, -10, 10)
        function = R.RooFormulaVar('f', formula, R.RooArgList(x, y))
        minimizer = R.RooMinimizer(function)
        minimizer.setPrintLevel(-1)
        minimizer.setStrategy(1)
        minimizer.setErrorLevel(.5)
        minimizer.migrad()
        minimizer.hesse()
        saved = minimizer.save()
        covariance, ours, correlations = minuit_hesse(hessian)
        assert saved.covQual() == ours == quality
        assert saved.status() == (HESSE_FAILED_STATUS if quality == 0 else 0)
        minuit = np.array([[saved.covarianceMatrix()[i][j] for j in range(2)] for i in range(2)])
        np.testing.assert_allclose(covariance, minuit, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(correlations, [saved.globalCorr(p) for p in saved.floatParsFinal()], rtol=1e-6)


class SaddleDriver:
    """The global fit state save_fit_result reads, with a Hessian that is no covariance."""

    def __init__(self, hessian):
        self.names = ['r', 'lumi', 'alternative_c1']
        self.global_point, self.global_value = np.array([1., .1, .5]), 12.5
        self.global_hessian = hessian if hessian is None else dict(active=np.array([0, 1]), hessian=np.array(hessian))
        self.records = [dict(kind='global', hessian_edm=1e-7)]
        self.curvature_record = dict(covariance_status='nonpositive_curvature')
        self.categories, self.global_indices = [], None
        self.profile_names = ()

    def global_covariance(self):
        raise RuntimeError('Global Hessian is not a valid covariance: nonpositive_curvature')

    from combine_jax.tensor.multidim_profile import MultiDimProfiler
    hesse_hessian = MultiDimProfiler.hesse_hessian
    del MultiDimProfiler


def test_a_hessian_that_is_no_covariance_gives_minuits_quality(counting_path, tmp_path):
    # A saddle: Minuit's MnPosDef adds 0.001*3 - (-1) to the diagonal factor; quality 2, status 0.
    summary = save_fit_result(SaddleDriver([[1., 2.], [2., 1.]]), tmp_path/'saddle.npz')
    assert (summary['covariance_quality'], summary['status'], summary['floating_parameters']) == (2, 0, 2)
    with np.load(summary['npz']) as matrices:
        assert list(matrices['names']) == ['r', 'lumi'] and list(matrices['constant_names']) == ['alternative_c1']
        np.testing.assert_allclose(matrices['covariance'], np.linalg.inv([[2.003, 2.], [2., 2.003]]), rtol=1e-12)
    # A negative second derivative: Minuit's Hesse fails, and no covariance is written; the run goes on.
    summary = save_fit_result(SaddleDriver([[-1., 0.], [0., 1.]]), tmp_path/'failed.npz')
    assert (summary['covariance_quality'], summary['status']) == (0, HESSE_FAILED_STATUS)
    R = load_root()
    generation = native_generation(R, counting_path, tmp_path, OPTIMIZED)
    with np.load(summary['npz']) as matrices:
        assert not np.any(matrices['covariance'])
        assert fit_result(R, generation, summary, matrices, tmp_path/'failed.root')['reopen_verified']
    saved = read_fit_mdf(R, tmp_path/'failed.root')
    # As Combine's fit_mdf after a failed Hesse: zero errors, covariance and correlations.
    assert (saved['quality'], saved['status']) == (0, HESSE_FAILED_STATUS)
    assert not np.any(saved['errors']) and not np.any(saved['covariance']) and not np.any(saved['correlation'])
    with pytest.raises(RuntimeError, match='not a valid covariance'):
        save_fit_result(SaddleDriver(None), tmp_path/'none.npz')


def test_fit_mdf_refuses_changed_inputs(counting_path, tmp_path):
    R = load_root()
    generation = native_generation(R, counting_path, tmp_path, OPTIMIZED)
    path = tmp_path/'fit_result.npz'
    summary = stand_in(path, ['r'], [1.], [[.04]])
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='changed after generation'):
            fit_result(R, dict(generation, workspace_sha256='0'*64), summary, matrices, tmp_path/'a.root')
        with pytest.raises(ValueError, match='changed after the fit'):
            fit_result(R, generation, dict(summary, npz_sha256='0'*64), matrices, tmp_path/'b.root')
    summary = stand_in(path, ['nonexistent'], [1.], [[.04]])
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='not a workspace variable'):
            fit_result(R, generation, summary, matrices, tmp_path/'c.root')
    # The file keeps a symmetric matrix's upper triangle: an asymmetric one would change on reopen.
    summary = stand_in(path, ['r', 'lumi'], [1., 0.], [[.04, .001], [.002, 1.]])
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='Invalid fit-result covariance'):
            fit_result(R, generation, summary, matrices, tmp_path/'d.root')


def test_fit_mdf_holds_an_optimize_bounds_nuisance_outside_its_stored_range(counting_path, tmp_path):
    R = load_root()
    generation = native_generation(R, counting_path, tmp_path, OPTIMIZED)
    path = tmp_path/'fit_result.npz'
    # lumi, stored in [-7, 7], fitted without that range at 7.5, as Combine fits it.
    names, values = ['r', 'lumi', 'bkg'], [1.25, 7.5, -.5]
    covariance = [[.04, .001, .002], [.001, 1., .003], [.002, .003, .5]]
    summary = stand_in(path, names, values, covariance)
    with np.load(path) as matrices:
        assert fit_result(R, generation, summary, matrices, tmp_path/'a.root')['reopen_verified']
    saved = read_fit_mdf(R, tmp_path/'a.root')
    assert saved['names'] == names and list(saved['values']) == values
    np.testing.assert_array_equal(saved['covariance'], covariance)
    assert saved['ranges'] == dict(r=(0., 20.), lumi=(-np.inf, np.inf), bkg=(-np.inf, np.inf))
    # A parameter fitted within its range is refused outside it (r in [0, 20]).
    summary = stand_in(path, names, [25., 7.5, -.5], covariance)
    with np.load(path) as matrices:
        with pytest.raises(ValueError, match='outside the workspace range: r'):
            fit_result(R, generation, summary, matrices, tmp_path/'b.root')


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


def test_errors_in_a_range_are_minuits():
    from combine_jax.runtime.native_fit_result import reported_errors
    inf = np.inf
    errors = reported_errors([0., 0., 5., 4.], [1., 1., 2., .5], [-4., -inf, -inf, -4.], [4., inf, inf, 4.])
    np.testing.assert_allclose(errors, [4*np.sin(.25), 1., 2., .5], rtol=1e-12)


def test_the_native_script_finds_the_shared_value_check(tmp_path):
    # The native stage runs the writer as a script: its own folder, not the package, is on sys.path.
    from combine_jax.runtime import native_fit_result
    result = subprocess.run([sys.executable, native_fit_result.__file__], cwd=tmp_path, capture_output=True,
                            text=True, env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})
    assert 'missing 4 required positional arguments' in result.stderr, result.stderr[-2000:]


def test_the_fit_stage_passes_the_none_intervals(counting_path, tmp_path):
    # --algo none with --saveFitResult: Minos on every POI of the list, as MultiDimFit.cc:201-203; the
    # tree keeps the best-fit row only.
    from test_multidim_fit import stages
    _, fit = stages(tmp_path, counting_path, '--redefineSignalPOIs', 'r', '--algo', 'none', '--saveFitResult')
    interval = fit['poi_intervals']['r']
    assert fit['status'] == 'complete' and len(fit['rows']) == 1
    assert fit['fit_result']['minos'] == dict(r=[interval['lower']['value'], interval['upper']['value']])
    _, fit = stages(tmp_path/'plain', counting_path, '--redefineSignalPOIs', 'r', '--algo', 'none')
    assert 'poi_intervals' not in fit


def test_the_fit_stage_passes_the_singles_interval(counting_path, tmp_path):
    from test_multidim_fit import stages
    _, fit = stages(tmp_path, counting_path, '--redefineSignalPOIs', 'r', '--algo', 'singles', '--saveFitResult')
    interval = fit['impact_results']['r']['interval']
    assert fit['status'] == 'complete' and fit['fit_result']['covariance_quality'] == 3
    assert fit['fit_result']['minos'] == dict(r=[interval['lower']['value'], interval['upper']['value']])
