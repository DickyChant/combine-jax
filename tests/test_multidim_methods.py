"""Method semantics on analytic and imported likelihoods before native law gates."""
import numpy as np
import pytest

from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.model import from_workspace
from combine_jax.root_io import open_workspace
from combine_jax.methods.multidim import grid_points, interval, impacts, scan, DELTA68


def test_multidim_profiles_reuse_executable_and_restore_global(counting_path):
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    floating = [n for n, lo, hi in zip(model.metadata['parameter_names'],
        model.arrays['parameter_info__lower'], model.arrays['parameter_info__upper']) if lo != hi]
    nuisance = next(n for n in floating if n != 'r')
    driver = MultiDimProfiler(model, conditional_parameters=[('r',), (nuisance,), ('r', nuisance)])
    global_result = driver.global_minimum()
    global_point = np.asarray(driver.global_point).copy()
    executable = driver.executables['conditional_1']
    first_point, first = driver.profile({'r': .4})
    driver.profile({nuisance: float(global_point[driver.names.index(nuisance)])+.3})
    repeated_point, repeated = driver.profile({'r': .4})
    assert driver.executables['conditional_1'] is executable
    np.testing.assert_array_equal(first_point, repeated_point)
    assert first['value'] == repeated['value']
    np.testing.assert_array_equal(driver.global_point, global_point)
    point, result = driver.profile({'r': .8, nuisance: float(global_point[driver.names.index(nuisance)])})
    assert float(point[driver.names.index('r')]) == .8
    assert result['value'] >= global_result['value']-1e-4
    assert all(r['status'] == 0 for r in driver.records)
    assert max(m['total_bytes'] for m in driver.compiler_memory.values()) < 8*2**30
    with pytest.raises(ValueError, match='outside bounds'):
        driver.profile({'r': 1e100})


def test_grid_order_selection_and_standard_output(tmp_path):
    import uproot
    from combine_jax.methods.multidim_output import write_multidim_tree
    points = grid_points(['r', 's'], {'r': [-1, 1], 's': [2, 8]}, [3, 4], 2, 5)
    assert points == [{'r': -1., 's': 6.}, {'r': -1., 's': 8.},
                      {'r': 0., 's': 2.}, {'r': 0., 's': 4.}]
    rows = [dict(parameters={'r': 0., 's': 5.}, deltaNLL=0., quantile=-1., nll0=12., nll=-3.)]
    rows += [dict(parameters=p, deltaNLL=.7, quantile=.3, nll0=12., nll=-3.) for p in points]
    target = tmp_path/'scan.root'
    write_multidim_tree(target, rows, seed=2)
    with target.open('rb') as stream, uproot.open(stream) as handle:
        assert handle['limit'].classname == 'TTree'
        values = handle['limit'].arrays(library='np')
        assert values['nll0'].dtype == np.float64
        assert values['deltaNLL'].dtype == values['r'].dtype == np.float32
        assert values['quantileExpected'][0] == -1
        np.testing.assert_array_equal(values['r'][1:], [p['r'] for p in points])


class QuadraticProfiler:
    """Independent analytic Gaussian oracle for method and output conventions."""
    names = ['r', 'theta']
    global_point = np.array([1., .2])
    global_value = 3.
    initial_nll = 5.
    records = []
    constants, categories, profile_names, below_global = {}, [], (), None
    class info:
        arrays = dict(error=np.ones(2), lower=np.array([-10., -10.]), upper=np.array([10., 10.]))

    def profile(self, fixed, *, search=True):  # no RooMultiPdf: search changes nothing
        i = self.names.index(next(iter(fixed)))
        value = next(iter(fixed.values()))
        point = self.global_point.copy()
        delta = value-point[i]
        point[i] = value
        point[1-i] += .4*delta
        record = dict(value=3.+.5*delta**2, status=0)
        self.records.append(record)
        return point, record


def test_profile_intervals_and_impact_rows_follow_native_up():
    oracle = QuadraticProfiler()
    result = impacts(oracle, 'r', ['r', 'theta'], nll0=7.)
    width = 1.
    for name, center in [('r', 1.), ('theta', .2)]:
        bounds = result[name]['interval']
        assert bounds['lower']['value'] == pytest.approx(center-width, abs=1e-5)
        assert bounds['upper']['value'] == pytest.approx(center+width, abs=1e-5)
        assert all(r['nll'] == -2. for r in result[name]['rows'])
    theta_rows = result['theta']['rows']
    assert theta_rows[1]['parameters']['r'] == pytest.approx(1.-.4*width, abs=1e-5)
    assert theta_rows[2]['parameters']['r'] == pytest.approx(1.+.4*width, abs=1e-5)
    assert [r['quantile'] for r in theta_rows] == [-1., .32, .32]
    assert [r['quantile'] for r in result['r']['rows']] == [-1., -.32, .32]
    assert all(r['deltaNLL'] == 0. for r in result['r']['rows'])
    robust = interval(oracle, 'r', delta_nll=DELTA68)
    assert robust['upper']['value'] == pytest.approx(1.+np.sqrt(2*DELTA68), abs=1e-5)


def test_multidim_cli_dataset_selection():
    import argparse
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    base = ['multidim', '-d', 'model.root', '--poi', 'r', '--algo', 'grid',
            '--gridPoints', '3', '--setParameterRanges', 'r=-2,2']
    # Without -t -1 or -D, Combine fits the observed data_obs.
    config = request(parser.parse_args(base))
    assert config['dataset'] == dict(name='data_obs', kind='observed', observed_data_accessed=True)
    assert config['run'] == 'selected' and not config['no_fit_asimov']
    with pytest.raises(ValueError, match='at most one of -t -1'):
        request(parser.parse_args(base+['-t', '-1', '-D', 'toys/toy_asimov']))
    assert request(parser.parse_args(base+['-t', '-1']))['background_only']
    config = request(parser.parse_args(base+['-t', '-1', '--setParameters', 'r=1']))
    assert config['signal_strength'] == 1. and config['float64']
    assert config['host_memory_limit_gib']==11.
    # Combine's default alignEdges=0 puts points at interval centres.
    assert [p['r'] for p in config['points']] == pytest.approx([-4/3, 0., 4/3])
    config = request(parser.parse_args(base+['-t', '-1', '--setParameters', 'r=1', '--alignEdges', '1']))
    assert config['points'] == [{'r': -2.}, {'r': 0.}, {'r': 2.}]
    config = request(parser.parse_args(base+['-t', '-1', '--setParameters', 'r=1',
        '--X-rtd', 'REMOVE_CONSTANT_ZERO_POINT=1','--host-memory-limit-gib','30']))
    assert config['runtime_definitions'] == {'REMOVE_CONSTANT_ZERO_POINT': 1}
    assert config['host_memory_limit_gib']==30. and config['static_guard_gib']==8.
    with pytest.raises(ValueError, match='Unsupported MultiDimFit runtime'):
        request(parser.parse_args(base+['-t', '-1', '--setParameters', 'r=1',
            '--X-rtd', 'UNKNOWN_CHANGE=1']))


def test_multidim_cli_takes_combine_argument_names():
    import argparse
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    # Positional workspace, --redefineSignalPOIs and --points, as in a combine command.
    config = request(parser.parse_args(['multidim', 'model.root', '--redefineSignalPOIs', 'r', '--algo', 'grid',
        '--points', '4', '--setParameterRanges', 'r=0,4', '-t', '-1', '--setParameters', 'r=1']))
    assert config['workspace'].endswith('model.root') and config['datacard'] is None
    assert config['points'] == [{'r': .5}, {'r': 1.5}, {'r': 2.5}, {'r': 3.5}]
    # Two POIs: --points is the total, ceil(sqrt(points)) per axis.
    config = request(parser.parse_args(['multidim', '-d', 'model.root', '--redefineSignalPOIs', 'r,s',
        '--algo', 'grid', '--points', '5', '--alignEdges', '1', '--setParameterRanges', 'r=0,2:s=0,2',
        '-t', '-1', '--setParameters', 'r=1,s=1']))
    assert len(config['points']) == 9 and config['points'][1] == {'r': 0., 's': 1.}
    with pytest.raises(ValueError, match='Give the workspace once'):
        request(parser.parse_args(['multidim', 'a.root', '-d', 'b.root', '--redefineSignalPOIs', 'r',
            '--algo', 'singles', '-t', '-1', '--setParameters', 'r=1']))
    # -P a subset: the grid scans it, the other POIs are fixed (--floatOtherPOIs 0, grid's default) or float.
    subset = ['multidim', 'a.root', '--redefineSignalPOIs', 'r,s', '--algo', 'grid', '--points', '4',
              '--setParameterRanges', 'r=0,4', '-t', '-1', '--setParameters', 'r=1,s=1']
    config = request(parser.parse_args(subset+['-P', 'r']))
    assert config['scan_pois'] == ['r'] and config['pois'] == ['r', 's'] and config['fixed_pois'] == ['s']
    assert config['points'] == [{'r': .5}, {'r': 1.5}, {'r': 2.5}, {'r': 3.5}]
    config = request(parser.parse_args(subset+['-P', 'r', '--floatOtherPOIs', '1']))
    assert config['fixed_pois'] == [] and len(config['points']) == 4
    assert request(parser.parse_args(subset+['--gridPoints', '3', '-P', 's', '--setParameterRanges',
                                             'r=0,4:s=0,3']))['points'] == [{'s': .5}, {'s': 1.5}, {'s': 2.5}]
    for bad in ('x', 'r,r'):
        with pytest.raises(ValueError, match='-P must name'):
            request(parser.parse_args(subset+['-P', bad]))
    config = request(parser.parse_args(['multidim', 'a.root', '--redefineSignalPOIs', 'r', '--algo', 'impact',
        '-P', 'lumi', '-t', '-1', '--setParameters', 'r=1', '--jax-channel-card', 'card.txt']))
    assert config['impact_parameters'] == ['lumi'] and config['datacard'].endswith('card.txt')


def test_algo_none_is_combines_default_global_fit():
    import argparse
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    base = ['multidim', 'a.root', '--redefineSignalPOIs', 'r', '-t', '-1', '--setParameters', 'r=1']
    # No --algo: the global fit only, as Combine; no grid points and no conditional parameters.
    for extra in ([], ['--algo', 'none'], ['-P', 'r']):
        config = request(parser.parse_args(base+extra))
        assert (config['algo'], config['points'], config['impact_parameters']) == ('none', [], [])
        assert config['impact_method'] == 'profile'
    config = request(parser.parse_args(['multidim', 'a.root', '--redefineSignalPOIs', 'r,s', '-t', '-1',
                                        '--setParameters', 'r=1,s=1']))
    assert config['pois'] == ['r', 's'] and config['points'] == [] and config['fixed_pois'] == []
    # -P r: the best fit of r, s fixed at 1 as --floatOtherPOIs 0 (Combine's default for none) asks.
    config = request(parser.parse_args(['multidim', 'a.root', '--redefineSignalPOIs', 'r,s', '-t', '-1',
                                        '--setParameters', 'r=1,s=1', '-P', 'r']))
    assert config['scan_pois'] == ['r'] and config['fixed_pois'] == ['s']
    with pytest.raises(ValueError, match='-P must name'):
        request(parser.parse_args(base+['-P', 'lumi']))
    for method in ('batched', 'hesse'):
        with pytest.raises(ValueError, match='applies to'):
            request(parser.parse_args(base+['--impact-method', method]))


def test_minimizer_strategy_picks_the_edm_check():
    import argparse
    from combine_jax.runtime import options, multidim_options
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command')
    multidim_options.add_multidim_command(commands)
    options.add_limits_command(commands)
    scan = ['multidim', 'a.root', '--redefineSignalPOIs', 'r', '--algo', 'singles', '-t', '-1', '--setParameters', 'r=1']
    # Default 1, as Combine: Minuit2 strategy 1's exact-Hessian check, with Migrad's steps.
    config = multidim_options.request(parser.parse_args(scan))
    assert (config['minimizer_strategy'], config['edm_validation'], config['minimizer']) == (1, 'minuit', 'migrad')
    # Also with profiled RooMultiPdf indices, explicit or by default, as Combine.
    for policy in ([], ['--discrete-policy', 'profile']):
        config = multidim_options.request(parser.parse_args(scan+policy))
        assert (config['minimizer_strategy'], config['edm_validation']) == (1, 'minuit')
    config = multidim_options.request(parser.parse_args(scan+['--cminDefaultMinimizerStrategy', '0']))
    assert config['edm_validation'] == 'estimated'
    # 1: Minuit2 strategy 1, the exact Hessian while Dcovar > 0.05; 2: on every converged fit.
    for strategy, validation in (('1', 'minuit'), ('2', 'exact_hessian')):
        config = multidim_options.request(parser.parse_args(scan+['--cminDefaultMinimizerStrategy', strategy]))
        assert config['edm_validation'] == validation
    config = multidim_options.request(parser.parse_args(scan+['--edm-validation', 'minuit']))
    assert config['edm_validation'] == 'minuit'
    config = multidim_options.request(parser.parse_args(scan+['--cminDefaultMinimizerStrategy', '1',
                                                              '--edm-validation', 'estimated']))
    assert config['edm_validation'] == 'estimated'
    config = multidim_options.request(parser.parse_args(scan+['--edm-validation', 'exact_hessian']))
    assert config['edm_validation'] == 'exact_hessian'
    with pytest.raises(SystemExit):
        parser.parse_args(scan+['--cminDefaultMinimizerStrategy', '3'])
    limits = ['limits', 'a.root', '--redefineSignalPOIs', 'r', '--run', 'blind']
    config = options.request(parser.parse_args(limits))
    assert (config['minimizer_strategy'], config['edm_validation'], config['minimizer']) == (1, 'minuit', 'bfgs')
    for strategy, validation in (('0', 'estimated'), ('1', 'minuit'), ('2', 'exact_hessian')):
        config = options.request(parser.parse_args(limits+['--cminDefaultMinimizerStrategy', strategy,
                                                           '--jax-minimizer', 'migrad']))
        assert (config['edm_validation'], config['minimizer']) == (validation, 'migrad')


def test_method_dispatch_uses_combine_method_names(monkeypatch, capsys):
    import sys
    from combine_jax import cli
    assert cli.METHODS == {'AsymptoticLimits': 'limits', 'MultiDimFit': 'multidim', 'GoodnessOfFit': 'goodness',
                           'GenerateOnly': 'generate'}
    seen = {}
    def fake_run_limits(args, **kwargs):
        seen['command'] = args.command
        raise SystemExit(0)
    monkeypatch.setattr('combine_jax.runtime.controller.run_limits', fake_run_limits)
    for spelling in (['-M', 'AsymptoticLimits'], ['--method', 'AsymptoticLimits'], ['-MAsymptoticLimits']):
        monkeypatch.setattr(sys, 'argv', ['combine-jax', 'ws.root', *spelling, '--redefineSignalPOIs', 'r',
                                          '--run', 'blind'])
        with pytest.raises(SystemExit):
            cli.main()
        assert seen.pop('command') == 'limits'
    monkeypatch.setattr(sys, 'argv', ['combine-jax', '-M', 'FitDiagnostics', 'ws.root'])
    with pytest.raises(SystemExit):
        cli.main()
    assert 'not implemented in combine-jax' in capsys.readouterr().err


def test_promoted_nuisance_constraint_matches_native_nll(counting_path):
    import jax
    from combine_jax.root_io import load_caching_nll
    from combine_jax.tensor.model import make_model_function
    root = load_caching_nll()
    with open_workspace(counting_path) as workspace:
        mc = workspace.obj('ModelConfig')
        workspace.pdf('bkg_Pdf').setAttribute('ignoreConstraint')
        pois = root.RooArgSet(workspace.var('r'), workspace.var('bkg'))
        mc.SetParametersOfInterest(pois)
        nuis = root.RooArgSet(mc.GetNuisanceParameters()); nuis.remove(pois)
        mc.SetNuisanceParameters(nuis)
        model = from_workspace(workspace, fit_policy='combine_v11_default')
        assert 'bkg_Pdf' not in model.metadata['constraint_names']
        native = root.cacheutils.CachingSimNLL(mc.GetPdf(), workspace.data('data_obs'), mc.GetNuisanceParameters())
        native.setAnalyticBarlowBeeston(True); native.clearConstantZeroPoint(); native.clearZeroPoint()
        function = jax.jit(make_model_function(model, binned_gradient='structural_sequential'))
        names = model.metadata['parameter_names']
        initial = model.arrays['parameter_info__initial']
        for r, bkg in [(0., -.4), (.7, .2), (2., 1.1)]:
            theta = initial.copy(); theta[names.index('r')] = r; theta[names.index('bkg')] = bkg
            for n, value in zip(names, theta): workspace.var(n).setVal(float(value))
            assert float(function(theta, dict(model.arrays))) == pytest.approx(native.getVal(), abs=1e-10)


def test_flat_global_direction_can_use_explicit_estimated_policy(counting_path, monkeypatch):
    from combine_jax.tensor import model as model_module
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace)
    names = model.metadata['parameter_names']
    r, lumi = names.index('r'), names.index('lumi')
    def objective(theta, arrays):
        return .5*(theta[r]-1.)**2+.5*theta[lumi]**2
    monkeypatch.setattr(model_module, 'make_model_function', lambda *a, **k: objective)
    driver = MultiDimProfiler(model, conditional_parameters=[('r', 'bkg')],
        edm_validation='exact_hessian', global_edm_validation='estimated')
    result = driver.global_minimum()
    assert result['status'] == 0 and not result['edm_curvature_validated']
    _, result = driver.profile({'r': 2., 'bkg': .2})
    assert result['status'] == 0 and result['edm_curvature_validated']
    assert result['value'] == pytest.approx(.5)


def test_a_rerun_replaces_the_multidim_tree(tmp_path):
    # As Combine, writing the output again replaces it.
    import uproot
    from combine_jax.methods.multidim_output import write_multidim_tree
    rows = [dict(parameters={'r': 1.}, deltaNLL=0., quantile=-1., nll0=0., nll=0.)]
    path = tmp_path/'higgsCombineTest.MultiDimFit.mH120.root'
    write_multidim_tree(path, rows, mass=120, seed=1)
    write_multidim_tree(path, [dict(rows[0], parameters={'r': 2.})], mass=120, seed=2)
    with uproot.open(path) as handle:
        tree = handle['limit'].arrays(library='np')
    assert list(tree['r']) == [2.] and list(tree['iSeed']) == [2]


def test_a_grid_point_that_does_not_converge_has_no_row():
    """MultiDimFit::doGrid commits a point only when its fit succeeded, and goes on."""
    from combine_jax.tensor.multidim_profile import NonconvergedFit

    class Stalling(QuadraticProfiler):
        global_indices = None

        def __init__(self):
            self.records = []

        def profile(self, fixed, *, search=True):
            if fixed['r'] == 2.:
                self.records.append(dict(value=9., status=4, fixed=dict(fixed)))
                raise NonconvergedFit(self.records[-1])
            return super().profile(fixed)
    driver = Stalling()
    rows = scan(driver, ['r'], [{'r': 1.5}, {'r': 2.}, {'r': 2.5}], nll0=7.)
    assert [r['parameters']['r'] for r in rows] == [1., 1.5, 2.5]
    assert driver.skipped_points == [{'r': 2.}]
    assert [bool(r.get('grid_point_skipped')) for r in driver.records] == [False, True, False]
    # Another scan starts its own list.
    scan(driver, ['r'], [{'r': 1.5}], nll0=7.)
    assert driver.skipped_points == []


def test_a_fit_past_its_time_limit_ends_not_converged(counting_path):
    """--jax-max-fit-seconds: the fit reads the host clock; past the limit it stops, and a grid goes on."""
    from combine_jax.tensor import progress
    from combine_jax.tensor.multidim_profile import NonconvergedFit
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], fit_seconds=3600.)
    driver.global_minimum()
    reference, record = driver.profile({'r': .4})
    assert record['status'] == 0 and 'time_limit' not in record
    plain = MultiDimProfiler(model, conditional_parameters=[('r',)])
    plain.global_minimum()
    # The limit changes nothing in a fit that ends before it.
    assert plain.profile({'r': .4})[1]['value'] == pytest.approx(record['value'], abs=1e-9)
    # A deadline already passed: the same executable stops at its start.
    driver._fit_seconds = 1e-9
    with pytest.raises(NonconvergedFit) as failure:
        driver.profile({'r': .4})
    assert failure.value.record['status'] == 1 and failure.value.record['iteration'] == 0
    assert failure.value.record['time_limit'] == 1e-9
    rows = scan(driver, ['r'], [{'r': .4}, {'r': .8}], nll0=0.)
    assert len(rows) == 1 and driver.skipped_points == [{'r': .4}, {'r': .8}]
    assert progress._deadline is None
    with pytest.raises(ValueError, match='positive'):
        MultiDimProfiler(model, conditional_parameters=[('r',)], fit_seconds=0.)


def test_a_model_that_is_not_simultaneous_is_refused_with_the_remedy(tmp_path):
    """A counting card with one bin and no shapes line: text2workspace writes the bin's RooProdPdf."""
    import subprocess
    from combine_jax.graph import UnsupportedModelError
    card = tmp_path/'one.txt'
    card.write_text('imax 1\njmax 1\nkmax *\n---\nbin sr\nobservation 17\n---\nbin sr sr\n'
                    'process signal background\nprocess 0 1\nrate 5 10\n---\nlumi lnN 1.05 -\n')
    subprocess.run(['text2workspace.py', str(card), '-o', str(tmp_path/'one.root')], check=True, capture_output=True)
    with pytest.raises(UnsupportedModelError, match='shapes \\* \\* FAKE'):
        with open_workspace(tmp_path/'one.root'):
            pass


def test_fit_records_are_branches_on_request(tmp_path):
    import uproot
    from combine_jax.methods.multidim_output import write_multidim_tree

    class Recording(QuadraticProfiler):
        global_indices = None

        def __init__(self):
            self.records = [dict(kind='global', status=0, iteration=7, corrected_estimated_edm=1e-5,
                                 execution_seconds=2.)]

        def profile(self, fixed, *, search=True):
            # A failed attempt, then the fallback that the fit kept.
            self.records.append(dict(status=2, iteration=3, execution_seconds=1., corrected_estimated_edm=.1))
            point, record = super().profile(fixed)
            record.update(iteration=4, execution_seconds=.5, corrected_estimated_edm=2e-5)
            return point, record
    plain = scan(Recording(), ['r'], [{'r': 1.5}], nll0=7.)
    assert all('fit' not in row for row in plain)
    rows = scan(Recording(), ['r'], [{'r': 1.5}], nll0=7., fit_records=True)
    assert rows[0]['fit'] == dict(status=0, iterations=7, edm=1e-5, seconds=2., attempts=1)
    assert rows[1]['fit'] == dict(status=0, iterations=7, edm=2e-5, seconds=1.5, attempts=2)
    write_multidim_tree(tmp_path/'records.root', rows)
    write_multidim_tree(tmp_path/'plain.root', plain)
    with uproot.open(tmp_path/'records.root') as handle, uproot.open(tmp_path/'plain.root') as reference:
        values = handle['limit'].arrays(library='np')
        assert set(values)-set(reference['limit'].keys()) == {
            'jaxFitStatus', 'jaxFitIterations', 'jaxFitEDM', 'jaxFitSeconds', 'jaxFitAttempts'}
        np.testing.assert_array_equal(values['jaxFitIterations'], [7, 7])
        np.testing.assert_array_equal(values['jaxFitAttempts'], [1, 2])
        np.testing.assert_allclose(values['jaxFitEDM'], [1e-5, 2e-5])


def test_a_scan_past_its_time_limit_keeps_the_points_finished(monkeypatch):
    """--jax-max-scan-seconds: no point starts that would end past the deadline, as judged by the longest
    point so far; the rows finished are those of the scan without the limit."""
    import itertools
    from types import SimpleNamespace
    from combine_jax.methods import multidim

    class Driver(QuadraticProfiler):
        global_indices = None

        def __init__(self):
            self.records = []
    points = [{'r': r} for r in (.5, 1., 1.5, 2.)]
    full = scan(Driver(), ['r'], points, nll0=7.)
    # Each point takes 10 s: the third would end at 40 s.
    monkeypatch.setattr(multidim, 'time', SimpleNamespace(time=itertools.count(0., 10.).__next__))
    driver = Driver()
    assert scan(driver, ['r'], points, nll0=7., deadline=35.) == full[:3]
    assert driver.points_not_started == points[2:]
    # The clock is now past the deadline: the best-fit row only, every point not started.
    driver = Driver()
    assert scan(driver, ['r'], points, nll0=7., deadline=35.) == full[:1]
    assert driver.points_not_started == points
