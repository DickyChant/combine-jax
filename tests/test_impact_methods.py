"""Batched and Hesse impacts against sequential profile impacts with exact-Hessian EDM checks."""
import subprocess

import numpy as np
import pytest

from combine_jax.methods.multidim import IMPACT_METHODS, batched_impacts, hesse_impacts, impacts
from combine_jax.root_io import open_workspace
from combine_jax.tensor.model import from_workspace, make_model_function
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.parameter_info import fit_coordinates


def load(path):
    with open_workspace(path) as workspace:
        return from_workspace(workspace, fit_policy='combine_v11_default')


def floating(model):
    a = model.arrays
    return [n for n, lo, hi in zip(model.metadata['parameter_names'], a['parameter_info__lower'],
                                   a['parameter_info__upper']) if lo != hi]


def driver(model, edm_validation='estimated', groups=()):
    result = MultiDimProfiler(model, conditional_parameters=list(groups), edm_validation=edm_validation)
    result.global_minimum()
    return result


def ends(result, name):
    return np.array([result[name]['interval'][side]['value'] for side in ('lower', 'upper')])


def poi_values(result, name):
    return np.array([row['parameters']['r'] for row in result[name]['rows'][1:]])


def sigmas(fitted):
    free = list(fit_coordinates(fitted.info)['free_indices'])
    covariance = np.asarray(fitted.global_covariance()['covariance'])
    return {n: float(np.sqrt(covariance[free.index(i), free.index(i)])) for i, n in enumerate(fitted.names)
            if i in free}


@pytest.fixture(scope='module')
def counting(counting_path):
    model = load(counting_path)
    names = floating(model)
    return model, names, impacts(driver(model, 'exact_hessian', [('r',)]), 'r', names, nll0=0.)


def test_batched_impacts_match_exact_profile_impacts_without_a_conditional_executable(counting):
    model, names, exact = counting
    fitted = driver(model)
    result = batched_impacts(fitted, 'r', names, nll0=0., batch_size=4)
    sigma = sigmas(fitted)
    assert fitted.impact_batch_size == 4 and 'conditional_1' not in fitted.executables
    for name in names:
        interval = result[name]['interval']
        assert interval['algorithm'] == 'batched_newton_profile'
        assert {interval[s]['status'] for s in ('lower', 'upper')} == {'crossing'}
        assert all(abs(interval[s]['delta_nll']-.5) <= 5e-4 and interval[s]['rounds'] <= 4
                   for s in ('lower', 'upper'))
        np.testing.assert_allclose(ends(result, name), ends(exact, name), atol=1e-3*sigma[name])
        # Both fits stop at EDM < 1e-4, which leaves about 0.02 sigma of play along flat directions.
        np.testing.assert_allclose(poi_values(result, name), poi_values(exact, name), atol=.02*sigma['r'])
        assert [row['quantile'] for row in result[name]['rows']] == [row['quantile'] for row in exact[name]['rows']]
    lanes = [r for r in fitted.records if r['kind'] == 'impact_lane']
    assert len(lanes) == 2*len(names) and all(r['status'] == 0 for r in lanes) and not fitted.failed_lanes
    # One lane at a time gives the same crossings as four vmapped lanes.
    single = batched_impacts(fitted, 'r', names, nll0=0., batch_size=1)
    for name in names:
        np.testing.assert_allclose(ends(single, name), ends(result, name), rtol=1e-9, atol=1e-12)


def test_lane_width_follows_device_memory(counting, monkeypatch):
    from combine_jax.tensor.profile_compiler import ProfileCompiler
    model, names, _ = counting

    class Unlowered:  # XLA fails while compiling, before any memory analysis exists
        def __init__(self, message):
            self.message = message

        def lower(self, *arguments):
            return self

        def compile(self):
            raise RuntimeError(self.message)
    fitted = driver(model)
    exhausted = 'RESOURCE_EXHAUSTED: Failed to get configs for: 2 out of 743 instructions.\nAutotuning failed'
    with pytest.raises(MemoryError, match='lanes compilation ran out of device memory: RESOURCE_EXHAUSTED: '
                                          'Failed to get configs for: 2 out of 743 instructions.$'):
        fitted._compile(Unlowered(exhausted), (), 'lanes', 16)
    with pytest.raises(RuntimeError, match='INVALID_ARGUMENT'):
        fitted._compile(Unlowered('INVALID_ARGUMENT: other'), (), 'lanes', 16)
    reference = batched_impacts(fitted, 'r', names, nll0=0., batch_size=1)
    original, attempted = ProfileCompiler._compile, []

    def compile(self, function, arguments, name, limit):
        if name.startswith('impact_lanes'):
            attempted.append(int(name.rsplit('x', 1)[1]))
            function = Unlowered(exhausted) if attempted[-1] > 2 else function
        return original(self, function, arguments, name, 16)
    monkeypatch.setattr(MultiDimProfiler, '_compile', compile)
    # Out of device memory while compiling, as for the static guard: the lanes are rebuilt with
    # sequential shape pullbacks at the same width, then the width halves.
    halved = driver(model)
    result = batched_impacts(halved, 'r', names, nll0=0., batch_size=4)
    assert attempted == [4, 4, 2] and halved.impact_batch_size == 2
    assert halved.gradient_policy == 'structural_sequential'
    for name in names:
        np.testing.assert_allclose(ends(result, name), ends(reference, name), rtol=1e-9, atol=1e-12)
    # A width whose two dense matrices per lane already exceed the guard is never compiled.
    attempted.clear()
    tight = driver(model)
    tight._compiler_memory_limit_gib = 1e-9
    batched_impacts(tight, 'r', names, nll0=0., batch_size=4)
    assert attempted == [1] and tight.impact_batch_size == 1


def test_hesse_impacts_are_the_linear_covariance_prediction(counting):
    import jax
    model, names, exact = counting
    fitted = driver(model)
    result = hesse_impacts(fitted, 'r', names, nll0=0.)
    free = fit_coordinates(fitted.info)['free_indices']
    point = np.asarray(fitted.global_point)
    function = make_model_function(model)
    arrays = jax.device_put({n: a for n, a in model.arrays.items() if not n.startswith('parameter_info__')})
    hessian = jax.hessian(lambda x: function(jax.numpy.asarray(point).at[free].set(x), arrays))(point[free])
    covariance = np.linalg.inv(np.asarray(hessian))
    r = list(free).index(fitted.names.index('r'))
    for name in names:
        k = list(free).index(fitted.names.index(name))
        sigma = np.sqrt(covariance[k, k])
        np.testing.assert_allclose(ends(result, name), point[free[k]]+np.array([-1, 1])*sigma, rtol=1e-8)
        np.testing.assert_allclose(poi_values(result, name),
                                   point[free[r]]+np.array([-1, 1])*covariance[r, k]/sigma, rtol=1e-8)
        assert result[name]['interval']['algorithm'] == 'hesse_covariance'
        # A linear prediction: close to the profile impacts on this mildly non-Gaussian card.
        np.testing.assert_allclose(poi_values(result, name), poi_values(exact, name), atol=.1*np.sqrt(covariance[r, r]))
    assert [r['kind'] for r in fitted.records] == ['global'] and fitted.curvature_record['status'] == 0
    assert fitted.global_covariance()['saddle_free'] is False


def test_a_saddle_ranks_and_seeds_but_reports_no_hesse_impacts(counting, monkeypatch):
    """A Hessian with a negative eigenvalue: its saddle-free inverse ranks and seeds lanes only."""
    import jax
    import jax.numpy as jnp
    from combine_jax.methods.multidim import hesse_ranking
    from combine_jax.runtime.multidim_fit import resolve_impact_method
    from combine_jax.tensor import batched_impacts as kernels
    model, names, exact = counting
    sigma = sigmas(driver(model))
    original = kernels.make_global_curvature

    def saddle(function, **options):
        curvature = original(function, **options)

        def flipped(point, free, arrays):  # the first free parameter curves downward
            result = curvature(point, free, arrays)
            h = result['hessian'].at[0, 0].multiply(-1.)
            return dict(result, hessian=h, covariance=jnp.linalg.inv(h), status=jnp.int32(4))
        return flipped
    monkeypatch.setattr(kernels, 'make_global_curvature', saddle)
    fitted = driver(model)
    with pytest.raises(RuntimeError, match='nonpositive_curvature; 1 nonpositive of'):
        hesse_impacts(fitted, 'r', names, nll0=0.)
    record = fitted.curvature_record
    curvature = fitted.global_covariance(saddle_free=True)
    assert curvature['saddle_free'] and fitted.curvature_record is record
    # |lambda| for the one negative scaled eigenvalue, exact everywhere else.
    free = fit_coordinates(fitted.info)['free_indices']
    scale = np.asarray(fit_coordinates(fitted.info)['scale'])
    point = np.asarray(fitted.global_point)
    function = make_model_function(model)
    arrays = jax.device_put({n: a for n, a in model.arrays.items() if not n.startswith('parameter_info__')})
    h = np.array(jax.hessian(lambda x: function(jnp.asarray(point).at[free].set(x), arrays))(point[free]))
    h[0, 0] *= -1
    values, vectors = np.linalg.eigh(scale[:, None]*h*scale[None, :])
    assert np.sum(values < 0) == 1
    expected = scale[:, None]*(vectors/np.abs(values))@vectors.T*scale[None, :]
    np.testing.assert_allclose(np.asarray(curvature['covariance']), expected, rtol=1e-6,
                               atol=1e-9*np.max(np.abs(expected)))
    ranked, ranking = hesse_ranking(fitted, 'r', names, nll0=0.)
    assert {r['interval']['algorithm'] for r in ranked.values()} == {'hesse_saddle_free_covariance'}
    assert sorted(r['parameter'] for r in ranking) == sorted(n for n in names if n != 'r')
    assert resolve_impact_method(fitted, dict(impact_method='batched', impact_method_default=True)) == ('batched', None)
    # Lanes seeded by the saddle-free covariance still end on converged profile crossings.
    result = batched_impacts(fitted, 'r', names, nll0=0., batch_size=4)
    assert fitted.impact_seed_covariance == 'saddle_free' and fitted.curvature_record is record
    for name in names:
        np.testing.assert_allclose(ends(result, name), ends(exact, name), atol=1e-3*sigma[name])
        np.testing.assert_allclose(poi_values(result, name), poi_values(exact, name), atol=.02*sigma['r'])


@pytest.fixture(scope='module')
def bounded_path(tmp_path_factory):
    """Few signal-region events, so the lower r crossing lies below r = 0."""
    directory = tmp_path_factory.mktemp('bounded')
    card = directory/'card.txt'
    card.write_text('\n'.join(['imax 2', 'jmax 1', 'kmax *', '-'*10, 'shapes * * FAKE', '-'*10,
        'bin signal_region control_region', 'observation 11 23', '-'*10,
        'bin signal_region signal_region control_region control_region',
        'process signal background signal background', 'process 0 1 0 1', 'rate 5 10 1 22', '-'*10,
        'lumi lnN 1.05 - 1.05 -', 'bkg lnN - 0.8/1.15 - 1.10', '']))
    subprocess.run(['text2workspace.py', str(card), '-o', str(directory/'workspace.root')], check=True,
                   capture_output=True)
    return directory/'workspace.root'


def test_bound_truncated_intervals_agree(bounded_path):
    model = load(bounded_path)
    names = floating(model)
    exact = impacts(driver(model, 'exact_hessian', [('r',)]), 'r', names, nll0=0.)
    assert exact['r']['interval']['lower']['status'] == 'bound_truncated'
    fitted = driver(model)
    result = batched_impacts(fitted, 'r', names, nll0=0., batch_size=8)
    sigma = sigmas(fitted)
    assert result['r']['interval']['lower']['status'] == 'bound_truncated'
    assert result['r']['interval']['lower']['value'] == 0.
    for name in names:
        np.testing.assert_allclose(ends(result, name), ends(exact, name), atol=1e-3*sigma[name])
        np.testing.assert_allclose(poi_values(result, name), poi_values(exact, name), atol=.02*sigma['r'])
    assert hesse_impacts(fitted, 'r', ['r'], nll0=0.)['r']['interval']['lower']['status'] == 'bound_truncated'


def test_failed_lanes_are_redone_sequentially(counting):
    model, names, _ = counting
    fitted = driver(model)
    result = batched_impacts(fitted, 'r', names, nll0=0., tolerance=1e-12, max_rounds=1)
    assert len(fitted.failed_lanes) == 2*len(names) and 'conditional_1' in fitted.executables
    sequential = impacts(fitted, 'r', names, nll0=0.)
    for name in names:
        interval = result[name]['interval']
        assert interval['algorithm'] == 'brentq_profile_after_batched_lane_failure'
        assert {lane['status'] for lane in interval['batched_lanes'].values()} == {'rounds_exhausted'}
        np.testing.assert_array_equal(ends(result, name), ends(sequential, name))
        np.testing.assert_array_equal(poi_values(result, name), poi_values(sequential, name))


def test_an_exact_initial_metric_reaches_a_quadratic_minimum_in_one_step():
    import jax
    import jax.numpy as jnp
    from combine_jax.tensor.fitting import make_fit_function
    rng = np.random.default_rng(1)
    factors = rng.normal(size=(5, 5))
    hessian = factors@factors.T+5*np.eye(5)
    center = rng.normal(size=5)

    def function(theta, arrays):
        delta = theta-arrays['center']
        return .5*delta@arrays['hessian']@delta
    infinite = np.full(5, np.inf)
    coordinates = dict(reference=np.zeros(5), free_indices=np.arange(5, dtype=np.int32), scale=np.ones(5),
                       lower=-infinite, upper=infinite, physical_lower=-infinite, physical_upper=infinite)
    fit = jax.jit(make_fit_function(function, covariance=False, stopping_criterion='edm',
                                    edm_tolerance=1e-4, edm_validation='estimated'))
    arrays = dict(center=jnp.asarray(center), hessian=jnp.asarray(hessian))
    seeded = fit(dict(coordinates, initial_inverse=np.linalg.inv(hessian)), arrays)
    plain = fit(coordinates, arrays)
    assert int(seeded['status']) == int(plain['status']) == 0
    assert int(seeded['iteration']) == 1 < int(plain['iteration'])
    np.testing.assert_allclose(seeded['values'], center, atol=1e-10)


def test_impact_method_options():
    import argparse
    from combine_jax.runtime import multidim_options
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    assert multidim_options.IMPACT_METHODS == IMPACT_METHODS
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    base = ['multidim', 'model.root', '--redefineSignalPOIs', 'r', '-t', '-1', '--setParameters', 'r=1']
    config = request(parser.parse_args(base+['--algo', 'batch-impacts', '-P', 'lumi,bkg', '--backend', 'gpu']))
    assert config['impact_method'] == 'batched' and config['impact_method_default'] and config['impact_batch'] == 16
    # auto is profile where batched does not apply; an explicit method is not a default.
    for extra in (['--algo', 'singles'], ['--algo', 'grid', '--setParameterRanges', 'r=0,2']):
        config = request(parser.parse_args(base+extra))
        assert config['impact_method'] == 'profile' and config['impact_method_default']
    # Profiled RooMultiPdf choices are batched too, and every method accepts them.
    discrete = ['--algo', 'impact', '-P', 'lumi', '--discrete-policy', 'profile']
    assert request(parser.parse_args(base+discrete))['impact_method'] == 'batched'
    for method in ('hesse', 'profile'):
        assert request(parser.parse_args(base+discrete+['--impact-method', method]))['impact_method'] == method
    # Shared-shape profiling and the native discrete-profiling minimizer settings.
    native = ['--X-rtd', 'MINIMIZER_freezeDisassociatedParams', '--X-rtd', 'MINIMIZER_multiMin_hideConstants',
              '--X-rtd', 'MINIMIZER_multiMin_maskConstraints', '--X-rtd', 'MINIMIZER_multiMin_maskChannels=2',
              '--X-rtd', 'REMOVE_CONSTANT_ZERO_POINT=1']
    config = request(parser.parse_args(base+discrete+native+['--jax-discrete-mode', 'native-batched']))
    assert config['discrete_profile_mode'] == 'native_batched'
    assert config['runtime_definitions'] == {'REMOVE_CONSTANT_ZERO_POINT': 1}
    assert config['discrete_definitions']['MINIMIZER_multiMin_maskChannels'] == 2
    assert request(parser.parse_args(base+discrete))['discrete_profile_mode'] == 'independent'
    config = request(parser.parse_args(base+discrete+['--jax-static-memory-limit-gib', '16']))
    assert config['static_guard_gib'] == 16. and request(parser.parse_args(base+discrete))['static_guard_gib'] == 8.
    for extra, message in [(['--jax-discrete-mode', 'native-batched', '--discrete-policy', 'fixed'],
                            'requires --discrete-policy profile'),
                           (discrete+['--X-rtd', 'MINIMIZER_skipDiscreteIterations'], 'keeps the RooMultiPdf choices fixed'),
                           (discrete+['--X-rtd', 'MINIMIZER_multiMin_maskChannels=1'], 'Unsupported')]:
        with pytest.raises(ValueError, match=message):
            request(parser.parse_args(base+['--algo', 'impact', '-P', 'lumi']+extra))
    with pytest.raises(SystemExit):
        parser.parse_args(base+discrete+['--jax-static-memory-limit-gib', '17'])
    # Up to 16 GiB on CPU too: the RooMultiPdf couplings cards compile 8.1-8.6 GiB executables there.
    config = request(parser.parse_args(base+discrete+['--jax-static-memory-limit-gib', '12', '--backend', 'cpu']))
    assert config['static_guard_gib'] == 12. and config['backend'] == 'cpu'
    config = request(parser.parse_args(base+['--algo', 'impact', '-P', 'lumi', '--impact-method', 'profile']))
    assert config['impact_method'] == 'profile' and not config['impact_method_default']
    assert request(parser.parse_args(base+['--algo', 'impact', '-P', 'lumi', '--backend', 'cpu']))['impact_batch'] == 1
    config = request(parser.parse_args(base+['--algo', 'batch-impacts', '-P', 'lumi,bkg',
                                              '--impact-method', 'batched', '--impact-batch', '32']))
    assert config['impact_method'] == 'batched' and config['impact_batch'] == 32
    assert request(parser.parse_args(base+['--algo', 'singles', '--impact-method', 'batched']))['impact_method'] == 'batched'
    assert request(parser.parse_args(base+['--algo', 'impact', '-P', 'lumi', '--impact-method', 'hesse']))['impact_method'] == 'hesse'
    for extra, message in [(['--algo', 'singles', '--impact-method', 'hesse'], 'applies to impacts'),
                           (['--algo', 'grid', '--setParameterRanges', 'r=0,2', '--impact-method', 'batched'],
                            'applies to impacts and singles'),
                           (['--algo', 'impact', '-P', 'lumi', '--impact-batch', '0'], 'must be positive')]:
        with pytest.raises(ValueError, match=message):
            request(parser.parse_args(base+extra))


def test_global_restarts_option():
    import argparse
    from combine_jax.runtime import multidim_fit
    from combine_jax.runtime.multidim_options import MAX_GLOBAL_RESTARTS, add_multidim_command, request
    assert MAX_GLOBAL_RESTARTS == multidim_fit.MAX_GLOBAL_RESTARTS
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    base = ['multidim', 'model.root', '--redefineSignalPOIs', 'r', '-t', '-1', '--setParameters', 'r=1']
    assert request(parser.parse_args(base))['global_restarts'] == 3
    assert request(parser.parse_args(base+['--jax-global-restarts', '0']))['global_restarts'] == 0
    with pytest.raises(ValueError, match='must not be negative'):
        request(parser.parse_args(base+['--jax-global-restarts', '-1']))


def test_default_falls_back_to_profile_without_covariance():
    from combine_jax.runtime.multidim_fit import resolve_impact_method

    class Driver:
        def __init__(self, valid):
            self.valid, self.conditional = valid, []

        def global_covariance(self, saddle_free=False):
            assert saddle_free  # the default may seed lanes from a saddle-free covariance
            if not self.valid:
                raise RuntimeError('Global Hessian is not a valid covariance: not positive definite')

        def ensure_conditional(self, count):
            self.conditional.append(count)

    default = dict(impact_method='batched', impact_method_default=True)
    assert resolve_impact_method(Driver(True), default) == ('batched', None)
    driver = Driver(False)
    method, reason = resolve_impact_method(driver, default)
    assert method == 'profile' and 'not positive definite' in reason and driver.conditional == [1]
    # An explicit batched request is never replaced; the error then reaches the user.
    explicit = dict(impact_method='batched', impact_method_default=False)
    assert resolve_impact_method(Driver(False), explicit) == ('batched', None)
    assert resolve_impact_method(Driver(False), dict(impact_method='hesse')) == ('hesse', None)


def stuck(model, groups=(), shift=2.):
    """A driver whose global fit stopped short of the minimum: r is ``shift`` sigma off its best fit."""
    fitted = driver(model, groups=groups)
    truth = np.asarray(fitted.global_point), fitted.global_value
    objective = fitted.executables['objective']
    # The fit's NLL and the objective agree, so a hand-placed point is a faithful stuck fit.
    assert abs(float(objective(fitted.global_point, fitted.arrays))-fitted.global_value) < 1e-6
    sigma = sigmas(fitted)['r']
    fitted.global_point = fitted.global_point.at[fitted.names.index('r')].add(shift*sigma)
    fitted.global_value = float(objective(fitted.global_point, fitted.arrays))
    fitted._curvature = fitted.curvature_record = fitted._curvature_failure = fitted._saddle_free = None
    assert fitted.global_value > truth[1]+1.5
    return fitted, truth, sigma


def test_a_global_fit_restarts_from_another_point(counting):
    model, names, _ = counting
    fitted = driver(model)
    point, value = np.asarray(fitted.global_point), fitted.global_value
    sigma = sigmas(fitted)
    start = fitted.global_point
    for name in names[:3]:
        start = start.at[fitted.names.index(name)].add(1.5*sigma[name])
    record = fitted.global_minimum(start=start)
    assert record['restart'] and record['status'] == 0 and abs(fitted.global_value-value) < 1e-4
    for name in names:
        i = fitted.names.index(name)
        assert abs(float(fitted.global_point[i])-point[i]) <= .02*sigma[name]
    with pytest.raises(ValueError, match='full parameter vector'):
        fitted.global_minimum(start=start[:-1])
    frozen = sorted(set(range(len(fitted.names)))-{int(i) for i in fit_coordinates(fitted.info)['free_indices']})
    if frozen:
        with pytest.raises(ValueError, match='frozen'):
            fitted.global_minimum(start=start.at[frozen[0]].add(1.))


def test_algo_none_writes_the_global_fit_as_the_best_fit_row(counting):
    from combine_jax.methods.multidim import scan
    model, _, _ = counting
    fitted = driver(model, groups=[])
    # --algo none: scan() with no points, as the MultiDimFit runtime calls it.
    (row,) = scan(fitted, ['r'], [], nll0=0.)
    assert row['parameters'] == {'r': float(fitted.global_point[fitted.names.index('r')])}
    assert (row['deltaNLL'], row['quantile']) == (0., -1.)
    assert row['nll'] == fitted.global_value-fitted.initial_nll


def test_a_stuck_global_fit_restarts_before_any_result(counting):
    from combine_jax.methods.multidim import BelowGlobalMinimum, scan
    from combine_jax.runtime.multidim_fit import with_global_restarts
    model, names, exact = counting

    def check(report, fitted, truth, sigma):
        (restart,) = report['global_restarts']
        assert restart['global_value'] < restart['previous_global_value']-1.5
        assert abs(restart['pois']['r']['restarted']-truth[0][fitted.names.index('r')]) <= .02*sigma
        assert abs(fitted.global_value-truth[1]) < 1e-4
        assert report['global_values']['r'] == restart['pois']['r']['restarted']

    # Grid scan: the first point below the stuck fit triggers the restart, then every deltaNLL is >= 0.
    fitted, truth, sigma = stuck(model, groups=[('r',)])
    centre = float(truth[0][fitted.names.index('r')])
    points = [{'r': centre+k*sigma} for k in (-1, 0, 1)]
    with pytest.raises(BelowGlobalMinimum) as caught:
        scan(fitted, ['r'], points, nll0=0.)
    assert caught.value.values.shape == fitted.global_point.shape
    report = {}
    rows = with_global_restarts(fitted, lambda: scan(fitted, ['r'], points, nll0=0.), ['r'], report)
    check(report, fitted, truth, sigma)
    reference = driver(model, groups=[('r',)])
    expected = scan(reference, ['r'], points, nll0=0.)
    assert min(row['deltaNLL'] for row in rows[1:]) > -1e-4
    np.testing.assert_allclose([row['deltaNLL'] for row in rows[1:]],
                               [row['deltaNLL'] for row in expected[1:]], atol=2e-4)

    # Batched impacts: the lowest lane restarts the global fit; the impacts then match the exact ones.
    fitted, truth, sigma = stuck(model)
    report = {}
    result = with_global_restarts(fitted, lambda: batched_impacts(fitted, 'r', names, nll0=0., batch_size=4),
                                  ['r'], report)
    check(report, fitted, truth, sigma)
    assert report['global_restarts'][0]['trigger']['status'] == 'below_global_minimum'
    widths = sigmas(fitted)
    for name in names:
        np.testing.assert_allclose(ends(result, name), ends(exact, name), atol=1e-3*widths[name])
        np.testing.assert_allclose(poi_values(result, name), poi_values(exact, name), atol=.02*widths['r'])

    # Sequential profile impacts stop at the first conditional fit below the stuck one.
    fitted, truth, sigma = stuck(model, groups=[('r',)])
    report = {}
    result = with_global_restarts(fitted, lambda: impacts(fitted, 'r', ['r'], nll0=0.), ['r'], report)
    check(report, fitted, truth, sigma)
    np.testing.assert_allclose(ends(result, 'r'), ends(exact, 'r'), atol=1e-3*sigma)

    # The number of restarts is capped; past it the error reaches the user.
    class Lowering:
        """Every run finds a lower point, and every restart lowers the global fit by 1."""
        names, global_point, global_value = ['r'], np.zeros(1), 0.

        def global_minimum(self, start):
            self.global_value -= 1.

    lowering, report = Lowering(), {}

    def below():
        raise BelowGlobalMinimum(dict(value=lowering.global_value-1.), np.zeros(1))
    with pytest.raises(BelowGlobalMinimum, match='improves global baseline'):
        with_global_restarts(lowering, below, ['r'], report, max_restarts=2)
    assert len(report['global_restarts']) == 2


def test_an_unresolved_side_reports_the_range_edge_and_the_rest_continue(counting):
    """As Combine's robust search, a side whose search fails reports the range edge (HIG-21-012:
    r's lower side reaches yields that make the NLL NaN); the other parameters are unaffected."""
    from combine_jax.methods.multidim import profile_impact
    model, names, exact = counting
    fitted = driver(model, 'exact_hessian', [('r',)])
    fitted.global_minimum()
    i = fitted.names.index('r')
    center = float(fitted.global_point[i])
    original = fitted.profile

    def failing(fixed, *args, **kwargs):
        if 'r' in fixed and fixed['r'] < center:
            raise RuntimeError('Nonconverged MultiDimFit profile: stand-in for a NaN start')
        return original(fixed, *args, **kwargs)
    fitted.profile = failing
    result = profile_impact(fitted, 'r', 'r', nll0=0.)
    interval = result['interval']
    assert interval['lower']['status'] == 'unresolved' and 'stand-in' in interval['lower']['reason']
    assert interval['lower']['value'] == float(fitted.info.arrays['lower'][i])
    assert interval['upper']['status'] == 'crossing'
    np.testing.assert_allclose(interval['upper']['value'], ends(exact, 'r')[1], rtol=1e-4)
    # Every failed fit belongs to the abandoned search, so the run still counts as converged.
    assert all(r['status'] == 0 or r.get('unresolved_search') == 'r' for r in fitted.records)
    # The POI's rows: the global value, the range edge, the upper crossing.
    assert [row['parameters']['r'] for row in result['rows']][:2] == [center, interval['lower']['value']]
    # Another parameter's impact is untouched by the failing POI probes.
    other = [n for n in names if n != 'r'][0]
    fitted.profile = original
    again = profile_impact(fitted, 'r', other, nll0=0.)
    assert {again['interval'][s]['status'] for s in ('lower', 'upper')} <= {'crossing', 'bound_truncated', 'at_bound'}


def test_impact_rows_write_a_constant_poi(counting_path):
    """--floatOtherPOIs 0: the model holds r constant; every method writes it at its value."""
    with open_workspace(counting_path) as workspace:
        workspace.var('r').setVal(1.3)
        workspace.var('r').setConstant(True)
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    fitted = driver(model, groups=[('lumi',)])
    assert 'r' not in fitted.names
    with pytest.raises(ValueError, match='Not a model parameter: r'):
        impacts(fitted, 'r', ['lumi'], nll0=0.)
    fitted.constants = {'r': 1.3}
    for run in (impacts, batched_impacts, hesse_impacts):
        rows = run(fitted, 'r', ['lumi'], nll0=0.)['lumi']['rows']
        assert [row['parameters']['r'] for row in rows] == [1.3]*3
        assert rows[1]['parameters']['lumi'] < rows[0]['parameters']['lumi'] < rows[2]['parameters']['lumi']


def test_without_global_restarts_points_below_the_global_fit_are_written(counting):
    """--jax-global-restarts 0, Combine's behaviour: no restart; the point is written as it is and listed."""
    from combine_jax.methods.multidim import scan
    from combine_jax.runtime.multidim_fit import with_global_restarts
    model, names, _ = counting
    fitted, truth, sigma = stuck(model, groups=[('r',)])
    centre = float(truth[0][fitted.names.index('r')])
    points = [{'r': centre+k*sigma} for k in (-1, 0, 1)]
    value, report = fitted.global_value, {}
    rows = with_global_restarts(fitted, lambda: scan(fitted, ['r'], points, nll0=0.), ['r'], report, max_restarts=0)
    assert report['global_restarts'] == [] and fitted.global_value == value and len(rows) == 4
    below = report['below_global_minimum']
    assert [b['fixed'] for b in below] == [p for p, row in zip(points, rows[1:]) if row['deltaNLL'] < -.01]
    assert below and all(b['delta_nll'] < -.01 for b in below)
    # Batched impacts: the lanes below are listed and their parameters redone sequentially, as written.
    fitted, *_ = stuck(model)
    report = {}
    result = with_global_restarts(fitted, lambda: batched_impacts(fitted, 'r', names, nll0=0., batch_size=4),
                                  ['r'], report, max_restarts=0)
    assert result.keys() == set(names) and report['global_restarts'] == []
    assert report['below_global_minimum'] and all(b['delta_nll'] < -.01 for b in report['below_global_minimum'])
