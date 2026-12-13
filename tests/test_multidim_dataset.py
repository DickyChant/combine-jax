"""MultiDimFit on a selected dataset (-D), snapshots, native --X-rtd settings and ranked impacts."""
import argparse

import numpy as np
import pytest

from combine_jax.methods.multidim import default_impact_parameters, hesse_impacts, hesse_ranking
from combine_jax.root_io import open_workspace
from combine_jax.tensor.model import from_workspace
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.parameter_info import model_parameter_info

# The native settings of a published RooMultiPdf analysis's fixed-choice scan.
PUBLISHED = ['MINIMIZER_MaxCalls=9999999', 'MINIMIZER_analytic', 'FAST_VERTICAL_MORPH', 'OPTIMIZE_BOUNDS=0',
             'SIMNLL_GROUPCONSTRAINTS=10', 'CACHINGPDF_NOCLONE', 'MINIMIZER_skipDiscreteIterations',
             'MINIMIZER_freezeDisassociatedParams', 'MINIMIZER_multiMin_hideConstants',
             'MINIMIZER_multiMin_maskConstraints', 'MINIMIZER_multiMin_maskChannels=2']


@pytest.fixture(scope='module')
def parse():
    from combine_jax.runtime.multidim_options import add_multidim_command, request
    parser = argparse.ArgumentParser()
    add_multidim_command(parser.add_subparsers(dest='command'))
    return lambda words: request(parser.parse_args(['multidim', 'model.root', '--redefineSignalPOIs', 'kl']+words))


def test_selected_dataset_and_snapshot(parse):
    config = parse(['--algo', 'batch-impacts', '-D', 'toys/toy_asimov', '--snapshotName', 'MultiDimFit',
                    '--freezeWithAttributes', 'all'])
    # The POI starts from the snapshot: no --setParameters value is needed.
    assert config['run'] == 'selected' and not config['no_fit_asimov'] and config['signal_strength'] is None
    assert config['dataset'] == dict(name='toys/toy_asimov', kind='asimov', analysis='blind',
                                     observed_data_accessed=False, authorization='blinded Asimov')
    assert config['snapshot'] == 'MultiDimFit' and config['freeze_attributes'] == ['all']
    # batch-impacts without -P: the POI and every floating parameter, resolved after import.
    assert config['impact_parameters'] is None and config['impact_top'] is None
    generated = parse(['--algo', 'grid', '-t', '-1', '--setParameters', 'kl=1', '--setParameterRanges', 'kl=0,2'])
    assert generated['run'] == 'expected' and generated['dataset'] is None and generated['snapshot'] is None
    with pytest.raises(ValueError, match='prohibited for this blind analysis'):
        parse(['--algo', 'singles', '-D', 'data_obs'])
    observed = parse(['--algo', 'singles', '-D', 'data_obs', '--jax-analysis', 'hig23006'])
    assert observed['dataset']['kind'] == 'observed' and observed['dataset']['observed_data_accessed']
    published = parse(['-D', 'data_obs', '--jax-analysis', 'hig21012'])
    assert published['dataset']['authorization'] == 'SQ published HIG-21-012'
    from combine_jax.datasets import dataset_selection
    with pytest.raises(ValueError, match='prohibited for this blind analysis'):
        dataset_selection('data_obs', analysis='hig21012', kind='observed', parameter_names=('r_hhvv',))
    with pytest.raises(ValueError, match='not yet supported with -D'):
        parse(['--algo', 'singles', '-D', 'toys/toy_asimov', '--saveWorkspace'])


def test_native_runtime_definitions(parse):
    words = ['--algo', 'singles', '-D', 'toys/toy_asimov']
    config = parse(words+[w for d in PUBLISHED for w in ('--X-rtd', d)])
    # skipDiscreteIterations is Combine's fixed-choice setting.
    assert config['discrete_policy'] == 'fixed' and config['optimize_bounds'] is False
    assert config['native_definitions'] == dict(MINIMIZER_MaxCalls=9999999, MINIMIZER_analytic=1,
        FAST_VERTICAL_MORPH=1, OPTIMIZE_BOUNDS=0, SIMNLL_GROUPCONSTRAINTS=10, CACHINGPDF_NOCLONE=1,
        MINIMIZER_skipDiscreteIterations=1)
    assert config['discrete_definitions']['MINIMIZER_multiMin_maskChannels'] == 2
    assert config['runtime_definitions'] == {}
    assert parse(words)['optimize_bounds'] is True and parse(words)['discrete_policy'] == 'profile'
    for bad in ('MINIMIZER_MaxCalls=0', 'MINIMIZER_MaxCalls=many', 'OPTIMIZE_BOUNDS=2', 'FAST_VERTICAL_MORPH=2'):
        with pytest.raises(ValueError, match='Unsupported MultiDimFit runtime definition'):
            parse(words+['--X-rtd', bad])
    with pytest.raises(ValueError, match='keeps the RooMultiPdf choices fixed'):
        parse(words+['--discrete-policy', 'profile', '--X-rtd', 'MINIMIZER_skipDiscreteIterations'])


def test_parameter_lists_and_ranked_impacts(parse):
    base = ['--algo', 'batch-impacts', '-D', 'toys/toy_asimov']
    # -P may be repeated, as in Combine; long lists need not fit in one argument.
    assert parse(base+['-P', 'a,b', '-P', 'c'])['impact_parameters'] == ['a', 'b', 'c']
    with pytest.raises(ValueError, match='Distinct impact parameters'):
        parse(base+['-P', 'a,b', '-P', 'a'])
    with pytest.raises(ValueError, match='Empty -P'):
        parse(base+['-P', 'a,,b'])
    with pytest.raises(ValueError, match='Impact requires one nuisance'):
        parse(['--algo', 'impact', '-D', 'toys/toy_asimov'])
    config = parse(base+['--jax-impact-top', '5'])
    assert config['impact_top'] == 5 and config['impact_method'] == 'batched'
    assert parse(base+['--jax-impact-top', '5', '--impact-method', 'profile'])['impact_method'] == 'profile'
    for extra, message in [(['-P', 'a', '--jax-impact-top', '5'], 'without -P'),
                           (['--jax-impact-top', '5', '--impact-method', 'hesse'], 'ranks by Hesse'),
                           (['--jax-impact-top', '0'], 'must be positive')]:
        with pytest.raises(ValueError, match=message):
            parse(base+extra)
    with pytest.raises(ValueError, match='applies to batch-impacts'):
        parse(['--algo', 'singles', '-D', 'toys/toy_asimov', '--jax-impact-top', '5'])


def load(path, **options):
    with open_workspace(path) as workspace:
        return from_workspace(workspace, fit_policy='combine_v11_default', **options)


def test_optimize_bounds_zero_keeps_the_stored_nuisance_ranges(counting_path):
    removed = model_parameter_info(load(counting_path))
    kept = model_parameter_info(load(counting_path, optimize_bounds=False))
    optimized = removed.metadata['fit_policy']['nuisance_bounds_removed']
    assert optimized and kept.metadata['fit_policy']['nuisance_bounds_removed'] == []
    assert kept.metadata['fit_policy']['runtime_flags'] == dict(OPTIMIZE_BOUNDS=0, UNBOUND_GAUSSIANS=0)
    names = kept.metadata['names']
    for name in optimized:
        i = names.index(name)
        assert np.isinf(removed.arrays['lower'][i]) and np.isinf(removed.arrays['upper'][i])
        assert kept.arrays['lower'][i] == kept.arrays['stored_lower'][i] > -np.inf
        assert kept.arrays['upper'][i] == kept.arrays['stored_upper'][i] < np.inf
    np.testing.assert_array_equal(kept.arrays['initial'], removed.arrays['initial'])


def test_hesse_ranking_orders_every_floating_parameter(counting_path):
    driver = MultiDimProfiler(load(counting_path), conditional_parameters=[], edm_validation='estimated')
    driver.global_minimum()
    names = default_impact_parameters(driver, 'r')[0]
    assert names[0] == 'r' and len(names) == len(set(names)) > 2
    result, ranking = hesse_ranking(driver, 'r', names, nll0=0.)
    assert result.keys() == set(names) and sorted(r['parameter'] for r in ranking) == sorted(names[1:])
    shifts = [r['hesse_poi_shift'] for r in ranking]
    assert shifts == sorted(shifts, reverse=True) and shifts[0] > 0
    # The shift is the larger POI move of the two interval ends.
    reference = hesse_impacts(driver, 'r', names, nll0=0.)
    center = float(np.asarray(driver.global_point)[driver.names.index('r')])
    for entry in ranking:
        rows = reference[entry['parameter']]['rows']
        assert entry['hesse_poi_shift'] == pytest.approx(
            max(abs(rows[k]['parameters']['r']-center) for k in (1, 2)), rel=1e-12)
    with pytest.raises(ValueError, match='not floating'):
        default_impact_parameters(driver, 'not_a_parameter')


def test_hessian_column_batches_give_the_same_covariance(counting_path, monkeypatch):
    from combine_jax.tensor.parameter_info import fit_coordinates
    from combine_jax.tensor.profile_compiler import ProfileCompiler
    model = load(counting_path)

    def covariance(width):
        driver = MultiDimProfiler(model, conditional_parameters=[], edm_validation='estimated',
                                  hessian_batch_size=width)
        driver.global_minimum()
        return driver, np.asarray(driver.global_covariance()['covariance'])
    single, one = covariance(1)
    count = len(fit_coordinates(single.info)['free_indices'])
    assert count >= 3 and single.curvature_record['column_batch_size'] == 1
    # A width that does not divide the column count pads the last batch.
    driver, wide = covariance(count-1)
    assert driver.curvature_record['column_batch_size'] == count-1
    np.testing.assert_allclose(wide, one, rtol=1e-10, atol=1e-14)
    # Above the static memory guard, the width halves until the executable fits.
    original = ProfileCompiler._compile

    def guarded(self, function, arguments, name, limit):
        if name.startswith('curvature_columns') and int(name.rsplit('columns', 1)[1]) > 2:
            raise MemoryError('static guard')
        return original(self, function, arguments, name, limit)
    monkeypatch.setattr(ProfileCompiler, '_compile', guarded)
    driver, halved = covariance(64)
    assert driver.hessian_batch_size == driver.curvature_record['column_batch_size'] <= 2
    np.testing.assert_allclose(halved, one, rtol=1e-10, atol=1e-14)
    with pytest.raises(ValueError, match='positive integer'):
        MultiDimProfiler(model, conditional_parameters=[], hessian_batch_size=0)


def test_hessian_batch_option(parse):
    base = ['--algo', 'batch-impacts', '-D', 'toys/toy_asimov']
    assert parse(base+['--backend', 'gpu'])['hessian_batch'] == 16
    assert parse(base+['--backend', 'cpu'])['hessian_batch'] == 1
    # --backend auto (the default): set once the controller knows the device.
    assert parse(base)['hessian_batch'] is None and parse(base)['backend'] == 'auto'
    assert parse(base+['--jax-hessian-batch', '4'])['hessian_batch'] == 4
    with pytest.raises(ValueError, match='--jax-hessian-batch must be positive'):
        parse(base+['--jax-hessian-batch', '0'])


def test_failed_covariance_reports_its_diagnosis(counting_path, monkeypatch):
    import jax.numpy as jnp
    from combine_jax.tensor import batched_impacts
    from combine_jax.tensor.parameter_info import fit_coordinates
    original = batched_impacts.make_global_curvature

    def flat_first(function, **options):
        curvature = original(function, **options)

        def broken(point, free, arrays):  # the first free parameter has no curvature
            result = curvature(point, free, arrays)
            h = result['hessian'].at[0, :].set(0.).at[:, 0].set(0.)
            return dict(result, hessian=h, status=jnp.int32(4))
        return broken
    monkeypatch.setattr(batched_impacts, 'make_global_curvature', flat_first)
    driver = MultiDimProfiler(load(counting_path), conditional_parameters=[], edm_validation='estimated',
                              hessian_batch_size=2)
    driver.global_minimum()
    first = driver.names[int(fit_coordinates(driver.info)['free_indices'][0])]
    with pytest.raises(RuntimeError, match='nonpositive_curvature; 1 nonpositive of .* scaled eigenvalues, '
                                           '1 nonpositive diagonal entries; smallest 0 along '+first):
        driver.global_covariance()
    diagnosis = driver.curvature_record['diagnostics']
    assert diagnosis['nonpositive_diagonal'] == {first: 0.} and diagnosis['nonpositive_eigenvalues'] == 1
    assert diagnosis['smallest'][0]['eigenvalue'] == 0. and diagnosis['smallest'][1]['eigenvalue'] > 0
    assert abs(diagnosis['smallest'][0]['parameters'][first]) == pytest.approx(1.)
    # The failure is remembered: neither call recomputes the Hessian.
    record = driver.curvature_record
    with pytest.raises(RuntimeError, match='nonpositive_curvature; 1 nonpositive'):
        driver.global_covariance()
    flat = driver.global_covariance(saddle_free=True)
    assert driver.curvature_record is record and flat['saddle_free'] and record['saddle_free'] == {'replaced_eigenvalues': 1}
    # The flat direction gets the floor curvature n eps max|lambda| and decouples; the others keep
    # the exact covariance conditional on the first parameter.
    monkeypatch.undo()
    exact = MultiDimProfiler(load(counting_path), conditional_parameters=[], edm_validation='estimated')
    exact.global_minimum()
    c = np.asarray(exact.global_covariance()['covariance'])
    covariance = np.asarray(flat['covariance'])
    scale = np.asarray(fit_coordinates(driver.info)['scale'])
    floor = len(scale)*np.finfo(float).eps*max(diagnosis['largest_eigenvalue'], 1.)
    assert covariance[0, 0] == pytest.approx(scale[0]**2/floor, rel=1e-6)
    assert np.all(np.abs(covariance[0, 1:]) <= 1e-9*np.sqrt(covariance[0, 0]*np.diag(covariance)[1:]))
    np.testing.assert_allclose(covariance[1:, 1:], c[1:, 1:]-np.outer(c[1:, 0], c[0, 1:])/c[0, 0],
                               rtol=1e-6, atol=1e-9*np.max(np.abs(c)))


def test_observed_data_need_an_explicit_opt_in(parse):
    # Without -t or -D Combine fits data_obs: combine-jax needs --jax-analysis unblinded for that.
    with pytest.raises(ValueError, match='--jax-analysis unblinded'):
        parse(['--algo', 'singles'])
    config = parse(['--algo', 'singles', '--jax-analysis', 'unblinded'])
    assert config['dataset'] == dict(name='data_obs', kind='observed', analysis='unblinded',
                                     observed_data_accessed=True, authorization='explicit --jax-analysis unblinded')
    assert config['run'] == 'selected' and config['toys'] is None
    assert parse(['-D', 'data_obs', '--jax-analysis', 'unblinded'])['dataset']['observed_data_accessed']
    assert parse(['--jax-analysis', 'hig23006'])['dataset']['name'] == 'data_obs'
    with pytest.raises(ValueError, match='prohibited for this blind analysis.*--jax-analysis unblinded'):
        parse(['-D', 'data_obs'])
    with pytest.raises(ValueError, match='at most one of -t -1'):
        parse(['-t', '-1', '-D', 'toys/toy_asimov'])
    # The opt-in leaves the blind-analysis refusal as it is.
    from combine_jax.datasets import dataset_selection
    with pytest.raises(ValueError, match='prohibited for this blind analysis'):
        dataset_selection('data_obs', analysis='blind', kind='observed')
    assert not dataset_selection('toy', analysis='unblinded', kind='asimov')['observed_data_accessed']
