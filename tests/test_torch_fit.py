"""Experimental PyTorch fits: analytic Gaussians, and imported cards against the JAX fit."""
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from combine_jax.graph import Parameter
from combine_jax.root_io import open_workspace
from combine_jax.tensor.bundle import TensorBundle
from combine_jax.tensor.model import from_workspace, make_model_function
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.parameter_info import attach_parameter_info, pack_parameter_info
from combine_jax.tensor.torch_fit import make_external, to_internal, torch_fit

INF = np.inf
LOWER = np.array([-10., -INF, -5., -INF])
UPPER = np.array([10., INF, INF, 8.])
CENTER = np.array([1.5, -2., 3., -1.])


def correlated(n, seed=3):
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n, n))
    covariance = factors@factors.T+n*np.eye(n)
    return covariance/np.max(np.diag(covariance))*4.


def gaussian(center, covariance, lower, upper):
    """A model bundle with only parameter metadata, and its Gaussian PyTorch NLL."""
    names = [f'p{i}' for i in range(len(center))]
    start = np.clip(np.zeros(len(names)), lower, upper)
    info = pack_parameter_info([Parameter(n, float(s), float(lo), float(hi), 1., 'nuisance')
                                for n, s, lo, hi in zip(names, start, lower, upper)])
    base = TensorBundle(dict(schema='combine-jax.tensor.v1', parameter_names=names),
                        dict(scalars__parameter_initial=start, scalars__parameter_fixed=np.zeros(len(names), bool)))
    inverse = torch.as_tensor(np.linalg.inv(covariance))
    mu = torch.as_tensor(np.asarray(center, dtype=np.float64))

    def nll(theta, arrays):
        delta = theta-mu
        return .5*delta@inverse@delta
    return attach_parameter_info(base, info), nll


def test_internal_coordinates_round_trip_with_finite_gradients():
    x = np.array([-9.5, 1e3, -4.9, 7.9])
    reference, scale = np.zeros(4), np.full(4, .5)
    u = to_internal(x, LOWER, UPPER, reference, scale)
    external = make_external(LOWER, UPPER, reference, scale)
    point = torch.tensor(u, requires_grad=True)
    values = external(point)
    np.testing.assert_allclose(values.detach().numpy(), x, rtol=1e-12, atol=1e-12)
    gradient = torch.autograd.grad(values.sum(), point)[0]
    assert torch.isfinite(gradient).all() and (gradient != 0).all()


def test_gaussian_fit_recovers_center_covariance_and_conditional_minimum():
    covariance = correlated(4)
    model, nll = gaussian(CENTER, covariance, LOWER, UPPER)
    fit = torch_fit(model, function=nll, arrays={})
    assert fit['status'] == 0 and fit['edm'] < 1e-4
    sigma = np.sqrt(np.diag(covariance))
    assert np.all(np.abs(fit['values']-CENTER) < .02*sigma)
    np.testing.assert_allclose(fit['covariance'], covariance, rtol=1e-9)
    np.testing.assert_allclose(fit['errors'], sigma, rtol=1e-9)
    fixed = torch_fit(model, function=nll, arrays={}, fixed={'p1': .5})
    others = [0, 2, 3]
    exact = CENTER[others]+covariance[others, 1]/covariance[1, 1]*(.5-CENTER[1])
    assert fixed['status'] == 0 and fixed['values'][1] == .5 and fixed['errors'][1] == 0.
    assert fixed['free_names'] == ['p0', 'p2', 'p3']
    assert np.all(np.abs(fixed['values'][others]-exact) < .02*sigma[others])


def test_gaussian_minimum_beyond_a_bound_stops_at_the_bound():
    covariance = np.diag([1., 4., 1., 1.])
    center = np.array([12., 0., 0., 0.])
    model, nll = gaussian(center, covariance, LOWER, UPPER)
    fit = torch_fit(model, function=nll, arrays={}, covariance=False)
    assert fit['status'] == 0 and 'covariance' not in fit
    assert 10.-1e-3 < fit['values'][0] <= 10.
    assert np.all(np.abs(fit['values'][1:]) < .02)


def compare_with_jax(model, *, fixed=None):
    """The PyTorch fit against the JAX profiler, on the same imported model."""
    import jax
    fixed = fixed or {}
    driver = MultiDimProfiler(model, conditional_parameters=[tuple(fixed)] if fixed else [])
    record = driver.global_minimum()
    point = np.asarray(driver.global_point)
    if fixed:
        point, record = driver.profile(fixed)
        point = np.asarray(point)
    fit = torch_fit(model, fixed=fixed)
    assert record['status'] == 0 and fit['status'] == 0 and fit['edm'] < 1e-4
    # Both stop with EDM below 1e-4: NLLs within 1e-4, points within ~0.03 sigma.
    assert abs(fit['nll']-float(record['value'])) < 1e-4
    free = [fit['names'].index(n) for n in fit['free_names']]
    errors = fit['errors'][free]
    assert np.all(np.abs(fit['values'][free]-point[free]) < .03*errors+1e-9)
    # The covariance is the inverse of the exact Hessian, as JAX computes it at the same point.
    arrays = jax.device_put(dict(model.arrays))
    hessian = np.asarray(jax.hessian(make_model_function(model))(fit['values'], arrays))[np.ix_(free, free)]
    np.testing.assert_allclose(fit['covariance'], np.linalg.inv(hessian), rtol=1e-8, atol=1e-12)
    return fit


def test_counting_card_matches_the_jax_fit(counting_path):
    with open_workspace(counting_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    fit = compare_with_jax(model)
    assert 'r' in fit['free_names']
    conditional = compare_with_jax(model, fixed={'r': 1.})
    assert conditional['values'][conditional['names'].index('r')] == 1.


@pytest.fixture(scope='module')
def shape_path(tmp_path_factory, root):
    """One channel with a shape systematic and Barlow-Beeston-lite bin statistics."""
    directory = tmp_path_factory.mktemp('torch_shapes')
    contents = dict(signal=[1., 3., 6., 4., 2., 1.], background=[40., 32., 25., 19., 14., 10.])
    contents['background_shapeUp'] = [b*(1+.05*i) for i, b in enumerate(contents['background'])]
    contents['background_shapeDown'] = [b*(1-.04*i) for i, b in enumerate(contents['background'])]
    contents['data_obs'] = [43., 36., 33., 22., 17., 10.]
    output = root.TFile.Open(str(directory/'shapes.root'), 'RECREATE')
    for name, values in contents.items():
        histogram = root.TH1D(name, '', len(values), 0., float(len(values)))
        for i, value in enumerate(values, 1):
            histogram.SetBinContent(i, value)
            histogram.SetBinError(i, 0. if name == 'data_obs' else .1*value**.5)
        histogram.Write()
    output.Close()
    (directory/'card.txt').write_text('\n'.join([
        'imax 1', 'jmax 1', 'kmax *', '-'*10, 'shapes * * shapes.root $PROCESS $PROCESS_$SYSTEMATIC', '-'*10,
        'bin bin1', 'observation -1', '-'*10,
        'bin bin1 bin1', 'process signal background', 'process 0 1', 'rate -1 -1', '-'*10,
        'lumi lnN 1.025 1.025', 'bkgnorm lnN - 1.08', 'shape shape - 1', '* autoMCStats 0', '']))
    subprocess.run(['text2workspace.py', 'card.txt', '-o', 'workspace.root'], cwd=directory, check=True,
                   capture_output=True)
    return directory/'workspace.root'


def test_shape_card_with_bin_statistics_matches_the_jax_fit(shape_path):
    with open_workspace(shape_path) as workspace:
        model = from_workspace(workspace, fit_policy='combine_v11_default')
    fit = compare_with_jax(model)
    assert {'r', 'shape', 'bkgnorm', 'lumi'} <= set(fit['free_names'])
    compare_with_jax(model, fixed={'r': 2.})
