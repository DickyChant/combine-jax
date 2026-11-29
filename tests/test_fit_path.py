"""Fit-path records: read-only parameter snapshots, save/load, summary and plot."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax import fit_path
from combine_jax.tensor import progress
from combine_jax.tensor.optimize import make_bfgs


def rosenbrock(x, _):
    return 100.*jnp.sum((x[1:]-x[:-1]**2)**2)+jnp.sum((1.-x[:-1])**2)


def arguments(start, n=4):
    return jnp.full(n, start), {}, jnp.full(n, -5.), jnp.full(n, 5.)


def physical(x, _):
    return 2.*x+1.


def record(function, *args, names=None):
    path = fit_path.FitPath(names)
    with progress.sink(path.update):
        result = jax.device_get(jax.block_until_ready(function(*args)))
    return result, path


def test_parameter_records_leave_the_fit_unchanged(tmp_path):
    plain = jax.device_get(jax.jit(make_bfgs(rosenbrock, stopping_criterion='edm', progress_every=5))(*arguments(-1.2)))
    fn = jax.jit(make_bfgs(rosenbrock, stopping_criterion='edm', progress_every=5, progress_parameters=physical))
    result, path = record(fn, *arguments(-1.2), names=['a', 'b', 'c', 'd'])
    for name in ('x', 'value', 'iteration', 'status'):
        np.testing.assert_array_equal(result[name], plain[name])
    path.save(tmp_path/'path.npz')
    [fit] = fit_path.load(tmp_path/'path.npz')
    assert fit['iteration'][-1] == result['iteration'] and fit['value'][-1] == result['value']
    np.testing.assert_array_equal(fit['parameters'][-1], 2.*result['x']+1.)
    np.testing.assert_array_equal(fit['parameters'][0], 2.*np.full(4, -1.2)+1.)
    assert list(fit['parameter_names']) == ['a', 'b', 'c', 'd']
    assert fit['final'][-1] and fit['status'][-1] == 0
    text = fit_path.summary([fit])
    assert 'converged' in text and 'a ' in text


def test_batched_fits_become_one_fit_per_lane(tmp_path):
    fn = make_bfgs(rosenbrock, stopping_criterion='edm', progress_every=5, progress_parameters=physical)
    starts = jnp.array([-1.2, 0., 2.])
    result, path = record(jax.jit(jax.vmap(lambda s: fn(*arguments(s)))), starts)
    path.save(tmp_path/'batch.npz')
    fits = fit_path.load(tmp_path/'batch.npz')
    assert [f['index'] for f in fits] == [0, 1, 2]
    for lane, fit in enumerate(fits):
        assert fit['iteration'][-1] == result['iteration'][lane]
        np.testing.assert_array_equal(fit['parameters'][-1], 2.*result['x'][lane]+1.)


def test_new_fit_starts_on_restart_and_forwarding_drops_parameters():
    forwarded = []
    path = fit_path.FitPath(forward=forwarded.append)
    base = dict(value=1., edm=1., max_gradient=1., directional_edm=0., repairs=0, validating=False,
                final=False, status=-1, tolerance=1e-4, task='scan')
    for iteration, start in ((0, True), (10, False), (0, True), (5, False)):
        path.update(dict(base, iteration=iteration, start=start, parameters=np.zeros(2)))
    assert [row[0] for row in path.rows] == [0, 0, 1, 1]
    assert all('parameters' not in r for r in forwarded) and len(forwarded) == 4


def test_records_without_parameters_still_save(tmp_path):
    fn = jax.jit(make_bfgs(rosenbrock, stopping_criterion='edm', progress_every=5))
    _, path = record(fn, *arguments(-1.2))
    path.save(tmp_path/'scalars.npz')
    [fit] = fit_path.load(tmp_path/'scalars.npz')
    assert 'parameters' not in fit and fit_path.moved(fit, 3) == []


def test_progress_parameters_must_be_callable():
    with pytest.raises(ValueError, match='progress_parameters'):
        make_bfgs(rosenbrock, progress_parameters=1)


def test_plot_writes_a_figure(tmp_path):
    pytest.importorskip('matplotlib')
    fn = jax.jit(make_bfgs(rosenbrock, stopping_criterion='edm', progress_every=3, progress_parameters=physical))
    _, path = record(fn, *arguments(-1.2))
    path.save(tmp_path/'path.npz')
    fit_path.main(['plot', str(tmp_path/'path.npz'), str(tmp_path/'path.npz'), '-o', str(tmp_path/'path.png')])
    assert (tmp_path/'path.png').stat().st_size > 0


def test_moved_ranks_relative_change():
    # The third parameter swings to 9 and back: a transient, ranked last.
    fit = dict(parameters=np.array([[1e5, 1., 0., 0.], [1.001e5, .5, .2, 9.], [1.002e5, 0., .5, 0.]]))
    assert fit_path.moved(fit, 4) == [1, 2, 0]
