"""A conditional fit at other RooMultiPdf choices restarts the global fit from a smaller improvement."""
from types import SimpleNamespace

import numpy as np

from combine_jax.methods.multidim import below_global_allowance


def test_allowance_is_the_discrete_tolerance_at_other_choices():
    driver = SimpleNamespace(global_indices=np.array([0, 1]), discrete_tolerance=.001)
    assert below_global_allowance(driver, dict(discrete_indices=[0, 1])) == .01
    assert below_global_allowance(driver, dict(discrete_indices=[1, 1])) == .001
    assert below_global_allowance(driver, {}) == .01
    assert below_global_allowance(SimpleNamespace(), dict(discrete_indices=[1])) == .01


def test_lane_coordinates_and_restrict():
    import jax.numpy as jnp
    from combine_jax.tensor.discrete_fit import lane_coordinates, restrict
    # Channel 0 holds categories 0 and 1, channel 1 category 2; alternatives of 1-3 parameters.
    membership = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
    table = np.zeros((3, 2, 8), dtype=bool)
    table[0, 0, :1] = table[0, 1, 1:3] = table[1, 0, 3] = table[2, 1, 4:7] = True
    assert lane_coordinates(membership, table, [0, 0, 1]) == 3
    assert lane_coordinates(membership, table, [0, 2]) == 3
    assert lane_coordinates(membership, table, [-1]) == 6
    c = dict(free_indices=jnp.array([0, 2, 5, 7]), scale=jnp.arange(4.), reference=jnp.zeros(8), edm_target=1.)
    small = restrict(c, jnp.zeros(8, bool).at[5].set(True), 2)
    assert small['free_indices'].tolist() == [5, 0] and small['scale'].tolist() == [2., 0.]
    assert small['reference'].shape == (8,) and small['edm_target'] == 1.


def test_progress_with_a_cache_reports_finished_fits():
    from combine_jax.progress_display import per_fit, progress_every
    from combine_jax.tensor.progress import fit_finished, sink
    args = SimpleNamespace(show_progress='summary', save_fit_path=None, progress_every=10, cache_dir='cache')
    assert progress_every(args) == 0 and per_fit(args)
    args.save_fit_path = 'path.npz'  # needs the iterations
    assert progress_every(args) == 10 and not per_fit(args)
    records = []
    with sink(records.append):
        fit = dict(iteration=3, value=1., corrected_estimated_edm=1e-5, status=0)
        fit_finished(fit, dict(progress_every=10, max_iterations=5, edm_tolerance=1e-4))
        fit_finished(fit, dict(progress_every=0, max_iterations=5, edm_tolerance=1e-4))
    assert len(records) == 1 and records[0]['final'] and records[0]['iteration'] == 3
