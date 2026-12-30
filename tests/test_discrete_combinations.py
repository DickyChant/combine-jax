"""--cminRunAllDiscreteCombinations: full fits of the RooMultiPdf combinations, as multipleMinimize."""
import itertools

import jax
import numpy as np
import pytest

from combine_jax.tensor.discrete_combinations import combination_passes
from combine_jax.tensor.limit_profile import LimitProfiler
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)
from test_impact_methods_discrete import multipdf_model

jax.config.update('jax_enable_x64', True)


def test_the_passes_follow_combine():
    numbers, starts, offsets = combination_passes([2, 3])
    rows = [(int(n), tuple(map(int, o))) for n, o in zip(numbers, offsets)]
    single = [(0, 0), (1, 0), (0, 1), (0, 2)]
    # generateCombinations: the first index runs fastest; passes 1 and 2 skip the best combination.
    every = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    assert rows == [(0, o) for o in single]+[(1, o) for o in single[1:]]+[(2, o) for o in every[1:]]
    assert [int(n) for n, s in zip(numbers, starts) if s] == [0, 1, 2]
    # One index: pass 0 is already every combination.
    assert set(combination_passes([4])[0].tolist()) == {0}
    with pytest.raises(ValueError, match='combinations'):
        combination_passes([10]*8)


def test_all_combinations_reach_the_lowest_fixed_index_fit(multipdf_path):
    model = multipdf_model(multipdf_path)
    fits = {}
    for index in range(2):
        fixed = MultiDimProfiler(multipdf_model(multipdf_path, index), conditional_parameters=[('r',)])
        fixed.global_minimum()
        fits[index] = fixed.global_value, {r: fixed.profile({'r': r})[1]['value'] for r in (.5, 5.)}
    driver = MultiDimProfiler(model, conditional_parameters=[('r',)], all_discrete_combinations=True)
    record = driver.global_minimum()
    best = min(fits, key=lambda i: fits[i][0])
    assert driver.discrete_driver == 'all_combinations' and record['discrete_indices'] == [best]
    assert record['value'] == pytest.approx(fits[best][0], abs=2e-4)
    assert record['short_fits'] == 0 and record['continuous_fits'] == 3 and record['candidate_failures'] == 0
    for r in (.5, 5.):
        assert driver.profile({'r': r})[1]['value'] == pytest.approx(min(f[1][r] for f in fits.values()), abs=2e-4)


def test_all_combinations_in_limits(multipdf_path):
    model = multipdf_model(multipdf_path)
    short, every = (LimitProfiler(model, 'r', all_discrete_combinations=a) for a in (False, True))
    assert every.global_minimum() == pytest.approx(short.global_minimum(), abs=2e-4)
    assert every(1.) == pytest.approx(short(1.), abs=2e-4)
