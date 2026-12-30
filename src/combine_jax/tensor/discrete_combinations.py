"""--cminRunAllDiscreteCombinations: RooMultiPdf choices by full fits of their combinations.

CascadeMinimizer::minimize without its short combinations (CascadeMinimizer.cc, ``multipleMinimize``):
every choice gets a fit of all parameters, not of its own shape parameters alone. In three passes,
0: the combinations that change one index from the starting ones; with several indices, 1: those that
change one index from the best so far, dropping an alternative whose NLL is more than 5 above the
minimum; 2: every combination of the alternatives left. Then one more fit at the best choice.
"""
import itertools
import math

import numpy as np

# multipleMinimize's maxDeviation: pass 1 drops an alternative this far above the minimum.
MAXIMUM_DEVIATION = 5.
# Pass 2 fits every combination, so the product of the alternatives is bounded.
MAXIMUM_COMBINATIONS = 10000


def combination_passes(sizes):
    """The fits of the three passes, in Combine's order: (pass number, starts a pass, index offsets).

    The offsets count from the best indices when the pass starts (utils::reorderCombinations), modulo
    ``sizes``; passes 1 and 2 leave out the best combination itself, fitted already.
    """
    from .discrete_batch import orthogonal_offsets
    sizes = np.asarray(sizes, dtype=np.int64)
    total = math.prod(int(n) for n in sizes)
    if total > MAXIMUM_COMBINATIONS:
        raise ValueError(f'--cminRunAllDiscreteCombinations: {len(sizes)} RooMultiPdf indices have {total} '
                         f'combinations, above {MAXIMUM_COMBINATIONS}. Combine fits all it does not drop; the '
                         'default short combinations fit one index at a time')
    single = np.asarray(orthogonal_offsets(sizes, np.arange(len(sizes))), dtype=np.int32)
    passes = [single]
    if len(sizes) > 1:
        # utils::generateCombinations: the first index runs fastest.
        every = np.array([c[::-1] for c in itertools.product(*(range(int(n)) for n in sizes[::-1]))], dtype=np.int32)
        passes += [single[np.any(single != 0, axis=1)], every[np.any(every != 0, axis=1)]]
    return (np.concatenate([np.full(len(p), k, dtype=np.int32) for k, p in enumerate(passes)]),
            np.concatenate([np.arange(len(p)) == 0 for p in passes]), np.concatenate(passes))


def make_all_combinations_fit_function(model, *, discrete_tolerance=.001, _full_function=None,
                                       _channel_function=None, **fit_options):
    """Return ``fit(full_coordinates, short_coordinates, arrays)``, as ``make_discrete_fit_function``.

    The combinations are ranked by the full NLL of their fits with strategy 0, as multipleMinimize sets
    it, each from the starting parameters (the first of a pass from the best point so far). As in
    Combine a combination whose fit fails still ranks by the NLL it reached; ``candidate_failures``
    counts them and the last fit, with the nominal strategy, decides the status. The channel masks of
    MINIMIZER_multiMin_maskChannels do not enter: they change the cost of Combine's fits, not their NLL
    differences. ``discrete_tolerance`` has no role here, as in Combine: the passes run once.
    """
    import jax
    import jax.numpy as jnp
    from .discrete import active_parameters
    from .discrete_fit import COUNTERS, active_free, candidate_options, condition_shape_scales, recenter
    from .fitting import make_fit_function
    from .model import make_model_function
    from .profiling import PROFILE_FIELDS
    if 'discrete_profile' not in model.metadata:
        raise ValueError('Model lacks discrete profile maps')
    if 'covariance' in fit_options:
        raise ValueError('Discrete envelope does not define a covariance across index switches')
    full = (_full_function if _full_function is not None else
            make_model_function(model, binned_gradient='structural_sequential'))
    numbers, starts, offsets = combination_passes(model.arrays['discrete_profile__category_sizes'])

    def objective(theta, payload):
        return full(jnp.where(payload['active'], theta, payload['reference']), payload['arrays'])
    final_fit = make_fit_function(objective, covariance=False, free_mask=active_free, **fit_options)
    trial_fit = make_fit_function(objective, covariance=False, free_mask=active_free, **candidate_options(fit_options))

    def run(fitter, coordinates, arrays, indices):
        active = active_parameters(indices, arrays)
        result = fitter(coordinates, dict(arrays={**arrays, 'binned__discrete_indices': indices}, active=active,
                                          reference=coordinates['reference']))
        result['values'] = jnp.where(active, result['values'], coordinates['reference'])
        return {name: result[name] for name in PROFILE_FIELDS}

    def fit(coordinates, short_coordinates, arrays):
        coordinates = condition_shape_scales(coordinates, arrays)
        origin, sizes = coordinates['reference'], arrays['discrete_profile__category_sizes']
        first = arrays['binned__discrete_indices']
        categories = jnp.arange(len(sizes))
        width = arrays['discrete_profile__alternative_parameters'].shape[1]
        start = dict(anchor=first, indices=first, point=origin, value=jnp.float64(jnp.inf), fits=jnp.int32(0),
                     allowed=jnp.ones((len(sizes), width), dtype=bool), failures=jnp.int32(0), total=jnp.int32(0),
                     counts={name: jnp.int32(0) for name in COUNTERS})

        def combination(carry, item):
            number, begins, offset = item
            anchor = jnp.where(begins, carry['indices'], carry['anchor'])
            fits = jnp.where(begins, 0, carry['fits'])
            indices = ((anchor+offset) % sizes).astype(first.dtype)
            carry = dict(carry, anchor=anchor, fits=fits)

            def evaluate(c):
                result = run(trial_fit, recenter(coordinates, jnp.where(c['fits'] == 0, c['point'], origin)),
                             arrays, indices)
                value = jnp.where(jnp.isfinite(result['value']), result['value'], jnp.inf)
                better = value < c['value']
                best, best_indices = jnp.where(better, value, c['value']), jnp.where(better, indices, c['indices'])
                changed = indices != best_indices
                which = jnp.argmax(changed)
                drop = (number == 1) & (value > best+MAXIMUM_DEVIATION) & (jnp.sum(changed) == 1)
                failed = result['status'] != 0
                return dict(c, indices=best_indices, value=best,
                            point=jnp.where(better, result['values'], c['point']), fits=c['fits']+1,
                            allowed=c['allowed'].at[which, indices[which]].set(
                                c['allowed'][which, indices[which]] & ~drop),
                            failures=c['failures']+failed.astype(jnp.int32), total=c['total']+1,
                            counts={n: c['counts'][n]+result[n].astype(jnp.int32) for n in COUNTERS}), (
                    result['status'].astype(jnp.int64), result['iteration'].astype(jnp.int32),
                    result['corrected_estimated_edm'])

            def skip(c):
                return c, (jnp.int64(-1), jnp.int32(0), jnp.float64(jnp.nan))
            carry, trace = jax.lax.cond(jnp.all(carry['allowed'][categories, indices]), evaluate, skip, carry)
            return carry, (*trace, indices)
        best, trace = jax.lax.scan(combination, start, (jnp.asarray(numbers), jnp.asarray(starts), jnp.asarray(offsets)))
        result = run(final_fit, recenter(coordinates, best['point']), arrays, best['indices'])
        result.update({n: result[n]+best['counts'][n].astype(result[n].dtype) for n in COUNTERS})
        result.update(discrete_indices=best['indices'], discrete_iteration=jnp.int32(1), discrete_delta=jnp.float64(0.),
                      candidate_failures=best['failures'], continuous_fits=best['total']+1, short_fits=jnp.int32(0),
                      # -1: a combination pass 1 dropped.
                      candidate_status=trace[0], candidate_iterations=trace[1], candidate_edm=trace[2],
                      candidate_indices=trace[3])
        return result
    return fit
