"""Migrad's seed from per-term second differences: the direct seed's g2 in 2K+1 evaluations."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.root_io import open_workspace
from combine_jax.tensor.model import from_workspace, make_model_function, make_model_terms
from combine_jax.tensor.multidim_profile import MultiDimProfiler
from combine_jax.tensor.seed import colour_parameters, make_seed_probe

jax.config.update('jax_enable_x64', True)
SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
CARDS = Path(__file__).resolve().parent/'cards'


def build(name, directory):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Path(getattr(module, name)(directory))


@pytest.fixture(scope='module')
def models(counting_path, tmp_path_factory):
    """Counting, autoMCStats (analytic and explicit Barlow-Beeston), binned morphing,
    parametric and RooMultiPdf (fixed choice) models."""
    result = {}
    with open_workspace(counting_path) as workspace:
        result['counting'] = from_workspace(workspace, CARDS/'counting.txt', fit_policy='combine_v11_default')
    template = build('build_template_fixture', tmp_path_factory.mktemp('seed_template'))
    with open_workspace(template) as workspace:
        result['automcstats'] = from_workspace(workspace, template.parent/'card.txt')
        result['automcstats_explicit'] = from_workspace(workspace, template.parent/'card.txt',
                                                        analytic_barlow_beeston=False)
    binned = build('build_binned_fixture', tmp_path_factory.mktemp('seed_binned'))
    with open_workspace(binned) as workspace:
        result['binned'] = from_workspace(workspace, binned.parent/'card.txt')
    parametric = build('build_parametric_fixture', tmp_path_factory.mktemp('seed_parametric'))
    with open_workspace(parametric) as workspace:
        result['parametric'] = from_workspace(workspace)
    multipdf = build('build_multipdf_fixture', tmp_path_factory.mktemp('seed_multipdf'))
    with open_workspace(multipdf) as workspace:
        result['multipdf_fixed'] = from_workspace(workspace)
    return result


KINDS = ('counting', 'automcstats', 'automcstats_explicit', 'binned', 'parametric', 'multipdf_fixed',
         'channels')

CHANNELS = 6


@pytest.fixture(scope='module')
def channels_model(tmp_path_factory):
    """Six counting channels: r and lumi in all, each channel's own background
    uncertainty and free normalization. 14 free parameters, 4 colours."""
    import subprocess
    directory = tmp_path_factory.mktemp('seed_channels')
    bins = [f'c{i}' for i in range(CHANNELS)]
    lines = [f'imax {CHANNELS}', 'jmax 1', 'kmax *', '-'*12, 'shapes * * FAKE', '-'*12,
             'bin '+' '.join(bins), 'observation '+' '.join(str(20+7*i) for i in range(CHANNELS)), '-'*12,
             'bin '+' '.join(b for b in bins for _ in range(2)),
             'process '+' '.join(['signal', 'background']*CHANNELS),
             'process '+' '.join(['0', '1']*CHANNELS),
             'rate '+' '.join(f'{3+i} {15+6*i}' for i in range(CHANNELS)), '-'*12,
             'lumi lnN '+' '.join(['1.025', '1.025']*CHANNELS)]
    for i in range(CHANNELS):
        lines.append(f'bkg{i} lnN '+' '.join(('- 1.1' if j == i else '- -') for j in range(CHANNELS)))
    for i in range(CHANNELS):
        lines.append(f'norm{i} rateParam c{i} background 1 [0.2,5]')
    card = directory/'card.txt'
    card.write_text('\n'.join(lines)+'\n')
    path = directory/'workspace.root'
    subprocess.run(['text2workspace.py', str(card), '-o', str(path)], check=True, capture_output=True)
    with open_workspace(path) as workspace:
        return from_workspace(workspace, card, fit_policy='combine_v11_default')


@pytest.fixture(scope='module')
def all_models(models, channels_model):
    return {**models, 'channels': channels_model}


def both_seeds(model, point, batch_size=3):
    """The direct seed and the compressed seed at ``point``, whatever the colour count."""
    from combine_jax.tensor.multidim_profile import make_seed_scale
    from combine_jax.tensor.seed import make_compressed_seed_scale
    driver = MultiDimProfiler(model, conditional_parameters=[], seed_method='direct')
    free = driver._seed_free
    inputs = np.asarray(driver._seed_inputs).copy()
    inputs[0] = point
    inputs = jnp.asarray(inputs)
    direct = jax.jit(make_seed_scale(driver._function, free, batch_size=batch_size))(inputs, driver.arrays)
    terms, blocks = make_model_terms(model)
    results = jax.jit(make_seed_probe(blocks, free, batch_size=batch_size))(inputs, driver.arrays)
    pattern = np.concatenate([np.asarray(p) for p, _ in results])
    colours, (rows, columns), report = colour_parameters(pattern)
    plan = jax.device_put(dict(colour=colours.astype(np.int32), rows=rows, columns=columns))
    compressed, stray = jax.jit(make_compressed_seed_scale(terms, free, report['colours'], batch_size=batch_size))(
        (inputs, plan), driver.arrays)
    # A complete plan: no term moves without a parameter of its colour known to enter it.
    assert float(stray) <= 1.
    return np.asarray(direct), np.asarray(compressed), report, np.asarray(inputs[3]), free


def moved_point(model, fraction=.3, seed=5):
    """A point inside the bounds, 0.3 of a scale from the start along a random direction."""
    driver = MultiDimProfiler(model, conditional_parameters=[], seed_method='direct')
    rng = np.random.default_rng(seed)
    a = driver.info.arrays
    point = np.asarray(a['initial'], dtype=float).copy()
    free = driver._seed_free
    scale = np.asarray(driver._seed_inputs)[3][free]
    shift = fraction*scale*rng.choice([-1., 1.], len(free))
    lower, upper = a['lower'][free], a['upper'][free]
    point[free] = np.minimum(np.maximum(point[free]+shift, lower+abs(shift)), upper-abs(shift))
    return point


@pytest.mark.parametrize('kind', KINDS)
def test_compressed_seed_is_the_direct_seed(all_models, kind):
    model = all_models[kind]
    worst = 0.
    for point in (np.asarray(model.arrays['parameter_info__initial'], dtype=float), moved_point(model)):
        direct, compressed, report, scale, free = both_seeds(model, point)
        # The same steps and fallbacks: identical where the direct seed kept the scale.
        kept = direct == scale
        np.testing.assert_array_equal(compressed[kept], direct[kept])
        g2_direct, g2_compressed = 1/direct[free]**2, 1/compressed[free]**2
        # g2 to rounding: the direct seed's g2 also carries the rounding of all other terms.
        np.testing.assert_allclose(g2_compressed, g2_direct, rtol=1e-6)
        worst = max(worst, float(np.max(np.abs(g2_compressed/g2_direct-1))))
        assert report['colours'] <= report['free_parameters']
    print(f'{kind}: max |g2 relative difference| {worst:.2e}, {report["colours"]} colours, '
          f'{report["free_parameters"]} free parameters')


def test_profiler_takes_the_compressed_seed_when_it_needs_fewer_evaluations(all_models):
    model = all_models['channels']
    out = {}
    for method in ('direct', 'compressed'):
        driver = MultiDimProfiler(model, conditional_parameters=[('r',)], seed_method=method, seed_batch_size=2,
                                  minimizer='migrad')
        record = driver.global_minimum()
        _, conditional = driver.profile({'r': float(driver.global_point[driver.names.index('r')])+.5})
        out[method] = (record, conditional, driver)
    (r1, c1, d1), (r2, c2, d2) = out['direct'], out['compressed']
    report = d2.seed_report
    assert report['method'] == 'compressed' and report['reason'] is None
    assert report['free_parameters'] == 14 and report['colours'] == 4 and report['unknown_support'] == 0
    assert report['evaluations_per_seed'] == 9 and report['direct_evaluations_per_seed'] == 29
    assert report['seeds'] == 2 and d1.seed_report['seeds'] == 2  # global start and global minimum
    assert 'seed_plan_seconds' in d2.timings and 'seed_probe' in d2.executables
    np.testing.assert_allclose(np.asarray(d2.global_seed_scale), np.asarray(d1.global_seed_scale), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(d2.seed_scale), np.asarray(d1.seed_scale), rtol=1e-6)
    assert r1['status'] == r2['status'] == c1['status'] == c2['status'] == 0
    np.testing.assert_allclose(np.asarray(d2.global_point), np.asarray(d1.global_point), atol=1e-6)
    assert abs(r2['value']-r1['value']) < 1e-8 and abs(c2['value']-c1['value']) < 1e-8


def test_small_models_keep_the_direct_seed(models):
    driver = MultiDimProfiler(models['counting'], conditional_parameters=[], seed_method='compressed')
    driver.global_minimum()
    assert driver.seed_report['method'] == 'direct'
    assert driver.seed_report['reason'] == 'no fewer evaluations than the direct seed'


def test_colouring_separates_parameters_that_share_a_term():
    rng = np.random.default_rng(3)
    pattern = rng.random((40, 60)) < .05
    pattern[:, 7] = True        # a parameter in every term
    pattern[:, 11] = False      # one in none
    colours, (rows, columns), report = colour_parameters(pattern)
    for term in range(40):
        used = colours[pattern[term]]
        assert len(used) == len(set(used.tolist()))
    empty = np.flatnonzero(~pattern.any(axis=0))
    assert 11 in empty and report['unknown_support'] == len(empty)
    for i in empty:  # a colour of its own
        assert colours[i] not in np.delete(colours, i)
    assert report['colours'] == len(set(colours.tolist())) < 60
    # Each parameter's pairs are its terms; a parameter without a term takes every term.
    for i in range(60):
        terms = sorted(rows[columns == i].tolist())
        assert terms == (list(range(40)) if i in empty else np.flatnonzero(pattern[:, i]).tolist())


def test_probe_sees_terms_whose_gradient_vanishes_at_the_point():
    """At an Asimov-like minimum every term is stationary; the probe point is not."""
    def block(theta, arrays):
        return jnp.stack([(theta[0]-1.)**2+(theta[1]-1.)**2, (theta[2]-1.)**2, theta[3]*0.])
    inputs = jnp.asarray(np.stack([np.ones(4), np.full(4, -5.), np.full(4, 5.), np.ones(4)]))
    probe = jax.jit(make_seed_probe((('block', block),), np.arange(4)))
    ((pattern, values),) = probe(inputs, {})
    np.testing.assert_array_equal(np.asarray(pattern), [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])


def test_terms_that_do_not_sum_to_the_nll_keep_the_direct_seed(models, monkeypatch):
    from combine_jax.tensor import model as model_module
    model = models['counting']
    original = make_model_function

    def shifted(*args, **kwargs):
        function = original(*args, **kwargs)
        return lambda theta, arrays: function(theta, arrays)+1e-3
    monkeypatch.setattr(model_module, 'make_model_function', shifted)
    driver = MultiDimProfiler(model, conditional_parameters=[], seed_method='compressed')
    driver.global_minimum()
    assert driver.seed_report['method'] == 'direct' and 'sum to' in driver.seed_report['reason']


def test_model_terms_sum_to_the_nll(all_models):
    for kind in KINDS:
        model = all_models[kind]
        arrays = jax.device_put({n: a for n, a in model.arrays.items() if not n.startswith('parameter_info__')})
        terms, blocks = make_model_terms(model)
        point = jnp.asarray(model.arrays['parameter_info__initial'])
        total = float(make_model_function(model)(point, arrays))
        vector = terms(point, arrays)
        assert abs(float(jnp.sum(vector)+arrays['offset'])-total) <= 1e-9*max(1., abs(total))
        np.testing.assert_array_equal(np.concatenate([np.asarray(f(point, arrays)) for _, f in blocks]),
                                      np.asarray(vector))


def test_a_missed_dependence_is_caught_and_seeded_directly(channels_model):
    """A plan that misses a parameter's terms moves them unattributed: the seed is discarded."""
    from combine_jax.tensor.seed import make_compressed_seed_scale
    driver = MultiDimProfiler(channels_model, conditional_parameters=[], seed_method='direct')
    free = driver._seed_free
    inputs = jnp.asarray(driver._seed_inputs)
    terms, blocks = make_model_terms(channels_model)
    results = jax.jit(make_seed_probe(blocks, free))(inputs, driver.arrays)
    pattern = np.concatenate([np.asarray(p) for p, _ in results])
    names = [driver.names[i] for i in free]
    lumi = names.index('lumi')
    # Hide all but one of lumi's channels: the others then move with no parameter of lumi's colour.
    hidden = pattern.copy()
    kept = np.flatnonzero(hidden[:, lumi])[0]
    hidden[:, lumi] = False
    hidden[kept, lumi] = True
    colours, (rows, columns), report = colour_parameters(hidden)
    plan = jax.device_put(dict(colour=colours.astype(np.int32), rows=rows, columns=columns))
    _, stray = jax.jit(make_compressed_seed_scale(terms, free, report['colours']))((inputs, plan), driver.arrays)
    assert float(stray) > 1.
    # Through the driver: a probe blind to every channel leaves the constrained parameters sharing
    # one colour and no parameter claiming the channels they move, so the seed is redone directly.
    # (A missed term that a colour-mate does claim is not caught: that mate's g2 then carries a
    # cross term. The seed only sets Migrad's starting metric.)
    import combine_jax.tensor.seed as seed_module
    probe = seed_module.make_seed_probe

    def blind(blocks, free, **options):
        run = probe(blocks, free, **options)

        def hide(inputs, arrays):
            return [(pattern if name == 'constraints' else jnp.zeros_like(pattern), value)
                    for (name, _), (pattern, value) in zip(blocks, run(inputs, arrays))]
        return hide
    seed_module.make_seed_probe = blind
    try:
        compressed_driver = MultiDimProfiler(channels_model, conditional_parameters=[], seed_method='compressed')
        compressed_driver.global_minimum()
    finally:
        seed_module.make_seed_probe = probe
    report = compressed_driver.seed_report
    assert report['method'] == 'direct' and 'probe missed' in report['reason'] and report['stray_max'] > 1.


@pytest.mark.parametrize('kind', ('binned', 'channels'))
def test_a_rounding_level_second_difference_keeps_the_scale(all_models, kind):
    """At 1e-9 scales from a bound the step shrinks until the second difference is rounding:
    both seeds then keep the parameter's scale, as for g2 <= 0 (HIG-23-006 has such parameters)."""
    model = all_models[kind]
    point = moved_point(model)
    driver = MultiDimProfiler(model, conditional_parameters=[], seed_method='direct')
    free = driver._seed_free
    inputs = np.asarray(driver._seed_inputs)
    lower, upper, scale = inputs[1], inputs[2], inputs[3]
    bounded = [i for i in free if np.isfinite(lower[i]) and np.isfinite(upper[i])]
    target = bounded[0]
    point[target] = lower[target]+1e-9*scale[target]
    direct, compressed, report, scales, free = both_seeds(model, point)
    # Its step was shortened by the bound: both seeds give it 10x that step as its scale.
    step = min(.1*scales[target], .5*(point[target]-lower[target]), .5*(upper[target]-point[target]))
    assert direct[target] == compressed[target] == min(scales[target], 10*step)
    others = np.array([i for i in free if i != target])
    np.testing.assert_allclose(1/compressed[others]**2, 1/direct[others]**2, rtol=1e-6)


def test_the_direct_seed_is_the_default(models):
    """Compressed is opt-in until its probe is cheap: on HIG-23-006 it cost more than the seeds saved."""
    driver = MultiDimProfiler(models['counting'], conditional_parameters=[])
    driver.global_minimum()
    assert driver.seed_report['method'] == 'direct' and driver.seed_report['reason'] == 'requested'
