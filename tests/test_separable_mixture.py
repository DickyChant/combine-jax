"""Separable mixtures sum_k w_k P_k(x) Q_k(y) against CachingAddNLL and the materialized mixture."""
from itertools import product

import jax
import numpy as np
import pytest

from combine_jax.data import bind_data
from combine_jax.graph import parameters, walk
from combine_jax.root_io import load_caching_nll
from combine_jax.translators import default_registry
from combine_jax.validation import finite_difference
from combine_jax.tensor.jax_scalar import make_function
from combine_jax.tensor.binned_channels import (pack_binned_channels, make_binned_function,
                                                evaluate_binned_channels)
from test_tensor_likelihood_terms import scalar_export


def build(root, *, conditional=False, fractions=False, third=False):
    """Two observables; signal G(x)G(y), background E(x) x MultiPdf(y), optionally a conditional third process.
    ``fractions``: the background a nested non-extended sum f E(x) MultiPdf(y) + (1-f) E2(x) G2(y);
    ``third``: a third observable z, G(z) and E(z)."""
    x = root.RooRealVar('sep_x', '', 100., 180.)
    y = root.RooRealVar('sep_y', '', 70., 190.)
    keep = [x, y]
    def var(name, value, low, high):
        v = root.RooRealVar(name, '', value, low, high)
        keep.append(v)
        return v
    gx = root.RooGaussian('sep_gx', '', x, var('sep_mx', 125., 115., 135.), var('sep_wx', 2., 1., 4.))
    gy = root.RooGaussian('sep_gy', '', y, var('sep_my', 120., 100., 140.), var('sep_wy', 12., 6., 20.))
    ex = root.RooExponential('sep_ex', '', x, var('sep_lx', -.03, -.1, -.001))
    signal_factors, background_factors = [gx, gy], [ex]
    if third:
        z = root.RooRealVar('sep_z', '', 0., 10.)
        gz = root.RooGaussian('sep_gz', '', z, var('sep_mz', 5., 3., 7.), var('sep_wz', 1.5, .8, 3.))
        ez = root.RooExponential('sep_ez', '', z, var('sep_lz', -.2, -.5, -.05))
        signal_factors.append(gz)
        background_factors.append(ez)
        keep += [z, gz, ez]
    signal = root.RooProdPdf('sep_signal', '', root.RooArgList(*signal_factors))
    ey = root.RooExponential('sep_ey', '', y, var('sep_ly', -.02, -.08, -.001))
    py = root.RooPower('sep_py', '', y, var('sep_power', -2., -5., -.5))
    index = root.RooCategory('sep_index', '')
    index.defineType('exponential')
    index.defineType('power')
    choice = root.RooMultiPdf('sep_choice', '', index, root.RooArgList(ey, py))
    background = root.RooProdPdf('sep_background', '', root.RooArgList(*background_factors, choice))
    if fractions:
        ex2 = root.RooExponential('sep_ex2', '', x, var('sep_lx2', -.01, -.05, -.001))
        gy2 = root.RooGaussian('sep_gy2', '', y, var('sep_my2', 150., 130., 170.), var('sep_wy2', 20., 10., 30.))
        second = root.RooProdPdf('sep_second', '', root.RooArgList(ex2, gy2))
        mixture = root.RooAddPdf('sep_mixture', '', root.RooArgList(background, second),
                                 root.RooArgList(var('sep_fbkg', .7, .3, .95)))
        keep += [background, ex2, gy2, second]
        background = mixture
    pdfs = [signal, background]
    yields = [var('sep_nsig', 20., 1., 100.), var('sep_nbkg', 400., 100., 900.)]
    keep += [gx, gy, ex, ey, py, index, choice, signal, background]
    if conditional:
        # A Gaussian in y whose mean moves with x: one factor on both observables.
        mean = root.RooFormulaVar('sep_cmean', '', '@0+0.5*(@1-140.)', root.RooArgList(var('sep_c0', 120., 100., 140.), x))
        cy = root.RooGaussian('sep_cy', '', y, mean, var('sep_cw', 15., 8., 25.))
        conditional_pdf = root.RooProdPdf('sep_conditional', '', root.RooArgSet(ex),
                                          root.RooFit.Conditional(root.RooArgSet(cy), root.RooArgSet(y)))
        pdfs.append(conditional_pdf)
        yields.append(var('sep_ncond', 50., 5., 200.))
        keep += [mean, cy, conditional_pdf]
    pdf = root.RooAddPdf('sep_sum', '', root.RooArgList(*pdfs), root.RooArgList(*yields))
    keep.append(pdf)
    return pdf, (x, y, z) if third else (x, y), index, keep


def coordinates(layout):
    if layout == 'grid':
        xs = np.linspace(101., 179., 26)
        ys = np.linspace(71., 189., 30)
        points = np.array(list(product(xs, ys)))
    else:
        rng = np.random.default_rng(4512)
        points = np.stack([rng.uniform(100.5, 179.5, 300), rng.uniform(70.5, 189.5, 300)], axis=1)
    weights = 0.2 + np.random.default_rng(77).uniform(0., 1.5, len(points))
    return points, weights


def bind(root, pdf, axes, points, weights, *, separable):
    weight = root.RooRealVar('sep_weight', '', 1., 0., 100.)
    columns = root.RooArgSet(*axes, weight)
    data = root.RooDataSet('sep_data', '', columns, root.RooFit.WeightVar(weight))
    names = tuple(str(v.GetName()) for v in axes)
    for point, w in zip(points, weights, strict=True):
        for v, value in zip(axes, point, strict=True):
            v.setVal(float(value))
        data.add(columns, float(w))
    raw = walk(pdf)
    registry = default_registry(profile_multipdf={n for n, v in raw.items() if v.InheritsFrom('RooCategory')})
    graph = registry.export([pdf], names)
    info = parameters(pdf, names)
    nodes = {n: (v.class_name, v.inputs, dict(v.attrs)) for n, v in graph.items()}
    binding = bind_data(data, names)
    scalar = scalar_export(nodes, info, lambda n: float(raw[n].getVal()), observables=names)
    rows = [dict(name='sep', pdf=str(pdf.GetName()), observables=names, coordinates=dict(binding.coordinates),
                 weights=binding.weights)]
    binned = pack_binned_channels(nodes, rows, scalar, separable=separable)
    sf = make_function(scalar)
    category = [n for n in raw.values() if n.InheritsFrom('RooCategory')][0]
    references = {}
    def native(theta):
        # A CachingAddNLL tracks the alternative selected when it is built: one per choice.
        choice = int(category.getCurrentIndex())
        if choice not in references:
            reference = root.cacheutils.CachingAddNLL(f'sep_reference_{choice}', '', pdf, data, True)
            reference.clearZeroPoint()
            reference.clearConstantZeroPoint()
            references[choice] = reference
        for p, v in zip(info, theta, strict=True):
            raw[p.name].setVal(float(v))
        return float(references[choice].getVal())
    return dict(binned=binned, scalar=scalar, sf=sf, info=info, native=native, data=data, references=references,
                nodes=nodes, rows=rows)


def functions(model, gradient):
    bf = make_binned_function(model['binned'], gradient=gradient)
    arrays = jax.device_put(dict(s=dict(model['scalar'].arrays), b=dict(model['binned'].arrays)))
    def nll(theta, arrays):
        return bf(model['sf'](theta, arrays['s']), arrays['b'])[0]
    return nll, arrays


def operations(model):
    return {(b['operation'], (b.get('spec') or {}).get('contraction')) for b in model['binned'].metadata['program']}


@pytest.mark.parametrize('layout,contraction', [('grid', 'dense'), ('scatter', 'rows')])
def test_separable_mixture_matches_native_and_materialized(layout, contraction):
    root = load_caching_nll()
    pdf, axes, index, keep = build(root)
    points, weights = coordinates(layout)
    separable = bind(root, pdf, axes, points, weights, separable=True)
    materialized = bind(root, pdf, axes, points, weights, separable=False)
    assert ('separable_mixture_yields', contraction) in operations(separable)
    assert not any(op.startswith('separable_') for op, _ in operations(materialized))
    assert len(separable['binned'].arrays['initial_values']) < len(materialized['binned'].arrays['initial_values'])
    info = separable['info']
    rng = np.random.default_rng(3301)
    initial = np.array([p.value for p in info])
    points_theta = [initial] + [np.array([rng.uniform(p.minimum+.2*(p.maximum-p.minimum), p.maximum-.2*(p.maximum-p.minimum))
                                          for p in info]) for _ in range(3)]
    for gradient in ('ad', 'structural_sequential'):
        f, arrays = functions(separable, gradient)
        g, other = functions(materialized, gradient)
        value, grad = jax.jit(f), jax.jit(jax.grad(f))
        value_m, grad_m = jax.jit(g), jax.jit(jax.grad(g))
        for choice in (0, 1):
            arrays['b']['discrete_indices'] = jax.numpy.array([choice], dtype=jax.numpy.int32)
            other['b']['discrete_indices'] = jax.numpy.array([choice], dtype=jax.numpy.int32)
            index.setIndex(choice)
            for i, theta in enumerate(points_theta):
                native = separable['native'](theta)
                np.testing.assert_allclose(value(theta, arrays), native, atol=1e-8, rtol=0.)
                np.testing.assert_allclose(value(theta, arrays), value_m(theta, other), atol=1e-9, rtol=1e-13)
                np.testing.assert_allclose(grad(theta, arrays), grad_m(theta, other), atol=1e-9, rtol=1e-10)
                if i == 0 and gradient == 'ad':
                    np.testing.assert_allclose(grad(theta, arrays),
                                               finite_difference(separable['native'], theta, np.full(len(theta), 2e-4)),
                                               atol=2e-6, rtol=1e-4)
                    hess, hess_m = jax.hessian(f)(theta, arrays), jax.hessian(g)(theta, other)
                    np.testing.assert_allclose(hess, hess_m, atol=1e-8, rtol=1e-9)
                    scalars = np.asarray(separable['sf'](theta, arrays['s']))
                    bundle = separable['binned']
                    choices = np.array([choice], dtype=np.int32)
                    choices.flags.writeable = False
                    numpy = evaluate_binned_channels(type(bundle)._from_frozen(bundle.metadata,
                        {**bundle.arrays, 'discrete_indices': choices}), scalars)
                    np.testing.assert_allclose(numpy, [native], atol=1e-8, rtol=0.)
    index.setIndex(0)


def test_dense_tables_of_different_shapes_never_share_a_batch():
    """Two channels with dense X x Y tables of different shapes: separate batches, same NLL as materialized."""
    root = load_caching_nll()
    pdf, axes, index, keep = build(root)
    tall = np.array(list(product(np.linspace(101., 179., 12), np.linspace(71., 189., 60))))
    wide = np.array(list(product(np.linspace(101., 179., 60), np.linspace(71., 189., 12))))
    weights = 0.2 + np.random.default_rng(91).uniform(0., 1.5, len(tall))
    models = {}
    for separable in (True, False):
        model = bind(root, pdf, axes, tall, weights, separable=separable)
        extra = bind(root, pdf, axes, wide, weights, separable=separable)
        rows = [dict(name=f'sep_{i}', pdf=str(pdf.GetName()), observables=('sep_x', 'sep_y'),
                     coordinates=dict(m['rows'][0]['coordinates']), weights=m['rows'][0]['weights'])
                for i, m in enumerate((model, extra))]
        model['binned'] = pack_binned_channels(model['nodes'], rows, model['scalar'], separable=separable)
        models[separable] = model
    tables = [b['spec']['table'] for b in models[True]['binned'].metadata['program']
              if b['operation'].startswith('separable_') and b['spec']['contraction'] == 'dense']
    assert len(tables) == 2 and tables[0] == tables[1][::-1] and tables[0] != tables[1]
    theta = np.array([p.value for p in models[True]['info']])
    out = {}
    for separable, model in models.items():
        arrays = jax.device_put(dict(s=dict(model['scalar'].arrays), b=dict(model['binned'].arrays)))
        bf = make_binned_function(model['binned'], gradient='structural_sequential')
        def total(t, a, bf=bf, sf=model['sf']):
            return jax.numpy.sum(bf(sf(t, a['s']), a['b']))
        out[separable] = (float(total(theta, arrays)), np.asarray(jax.grad(total)(theta, arrays)))
    np.testing.assert_allclose(out[True][0], out[False][0], atol=1e-9, rtol=1e-13)
    np.testing.assert_allclose(out[True][1], out[False][1], atol=1e-9, rtol=1e-10)


def test_non_separable_component_keeps_the_materialized_mixture():
    root = load_caching_nll()
    pdf, axes, index, keep = build(root, conditional=True)
    points, weights = coordinates('grid')
    model = bind(root, pdf, axes, points, weights, separable=True)
    assert not any(op.startswith('separable_') for op, _ in operations(model))
    f, arrays = functions(model, 'ad')
    theta = np.array([p.value for p in model["info"]])
    np.testing.assert_allclose(jax.jit(f)(theta, arrays), model['native'](theta), atol=1e-8, rtol=0.)


@pytest.mark.parametrize('variant', ['fractions', 'three_observables'])
def test_separable_mixture_variants_match_native_for_every_gradient_and_compact_storage(variant):
    # The fractions rule (a non-extended sum), a second group of two observables (Y = y, z), the batched
    # structural pullback and compact density storage, against CachingAddNLL and the materialized mixture.
    from combine_jax.tensor.density_compaction import compact_density_storage
    root = load_caching_nll()
    third = variant == 'three_observables'
    pdf, axes, index, keep = build(root, fractions=not third, third=third)
    rng = np.random.default_rng(613)
    if third:
        points = np.array(list(product(np.linspace(101., 179., 9), np.linspace(71., 189., 8), np.linspace(.5, 9.5, 6))))
    else:
        points, _ = coordinates('grid')
    weights = .2 + rng.uniform(0., 1.5, len(points))
    separable = bind(root, pdf, axes, points, weights, separable=True)
    materialized = bind(root, pdf, axes, points, weights, separable=False)
    kinds = {op for op, _ in operations(separable)}
    assert ('separable_mixture_yields' in kinds) if third else ('separable_mixture_fractions' in kinds)
    compact = dict(separable, binned=compact_density_storage(separable['binned']))
    info = separable['info']
    initial = np.array([p.value for p in info])
    thetas = [initial, np.array([rng.uniform(p.minimum+.2*(p.maximum-p.minimum), p.maximum-.2*(p.maximum-p.minimum))
                                 for p in info])]
    for gradient in ('ad', 'structural', 'structural_sequential'):
        evaluated = {}
        for name, model in (('separable', separable), ('compact', compact), ('materialized', materialized)):
            f, arrays = functions(model, gradient)
            evaluated[name] = (jax.jit(f), jax.jit(jax.grad(f)), arrays)
        for choice in (0, 1):
            index.setIndex(choice)
            for _, _, arrays in evaluated.values():
                arrays['b']['discrete_indices'] = jax.numpy.array([choice], dtype=jax.numpy.int32)
            for theta in thetas:
                native = separable['native'](theta)
                value, grad, arrays = evaluated['materialized']
                reference = (value(theta, arrays), grad(theta, arrays))
                for name in ('separable', 'compact'):
                    value, grad, arrays = evaluated[name]
                    np.testing.assert_allclose(value(theta, arrays), native, atol=1e-8, rtol=0.)
                    np.testing.assert_allclose(value(theta, arrays), reference[0], atol=1e-9, rtol=1e-13)
                    np.testing.assert_allclose(grad(theta, arrays), reference[1], atol=1e-9, rtol=1e-10)
    index.setIndex(0)
