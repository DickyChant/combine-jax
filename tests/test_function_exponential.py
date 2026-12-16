"""RooExponential of a function of the observable: RooFit normalizes it numerically.

Native reference: Combine's CachingSimNLL. With more than one parameter Combine
evaluates the RooFit shape; with one parameter its direct-exponential cache
evaluates exp(lambda*x) over the observable instead, whatever the argument is.
MultiPdf alternatives always keep the RooFit shape.
"""
import jax
import numpy as np
import pytest

from combine_jax.likelihood import from_workspace as oracle_import
from combine_jax.root_io import load_caching_nll
from combine_jax.tensor.model import from_workspace, evaluate_model_numpy, make_model_function
from combine_jax.validation import finite_difference

KINDS = ('poly2_direct', 'poly2_multipdf', 'nested', 'negated', 'single_direct', 'single_multipdf')


def fixture(root, kind):
    w = root.RooWorkspace('w')
    for expression in ('x[130,100,180]', 'p0[0.1,-2,3]', 'p1[1.6,0.5,3]', 'lam[-0.03,-0.08,-0.005]',
                       'rate[94,30,160]'):
        w.factory(expression)
    x, p0, p1 = w.var('x'), w.var('p0'), w.var('p1')
    keep = []
    if kind in ('poly2_direct', 'poly2_multipdf'):
        poly = root.RooFormulaVar('poly', '@1*(@0/100)+@2*(@0/100)^2', root.RooArgList(x, p0, p1))
        minus = root.RooConstVar('-1', '-1', -1.)
        shape = root.RooExponential('shape', '', poly, minus)
        keep += [poly, minus]
    elif kind == 'nested':
        scaled = root.RooFormulaVar('scaled', '@0/100', root.RooArgList(x))
        poly = root.RooFormulaVar('poly', '@1*@0+@2*pow(@0,2)', root.RooArgList(scaled, p0, p1))
        coefficient = root.RooFormulaVar('coefficient', '-1+0*@0', root.RooArgList(p0))
        shape = root.RooExponential('shape', '', poly, coefficient)
        keep += [scaled, poly, coefficient]
    elif kind == 'negated':
        linear = root.RooFormulaVar('linear', '@0/100+@1', root.RooArgList(x, p0))
        shape = root.RooExponential('shape', '', linear, p1, True)
        keep += [linear]
    else:
        # RooFit: exp(2*lam*x). Combine's one-parameter cache: exp(lam*x).
        scaled = root.RooFormulaVar('scaled', '@0/50', root.RooArgList(x))
        slope = root.RooFormulaVar('slope', '100*@0', root.RooArgList(w.var('lam')))
        shape = root.RooExponential('shape', '', scaled, slope)
        keep += [scaled, slope]
    other = root.RooExponential('other', '', x, w.var('lam'))
    if kind.endswith('multipdf'):
        index = root.RooCategory('index', '')
        alternatives = root.RooArgList(shape, other)
        chosen = root.RooMultiPdf('chosen', '', index, alternatives)
        keep += [index, alternatives]
    else:
        chosen = shape
    category = root.RooCategory('CMS_channel', '')
    category.defineType('main')
    total = root.RooAddPdf('total', '', root.RooArgList(chosen), root.RooArgList(w.var('rate')))
    pdf = root.RooSimultaneous('model', '', category); pdf.addPdf(total, 'main')
    getattr(w, 'import')(pdf, root.RooFit.RecycleConflictNodes(), root.RooFit.Silence())
    weight = root.RooRealVar('weight', '', 1., 0., 100.)
    columns = root.RooArgSet(w.var('x'), w.cat('CMS_channel'), weight)
    data = root.RooDataSet('toy_asimov', '', columns, root.RooFit.WeightVar(weight))
    grid = np.linspace(100.5, 179.5, 80)
    weights = 94*np.exp(-.03*grid)/np.exp(-.03*grid).sum()
    w.cat('CMS_channel').setLabel('main')
    for value, count in zip(grid, weights, strict=True):
        w.var('x').setVal(float(value)); data.add(columns, float(count))
    getattr(w, 'import')(data)
    nuisances = root.RooArgSet(w.var('p0'), w.var('p1'), w.var('lam'))
    mc = root.RooStats.ModelConfig('ModelConfig', w); mc.SetPdf(w.pdf('model'))
    mc.SetObservables(root.RooArgSet(w.var('x'), w.cat('CMS_channel')))
    mc.SetParametersOfInterest(root.RooArgSet(w.var('rate')))
    mc.SetNuisanceParameters(nuisances)
    getattr(w, 'import')(mc)
    return w


@pytest.mark.parametrize('kind', KINDS)
def test_function_exponential_matches_native_nll_and_gradient(root, kind):
    root = load_caching_nll(); w = fixture(root, kind)
    old = oracle_import(w, data='toy_asimov', analytic_barlow_beeston=False)
    model = from_workspace(w, data='toy_asimov', analytic_barlow_beeston=False)
    shape = old.nodes['shape']
    assert shape.attrs['native_class'] == 'RooExponential'
    assert shape.class_name == 'RooGenericPdf' and 'x' in shape.inputs
    routes = model.metadata['provenance']['native_cache_routes']
    assert len(routes) == (1 if kind == 'single_direct' else 0)
    if routes:
        assert routes[0]['cached_parameter'] == 'lam'
        assert old.nodes[routes[0]['alias']].inputs == ('x', 'lam')
    native = root.cacheutils.CachingSimNLL(w.pdf('model'), w.data('toy_asimov'), root.RooArgSet())
    native.clearZeroPoint(); native.clearConstantZeroPoint()
    if kind.startswith('single'):
        # The two native routes differ here, so the test separates them.
        w.var('x').setVal(150.); norm = root.RooArgSet(w.var('x'))
        roofit = w.pdf('shape').getVal(norm)
        cached = -.03*np.exp(-.03*150.)/(np.exp(-.03*180.)-np.exp(-.03*100.))
        assert abs(roofit/cached-1) > .1
    def reference(theta):
        for name, value in zip(old.parameter_names, theta, strict=True): w.var(name).setVal(float(value))
        return float(native.getVal())
    arrays = jax.device_put(dict(model.arrays))
    vg = jax.jit(jax.value_and_grad(make_model_function(model)))
    rng = np.random.default_rng(4513)
    bounds = [(w.var(n).getMin(), w.var(n).getMax()) for n in old.parameter_names]
    points = [old.initial.copy()] + [np.array([rng.uniform(lo+.1*(hi-lo), hi-.1*(hi-lo)) for lo, hi in bounds])
                                     for _ in range(25)]
    steps = np.full(len(old.parameter_names), 1e-5)
    for point in points:
        expected = reference(point)
        actual, gradient = vg(point, arrays)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(evaluate_model_numpy(model, point), expected, atol=1e-9, rtol=0.)
        np.testing.assert_allclose(old._value(point), expected, atol=1e-9, rtol=0.)
        derivative = finite_difference(reference, point, steps)
        np.testing.assert_allclose(gradient, derivative, atol=1e-6, rtol=1e-5)
