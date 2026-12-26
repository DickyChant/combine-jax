"""The fast DoubleCB has distinct native tail and far-range integral branches."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from combine_jax.registry import Evaluation
from combine_jax.translators import default_registry
from combine_jax.validation import finite_difference


def make_fast_cb(root, bounds=(-10., 12.)):
    x = root.RooRealVar('fcx', '', 0., *bounds)
    config = [('mean', .2, -.7, .7), ('width', 1.1, .5, 2.), ('alpha1', 1.8, .8, 2.5),
              ('n1', 2.2, 1.2, 5.), ('alpha2', 2.1, .8, 2.5), ('n2', 3.4, 1.2, 5.)]
    variables = [root.RooRealVar('fc'+name, '', value, low, high) for name,value,low,high in config]
    pdf = root.RooDoubleCBFast('fastcb', '', x, *variables)
    return locals()


@pytest.mark.parametrize('bounds', [(-10.,12.),(-12.,-6.),(6.,12.),(-.1,.4),(-3000.,4000.)])
def test_fast_cb_native_value_integral_gradients(root, bounds):
    f = make_fast_cb(root,bounds);x,pdf,variables = [f[n] for n in ('x','pdf','variables')]
    names = tuple(v.GetName() for v in variables)
    coordinates = {'fcx': np.linspace(*bounds,9)}
    registry = default_registry();nodes = registry.export([pdf],['fcx'])
    norm=root.RooArgSet(x);integral=pdf.createIntegral(norm)
    def function(theta):
        ctx=Evaluation(nodes,registry,names,theta,coordinates)
        return jnp.concatenate((jnp.atleast_1d(ctx.integral('fastcb',('fcx',))),ctx.value('fastcb'),ctx.density('fastcb',('fcx',))))
    function=jax.jit(function);gradient=jax.jit(jax.jacrev(function))
    def reference(theta):
        for variable,value in zip(variables,theta,strict=True):variable.setVal(float(value))
        raw,density=[],[]
        for value in coordinates['fcx']:
            x.setVal(float(value));raw.append(pdf.getVal());density.append(pdf.getVal(norm))
        return np.array([integral.getVal(),*raw,*density])
    for theta in np.random.default_rng(2013).uniform([v.getMin() for v in variables],[v.getMax() for v in variables],(25,len(variables))):
        np.testing.assert_allclose(function(theta),reference(theta),rtol=3e-12,atol=2e-13)
        fd=finite_difference(reference,theta,np.full(len(theta),2e-4)).T
        np.testing.assert_allclose(gradient(theta),fd,rtol=2e-6,atol=1e-8)


@pytest.mark.parametrize('power', [1.-1e-6,1.,1.+1e-6,1.2,2.])
def test_fast_cb_log_branch_and_far_tail_threshold(root,power):
    f=make_fast_cb(root);pdf,x,variables=[f[n] for n in ('pdf','x','variables')]
    for index in (3,5):variables[index].setRange(.1,5.);variables[index].setVal(power)
    variables[0].setVal(0.);variables[1].setVal(1.)
    registry=default_registry()
    for low,high in [(-20.,30.),(-1000.,20.),(-1000.01,20.),(-20.,1000.),(-20.,1000.01),(-2000.,3000.)]:
        x.setRange(low,high);nodes=registry.export([pdf]);norm=root.RooArgSet(x);integral=pdf.createIntegral(norm)
        function=jax.jit(lambda t:Evaluation(nodes,registry,('fcn1','fcn2'),t).integral('fastcb',('fcx',)))
        np.testing.assert_allclose(function(np.array([power,power])),integral.getVal(),rtol=3e-12,atol=2e-13)
        if abs(power-1)<1e-5 and low==-20. and high==30.:
            def ref(t):
                variables[3].setVal(float(t[0]));variables[5].setVal(float(t[1]));return integral.getVal()
            fd=finite_difference(ref,np.array([power,power]),np.full(2,1e-7))
            np.testing.assert_allclose(jax.grad(function)(np.array([power,power])),fd,rtol=1e-6,atol=2e-8)
            ref([power,power])


def test_fast_cb_tail_integral_follows_the_loaded_combine(root):
    from combine_jax.resonance import doublecb_fast_tail
    f=make_fast_cb(root);pdf,variables=f['pdf'],f['variables']
    variables[3].setRange(.1,5.);variables[3].setVal(1.00002)
    variables[2].setVal(.8)
    registry=default_registry();nodes=registry.export([pdf]);ctx=Evaluation(nodes,registry,(),())
    assert nodes['fastcb'].attrs['tail']==doublecb_fast_tail()
    integral=pdf.createIntegral(root.RooArgSet(f['x']))
    native,ours=integral.getVal(),float(ctx.integral('fastcb',('fcx',)))
    if doublecb_fast_tail()=='product':
        # Combine from v11.1.0: r^n b^(1-n), finite for n just above the logarithmic branch.
        np.testing.assert_allclose(ours,native,rtol=3e-12)
        # (Not within 1e-7 of 1.00001: the logarithmic branch joins with a step of order n-1.)
        for power in (1.00002,1.0003,1.0006,1.002):
            variables[3].setVal(power)
            function=jax.jit(lambda t:Evaluation(nodes,registry,('fcn1',),t).integral('fastcb',('fcx',)))
            np.testing.assert_allclose(function(np.array([power])),integral.getVal(),rtol=3e-12)
            def ref(t):
                variables[3].setVal(float(t[0]));return integral.getVal()
            fd=finite_difference(ref,np.array([power]),np.full(1,1e-7))
            # The native difference of two tail terms over n-1 limits the finite difference.
            np.testing.assert_allclose(jax.grad(function)(np.array([power])),fd,rtol=1e-3,atol=1e-7)
    else:
        # Earlier Combine: the inner fast_pow underflows. Retain a nonfinite result instead of
        # smoothing it.
        assert not np.isfinite(native)
        assert not np.isfinite(ours)


@pytest.mark.parametrize('conditional',[False,True])
def test_fast_cb_tensor_native_nll_gradients_hessian_and_root_roundtrip(root,tmp_path,conditional):
    from combine_jax.root_io import load_caching_nll
    from test_tensor_binned_channels import bind_model,check_model
    root=load_caching_nll();f=make_fast_cb(root);pdf=f['pdf'];axes=[f['x']]
    coordinates={'fcx':np.linspace(-8.,9.,9)}
    if conditional:
        y=root.RooRealVar('fcy','',.1,-1.,1.);axes.append(y)
        mean=root.CMSHggFormulaC1('fc_conditional_mean','',root.RooArgList(y,f['variables'][0]),root.std.vector('double')([.2,.1]))
        width=root.RooFormulaVar('fc_conditional_width','@0*(1+0.1*@1)',root.RooArgList(f['variables'][1],y))
        child=root.RooDoubleCBFast('conditional_fastcb','',f['x'],mean,width,*f['variables'][2:])
        marginal=root.RooUniform('fcy_pdf','',root.RooArgSet(y))
        prod=root.RooProdPdf('fc_conditional_product','',root.RooArgSet(marginal),root.RooFit.Conditional(root.RooArgSet(child),root.RooArgSet(f['x'])))
        pdf=root.SimpleProdPdf('fc_simple','',prod)
        coordinates['fcy']=np.repeat([-.7,0.,.8],3)
    workspace=root.RooWorkspace('w');getattr(workspace,'import')(pdf)
    path=tmp_path/'fast.root';workspace.writeToFile(str(path));handle=root.TFile.Open(str(path));w=handle.Get('w')
    model=bind_model(root,w.pdf(pdf.GetName()),[w.var(a.GetName()) for a in axes],coordinates)
    check_model(model)
    handle.Close()


@pytest.mark.parametrize('n', [1.0005743503570557, 1.0006319284439087, 1.01, 3.])
def test_reverse_gradient_of_the_integral_with_a_tail_exponent_near_one(n):
    # n/alpha to the power -n/(n-1) reaches 1e306 here: the native value is finite, but the
    # cotangent of a reverse pass through it underflowed, and part of d/dmean was lost.
    from scipy.special import erf as scipy_erf
    from jax.scipy.special import erf
    from combine_jax.crystalball_fast_math import integral
    p = jnp.array([111.85654364986057, 20.139895421926422, 1., 16.156822204589844, 1.562583327293396, n])

    def native(q):
        return float(integral(80., 190., *np.asarray(q), np, scipy_erf))
    assert float(integral(80., 190., *p, jnp, erf)) == pytest.approx(native(p), rel=1e-12)
    for scale in (1., 1e-3, 1e-12):  # the lost part depended on the cotangent's size
        gradient = jax.grad(lambda q: scale*integral(80., 190., *q, jnp, erf))(p)/scale
        for k in (0, 1):
            step = 1e-3*jnp.eye(6)[k]
            assert float(gradient[k]) == pytest.approx((native(p+step)-native(p-step))/2e-3, rel=1e-6)
    hessian = jax.hessian(lambda q: 1e-3*integral(80., 190., q[0], q[1], *p[2:], jnp, erf))(p[:2])
    assert float(hessian[0, 1]) == pytest.approx(float(hessian[1, 0]), rel=1e-9)
