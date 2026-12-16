"""Allowlisted GenericPdf values and native numerical normalization."""
import math

import jax.numpy as jnp

from .formula import extract_formula, formula_value, evaluate_formula, parse_formula, substitute_arguments
from .graph import UnsupportedModelError
from .romberg import extract_config, RombergConfig
from .romberg_jax import integrate
from .root_io import load_root


def extract_generic(root):
    if root.normRange():
        raise UnsupportedModelError('GenericPdf named normalization range is not translated')
    inputs,attrs=extract_formula(root)
    attrs['integration_config']=extract_config(root)
    attrs['fixed_normalizations']=fixed_normalizations(root)
    return inputs,attrs


def fixed_normalizations(root):
    """A shape with only one floating real leaf has no floating shape parameter
    when that leaf is its integration axis. Fold the native integral itself,
    retaining the range and stack provenance, rather than a fitted surrogate."""
    folded={}
    variables=[v for v in root.getVariables() if v.InheritsFrom('RooRealVar') and not v.isConstant()]
    if len(variables)==1:
        axis=variables[0];low,high=float(axis.getMin()),float(axis.getMax())
        if math.isfinite(low+high) and high>low:
            R=load_root();normalization=root.createIntegral(R.RooArgSet(axis))
            value=float(normalization.getVal())
            if not math.isfinite(value) or value<=0:
                raise UnsupportedModelError('Nonfinite/nonpositive fixed GenericPdf normalization')
            folded[str(axis.GetName())]=dict(bounds=(low,high),value=value,
                root_version=str(R.gROOT.GetVersion()),method='native integral with other leaves fixed')
    return folded


def extract_function_exponential(root):
    """RooExponential whose argument is a function, e.g. exp(-(p0*t + p1*t*t)) with t = x/100.

    RooExponential has an analytic integral only over its argument itself, so RooFit
    normalizes this shape numerically, as it does a RooGenericPdf. Inline the formula
    chains of both arguments down to their leaves and lower the node to that
    GenericPdf: exp(c*x), or exp(-c*x) for a negated coefficient (RooExponential::evaluate).
    Combine's optimized exponential cache, used when the shape has exactly one
    parameter, is resolved against the channel observables in cached_exponential.
    """
    if root.normRange():
        raise UnsupportedModelError('RooExponential named normalization range is not translated')
    leaves=[];index={}

    def inline(argument):
        if argument.ClassName()=='RooFormulaVar':
            dependents=list(argument.dependents())
            tree=parse_formula(str(argument.expression()),tuple(str(a.GetName()) for a in dependents))
            return substitute_arguments(tree,[inline(a) for a in dependents])
        name=str(argument.GetName())
        if name not in index:
            index[name]=len(leaves);leaves.append(name)
        return ('argument',index[name])

    exponent=('binary','*',inline(root.coefficient()),inline(root.variable()))
    if root.negateCoefficient():
        exponent=('unary','-',exponent)
    parameters=tuple((str(p.GetName()),str(p.ClassName())) for p in root.getParameters(load_root().RooArgSet()))
    expression='exp({}({})*({}))'.format('-' if root.negateCoefficient() else '',
        _formula_text(root.coefficient()),_formula_text(root.variable()))
    return tuple(leaves),{'expression':expression,'ast':('call','exp',(exponent,)),
        'integration_config':extract_config(root),'fixed_normalizations':fixed_normalizations(root),
        'cache_parameters':parameters,'lowered_class':'RooGenericPdf'}


def _formula_text(argument):
    if argument.ClassName()=='RooFormulaVar':
        return '{}[{}]'.format(argument.expression(),','.join(str(a.GetName()) for a in argument.dependents()))
    return str(argument.GetName())


def generic_integral(node,context,axes):
    if len(axes)!=1:
        raise UnsupportedModelError(f'{node.name}: only one-dimensional GenericPdf normalization is translated')
    axis=axes[0];low,high=context.bounds(axis)
    fixed=node.attrs['fixed_normalizations'].get(axis)
    if fixed and (low,high)==tuple(fixed['bounds']):
        return jnp.asarray(fixed['value'],dtype=jnp.float64)
    if axis not in node.inputs or any(context.depends_on(n,axis) for n in node.inputs if n!=axis):
        raise UnsupportedModelError(f'{node.name}: numerical GenericPdf needs a direct axis and independent scalar arguments')
    index=node.inputs.index(axis);names=tuple(n for n in node.inputs if n!=axis)
    parameters=jnp.stack(context.values(names)) if names else jnp.empty(0,dtype=jnp.float64)
    if parameters.ndim!=1:
        raise UnsupportedModelError(f'{node.name}: conditional GenericPdf normalization needs batched lowering')
    def function(p,x):
        values=[p[i] for i in range(len(names))];values.insert(index,x)
        return jnp.broadcast_to(evaluate_formula(node.attrs['ast'],values),jnp.shape(x))
    return integrate(function,parameters,low,high,RombergConfig(**node.attrs['integration_config']))


generic_value=formula_value
