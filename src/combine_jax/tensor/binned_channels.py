"""Batched binned densities, mixtures and conditional products.

The importer resolves normalization requests and folds fixed quantities. Runtime
programs batch by operator, dependency depth and data-row count, never RooFit node.
"""
from collections import defaultdict
import json
import math

import numpy as np

from ..graph import UnsupportedModelError
from ..product_axes import simple_product_axes
from ..hist_pdf_geometry import integral_table
from .bundle import TensorBundle
from .analytic_shapes import (ANALYTIC_CLASSES,ANALYTIC_OPERATIONS,GRID_ANALYTIC_OPERATIONS,pack_analytic_query,
    analytic_operation,validate_analytic_fields)
from .grid_expressions import GridBuilder,GRID_OPERATIONS,grid_operation,validate_grid_fields
from .numeric_shapes import (NUMERIC_CLASSES,NUMERIC_OPERATIONS,bind_literals,
    numeric_operation,validate_numeric_fields)
from .shape_data import prepare_shape_data,validate_shape_data,padded_size
from .fast_histograms import (FAST_CLASSES,scalar_bindings,pack_fast_histograms,pack_fast_queries,
    make_fast_function,make_query_function,evaluate_fast_histograms,evaluate_fast_queries,
    validate_fast_histograms,validate_fast_queries)


BINNED_CLASSES=FAST_CLASSES|ANALYTIC_CLASSES|NUMERIC_CLASSES|frozenset(('RooAddPdf','RooProdPdf','SimpleProdPdf','VerticalInterpPdf',
    'RooParametricHist','RooParametricHist2D','RooParametricStepFunction','RooHistPdf','RooUniform','RooMultiPdf'))


def density_children(node):
    cls,inputs,a=node
    if cls=='RooAddPdf':return a['pdfs']
    if cls in ('RooProdPdf','SimpleProdPdf'):return inputs
    if cls=='VerticalInterpPdf':return a['functions']
    if cls=='RooMultiPdf':return a['alternatives'] if a.get('profiled') else (a['selected'],)
    return ()


def supports_binned(nodes,name):
    cls,_,_=nodes[name]
    return cls in BINNED_CLASSES and all(supports_binned(nodes,n) for n in density_children(nodes[name]))


def product_normalizations(name,node,axes,depends):
    """Native factor ownership and acyclic conditional normalization semantics."""
    _,inputs,a=node;owners={};dependencies=[];normalizations=[]
    for i,(child,(kind,specified)) in enumerate(zip(inputs,a['normalisations'],strict=True)):
        if kind not in ('all','nset','cset'):raise UnsupportedModelError(f'{name}: unknown product normalization kind {kind}')
        dependent={v for v in axes if depends(child,v)}
        selected={v for v in specified if depends(child,v)}
        if kind=='cset':selected=dependent-selected
        normalized=dependent&selected if selected else dependent
        for v in normalized:
            if v in owners:raise UnsupportedModelError(f'{name}: overlapping product normalization over {v}')
            owners[v]=i
        dependencies.append(dependent);normalizations.append(tuple(sorted(normalized)))
    incoming=[{owners[v] for v in dep-set(norm) if v in owners} if norm else set()
        for dep,norm in zip(dependencies,normalizations,strict=True)]
    pending=set(range(len(inputs)))
    while pending:
        ready={i for i in pending if not incoming[i]&pending}
        if not ready:raise UnsupportedModelError(f'{name}: cyclic conditional product requires a joint integral')
        pending-=ready
    return normalizations


def operation(op,values,scalars,b,xp=np,*,spec=None):
    """Rows have axes (batch, children or coefficients, data)."""
    if op=='select_pdf':
        selected=xp.take_along_axis(b['children'],b['choice'][:,None,None],axis=1)[:,0,:]
        return values[selected]
    if op in ANALYTIC_OPERATIONS:return analytic_operation(op,scalars,b,xp)
    if op in GRID_ANALYTIC_OPERATIONS:
        parameters=values[b['children']]
        if 'child_mask' in b:parameters=xp.where(b['child_mask'][:,:,None],parameters,0.)
        return analytic_operation(op,scalars,b,xp,parameters=parameters)
    if op in GRID_OPERATIONS:return grid_operation(op,values,b,xp)
    if op in NUMERIC_OPERATIONS:return numeric_operation(op,scalars,b,spec,xp)
    if op=='divide':return values[b['children'][:,0,:]]/values[b['children'][:,1,:]]
    if op=='product':
        return xp.prod(xp.where(b['child_mask'][:,:,None],values[b['children']],1.),axis=1)*b['factor'][:,None]
    coefs=xp.where(b['coef_mask'],scalars[b['coefs']],0.)
    if op in ('parametric1d_bins','parametric1d_sum'):
        raw=xp.take_along_axis(coefs,b['bin_indices'],axis=1)
        theta=xp.take_along_axis(coefs,b['morph_indices'],axis=1)
        region=b['region'][:,None]
        z=theta/xp.where(region>0,region,1.)
        smooth=xp.where(xp.abs(theta)>=region,xp.where(theta>0,1.,-1.),
                        .125*z*(z*z*(3*z*z-10)+15))
        denominator=xp.where(b['bin_mask'],raw,1.)
        factors=1.+(1./denominator[:,:,None])*(.5*theta[:,None,:])*(b['diffs']+smooth[:,None,:]*b['sums'])
        morphed=xp.where(b['bin_mask'],raw*xp.prod(xp.where(b['morph_mask'][:,None,:],factors,1.),axis=2),0.)
        if op=='parametric1d_sum':return xp.sum(morphed,axis=1)[:,None]+b['broadcast']
        selected=xp.take_along_axis(morphed,b['data_bins'],axis=1)/b['volume']
        return xp.where(b['data_valid'],selected,0.)
    if op=='coef_sum':return xp.sum(coefs,axis=1)[:,None]+b['broadcast']
    if op=='parametric_bins':
        selected=xp.take_along_axis(coefs,b['data_bins'],axis=1)/b['volume']
        return xp.where(b['data_valid'],selected,0.)
    if op=='step_bins':
        last=(1.-xp.sum(coefs*b['widths'],axis=1))/b['last_width']
        last=xp.where(last>0,last,1e-6)
        selected=xp.take_along_axis(coefs,b['data_bins'],axis=1)
        return xp.where(b['data_valid'],xp.where(b['last_bin'],last[:,None],selected),0.)
    if op in ('mixture_yields','mixture_fractions','separable_mixture_yields','separable_mixture_fractions'):
        if op.endswith('yields'):weights=coefs/xp.sum(coefs,axis=1)[:,None]
        else:weights=coefs+b['last_component']*(1.-xp.sum(coefs,axis=1))[:,None]
        if op.startswith('mixture_'):
            return xp.sum(xp.where(b['child_mask'][:,:,None],values[b['children']],0.)*weights[:,:,None],axis=1)
        # sum_k w_k P_k(x) Q_k(y) on the target cells; padded components and grid cells are zero.
        x=xp.where(b['child_mask'][:,:,None]&b['mask_x'][:,None,:],values[b['children_x']],0.)
        y=xp.where(b['child_mask'][:,:,None]&b['mask_y'][:,None,:],values[b['children_y']],0.)
        if (spec or {}).get('contraction')=='dense':
            table=xp.matmul(xp.swapaxes(x*weights[:,:,None],1,2),y)
            return xp.take_along_axis(table.reshape(table.shape[0],-1),b['cell_x']*y.shape[2]+b['cell_y'],axis=1)
        return xp.sum(weights[:,:,None]*xp.take_along_axis(x,b['cell_x'][:,None,:],axis=2)
                      *xp.take_along_axis(y,b['cell_y'][:,None,:],axis=2),axis=1)
    if op.startswith('vertical_'):
        table=values[b['children']];central=table[:,0,:]
        high,low=table[:,1::2,:],table[:,2::2,:]
        theta=coefs[:,:,None];region=b['region'][:,None,None]
        safe=xp.where(region>0,region,1.)
        linear=theta*xp.where(theta>0,high-central[:,None,:],central[:,None,:]-low)
        if op=='vertical_0':
            up=theta*(region+theta)/(2*safe);down=-theta*(region-theta)/(2*safe)
            middle=up*high+down*low-theta**2/safe*central[:,None,:]
        elif op=='vertical_1':
            up=(region+theta)**2/(4*safe);down=(region-theta)**2/(4*safe)
            middle=up*high+down*low-(up+down)*central[:,None,:]
        elif op=='vertical_polynomial':
            z=theta/safe;alpha=z*(z*z*(3*z*z-10)+15)/8
            middle=.5*theta*((high-low)+alpha*(high+low-2*central[:,None,:]))
        else:raise ValueError(f'Unknown interpolation operation {op}')
        shift=xp.where((region==0)|(xp.abs(theta)>=region),linear,middle)
        result=central+xp.sum(xp.where(b['coef_mask'][:,:,None],shift,0.),axis=1)
        result=xp.where(result>0,result,b['pdf_floor'][:,None])
        return xp.where(result>0,result,b['second_floor'][:,None])
    raise ValueError(f'Unknown binned density operation {op}')


def nll_batch(values,scalars,b,xp=np):
    expected=xp.sum(xp.where(b['rate_mask'],scalars[b['rates']],0.),axis=1)
    observed=xp.sum(b['weights'],axis=1)
    density=xp.where(b['weights']==0,1.,values[b['densities']])
    correction=b['correction']
    if 'correction_table' in b:
        correction=correction+xp.sum(xp.take_along_axis(b['correction_table'],
            b['correction_indices'][:,:,None],axis=2)[:,:,0],axis=1)
    return (-xp.sum(b['weights']*xp.log(density),axis=1)+expected-observed
        -observed*(xp.log(expected)-xp.log(xp.where(observed>0,observed,1.)))+correction)


def program_fields(batch,arrays):
    """Bind categorical controls without differentiating or host-copying them."""
    b={k:arrays[n] for k,n in batch['buffers'].items()}
    if batch['operation']=='select_pdf':
        b['choice']=arrays['discrete_indices'][b['category']]
    if 'correction_table' in b:
        # Broadcasting is valid in NumPy and JAX take_along_axis.
        b['correction_indices']=arrays['discrete_indices'][None,:]
    return b


def _stack_records(records):
    """Pad child/coefficient axes; each operator's masks supply neutral entries."""
    fields={}
    for key in records[0]:
        arrays=[np.asarray(r[key]) for r in records]
        rank=arrays[0].ndim
        if any(a.ndim!=rank or a.dtype!=arrays[0].dtype for a in arrays):raise ValueError(f'Inconsistent operator field {key}')
        shape=tuple(max(a.shape[i] for a in arrays) for i in range(rank))
        result=np.zeros((len(arrays),*shape),dtype=arrays[0].dtype)
        for i,a in enumerate(arrays):result[(i,*(slice(0,n) for n in a.shape))]=a
        fields[key]=result
    return fields


def pack_binned_channels(nodes,channels,scalars,*,compact_data=True,separable=True):
    """Pack channel densities as batched operators on observable grids.

    Every density request lives on the distinct data points of the observables
    it depends on (a grid), and an operator runs on the union of its inputs'
    grids; the per-row layout is the general fallback. A RooAddPdf whose
    components factor over disjoint groups of observables (products of
    factors that each depend on one group) is contracted as
    sum_k w_k P_k(x) Q_k(y) without materializing the products
    (``separable_mixture_*``); ``separable=False`` keeps the materialized
    mixture. Both give the same density up to floating-point reassociation.
    """
    from ..cbshape import reject_untranslated_cache_routes
    reject_untranslated_cache_routes(nodes, [c['pdf'] for c in channels if not c.get('masked',False)])
    # Rows and grids pad to a multiple of 1/16 of the next power of two (at most
    # 1/8 extra above 16): shapes stay few for batching without doubling work.
    row_padding='sixteenths'
    channels,data_layouts,data_arrays=prepare_shape_data(channels,compact=compact_data,padding=row_padding)
    lookup,dynamic,constant=scalar_bindings(scalars)
    scalar_initial=np.array([constant.get(n,0.) for n in scalars.metadata['output_names']])
    add_contexts={}
    fast_names=set();active_pdfs=set()
    def visit(name):
        if name in active_pdfs:return
        active_pdfs.add(name)
        cls,_,_=nodes[name]
        if cls not in BINNED_CLASSES:raise UnsupportedModelError(f'{name}: unsupported binned density class {cls}')
        if cls in FAST_CLASSES:fast_names.add(name)
        for child in density_children(nodes[name]):visit(child)
    for ch in channels:
        if not ch.get('masked',False):visit(ch['pdf'])
    discrete={}
    for name in sorted(active_pdfs):
        cls,_,a=nodes[name]
        if cls!='RooMultiPdf' or not a.get('profiled'):continue
        category=a['category'];count=len(a['alternatives'])
        states=nodes[category][2]['states']
        if sorted(index for _,index in states)!=list(range(count)):
            raise UnsupportedModelError(f'{name}: MultiPdf requires contiguous category indices matching all alternatives')
        item=dict(name=category,count=count,initial=a['index'])
        if category in discrete and discrete[category]!=item:
            raise UnsupportedModelError(f'{category}: shared MultiPdfs have different index domains')
        discrete[category]=item
    discrete=[discrete[name] for name in sorted(discrete)]
    category_lookup={entry['name']:i for i,entry in enumerate(discrete)}
    max_choices=max((entry['count'] for entry in discrete),default=0)
    histograms=pack_fast_histograms(nodes,sorted(fast_names),scalars)
    fixed_histograms=set(histograms.metadata['folded_histograms'])
    initial_chunks=[];initial_size=0;records=[];fast_requests=[];fast_bindings=[];cache={};folded=[];dependencies={};grids={};grid_queries=[]
    def depends(name,axis):
        key=name,axis
        if key not in dependencies:dependencies[key]=(name==axis or any(depends(n,axis) for n in nodes[name][1]))
        return dependencies[key]
    def scalar_fields(names,minimum=1):
        if any(n not in lookup for n in names):raise UnsupportedModelError(f'Observable/profile-dependent or missing scalar coefficients: {set(names)-lookup.keys()}')
        indices=np.zeros(max(len(names),minimum),dtype=np.int32);mask=np.zeros(len(indices),dtype=bool)
        indices[:len(names)]=[lookup[n] for n in names];mask[:len(names)]=True
        return dict(coefs=indices,coef_mask=mask)
    def allocate(rows):
        nonlocal initial_size
        start=initial_size;initial_size+=rows;initial_chunks.append(np.zeros(rows))
        return np.arange(start,initial_size,dtype=np.int32)
    def emit(op,rows,fields,children=(),coef_names=(),label='',*,spec=None,stack_children=True):
        output=allocate(rows);depth=1+max((c[2] for c in children),default=-1)
        is_dynamic=op=='select_pdf' or any(c[1] for c in children) or any(n in dynamic for n in coef_names)
        if children and stack_children:fields['children']=np.stack([c[0] for c in children])
        records.append(dict(op=op,rows=rows,fields=fields,outputs=output,dynamic=is_dynamic,depth=depth,label=label,spec=spec))
        return output,is_dynamic,depth
    def fixed(values,label):
        values=np.asarray(values,dtype=np.float64).reshape(-1);output=allocate(len(values))
        initial_chunks[-1][:]=values
        folded.append(label);return output,False,-1
    # Grids: key (channel key, axes) for the distinct data points over sorted
    # observables, or (channel key, 'rows') for the data rows themselves.
    # grid_info[key] = (cells, row -> cell, cell -> representative row, channel key).
    grid_info={};projections={}
    def axis_grid(channel_index,ch,data_axes):
        # Compress actual data coordinates, not an approximate integration grid.
        key=channel_index,data_axes
        if key not in grids:
            R=len(ch['weights'])
            if data_axes:
                points,first,inverse=np.unique(np.stack([ch['coordinates'][v] for v in data_axes],axis=1),axis=0,
                                               return_index=True,return_inverse=True)
                inverse=inverse.reshape(-1);distinct=len(points)
                count=padded_size(max(distinct,ch.get('minimum_rows',{}).get(data_axes,0)),row_padding) if compact_data else distinct
                if count>distinct:
                    points=np.concatenate((points,np.repeat(points[:1],count-distinct,axis=0)))
                    first=np.concatenate((first,np.repeat(first[:1],count-distinct)))
                coords=dict(zip(data_axes,points.T,strict=True))
            else:coords={};count=distinct=1;inverse=np.zeros(R,dtype=np.int64);first=np.zeros(1,dtype=np.int64)
            builder=GridBuilder(nodes,coords,count,lookup,dynamic,constant,emit,fixed,f'{ch["name"]}:grid:{data_axes}')
            grids[key]=(builder,coords,count,distinct,inverse)
            grid_info[key]=(count,np.asarray(inverse,dtype=np.int64),np.asarray(first,dtype=np.int64),channel_index)
        builder,coords,count,distinct,inverse=grids[key]
        return builder,coords,count,distinct,inverse,data_axes
    def coordinate_grid(channel_index,ch,name,mode,axes):
        data_axes=tuple(sorted(v for v in ch['observables'] if depends(name,v) and (mode!='integral' or v not in axes)))
        return axis_grid(channel_index,ch,data_axes)
    def rows_grid(channel_index,ch):
        key=channel_index,'rows'
        if key not in grid_info:
            index=np.arange(len(ch['weights']),dtype=np.int64);grid_info[key]=(len(index),index,index,channel_index)
        return key
    def scalar_grid(channel_index,ch):
        axis_grid(channel_index,ch,());return channel_index,()
    def project(target,source):
        """Cell of ``source`` for every cell of ``target``; None for the identity.

        A source on a subset of the target's observables (or a single cell)
        takes one value per target cell; a target on the data rows maps each
        row through the source's row -> cell table.
        """
        if target==source:return None
        if (target,source) not in projections:
            count,_,first,channel=grid_info[target];cells,inverse,_,source_channel=grid_info[source]
            if cells==1:projections[target,source]=np.zeros(count,dtype=np.int64)
            elif (source_channel!=channel or source[1]=='rows'
                  or (target[1]!='rows' and not set(source[1])<=set(target[1]))):
                raise UnsupportedModelError(f'Cannot project the density grid {source} onto {target}')
            else:projections[target,source]=inverse[first]
        return projections[target,source]
    def on_grid(reference,target):
        cells=project(target,reference[3])
        return (reference[0] if cells is None else reference[0][cells],reference[1],reference[2],target)
    def align(channel_index,ch,children):
        """One grid for an operator: the union of its inputs' observables, or the rows."""
        axes=set();rows=False
        for c in children:
            count,_,_,channel=grid_info[c[3]]
            if channel!=channel_index:
                if count!=1:raise UnsupportedModelError(f'{ch["name"]}: density input from another channel')
            elif c[3][1]=='rows':rows=True
            else:axes.update(c[3][1])
        if rows:target=rows_grid(channel_index,ch)
        else:target=(channel_index,tuple(sorted(axes)));axis_grid(channel_index,ch,target[1])
        return target,[on_grid(c,target) for c in children]
    def emit_on(channel_index,ch,op,fields,children,coef_names=(),label='',*,spec=None):
        target,aligned=align(channel_index,ch,children)
        return (*emit(op,grid_info[target][0],fields,aligned,coef_names,label,spec=spec),target)
    def fixed_scalar(channel_index,ch,value,label):
        return (*fixed(np.array([value],dtype=np.float64),label),scalar_grid(channel_index,ch))
    def fixed_rows(channel_index,ch,values,label):
        return (*fixed(values,label),rows_grid(channel_index,ch))
    def analytic_grid(channel_index,ch,name,mode,axes,label):
        builder,coords,count,distinct,inverse,data_axes=coordinate_grid(channel_index,ch,name,mode,axes)
        coordinates={**coords,**{v:np.zeros(count) for v in axes if v not in coords}}
        op,fields,names=pack_analytic_query(name,nodes[name],mode,axes,coordinates,nodes,lookup,depends,count,allow_grid=True)
        op=op.replace('analytic_','gridanalytic_',1);fields={k:v for k,v in fields.items() if k not in ('coefs','coef_mask')}
        parameters=[builder.node(n) for n in names]
        if all(v.fixed is not None for v in parameters):
            params=np.stack([v.fixed for v in parameters])[None,...] if parameters else np.empty((1,0,count))
            value=analytic_operation(op,None,{k:v[None,...] for k,v in fields.items()},parameters=params)[0]
            if not np.all(np.isfinite(value)):raise UnsupportedModelError(f'{label}: invalid fixed analytic grid')
            result=fixed(value,label)
        else:
            fields['child_mask']=np.ones(len(parameters),dtype=bool)
            result=emit(op,count,fields,[builder.reference(v) for v in parameters],label=label)
        grid_queries.append(dict(name=label,coordinate_axes=data_axes,grid_rows=count,distinct_grid_rows=distinct,data_rows=len(inverse),folded=not result[1]))
        return (*result,(channel_index,data_axes))
    def numeric_query(channel_index,ch,name,mode,axes,label):
        cls,inputs,a=nodes[name];rows=len(ch['weights'])
        if cls=='RooGenericPdf' and mode=='value':
            builder,_,count,distinct,inverse,data_axes=coordinate_grid(channel_index,ch,name,mode,axes)
            value=builder.formula(a['ast'],[builder.node(n) for n in inputs])
            result=builder.reference(value)
            grid_queries.append(dict(name=label,coordinate_axes=data_axes,grid_rows=count,distinct_grid_rows=distinct,
                data_rows=len(inverse),folded=not result[1]))
            return (*result,(channel_index,data_axes))
        if mode=='integral':
            if len(axes)!=1:raise UnsupportedModelError(f'{label}: numerical normalization requires one axis')
            axis=axes[0]
        else:axis=a['fields'][0]
        if axis not in ch['coordinates'] or nodes[axis][0]!='RooRealVar':
            raise UnsupportedModelError(f'{label}: numerical query needs a direct coordinate')
        low,high=(float(nodes[axis][2][n]) for n in ('minimum','maximum'))
        if not math.isfinite(low+high) or high<=low:raise UnsupportedModelError(f'{label}: invalid numerical bounds')
        if cls=='RooGenericPdf':
            folded=a['fixed_normalizations'].get(axis)
            if folded and tuple(folded['bounds'])==(low,high):return fixed_scalar(channel_index,ch,folded['value'],label)
            if axis not in inputs or any(depends(n,axis) for n in inputs if n!=axis):
                raise UnsupportedModelError(f'{label}: numerical GenericPdf requires a direct axis and independent arguments')
            names=tuple(n for n in inputs if n!=axis)
            fields=scalar_fields(names,minimum=0);fields['defaults']=np.zeros(len(names))
            literals=[];expression=bind_literals(a['ast'],literals)
            fields['literals']=np.asarray(literals,dtype=np.float64)
            spec=dict(integration_config=a['integration_config'],expression=expression,axis_index=inputs.index(axis),parameter_count=len(names))
            op='numeric_generic_integral'
        else:
            if axis!=a['fields'][0]:raise UnsupportedModelError(f'{label}: ModZ requires its direct axis')
            names=(*a['fields'][1:],*a['coefficients'])
            if any(n and (n not in lookup or depends(n,axis)) for n in names):
                raise UnsupportedModelError(f'{label}: conditional ModZ parameters require additional lowering')
            fields=dict(coefs=np.array([lookup[n] if n else 0 for n in names],dtype=np.int32),
                coef_mask=np.array([bool(n) for n in names]),defaults=np.array([0.,0.,2.,91.2,2.5]+[0.]*len(a['coefficients'])),
                reference=np.asarray(a['reference_range'],dtype=np.float64))
            spec=dict(integration_config=a['integration_config'],parameter_count=len(names))
            op='numeric_modz_'+mode
        fields['bounds']=np.array([low,high])
        if mode=='value':fields['data']=np.asarray(ch['coordinates'][axis],dtype=np.float64)
        count=1 if mode=='integral' else rows
        result=emit(op,count,fields,coef_names=tuple(n for n in names if n),label=label,spec=spec)
        return (*result,scalar_grid(channel_index,ch) if mode=='integral' else rows_grid(channel_index,ch))
    def product_parts(channel_index,ch,name,mode,axes):
        """RooProdPdf factors as ('request', name, mode, axes) or ('unit', name) and a constant; None for joint normalizations."""
        _,inputs,a=nodes[name];label=f'{ch["name"]}:{name}:{mode}:{axes}'
        joint=a.get('joint_spline_cheby') or a.get('joint_numeric_product')
        if mode=='density' and axes and joint:return None
        factor=1.;parts=[]
        if mode=='density' and axes:
            normalizations=product_normalizations(name,nodes[name],axes,depends)
            parts=[('request',n,'density',norm) for n,norm in zip(inputs,normalizations,strict=True) if norm]
        elif mode=='integral':
            used=set()
            for n in inputs:
                selected=tuple(v for v in axes if depends(n,v))
                if used&set(selected) and not (joint and axes==(joint['axis'],)):
                    raise UnsupportedModelError(f'{label}: overlapping raw product integral')
                used.update(selected)
                parts.append(('unit',n) if joint and axes==(joint['axis'],) and n in joint.get('unit_integral_factors',())
                             else ('request',n,'integral',selected))
            factor=math.prod(nodes[v][2]['maximum']-nodes[v][2]['minimum'] for v in set(axes)-used)
        else:parts=[('request',n,'value',()) for n in inputs]
        return parts,factor
    def factor_refs(channel_index,ch,name,mode,axes):
        """Grid references whose product is request(name, mode, axes), leaving RooProdPdf products unmaterialized."""
        axes=tuple(sorted(axes))
        if mode=='integral' and not axes:mode='value'
        cls,_,a=nodes[name]
        if cls=='RooMultiPdf' and not a.get('profiled'):return factor_refs(channel_index,ch,a['selected'],mode,axes)
        if cls=='RooProdPdf':
            parts=product_parts(channel_index,ch,name,mode,axes)
            if parts is not None:
                specs,factor=parts
                refs=[r for spec in specs if spec[0]=='request' for r in factor_refs(channel_index,ch,*spec[1:])]
                if factor!=1.:refs.append(fixed_scalar(channel_index,ch,factor,f'{ch["name"]}:{name}:{mode}:{axes}:factor'))
                return refs
        return [request(channel_index,ch,name,mode,axes)]
    def separable_mixture(channel_index,ch,specs,fields,coefs,kind,label):
        """sum_k w_k P_k(x) Q_k(y) when the components' factors split the observables into independent groups.

        Observables are linked when one factor depends on both; with two or
        more groups, X is the first group and Y the others. P_k is the product
        of component k's factors on X (and its constants), Q_k on Y. A dense
        contraction forms the full X x Y table when it is no larger than twice
        the target grid; otherwise each cell takes its row of P and Q.
        """
        if not separable:return None
        components=[factor_refs(channel_index,ch,*spec) for spec in specs]
        parent={}
        def find(v):
            while parent.setdefault(v,v)!=v:v=parent[v]
            return v
        for refs in components:
            for r in refs:
                count,_,_,channel=grid_info[r[3]]
                if channel!=channel_index:
                    if count!=1:return None
                    continue
                if r[3][1]=='rows':return None
                for v in r[3][1]:parent[find(v)]=find(r[3][1][0])
        groups=defaultdict(list)
        for v in list(parent):groups[find(v)].append(v)
        if len(groups)<2:return None
        groups=sorted(tuple(sorted(g)) for g in groups.values())
        X=groups[0];Y=tuple(sorted(v for g in groups[1:] for v in g));T=tuple(sorted(X+Y))
        for axes in (X,Y,T):axis_grid(channel_index,ch,axes)
        gx,gy,gt=((channel_index,axes) for axes in (X,Y,T))
        nx,ny,nt=(grid_info[g][0] for g in (gx,gy,gt))
        def product(refs,grid,side):
            if not refs:return on_grid(fixed_scalar(channel_index,ch,1.,f'{label}:{side}:unit'),grid)
            if len(refs)==1:return on_grid(refs[0],grid)
            reference=emit_on(channel_index,ch,'product',dict(child_mask=np.ones(len(refs),dtype=bool),factor=np.array(1.)),
                              refs,label=f'{label}:{side}')
            return on_grid(reference,grid)
        xs=[];ys=[]
        for k,refs in enumerate(components):
            in_x=[r for r in refs if grid_info[r[3]][3]!=channel_index or set(r[3][1])<=set(X)]
            xs.append(product(in_x,gx,f'x{k}'));ys.append(product([r for r in refs if not any(r is s for s in in_x)],gy,f'y{k}'))
        # The table shape is part of the batching key: instances batch only with
        # the same X x Y table, so padding never enlarges a dense contraction.
        dense=nx*ny<=2*nt and nx*ny<2**31
        fields={**fields,'children_x':np.stack([r[0] for r in xs]).astype(np.int32),
                'children_y':np.stack([r[0] for r in ys]).astype(np.int32),
                'mask_x':np.ones(nx,dtype=bool),'mask_y':np.ones(ny,dtype=bool),
                'cell_x':project(gt,gx).astype(np.int32),'cell_y':project(gt,gy).astype(np.int32)}
        result=emit('separable_'+kind,nt,fields,xs+ys,coefs,label,
                    spec=dict(contraction='dense',table=[nx,ny]) if dense else dict(contraction='rows'),stack_children=False)
        return (*result,gt)
    def request(channel_index,ch,name,mode,axes):
        axes=tuple(sorted(axes));key=channel_index,name,mode,axes
        if key in cache:return cache[key]
        cls,inputs,a=nodes[name];R=len(ch['weights']);coords=ch['coordinates'];label=f'{ch["name"]}:{name}:{mode}:{axes}'
        if mode=='integral' and not axes:mode='value'
        def divide():
            children=[request(channel_index,ch,name,m,axes) for m in ('value','integral')]
            return emit_on(channel_index,ch,'divide',{},children,label=label)
        if cls in FAST_CLASSES:
            output=allocate(R);query_name=f'q{len(fast_requests)}'
            fast_requests.append(dict(name=query_name,pdf=name,mode=mode,axes=axes,coordinates=coords))
            fast_bindings.append((output,query_name));result=output,name not in fixed_histograms,0,rows_grid(channel_index,ch)
        elif cls=='RooMultiPdf':
            if a.get('profiled'):
                children=[request(channel_index,ch,n,mode,axes) for n in a['alternatives']]
                result=emit_on(channel_index,ch,'select_pdf',dict(category=np.array(category_lookup[a['category']],dtype=np.int32)),
                    children,label=label)
            else:result=request(channel_index,ch,a['selected'],mode,axes)
        elif cls in ANALYTIC_CLASSES:
            if mode=='density':result=divide()
            else:
                op,fields,coefs=pack_analytic_query(name,nodes[name],mode,axes,coords,nodes,lookup,depends,R,allow_grid=True)
                if compact_data or any(n and n not in lookup for n in coefs):result=analytic_grid(channel_index,ch,name,mode,axes,label)
                else:result=(*emit(op,R,fields,coef_names=coefs,label=label),rows_grid(channel_index,ch))
        elif cls in NUMERIC_CLASSES:
            if mode=='density':result=divide()
            else:result=numeric_query(channel_index,ch,name,mode,axes,label)
        elif cls=='RooAddPdf':
            context_mode='density' if mode=='density' and axes else 'raw'
            if add_contexts.setdefault(name,context_mode)!=context_mode:
                raise UnsupportedModelError(f'{label}: mixed raw/normalized RooAddPdf contexts require native cache resolution')
            specs=[(n,mode,tuple(axis for axis in axes if depends(n,axis)) if mode=='integral' else axes) for n in a['pdfs']]
            coefs=a['coefs'];fields=scalar_fields(coefs,minimum=len(specs))
            fields['child_mask']=np.ones(len(specs),dtype=bool)
            if not a['extended']:
                last=np.zeros(len(specs));last[-1]=1.;fields['last_component']=last
            if len(coefs)!=(len(specs) if a['extended'] else len(specs)-1):raise UnsupportedModelError(f'{label}: invalid mixture layout')
            kind='mixture_yields' if a['extended'] else 'mixture_fractions'
            result=separable_mixture(channel_index,ch,specs,fields,coefs,kind,label)
            if result is None:
                children=[request(channel_index,ch,*spec) for spec in specs]
                result=emit_on(channel_index,ch,kind,fields,children,coefs,label)
        elif cls=='SimpleProdPdf':
            if mode=='density':result=divide()
            else:
                selected=(simple_product_axes(inputs,a['settings'],axes,depends) if mode=='integral' else [()]*len(inputs))
                children=[request(channel_index,ch,n,mode,chosen) for n,chosen in zip(inputs,selected,strict=True)]
                result=(emit_on(channel_index,ch,'product',dict(child_mask=np.ones(len(children),dtype=bool),factor=np.array(1.)),children,label=label)
                    if children else fixed_scalar(channel_index,ch,1.,label))
        elif cls=='RooProdPdf':
            parts=product_parts(channel_index,ch,name,mode,axes)
            if parts is None:
                joint=a.get('joint_spline_cheby') or a.get('joint_numeric_product')
                if axes!=(joint['axis'],) or tuple(nodes[joint['axis']][2][n] for n in ('minimum','maximum'))!=tuple(joint['bounds']):
                    raise UnsupportedModelError(f'{label}: joint product normalization axis/range changed')
                raw=request(channel_index,ch,name,'value',())
                spec=dict(integration_config=joint['integration_config'],parameter_count=len(joint['coefs']))
                if 'joint_numeric_product' in a:
                    fields=dict(coefs=np.array([lookup[n] if n else 0 for n in joint['coefs']],dtype=np.int32),
                        coef_mask=np.array([n is not None for n in joint['coefs']]),defaults=np.asarray(joint['defaults']),
                        bounds=np.asarray(joint['bounds']),references=np.asarray(joint['references']))
                    spec.update(shape=joint['shape'],shape_parameter_count=joint['shape_parameter_count'])
                    op='numeric_joint_integral'
                else:
                    fields=scalar_fields(joint['coefs'],minimum=0)
                    fields.update(defaults=np.zeros(len(joint['coefs'])),bounds=np.asarray(joint['bounds']),
                                  refinement_table=np.asarray(joint['refinement_table']))
                    op='numeric_linear_basis_integral'
                    if len(joint.get('coefficient_groups',()))>1:
                        op='numeric_product_basis_integral';spec['coefficient_groups']=joint['coefficient_groups']
                denominator=(*emit(op,1,fields,coef_names=tuple(n for n in joint['coefs'] if n),label=label+':joint_denominator',spec=spec),
                             scalar_grid(channel_index,ch))
                result=emit_on(channel_index,ch,'divide',{},[raw,denominator],label=label)
            else:
                specs,factor=parts
                children=[request(channel_index,ch,*spec[1:]) if spec[0]=='request' else fixed_scalar(channel_index,ch,1.,label+':unit:'+spec[1])
                          for spec in specs]
                result=(emit_on(channel_index,ch,'product',dict(child_mask=np.ones(len(children),dtype=bool),factor=np.array(factor)),children,label=label)
                    if children else fixed_scalar(channel_index,ch,factor,label))
        elif cls=='VerticalInterpPdf':
            if mode=='density':result=divide()
            else:
                child_index,child_channel=channel_index,ch
                if mode=='integral' and R and not any(depends(name,v) for v in ch['observables'] if v not in axes):
                    # Match RooRealIntegral's full-normalization cache at the
                    # first positive row, before/after optional row compaction.
                    positive=np.flatnonzero(ch['weights']>0)
                    anchor=int(positive[0]) if len(positive) else 0
                    child_index=(channel_index,'normalization',axes)
                    child_channel={**ch,'weights':np.ones(1),'minimum_rows':{},
                        'coordinates':{v:np.asarray(x)[anchor:anchor+1] for v,x in coords.items()}}
                children=[request(child_index,child_channel,n,mode,axes) for n in a['functions']]
                if len(children)!=2*len(a['coefs'])+1 or a['algorithm']<0 or a['region']<0:raise UnsupportedModelError(f'{label}: invalid vertical interpolation')
                fields=scalar_fields(a['coefs'],minimum=0)
                fields.update(region=np.array(a['region'],dtype=np.float64),pdf_floor=np.array(a['pdf_floor'],dtype=np.float64),
                    second_floor=np.array(a['integral_floor'] if mode=='integral' else a['pdf_floor'],dtype=np.float64))
                op=f'vertical_{a["algorithm"]}' if a['algorithm'] in (0,1) else 'vertical_polynomial'
                result=emit_on(child_index,child_channel,op,fields,children,a['coefs'],label)
                if child_index!=channel_index:result=(*result[:3],scalar_grid(channel_index,ch))
        elif cls=='RooParametricHist':
            if mode=='density':result=divide()
            else:
                names=(*a['coefs'],*a['morphs']);fields=scalar_fields(names)
                count=len(a['coefs']);morph_count=len(a['morphs'])
                fields.update(bin_indices=np.arange(count,dtype=np.int32),bin_mask=np.ones(count,dtype=bool),
                    morph_indices=np.arange(count,count+morph_count,dtype=np.int32),morph_mask=np.ones(morph_count,dtype=bool),
                    diffs=np.asarray(a['diffs']),sums=np.asarray(a['sums']),region=np.array(a['region'],dtype=np.float64))
                if mode=='integral':
                    if tuple(axes)!=tuple(a['axes']):raise UnsupportedModelError(f'{label}: parametric histogram requires its full axis integral')
                    result=(*emit('parametric1d_sum',1,{**fields,'broadcast':np.zeros(1)},coef_names=names,label=label),scalar_grid(channel_index,ch))
                else:
                    edge=np.asarray(a['edges'][0]);width=np.asarray(a['widths'][0]);x=np.asarray(coords[a['axes'][0]])
                    if len(edge)!=count+1 or width.shape!=(count,) or np.any(np.diff(edge)<=0):
                        raise UnsupportedModelError(f'{label}: invalid parametric histogram geometry')
                    index=np.clip(np.searchsorted(edge,x,side='right')-1,0,count-1).astype(np.int32)
                    fields.update(data_bins=index,data_valid=(x>=edge[0])&(x<edge[-1]),volume=width[index])
                    result=(*emit('parametric1d_bins',R,fields,coef_names=names,label=label),rows_grid(channel_index,ch))
        elif cls in ('RooParametricHist2D','RooParametricStepFunction'):
            if mode=='density':result=divide()
            else:
                coefs=a['coefs'];fields=scalar_fields(coefs)
                if mode=='integral':
                    if set(axes)!=set(a['axes']):raise UnsupportedModelError(f'{label}: parametric template requires a full joint integral')
                    result=(fixed_scalar(channel_index,ch,1.,label) if cls=='RooParametricStepFunction'
                        else (*emit('coef_sum',1,{**fields,'broadcast':np.zeros(1)},coef_names=coefs,label=label),scalar_grid(channel_index,ch)))
                elif cls=='RooParametricStepFunction':
                    e=np.asarray(a['edges']);x=np.asarray(coords[a['axes'][0]])
                    if len(coefs)!=len(e)-2 or np.any(np.diff(e)<=0):raise UnsupportedModelError(f'{label}: invalid step geometry')
                    index=np.clip(np.searchsorted(e,x,side='right')-1,0,len(e)-2)
                    widths=np.zeros(len(fields['coefs']));widths[:len(coefs)]=np.diff(e)[:-1]
                    fields.update(data_bins=np.minimum(index,max(0,len(coefs)-1)).astype(np.int32),last_bin=index==len(coefs),
                        data_valid=(x>=e[0])&(x<e[-1]),widths=widths,last_width=np.array(e[-1]-e[-2],dtype=np.float64))
                    result=(*emit('step_bins',R,fields,coef_names=coefs,label=label),rows_grid(channel_index,ch))
                else:
                    indices=[];valid=np.ones(R,dtype=bool);volume=np.ones(R)
                    if len(coefs)!=math.prod(a['shape']) or len(a['axes'])!=2:raise UnsupportedModelError(f'{label}: invalid parametric grid')
                    for axis,e,width in zip(a['axes'],a['edges'],a['widths'],strict=True):
                        x=np.asarray(coords[axis]);idx=np.clip(np.searchsorted(e,x,side='right')-1,0,len(e)-2)
                        indices.append(idx);valid&=(x>=e[0])&(x<e[-1]);volume*=np.asarray(width)[idx]
                    fields.update(data_bins=(indices[1]*a['shape'][0]+indices[0]).astype(np.int32),data_valid=valid,volume=volume)
                    result=(*emit('parametric_bins',R,fields,coef_names=coefs,label=label),rows_grid(channel_index,ch))
        elif cls=='RooUniform':
            if mode!='value' and not set(axes)<=set(inputs):raise UnsupportedModelError(f'{label}: incompatible uniform normalization')
            volume=math.prod(nodes[v][2]['maximum']-nodes[v][2]['minimum'] for v in axes)
            result=fixed_scalar(channel_index,ch,1. if mode=='value' else volume if mode=='integral' else 1./volume,label)
        elif cls=='RooHistPdf':
            if mode!='value':
                remaining,edges,table=integral_table(label,a,axes,
                    {axis:tuple(nodes[axis][2][k] for k in ('minimum','maximum')) for axis in axes})
                indices=tuple(np.clip(np.searchsorted(edge,np.asarray(coords[axis]),side='right')-1,0,len(edge)-2)
                              for axis,edge in zip(remaining,edges,strict=True))
                denominator=np.broadcast_to(table[indices] if remaining else table,(R,))
            if mode=='integral':result=fixed_rows(channel_index,ch,denominator,label)
            else:
                index=[];valid=np.ones(R,dtype=bool)
                for axis,e in zip(a['axes'],a['edges'],strict=True):
                    x=np.asarray(coords[axis]);index.append(np.clip(np.searchsorted(e,x,side='right')-1,0,len(e)-2));valid&=(x>=e[0])&(x<=e[-1])
                value=np.where(valid,np.maximum(np.asarray(a['values'])[tuple(index)],0.),0.)
                result=fixed_rows(channel_index,ch,value if mode=='value' else value/denominator,label)
        else:raise UnsupportedModelError(f'{label}: unsupported binned PDF {cls}')
        cache[key]=result;return result
    channel_records=[]
    def correction(name,table):
        cls,_,a=nodes[name]
        if cls=='RooMultiPdf':
            if a.get('profiled'):
                table[category_lookup[a['category']],:len(a['corrections'])]+=a['corrections']
                return 0.
            return float(a['correction'])
        if cls=='RooAddPdf':return sum(correction(n,table) for n in a['pdfs'])
        return 0.
    for i,ch in enumerate(channels):
        if ch.get('masked',False):
            channel_records.append(dict(name=ch['name'],masked=True));continue
        cls,_,a=nodes[ch['pdf']]
        if cls!='RooAddPdf' or not a['extended']:raise UnsupportedModelError(f'{ch["name"]}: requires extended RooAddPdf')
        weights=np.asarray(ch['weights'],dtype=np.float64)
        if weights.ndim!=1 or not np.all(np.isfinite(weights)) or np.any(weights<0):raise UnsupportedModelError(f'{ch["name"]}: invalid weights')
        if any(n not in ch['coordinates'] or np.shape(ch['coordinates'][n])!=weights.shape or not np.all(np.isfinite(ch['coordinates'][n])) for n in ch['observables']):
            raise UnsupportedModelError(f'{ch["name"]}: invalid data coordinates')
        density=on_grid(request(i,ch,ch['pdf'],'density',ch['observables']),rows_grid(i,ch));fields=scalar_fields(a['coefs'])
        correction_table=np.zeros((len(discrete),max_choices))
        fixed_correction=correction(ch['pdf'],correction_table)
        fields=dict(densities=density[0],weights=weights,rates=fields['coefs'],rate_mask=fields['coef_mask'],correction=np.array(fixed_correction))
        if discrete:fields['correction_table']=correction_table
        channel_records.append(dict(name=ch['name'],masked=False,fields=fields,dynamic=density[1] or any(n in dynamic for n in a['coefs'])))
    if len({r['name'] for r in channel_records})!=len(channel_records):raise ValueError('Duplicate channel name')
    queries=pack_fast_queries(histograms,fast_requests);query_lookup={q['name']:q for q in queries.metadata['queries']}
    fast_requests.clear();cache.clear();grids.clear();grid_info.clear();projections.clear()
    initial=np.concatenate(initial_chunks) if initial_chunks else np.empty(0);initial_chunks.clear()
    fast_outputs=[];fast_inputs=[]
    for output,label in fast_bindings:
        q=query_lookup[label];indices=np.arange(q['offset'],q['offset']+q['size'],dtype=np.int32)
        indices=np.broadcast_to(indices,output.shape)
        if label in queries.metadata['folded_queries']:initial[output]=queries.arrays['initial_values'][indices];folded.append(label)
        else:fast_outputs.append(output);fast_inputs.append(indices)
    groups=defaultdict(list)
    for r in records:
        if r['dynamic']:groups[(r['depth'],r['op'],r['rows'],json.dumps(r['spec'],sort_keys=True))].append(r)
        else:
            value=operation(r['op'],initial,scalar_initial,{k:v[None,...] for k,v in r['fields'].items()},spec=r['spec'])[0]
            if not np.all(np.isfinite(value)):raise UnsupportedModelError(f'{r["label"]}: invalid fixed density')
            initial[r['outputs']]=value;folded.append(r['label'])
    records.clear()
    arrays=dict(initial_values=initial,fast_outputs=np.concatenate(fast_outputs).astype(np.int32) if fast_outputs else np.empty(0,dtype=np.int32),
        fast_inputs=np.concatenate(fast_inputs).astype(np.int32) if fast_inputs else np.empty(0,dtype=np.int32),**data_arrays)
    if discrete:arrays['discrete_indices']=np.array([entry['initial'] for entry in discrete],dtype=np.int32)
    fast_outputs.clear();fast_inputs.clear();fast_bindings.clear()
    schedule=[]
    for gi,((depth,op,rows,spec_key),group) in enumerate(sorted(groups.items())):
        fields=_stack_records([r['fields'] for r in group]);fields['outputs']=np.stack([r['outputs'] for r in group])
        bindings={k:f'program_{gi}_{k}' for k in fields};arrays.update({bindings[k]:v for k,v in fields.items()})
        schedule.append(dict(operation=op,depth=depth,buffers=bindings))
        if group[0]['spec'] is not None:schedule[-1]['spec']=group[0]['spec']
        group.clear()
    channel_initial=np.zeros(len(channel_records));channel_groups=defaultdict(list);folded_channels=[]
    for i,r in enumerate(channel_records):
        if r['masked']:folded_channels.append(r['name'])
        elif not r['dynamic']:
            b={k:v[None,...] for k,v in r['fields'].items()}
            if discrete:b['correction_indices']=arrays['discrete_indices'][None,:]
            value=nll_batch(initial,scalar_initial,b)[0]
            if not np.isfinite(value):raise UnsupportedModelError(f'{r["name"]}: invalid fixed NLL')
            channel_initial[i]=value;folded_channels.append(r['name'])
        else:channel_groups[len(r['fields']['weights'])].append((i,r['fields']))
    arrays['initial_nll']=channel_initial;nll_schedule=[]
    for gi,(rows,group) in enumerate(sorted(channel_groups.items())):
        fields=_stack_records([r for _,r in group]);fields['outputs']=np.array([i for i,_ in group],dtype=np.int32)
        bindings={k:f'nll_{gi}_{k}' for k in fields};arrays.update({bindings[k]:v for k,v in fields.items()})
        nll_schedule.append(dict(operation='extended_binned_mixture',buffers=bindings))
    for key,bundle in [('histograms',histograms),('queries',queries)]:arrays.update({key+'__'+n:v for n,v in bundle.arrays.items()})
    result=TensorBundle(dict(schema='combine-jax.tensor.v1',kind='binned_channels',
        schedule=[dict(component='histograms',schedule=histograms.metadata['schedule']),dict(component='queries',schedule=queries.metadata['schedule']),
            dict(component='densities',schedule=schedule),dict(component='nll',schedule=nll_schedule)],
        histograms=histograms.metadata,queries=queries.metadata,program=schedule,nll_program=nll_schedule,
        scalar_names=scalars.metadata['output_names'],names=[r['name'] for r in channel_records],folded_queries=folded,folded_channels=folded_channels,
        analytic_grid_queries=grid_queries,compact_shape_data=bool(compact_data),data_layouts=data_layouts,row_padding=row_padding,
        active_pdf_classes=sorted({nodes[n][0] for n in active_pdfs}),discrete_categories=discrete,
        scope='All supplied binned channels, with explicit normalization requests, fixed folding and batched density/NLL reductions.'),arrays)
    validate_binned_channels(result)
    return result


def unpack_binned(bundle):
    return {key:TensorBundle._from_frozen(bundle.metadata[key],{n[len(key)+2:]:a for n,a in bundle.arrays.items() if n.startswith(key+'__')}) for key in ('histograms','queries')}


def _claim_outputs(values,seen):
    """Certify disjoint scatter destinations in linear time: no index already claimed or repeated."""
    flat=values.reshape(-1)
    if not flat.size:return
    if np.any(seen[flat]):raise ValueError('Repeated binned outputs')
    before=np.count_nonzero(seen);seen[flat]=True
    if np.count_nonzero(seen)-before!=flat.size:raise ValueError('Repeated binned outputs')


def validate_binned_channels(bundle):
    m,a=bundle.metadata,bundle.arrays
    if m['kind']!='binned_channels':raise ValueError('Expected binned channels')
    validate_shape_data(m,a)
    parts=unpack_binned(bundle);validate_fast_histograms(parts['histograms']);validate_fast_queries(parts['queries'])
    if parts['queries'].metadata['histogram_structure_key']!=parts['histograms'].structure_key or parts['histograms'].metadata['scalar_names']!=m['scalar_names']:
        raise ValueError('Binned component bindings differ')
    expected=[dict(component='histograms',schedule=m['histograms']['schedule']),dict(component='queries',schedule=m['queries']['schedule']),
        dict(component='densities',schedule=m['program']),dict(component='nll',schedule=m['nll_program'])]
    if m['schedule']!=expected:raise ValueError('Binned program schedules differ')
    if len(m['names'])!=len(set(m['names'])) or a['initial_nll'].shape!=(len(m['names']),):raise ValueError('Invalid channel layout')
    for name in ('initial_values','initial_nll'):
        if a[name].ndim!=1 or a[name].dtype!=np.float64 or not np.all(np.isfinite(a[name])):raise ValueError(f'Invalid binned buffer {name}')
    N=len(a['initial_values']);S=len(m['scalar_names']);Q=len(parts['queries'].arrays['initial_values'])
    def indices(values,limit,label):
        if values.dtype!=np.int32 or np.any(values<0) or np.any(values>=limit):raise ValueError(f'Invalid binned index {label}')
    discrete=m.get('discrete_categories',[])
    if discrete:
        choices=a['discrete_indices']
        counts=np.array([entry['count'] for entry in discrete])
        if (choices.dtype!=np.int32 or choices.shape!=(len(discrete),)
                or np.any(choices<0) or np.any(choices>=counts)
                or len({entry['name'] for entry in discrete})!=len(discrete)):
            raise ValueError('Invalid discrete category controls')
    indices(a['fast_outputs'],N,'fast_outputs');indices(a['fast_inputs'],Q,'fast_inputs')
    if a['fast_outputs'].shape!=a['fast_inputs'].shape:raise ValueError('Fast output shape differs')
    outputs=np.zeros(N,dtype=bool);channel_outputs=np.zeros(len(m['names']),dtype=bool)
    _claim_outputs(a['fast_outputs'],outputs)
    for sequence,is_nll in ((m['program'],False),(m['nll_program'],True)):
        for batch in sequence:
            b={k:a[n] for k,n in batch['buffers'].items()}
            op=batch['operation']
            allowed=ANALYTIC_OPERATIONS|GRID_ANALYTIC_OPERATIONS|GRID_OPERATIONS|NUMERIC_OPERATIONS|{'divide','product','coef_sum','parametric_bins','parametric1d_bins','parametric1d_sum','step_bins','mixture_yields','mixture_fractions',
                     'vertical_0','vertical_1','vertical_polynomial','select_pdf','separable_mixture_yields','separable_mixture_fractions'}
            if op not in ({'extended_binned_mixture'} if is_nll else allowed):raise ValueError('Unknown binned operation')
            indices(b['outputs'],len(m['names']) if is_nll else N,'outputs')
            if b['outputs'].ndim!=(1 if is_nll else 2):raise ValueError('Invalid binned output rank')
            H=len(b['outputs']);R=b['weights'].shape[1] if is_nll else b['outputs'].shape[1]
            _claim_outputs(b['outputs'],channel_outputs if is_nll else outputs)
            for n in ('coefs','rates'):
                if n in b:
                    indices(b[n],S,n);mask=b['rate_mask' if n=='rates' else 'coef_mask']
                    if b[n].ndim!=2 or len(b[n])!=H or mask.dtype!=bool or mask.shape!=b[n].shape:raise ValueError('Invalid coefficient mask')
            for n in ('children','densities'):
                if n in b:
                    indices(b[n],N,n)
                    if b[n].ndim!=(3 if n=='children' else 2) or b[n].shape[0]!=H or b[n].shape[-1]!=R:raise ValueError('Invalid density gather shape')
            if 'children' in b and 'child_mask' in b and (b['child_mask'].dtype!=bool or b['child_mask'].shape!=b['children'].shape[:2]):raise ValueError('Invalid child mask')
            if op.startswith('separable_mixture_'):
                K=b['coefs'].shape[1]
                if b['child_mask'].dtype!=bool or b['child_mask'].shape!=(H,K) or (batch.get('spec') or {}).get('contraction') not in ('dense','rows'):
                    raise ValueError('Invalid separable mixture layout')
                for side in ('x','y'):
                    children,mask,cell=b['children_'+side],b['mask_'+side],b['cell_'+side]
                    indices(children,N,'children_'+side);indices(cell,max(children.shape[2],1),'cell_'+side)
                    if (children.ndim!=3 or children.shape[:2]!=(H,K) or mask.dtype!=bool or mask.shape!=(H,children.shape[2])
                            or cell.shape!=(H,R) or not np.all(np.take_along_axis(mask,cell,axis=1))):
                        raise ValueError('Invalid separable mixture grids')
                if batch['spec']['contraction']=='dense':
                    table=[b['children_x'].shape[2],b['children_y'].shape[2]]
                    if batch['spec'].get('table')!=table or table[0]*table[1]>=2**31:
                        raise ValueError('Invalid dense separable mixture table')
            if 'data_bins' in b:
                indices(b['data_bins'],b['coefs'].shape[1],'data_bins')
                if b['data_bins'].shape!=(H,R) or b['data_valid'].shape!=(H,R) or b['data_valid'].dtype!=bool:raise ValueError('Invalid data gather')
            if op in ('parametric1d_bins','parametric1d_sum'):
                for prefix in ('bin','morph'):
                    table,mask=b[prefix+'_indices'],b[prefix+'_mask']
                    indices(table,b['coefs'].shape[1],prefix+'_indices')
                    if table.ndim!=2 or table.shape[0]!=H or mask.shape!=table.shape or mask.dtype!=bool:
                        raise ValueError('Invalid parametric histogram parameter indices')
                count,morph_count=b['bin_indices'].shape[1],b['morph_indices'].shape[1]
                if (not count or b['diffs'].shape!=(H,count,morph_count) or b['sums'].shape!=b['diffs'].shape
                        or b['region'].shape!=(H,) or np.any(b['region']<0)):
                    raise ValueError('Invalid parametric histogram morph tables')
                if op=='parametric1d_bins':indices(b['data_bins'],count,'parametric1d data_bins')
            if is_nll and (b['weights'].shape!=(H,R) or np.any(b['weights']<0) or b['correction'].shape!=(H,)):raise ValueError('Invalid extended NLL buffers')
            if op=='divide' and b['children'].shape[1]!=2:raise ValueError('Division needs two inputs')
            if op=='select_pdf':
                indices(b['category'],len(discrete),'category')
                if b['category'].shape!=(H,) or any(discrete[i]['count']>b['children'].shape[1] for i in b['category']):
                    raise ValueError('Invalid MultiPdf alternative selection')
            if 'correction_table' in b:
                if not discrete or b['correction_table'].shape!=(H,len(discrete),max(entry['count'] for entry in discrete)):
                    raise ValueError('Invalid discrete correction table')
            if op.startswith('mixture_') and b['children'].shape[1]!=b['coefs'].shape[1]:raise ValueError('Mixture component/rate mismatch')
            if op.startswith('separable_mixture_') and 'children' in b:raise ValueError('Separable mixture takes grid children only')
            if op.startswith('vertical_') and b['children'].shape[1]!=2*b['coefs'].shape[1]+1:raise ValueError('Vertical component/morph mismatch')
            if op in ANALYTIC_OPERATIONS|GRID_ANALYTIC_OPERATIONS:validate_analytic_fields(op,b,R)
            if op in GRID_OPERATIONS:validate_grid_fields(op,b,R)
            if op in NUMERIC_OPERATIONS:validate_numeric_fields(op,b,batch.get('spec'),R)
            for n in ('volume','last_width'):
                if n in b and np.any(b[n]<=0):raise ValueError('Invalid bin volume/width')
            for n,value in b.items():
                if value.dtype.kind=='f' and (value.dtype!=np.float64 or not np.all(np.isfinite(value))):raise ValueError(f'Invalid numerical binned buffer {n}')


def evaluate_binned_channels(bundle,scalar_values):
    validate_binned_channels(bundle)
    if np.shape(scalar_values)!=(len(bundle.metadata['scalar_names']),):raise ValueError('Scalar vector shape mismatch')
    parts=unpack_binned(bundle);a=bundle.arrays
    fast=evaluate_fast_queries(parts['queries'],evaluate_fast_histograms(parts['histograms'],scalar_values))
    values=a['initial_values'].copy();values[a['fast_outputs']]=fast[a['fast_inputs']]
    for batch in bundle.metadata['program']:
        b=program_fields(batch,a);values[b['outputs']]=operation(batch['operation'],values,scalar_values,b,spec=batch.get('spec'))
    output=a['initial_nll'].copy()
    for batch in bundle.metadata['nll_program']:
        b=program_fields(batch,a);output[b['outputs']]=nll_batch(values,scalar_values,b)
    return output


def make_binned_function(bundle, *, gradient='ad', row_chunk_size=1024):
    import jax
    import jax.numpy as jnp
    if gradient not in ('ad', 'structural', 'structural_sequential'):
        raise ValueError('Unknown binned gradient policy')
    validate_binned_channels(bundle);parts=unpack_binned(bundle)
    # Recompute histogram morph intermediates in reverse AD rather than retain
    # them alongside the much larger event-density tape. Runtime model arrays
    # are already resident inputs and do not need additional saved copies.
    hf=jax.checkpoint(make_fast_function(parts['histograms']))
    qf=make_query_function(parts['queries'])
    component_fields={k:tuple(v.arrays) for k,v in parts.items()}
    program=tuple(bundle.metadata['program']);nll_program=tuple(bundle.metadata['nll_program']);size=len(bundle.metadata['scalar_names'])
    def histogram_queries(scalar_values,arrays):
        components={k:{n:arrays[k+'__'+n] for n in names} for k,names in component_fields.items()}
        return qf(hf(scalar_values,components['histograms']),components['queries'])
    def densities(scalar_values,arrays):
        if scalar_values.shape!=(size,):raise ValueError('Scalar vector shape mismatch')
        fast=histogram_queries(scalar_values,arrays)
        # validate_binned_channels certifies unique destinations, including all
        # fast bindings and every program output. Supplying that guarantee avoids
        # scatter-set AD bookkeeping for potentially repeated destinations.
        selected=fast.at[arrays['fast_inputs']].get(mode='promise_in_bounds',wrap_negative_indices=False)
        values=arrays['initial_values'].at[arrays['fast_outputs']].set(selected,
            unique_indices=True,mode='promise_in_bounds',wrap_negative_indices=False)
        for batch in program:
            b=program_fields(batch,arrays);values=values.at[b['outputs']].set(operation(batch['operation'],values,scalar_values,b,jnp,spec=batch.get('spec')),
                unique_indices=True,mode='promise_in_bounds',wrap_negative_indices=False)
        return values
    def evaluate(scalar_values,arrays):
        values=densities(scalar_values,arrays)
        output=arrays['initial_nll']
        for batch in nll_program:
            b=program_fields(batch,arrays);output=output.at[b['outputs']].set(nll_batch(values,scalar_values,b,jnp),unique_indices=True)
        return output
    if gradient!='ad':
        from .structural_gradient import make_structural_pullback
        return make_structural_pullback(evaluate,densities,histogram_queries,program,nll_program,
                                        row_chunk_size=row_chunk_size,sequential_shapes=gradient=='structural_sequential')
    return evaluate
