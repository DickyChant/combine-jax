"""Device-resident short-combination profiling of independent MultiPdf shapes."""
COUNTERS=('iteration','function_evaluations','gradient_evaluations','line_search_evaluations',
          'roundoff_accepts','hessian_evaluations')


def recenter(coordinates,point):
    free=coordinates['free_indices']
    return {**coordinates,'reference':point,
        'lower':(coordinates['physical_lower']-point[free])/coordinates['scale'],
        'upper':(coordinates['physical_upper']-point[free])/coordinates['scale']}


def condition_shape_scales(coordinates,arrays):
    """Avoid stale tiny nominal errors preventing any BFGS secant update.

    For discrete shape coordinates only, floor the optimization scale at 1% of
    a finite native interval (0.1*max(|nominal|,1) if unbounded). This changes
    neither the physical starting point nor the bounds, EDM threshold or NLL.
    Scales are not fitted uncertainties. Common parameters retain their policy.
    """
    import jax.numpy as jnp
    free=coordinates['free_indices'];point=coordinates['reference']
    width=coordinates['physical_upper']-coordinates['physical_lower']
    floor=jnp.where(jnp.isfinite(width),.01*width,.1*jnp.maximum(jnp.abs(point[free]),1.))
    scale=jnp.where(arrays['discrete_profile__parameter_union'][free],
        jnp.maximum(coordinates['scale'],floor),coordinates['scale'])
    return recenter({**coordinates,'scale':scale},point)


def active_free(data):
    """The free coordinates a discrete fit's objective depends on: its active parameters'.

    The parameters of RooMultiPdf alternatives that are not chosen stay at their
    reference, so their gradient and Hessian rows are zero (``make_fit_function``'s
    ``free_mask``).
    """
    return data['model']['active'][data['coordinates']['free_indices']]


def lane_coordinates(membership,table,changed):
    """The most shape parameters one candidate fit of ``changed`` categories can move (host, static):
    those of the largest alternative of every category in the channels it fits."""
    import numpy as np
    membership=np.asarray(membership,dtype=bool)
    largest=np.count_nonzero(np.asarray(table),axis=2).max(axis=1)
    return max((int(largest[membership[membership[:,c]].any(axis=0) if c>=0 else slice(None)].sum())
                for c in np.unique(changed)),default=0)


def restrict(coordinates,active,count):
    """``coordinates`` on the ``count`` free parameters that hold every active one: the others have no
    gradient and stay at the reference, so the fit is the same with a metric of that size only."""
    import jax.numpy as jnp
    free=coordinates['free_indices']
    chosen=jnp.argsort(~active[free],stable=True)[:count]
    return {n:v[chosen] if n in ('free_indices','scale','lower','upper','physical_lower','physical_upper') else v
            for n,v in coordinates.items()}


def candidate_options(fit_options):
    """Fit options of the short candidate fits, which only rank RooMultiPdf choices.

    They keep the estimated EDM (strategy 0); the exact-Hessian checks of
    strategies 1 and 2 apply to the full continuous fit at the chosen indices,
    which ends every discrete pass.
    """
    return {**fit_options, 'edm_validation': 'estimated'}


def candidate_rounds(membership,offsets,*,width=None):
    """The candidate fits of a discrete pass as rounds of independent lanes (host, static).

    Candidate ``j`` (row ``j`` of ``offsets``) fits on the channels of the category
    that changed from the previous candidate (all channels when none did, as for
    the anchor), the shape parameters of every category in those channels; its
    ranking NLL changes only on the channels of those categories and of its own
    changed category, its set ``A_j``. Candidates with disjoint sets touch
    disjoint channels and parameters: they run together, each after every
    earlier candidate (native order) whose set meets its own, from which it may
    start. Returns dict(rounds=(R, L) candidate numbers, -1 in rounds with
    fewer lanes, at most ``width`` lanes per round; position=(J,) flat index of
    each candidate in ``rounds``; changed=(J,) category, -1 for none;
    affected=(J, channels) its set), or None if an offset changes two categories.
    """
    import numpy as np
    membership=np.asarray(membership,dtype=bool);offsets=np.asarray(offsets)
    if np.any(np.count_nonzero(offsets,axis=1)>1):return None
    previous=np.zeros(offsets.shape[1],dtype=offsets.dtype);rounds=[];placed=[];changed=[]
    for j,offset in enumerate(offsets):
        moved=np.flatnonzero(offset!=previous);previous=offset
        changed.append(moved.max() if len(moved) else -1)
        if not len(moved):
            affected=np.ones(len(membership),dtype=bool)
        else:
            channels=membership[:,moved.max()]
            enabled=membership[channels].any(axis=0)|(offset!=0)
            affected=membership[:,enabled].any(axis=1)
        r=1+max((q for q,a,_ in placed if np.any(a&affected)),default=-1)
        while width is not None and r<len(rounds) and len(rounds[r])>=width:r+=1
        rounds+= [[] for _ in range(r+1-len(rounds))]
        placed.append((r,affected,len(rounds[r])))
        rounds[r].append(j)
    table=np.full((len(rounds),max(map(len,rounds))),-1,dtype=np.int32)
    for i,members in enumerate(rounds):table[i,:len(members)]=members
    return dict(rounds=table,position=np.asarray([r*table.shape[1]+lane for r,_,lane in placed],dtype=np.int32),
                changed=np.asarray(changed,dtype=np.int32),affected=np.stack([a for _,a,_ in placed]))


def make_discrete_fit_function(model,*,discrete_tolerance=.001,maximum_discrete_iterations=15,
                               candidate_lanes=True,vmapped=False,_full_function=None,_channel_function=None,**fit_options):
    """Return fit(full_coordinates, short_coordinates, arrays), for one outer JIT.

    Match the native short-combination ordering and reset only the parameters
    active at the beginning of each discrete pass. The common-parameter fit and
    candidate fits retain EDM stopping; neither parameters nor choices leave the
    device. Nonconverged candidate fits are explicit failures, never silently
    omitted from the envelope. The caller must enforce the 8 GiB static guard.

    The first full fit runs as a pass without candidates, so that the program holds the full
    minimization once. ``vmapped`` (a fit inside a vmap, whose cond would run the candidates
    there too) keeps it before the loop, at the price of compiling it twice.
    """
    import jax
    import jax.numpy as jnp
    from .discrete import active_parameters,make_discrete_channels_function
    from .model import make_model_function
    from .fitting import make_fit_function
    from .profiling import PROFILE_FIELDS
    if 'discrete_profile' not in model.metadata:raise ValueError('Model lacks discrete profile maps')
    if model.metadata['discrete_profile'].get('driver')=='native_batched':
        raise ValueError('Native shared-shape maps require the batched masking replay driver')
    if discrete_tolerance<=0 or maximum_discrete_iterations<1:raise ValueError('Invalid discrete convergence policy')
    if 'covariance' in fit_options:raise ValueError('Discrete envelope does not define a covariance across index switches')
    # The limit driver shares these immutable objective closures between its
    # global and conditional solvers. Rebuilding them revalidates large model
    # arrays on the host; it changes neither objective nor fit coordinates.
    full=(_full_function if _full_function is not None else
        make_model_function(model,binned_gradient='structural_sequential'))
    small=(_channel_function if _channel_function is not None else
        make_discrete_channels_function(model))
    def objective(theta,payload):
        point=jnp.where(payload['active'],theta,payload['reference'])
        return full(point,payload['arrays'])
    def short_objective(theta,payload):
        point=jnp.where(payload['active'],theta,payload['reference'])
        return jnp.sum(jnp.where(payload['channels'],small(point,payload['arrays']),0.))
    full_fit=make_fit_function(objective,covariance=False,free_mask=active_free,**fit_options)
    short_fit=make_fit_function(short_objective,covariance=False,**candidate_options(fit_options))
    # Candidate fits on disjoint channels run as lanes of one vmapped fit, all
    # lanes' objectives from one evaluation of the discrete channels.
    plan=None
    if candidate_lanes:
        import numpy as np
        a=model.arrays
        shapes=max(1,int(np.count_nonzero(a['discrete_profile__parameter_union'])))
        # The anchor fits every channel, alone in the first round. The other lanes each carry a dense
        # BFGS metric, over the few shape parameters of their own channels (``restrict``).
        plan=candidate_rounds(a['discrete_profile__channel_categories'],a['discrete_profile__orthogonal_offsets'])
        if plan is not None:
            size=min(shapes,max(1,lane_coordinates(a['discrete_profile__channel_categories'],
                a['discrete_profile__alternative_parameters'],plan['changed'][1:])))
            plan=candidate_rounds(a['discrete_profile__channel_categories'],a['discrete_profile__orthogonal_offsets'],
                                  width=max(1,2**28//(8*size*size)))
            plan['coordinates']=size
            if plan['rounds'].shape[1]<2 or np.count_nonzero(plan['rounds'][0]>=0)!=1:plan=None
    def combined(points,active,base,indices,anchor):
        """One parameter vector and index vector holding every lane's (lanes are disjoint)."""
        point=jnp.where(jnp.any(active,axis=0),jnp.sum(jnp.where(active,points,0.),axis=0),base)
        moved=indices!=anchor
        return point,jnp.where(jnp.any(moved,axis=0),jnp.sum(jnp.where(moved,indices,0),axis=0),anchor)
    def lane_objective(theta,payload):
        point=jnp.where(payload['active'],theta,payload['reference'])
        data={**payload['arrays'],'binned__discrete_indices':payload['indices']}
        return jnp.sum(jnp.where(payload['channels'],small(point,data),0.))
    def evaluate_lanes(thetas,payload,batched,gradient):
        # The lanes share the model arrays, base point and anchor; a vmapped cond
        # (the line search's accepted step) broadcasts its operands, so these may
        # arrive as identical rows.
        shared={n:jax.tree_util.tree_map(lambda x,b:x[0] if b else x,payload[n],batched[n])
                for n in ('arrays','base','anchor')}
        payload={**payload,**shared}
        size=thetas.shape[0]
        lanes={n:payload[n] if batched[n] else jnp.broadcast_to(payload[n],(size,)+payload[n].shape)
               for n in ('active','channels','indices')}
        point,indices=combined(thetas,lanes['active'],payload['base'],lanes['indices'],payload['anchor'])
        data={**payload['arrays'],'binned__discrete_indices':indices}
        weights=lanes['channels'].astype(thetas.dtype)
        if not gradient:
            return weights@small(point,data)
        values,pullback=jax.vjp(lambda p:small(p,data),point)
        # Lanes own disjoint channels and parameters: one pullback of all their channels.
        return weights@values,jnp.where(lanes['active'],pullback(jnp.sum(weights,axis=0))[0],0.)
    lane_fit=(make_fit_function(lane_objective,covariance=False,lanes=evaluate_lanes,**candidate_options(fit_options))
              if plan is not None else None)
    def continuous(coordinates,arrays,indices):
        active=active_parameters(indices,arrays)
        data={**arrays,'binned__discrete_indices':indices}
        result=full_fit(coordinates,dict(arrays=data,active=active,reference=coordinates['reference']))
        result['values']=jnp.where(active,result['values'],coordinates['reference'])
        return {name:result[name] for name in PROFILE_FIELDS}
    def fit(coordinates,short_coordinates,arrays):
        if 'edm_target' in coordinates:  # a fallback's run-time tolerance, also of the candidate fits
            short_coordinates={**short_coordinates,'edm_target':coordinates['edm_target']}
        coordinates=condition_shape_scales(coordinates,arrays)
        short_coordinates=condition_shape_scales(short_coordinates,arrays)
        initial_indices=arrays['binned__discrete_indices']
        if vmapped:initial=continuous(coordinates,arrays,initial_indices)
        else:
            shapes=jax.eval_shape(continuous,coordinates,arrays,initial_indices)
            initial={n:jnp.zeros(v.shape,v.dtype) for n,v in shapes.items()}
            initial['values']=coordinates['reference']
        union=arrays['discrete_profile__parameter_union']
        table=arrays['discrete_profile__alternative_parameters']
        membership=arrays['discrete_profile__channel_categories']
        sizes=arrays['discrete_profile__category_sizes']
        offsets=arrays['discrete_profile__orthogonal_offsets']
        category_ids=jnp.arange(len(initial_indices))
        counts={name:initial[name] for name in COUNTERS}
        state=dict(result=initial,indices=initial_indices,delta=jnp.float64(jnp.inf),
            discrete_iteration=jnp.int32(0 if vmapped else -1),candidate_failures=jnp.int32(0),counts=counts,
            continuous_fits=jnp.int32(1 if vmapped else 0),short_fits=jnp.int32(0),
            candidate_status=jnp.zeros(len(offsets),dtype=jnp.int64),
            candidate_iterations=jnp.zeros(len(offsets),dtype=jnp.int32),
            candidate_edm=jnp.full(len(offsets),jnp.nan,dtype=jnp.float64),
            candidate_indices=jnp.zeros_like(offsets))
        def condition(s):
            return ((s['discrete_iteration']<maximum_discrete_iterations)&(s['delta']>=discrete_tolerance)
                &(s['result']['status']==0)&(s['candidate_failures']==0))
        def iteration(s):
            base=s['result']['values'];anchor=s['indices']
            reset=active_parameters(anchor,arrays)&union
            baseline=jnp.sum(small(base,{**arrays,'binned__discrete_indices':anchor}))
            start=dict(point=base,best_point=base,best_value=s['result']['value'],
                previous=anchor,best_indices=anchor,
                counts={name:value+(1 if name=='function_evaluations' else 0) for name,value in s['counts'].items()},
                failures=s['candidate_failures'])
            def lane_candidates():
                """Every candidate fit, as rounds of lanes, then the native sequential
                selection over their stored results (the same choice, point and counts)."""
                rounds=jnp.asarray(plan['rounds']);changed_at=jnp.asarray(plan['changed'])
                affected=jnp.asarray(plan['affected'])
                data={**arrays,'binned__discrete_indices':anchor}
                baseline_channels=small(base,data)
                def lane(number,written):
                    valid=number>=0;j=jnp.maximum(number,0)
                    indices=(anchor+offsets[j])%sizes
                    changed=changed_at[j]
                    channels=((changed<0)|membership[:,jnp.maximum(changed,0)])&valid
                    enabled=jnp.any(membership&channels[:,None],axis=0)
                    active=jnp.any(table[category_ids,indices]&enabled[:,None],axis=0)&union
                    return indices,channels,active,jnp.where((j>0)&reset,base,written)
                def run(written,numbers,count=None):
                    indices,channels,active,point=jax.vmap(lane,in_axes=(0,None))(numbers,written)
                    payload=dict(arrays=arrays,base=base,anchor=anchor,active=active,reference=point,
                                 channels=channels,indices=indices)
                    start=jax.vmap(lambda p:recenter(short_coordinates,p))(point)
                    if count is not None:start=jax.vmap(lambda c,a:restrict(c,a,count))(start,active)
                    result=jax.vmap(lane_fit,in_axes=(0,dict(arrays=None,base=None,anchor=None,active=0,
                        reference=0,channels=0,indices=0)))(start,payload)
                    point=jnp.where(active,result['values'],point)
                    # Each lane's full-NLL change, on the channels it can change.
                    fitted,moved=combined(point,active,base,indices,anchor)
                    change=small(fitted,{**arrays,'binned__discrete_indices':moved})-baseline_channels
                    mine=affected[jnp.maximum(numbers,0)]&(numbers>=0)[:,None]
                    value=s['result']['value']+jnp.sum(jnp.where(mine,change,0.),axis=1)
                    written=jnp.where(jnp.any(active,axis=0),jnp.sum(jnp.where(active,point,0.),axis=0),written)
                    return written,dict(point=point,active=active,value=value,indices=indices,status=result['status'],
                        edm=result['corrected_estimated_edm'],**{n:result[n] for n in COUNTERS})
                written,first=run(base,rounds[0,:1])
                _,rest=jax.lax.scan(lambda w,numbers:run(w,numbers,plan['coordinates']),written,rounds[1:])
                # The first round holds candidate 0 only.
                place=jnp.asarray(plan['position'])-(plan['rounds'].shape[1]-1)
                out=jax.tree_util.tree_map(lambda a,b:jnp.concatenate((a,b.reshape((-1,)+b.shape[2:])))[
                    jnp.maximum(place,0)],first,rest)
                def select(carry,item):
                    number,c=item
                    point=jnp.where((number>0)&reset,base,carry['point'])
                    point=jnp.where(c['active'],c['point'],point)
                    accept=(c['status']==0)&jnp.isfinite(c['value'])&(c['value']<carry['best_value'])
                    return dict(point=point,best_point=jnp.where(accept,point,carry['best_point']),
                        best_value=jnp.where(accept,c['value'],carry['best_value']),previous=c['indices'],
                        best_indices=jnp.where(accept,c['indices'],carry['best_indices']),
                        counts={name:carry['counts'][name]+c[name]+(1 if name=='function_evaluations' else 0) for name in COUNTERS},
                        failures=carry['failures']+((c['status']!=0)|~jnp.isfinite(c['value'])).astype(jnp.int32)),dict(
                            status=c['status'],iterations=c['iteration'],edm=c['edm'],indices=c['indices'])
                return jax.lax.scan(select,start,(jnp.arange(len(offsets)),out))
            def candidate(carry,item):
                number,offset=item
                indices=(anchor+offset)%sizes
                point=jnp.where((number>0)&reset,base,carry['point'])
                changed=jnp.max(jnp.where(indices!=carry['previous'],category_ids,-1))
                channels=(changed<0)|membership[:,jnp.maximum(changed,0)]
                enabled=jnp.any(membership&channels[:,None],axis=0)
                active=jnp.any(table[category_ids,indices]&enabled[:,None],axis=0)&union
                data={**arrays,'binned__discrete_indices':indices}
                result=short_fit(recenter(short_coordinates,point),
                    dict(arrays=data,active=active,reference=point,channels=channels))
                point=jnp.where(active,result['values'],point)
                # Import rejects shape sharing outside these independent channels
                # and constrained shape parameters, so native masking offsets are
                # constant in every changed parameter. Full NLL ranks the candidates.
                value=s['result']['value']+jnp.sum(small(point,data))-baseline
                accept=(result['status']==0)&jnp.isfinite(value)&(value<carry['best_value'])
                return dict(point=point,best_point=jnp.where(accept,point,carry['best_point']),
                    best_value=jnp.where(accept,value,carry['best_value']),previous=indices,
                    best_indices=jnp.where(accept,indices,carry['best_indices']),
                    counts={name:carry['counts'][name]+result[name]+(1 if name=='function_evaluations' else 0) for name in COUNTERS},
                    failures=carry['failures']+((result['status']!=0)|~jnp.isfinite(value)).astype(jnp.int32)),dict(
                        status=result['status'],iterations=result['iteration'],edm=result['corrected_estimated_edm'],indices=indices)
            def search():
                return (lane_candidates() if plan is not None else
                        jax.lax.scan(candidate,start,(jnp.arange(len(offsets)),offsets)))
            first=s['discrete_iteration']<0
            if vmapped:best,trace=search()
            else:
                # The first pass is the full fit at the initial choices alone.
                nothing=dict(status=s['candidate_status'],iterations=s['candidate_iterations'],
                             edm=s['candidate_edm'],indices=s['candidate_indices'])
                nothing=({**start,'counts':s['counts']},nothing)
                like=jax.eval_shape(search)
                nothing=jax.tree_util.tree_map(lambda x,t:jnp.asarray(x,t.dtype),nothing,like)
                best,trace=jax.lax.cond(first,lambda:nothing,search)
            result=continuous(recenter(coordinates,best['best_point']),arrays,best['best_indices'])
            return dict(result=result,indices=best['best_indices'],
                delta=jnp.where(first,jnp.inf,jnp.abs(result['value']-s['result']['value'])),
                discrete_iteration=s['discrete_iteration']+1,candidate_failures=best['failures'],
                counts={name:best['counts'][name]+result[name] for name in COUNTERS},
                continuous_fits=s['continuous_fits']+1,short_fits=s['short_fits']+jnp.where(first,0,len(offsets)).astype(jnp.int32),
                candidate_status=trace['status'],candidate_iterations=trace['iterations'],
                candidate_edm=trace['edm'],candidate_indices=trace['indices'])
        state=jax.lax.while_loop(condition,iteration,state)
        result={**state['result'],**state['counts']}
        # After the last pass Combine keeps the fit it has, converged or not in the indices
        # (CascadeMinimizer.cc:472-477): so does this, and says so (``discrete_pass_limit``).
        result['status']=jnp.where((result['status']==0)&(state['candidate_failures']!=0),6,result['status'])
        result['discrete_pass_limit']=(result['status']==0)&~(state['delta']<discrete_tolerance)
        result.update(discrete_indices=state['indices'],discrete_iteration=state['discrete_iteration'],
            discrete_delta=state['delta'],candidate_failures=state['candidate_failures'],
            continuous_fits=state['continuous_fits'],short_fits=state['short_fits'])
        result.update({name:state[name] for name in ('candidate_status','candidate_iterations','candidate_edm','candidate_indices')})
        return result
    return fit
