"""Small device-side gradient-hull problems for nonsmooth diagnostics.

This module does not certify a fit or modify its objective/derivatives. A finite
collection of nearby gradients is only a model of local nonsmooth geometry.
The caller must independently validate any descent step or stopping decision.
"""


def minimum_norm_hull(gradients, valid=None, *, at_lower=None, at_upper=None,
                      max_iterations=4096, tolerance=1e-12):
    """Minimize half the squared box-projected convex-combination norm.

    Pairwise Frank-Wolfe transfers weight from an active vertex to the vertex
    with the smallest directional score. A small affine active-set correction
    handles nearly duplicate gradients when bound projection is linear over
    the hull. Both solvers share the iteration budget and dual-gap check.
    The quadratic upper-bound step is
    exact without bound projection. With projection it is conservative: the
    projected-gradient map is 1-Lipschitz. Every iterate is a feasible convex
    combination; ``gap`` is its simplex dual gap, not a fit convergence test.
    Return ``solved=False`` if the numerical QP budget is exhausted. Work arrays
    scale as samples * parameters, never parameters squared.
    """
    import math
    import jax
    import jax.numpy as jnp
    if gradients.ndim != 2 or gradients.dtype != jnp.float64:
        raise ValueError('gradients must be a nonempty float64 matrix')
    k, n = gradients.shape
    if not k or not n:
        raise ValueError('gradients must be a nonempty float64 matrix')
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance <= 0.:
        raise ValueError('tolerance must be finite and positive')
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    valid = jnp.ones(k, dtype=bool) if valid is None else jnp.asarray(valid)
    at_lower = jnp.zeros(n, dtype=bool) if at_lower is None else jnp.asarray(at_lower)
    at_upper = jnp.zeros(n, dtype=bool) if at_upper is None else jnp.asarray(at_upper)
    if valid.shape != (k,) or valid.dtype != jnp.bool_:
        raise ValueError('valid must be a boolean sample mask')
    for active in (at_lower, at_upper):
        if active.shape != (n,) or active.dtype != jnp.bool_:
            raise ValueError('bound masks must be boolean parameter vectors')
    # Unfilled rows may contain NaN: exclude before reductions/multiplication.
    finite = jnp.all(jnp.isfinite(jnp.where(valid[:, None], gradients, 0.)))
    matrix = jnp.where(valid[:, None], gradients, 0.)
    def project(g):
        return jnp.where((at_lower & (g > 0.)) | (at_upper & (g < 0.)), 0., g)
    norms = jnp.sum(project(matrix)**2, axis=1)
    first = jnp.argmin(jnp.where(valid, norms, jnp.inf))
    weights = jax.nn.one_hot(first, k, dtype=jnp.float64)
    def metrics(w):
        combined = w @ matrix
        projected = project(combined)
        scores = matrix @ projected
        enter = jnp.argmin(jnp.where(valid, scores, jnp.inf))
        leave = jnp.argmax(jnp.where(w > 0., scores, -jnp.inf))
        gap = jnp.maximum(0., jnp.dot(w, scores)-scores[enter])
        # Absolute solver accuracy, with a floating-point cancellation floor.
        roundoff = 64*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,
            jnp.max(jnp.linalg.norm(matrix, axis=1))*jnp.linalg.norm(projected))
        return combined, projected, scores, enter, leave, gap, jnp.maximum(tolerance, roundoff)
    pairwise_budget=max(1,max_iterations//2)
    def condition(state):
        w, iteration = state
        *_, gap, threshold = metrics(w)
        return finite & jnp.any(valid) & (iteration < pairwise_budget) & (gap > threshold)
    def body(state):
        w, iteration = state
        _, _, scores, enter, leave, _, _ = metrics(w)
        difference = matrix[enter]-matrix[leave]
        denominator = jnp.dot(difference, difference)
        step = jnp.minimum(w[leave],jnp.maximum(0.,scores[leave]-scores[enter]) /
                           jnp.where(denominator > 0.,denominator,1.))
        w = w.at[leave].add(-step).at[enter].add(step)
        return w, iteration+1
    weights, iterations = jax.lax.while_loop(condition, body, (weights,jnp.int32(0)))
    # Nearly duplicate branch samples can make pairwise transfers converge
    # slowly. An affine active-set correction solves that small QP directly
    # when projection is linear over the complete hull. Mixed bound signs
    # retain the conservative general solver and its explicit failure status.
    all_positive=jnp.all(jnp.where(valid[:,None],matrix>=0.,True),axis=0)
    all_negative=jnp.all(jnp.where(valid[:,None],matrix<=0.,True),axis=0)
    mixed=jnp.any((at_lower|at_upper)&~(all_positive|all_negative))
    blocked=(at_lower&all_positive)|(at_upper&all_negative)
    linear_matrix=jnp.where(blocked[None,:],0.,matrix)
    gram=linear_matrix@linear_matrix.T
    def affine_correct(start):
        w, count=start
        active=(w>0.)&valid
        def cond(state):
            w,active,count=state
            *_,gap,threshold=metrics(w)
            return (count<max_iterations)&(gap>threshold)
        def iteration(state):
            w,active,count=state
            _,_,_,enter,_,_,_=metrics(w)
            active=active.at[enter].set(True)
            def minor_cond(t):return ~t[3]&(t[2]<max_iterations)
            def minor(t):
                w,active,count,_=t
                block=jnp.where(active[:,None]&active[None,:],gram,0.)+jnp.diag((~active).astype(xdtype))
                one=active.astype(xdtype)
                system=jnp.zeros((k+1,k+1),dtype=xdtype).at[:k,:k].set(block)
                system=system.at[:k,k].set(one).at[k,:k].set(one)
                rhs=jnp.zeros(k+1,dtype=xdtype).at[k].set(1.)
                solution=jnp.linalg.lstsq(system,rhs,rcond=32*jnp.finfo(xdtype).eps)[0][:k]
                solution=jnp.where(active,solution,0.)
                feasible=jnp.all(solution>=0.)&jnp.all(jnp.isfinite(solution))
                negative=solution<0.
                fractions=jnp.where(negative,w/jnp.where(negative,w-solution,1.),jnp.inf)
                alpha=jnp.min(fractions)
                boundary=jnp.where(fractions==alpha,0.,(1-alpha)*w+alpha*solution)
                new=jnp.where(feasible,solution,boundary)
                new=jnp.maximum(new,0.); new=new/jnp.sum(new)
                active=jnp.where(feasible,active,active&(new>0.))
                return new,active,count+1,feasible
            w,active,count,_=jax.lax.while_loop(minor_cond,minor,(w,active,count,jnp.array(False)))
            return w,active,count
        xdtype=gradients.dtype
        w,_,count=jax.lax.while_loop(cond,iteration,(w,active,count))
        return w,count
    *_,gap,threshold=metrics(weights)
    weights,iterations=jax.lax.cond(finite&jnp.any(valid)&~mixed&(gap>threshold),
        affine_correct,lambda s:s,(weights,iterations))
    combined, projected, _, _, _, gap, threshold = metrics(weights)
    return dict(weights=weights, gradient=combined, projected_gradient=projected,
                norm=jnp.linalg.norm(projected), gap=gap, gap_tolerance=threshold,
                iterations=iterations, solved=finite & jnp.any(valid) & (gap <= threshold))


def make_local_gradient_hull(value_and_grad, *, max_samples=17,
                             gradient_tolerance=1e-6, edm_tolerance=1e-4):
    """Build bounded local hulls at two radii using exact AD samples.

    A small hull is a *sampled* stationarity check, not a theorem about the
    unsampled function. This helper returns evidence for a caller's safeguard;
    it never changes the likelihood or accepts a fit itself. The second, four
    times smaller radius must independently pass. A failed QP, nonfinite sample,
    or objective variation above the existing EDM threshold fails closed.
    """
    import jax
    import jax.numpy as jnp
    if type(max_samples) is not int or max_samples < 2:
        raise ValueError('max_samples must be an integer of at least two')

    def probe(x, value, gradient, arrays, lower, upper):
        n=x.shape[0]
        eps=32*jnp.finfo(x.dtype).eps*(1+jnp.abs(x))
        at_lower=x<=lower+eps; at_upper=x>=upper-eps
        pg=jnp.where((at_lower&(gradient>0))|(at_upper&(gradient<0)),0.,gradient)
        # This radius controls an optimization model, never a native FD gate.
        radius=jnp.minimum(gradient_tolerance,edm_tolerance/(8*jnp.maximum(1.,jnp.linalg.norm(pg))))
        def at_radius(radius):
            matrix=jnp.zeros((max_samples,n),dtype=x.dtype).at[0].set(gradient)
            initial=dict(matrix=matrix,points=jnp.broadcast_to(x,(max_samples,n)),count=jnp.int32(1),gradient=pg,
                norm=jnp.linalg.norm(pg),gap=jnp.float64(jnp.inf),gap_tolerance=jnp.float64(0.),solved=jnp.array(False),
                variation=jnp.float64(0.),finite=jnp.array(True),
                previous_point=x,distinct=jnp.array(True),qp_iterations=jnp.int32(0))
            def condition(s):
                return (s['count']<max_samples)&s['finite']&s['distinct']&(
                    (s['count']==1)|(s['norm']>gradient_tolerance))
            def body(s):
                direction=-s['gradient']/jnp.maximum(s['norm'],jnp.finfo(x.dtype).tiny)
                candidate=jnp.clip(x+radius*direction,lower,upper)
                v,g=value_and_grad(candidate,arrays)
                matrix=s['matrix'].at[s['count']].set(g)
                solution=minimum_norm_hull(matrix,jnp.arange(max_samples)<=s['count'],
                    at_lower=at_lower,at_upper=at_upper)
                return dict(matrix=matrix,points=s['points'].at[s['count']].set(candidate),count=s['count']+1,
                    gradient=solution['projected_gradient'],norm=solution['norm'],
                    gap=solution['gap'],gap_tolerance=solution['gap_tolerance'],solved=solution['solved'],
                    variation=jnp.maximum(s['variation'],jnp.abs(v-value)),
                    finite=s['finite']&jnp.isfinite(v)&jnp.all(jnp.isfinite(g)),
                    previous_point=candidate,distinct=jnp.any(candidate!=s['previous_point']),
                    qp_iterations=s['qp_iterations']+solution['iterations'])
            result=jax.lax.while_loop(condition,body,initial)
            passed=(result['count']>=2)&result['finite']&result['solved']&(
                result['norm']<=gradient_tolerance)&(result['variation']<edm_tolerance)
            return dict(gradient=result['gradient'],norm=result['norm'],gap=result['gap'],gap_tolerance=result['gap_tolerance'],
                steps=result['points'][1:]-x,changes=result['matrix'][1:]-gradient,
                valid_samples=jnp.arange(1,max_samples)<result['count'],
                sampled_stationary=passed,samples=result['count']-1,
                variation=result['variation'],solved=result['solved'],
                qp_iterations=result['qp_iterations'])
        # Execute both radii through one sample/likelihood graph. A failed
        # first radius still stops immediately; successful runs retain the
        # second radius's samples and the same maxima/counts as before.
        initial=dict(gradient=pg,norm=jnp.float64(0.),gap=jnp.float64(0.),
            gap_tolerance=jnp.float64(0.),steps=jnp.zeros((max_samples-1,n),dtype=x.dtype),
            changes=jnp.zeros((max_samples-1,n),dtype=x.dtype),
            valid_samples=jnp.zeros(max_samples-1,dtype=bool),sampled_stationary=jnp.array(True),
            samples=jnp.int32(0),variation=jnp.float64(0.),solved=jnp.array(False),
            qp_iterations=jnp.int32(0),radii_checked=jnp.int32(0))
        def next_radius(s):
            current=at_radius(jnp.where(s['radii_checked']==0,radius,.25*radius))
            return dict(current,
                samples=s['samples']+current['samples'],
                qp_iterations=s['qp_iterations']+current['qp_iterations'],
                radii_checked=s['radii_checked']+1,
                **{key:jnp.maximum(s[key],current[key])
                   for key in ('norm','gap','gap_tolerance','variation')})
        result=jax.lax.while_loop(lambda s:(s['radii_checked']<2)&s['sampled_stationary'],
                                  next_radius,initial)
        return dict(result,radius=radius)
    return probe
