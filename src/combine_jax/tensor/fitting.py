"""A device fit loop followed by exact AD curvature and its unmodified inverse."""
from .optimize import make_bfgs
from .curvature import make_value_gradient_hessian
from .reported_errors import minuit_reported_errors
from .parameter_info import COORDINATE_FIELDS


COVARIANCE_STATUS = {0: 'positive_definite', 1: 'fit_not_converged',
                     2: 'nonfinite_hessian', 3: 'asymmetric_hessian',
                     4: 'nonpositive_curvature', 5: 'inverse_failed',
                     6: 'not_requested', 7: 'all_fixed'}

# Minuit2 strategy 1 (VariableMetricBuilder) checks a converged Migrad with
# MnHesse only while its covariance estimate is uncertain: Dcovar > 0.05.
MINUIT_DCOVAR_LIMIT = .05


def minuit_posdef(matrix):
    """Minuit2's MnPosDef on a symmetric matrix: ``(matrix, modified)``.

    MnHesse applies it to the second-derivative matrix before inverting it.
    A nonpositive smallest diagonal element d shifts every diagonal element
    by 0.5 + 1e-6 - d; then, if the smallest eigenvalue of the correlation
    form is not above 1e-6 times its largest (at least one), every diagonal
    element is multiplied by 1 + 0.001*largest - smallest. Positive definite
    matrices are returned unchanged.
    """
    import jax.numpy as jnp
    n = matrix.shape[0]
    epspdf = 1e-6  # max(1e-6, MnMachinePrecision.Eps2()) in double precision
    if n == 1:
        small = matrix[0, 0] < jnp.finfo(matrix.dtype).eps
        return jnp.where(small, jnp.ones_like(matrix), matrix), small
    diagonal = jnp.diag(matrix)
    dgmin = jnp.min(diagonal)
    shift = jnp.where(dgmin <= 0., .5+epspdf-dgmin, 0.)
    diagonal = diagonal+shift
    diagonal = jnp.where(diagonal < 0., 1., diagonal)
    shifted = matrix-jnp.diag(jnp.diag(matrix))+jnp.diag(diagonal)
    inverse_sqrt = 1./jnp.sqrt(diagonal)
    eigenvalues = jnp.linalg.eigvalsh(shifted*inverse_sqrt[:, None]*inverse_sqrt[None, :])
    pmin, pmax = eigenvalues[0], jnp.maximum(jnp.abs(eigenvalues[-1]), 1.)
    positive = pmin > epspdf*pmax
    scaled = shifted-jnp.diag(diagonal)+jnp.diag(diagonal*(1.+.001*pmax-pmin))
    return jnp.where(positive, shifted, scaled), (shift > 0.) | ~positive


def minuit_internal_scale(z, coordinates):
    """d(Minuit internal)/dz per free coordinate: the coordinate scale times Minuit's
    SinParameterTransformation derivative for doubly bounded parameters,
    du/dx = 2/((b-a) cos u), cos u = 2 sqrt((x-a)(b-x))/(b-a), held at Minuit's
    limit u = +-(pi/2 - 8 sqrt(eps2)) at a bound; one for other parameters."""
    import jax.numpy as jnp
    c = coordinates
    x = c['reference'][c['free_indices']]+z*c['scale']
    a, b = c['physical_lower'], c['physical_upper']
    bounded = jnp.isfinite(a) & jnp.isfinite(b)
    half = jnp.where(bounded, .5*(b-a), 1.)
    cos_u = jnp.sqrt(jnp.maximum(jnp.where(bounded, (x-a)*(b-x), 0.), 0.))/half
    floor = jnp.sin(8*jnp.sqrt(2*jnp.sqrt(4*jnp.finfo(jnp.float64).eps)))
    return c['scale']*jnp.where(bounded, 1/(half*jnp.maximum(cos_u, floor)), 1.)


def physical_parameters(z, coordinates):
    """Map feasible coordinates to physical bounds with affine AD derivatives.

    Fused origin + z*scale can round outside an exact physical bound, even when
    z equals its scaled bound. Correct that rounding in the primal value while
    retaining the affine derivative for the external NLL gradient/Hessian.
    Bounds come directly from metadata, never from an inverse scale round trip.
    """
    import jax
    import jax.numpy as jnp
    c = coordinates
    raw = c['reference'][c['free_indices']]+z*c['scale']
    bounded = jnp.clip(raw, c['physical_lower'], c['physical_upper'])
    corrected = raw+jax.lax.stop_gradient(bounded-raw)
    return c['reference'].at[c['free_indices']].set(corrected, unique_indices=True)


def lane_objectives(objective, lanes):
    """The value and the value-and-gradient of ``objective(z, data)``, whose vmap goes
    through ``lanes`` (``make_fit_function``): one call for all lanes, gradients pulled
    back to each lane's coordinates through ``physical_parameters``."""
    import jax
    import jax.numpy as jnp

    def coordinates(size, in_batched, z, data):
        z_batched, data_batched = in_batched
        z = z if z_batched else jnp.broadcast_to(z, (size,)+z.shape)
        c = jax.tree_util.tree_map(lambda x, b: x if b else jnp.broadcast_to(x, (size,)+jnp.shape(x)),
                                   data['coordinates'], data_batched['coordinates'])
        return z, c, data_batched['model']

    @jax.custom_batching.custom_vmap
    def value(z, data):
        return objective(z, data)

    @value.def_vmap
    def value_lanes(size, in_batched, z, data):
        z, c, batched = coordinates(size, in_batched, z, data)
        return lanes(jax.vmap(physical_parameters)(z, c), data['model'], batched, False), True

    @jax.custom_batching.custom_vmap
    def value_and_gradient(z, data):
        return jax.value_and_grad(objective)(z, data)

    @value_and_gradient.def_vmap
    def gradient_lanes(size, in_batched, z, data):
        z, c, batched = coordinates(size, in_batched, z, data)
        thetas, pullback = jax.vjp(lambda z: jax.vmap(physical_parameters)(z, c), z)
        values, gradients = lanes(thetas, data['model'], batched, True)
        return (values, pullback(gradients)[0]), (True, True)
    return value, value_and_gradient


def make_fit_function(function, *, covariance=True, return_matrices=True, column_batch_size=4,
                      curvature_linearization='reuse',
                      max_iterations=1000, max_linesearch=40, gradient_tolerance=1e-6,armijo_roundoff_multiplier=8.,
                      stopping_criterion='projected_gradient', edm_tolerance=1e-4, max_edm_refinements=3,
                      edm_validation='exact_hessian', inverse_update_block_size=0,inverse_transpose_gather=False,
                      rescale_small_secants=False, edm_curvature_function=None, edm_guard_patience=0,
                      progress_every=0, progress_path=False, seed_metric=False, migrad=False, free_mask=None,
                      hessian_seed=False, lanes=None, time_limit=False):
    """Return ``fit(coordinates, model_arrays)`` for one outer JIT compilation.

    Coordinates are numeric runtime fields produced by ``fit_coordinates``:
    reference, unique free_indices, positive scale, scaled lower/upper and exact
    physical_lower/physical_upper. Host setup
    validates these before dispatch; no parameter or intermediate state is copied
    to the host during fitting. The covariance is the raw inverse of the exact
    free-coordinate Hessian, transformed to physical units. At an active bound
    it is a local curvature covariance, not a bounded confidence interval.
    Invalid covariance matrices are NaN with an explicit status, never repaired.
    EDM candidates with valid positive exact curvature are checked against the
    same raw EDM threshold and refined on device using that inverse as the next
    search metric. At most max_edm_refinements refinements share the original
    iteration budget. Invalid curvature remains explicit and cannot certify EDM;
    it does not erase the optimizer's separately reported estimated-EDM status.
    Explicit ``edm_validation='estimated'`` retains exact final curvature as a
    diagnostic but disables curvature-based refinement. This is intended for
    separately validated nonsmooth objectives; it does not certify a minimum
    or covariance and never changes the estimated-EDM threshold.
    With ``covariance=False`` and estimated EDM, fitting uses only values and
    gradients. No final Hessian is evaluated; covariance/error fields remain
    explicitly unavailable. Separate HVP uncertainty calculations can follow.
    ``return_matrices=False`` omits the Hessian and covariance from the result,
    allowing XLA to eliminate quadratic-size unavailable-matrix placeholders.
    It changes neither minimization nor any requested curvature calculation;
    vector errors, convergence and curvature-status fields remain available.
    ``edm_validation='directional'`` checks exact HVP curvature along the
    largest projected-gradient coordinate and the projected-gradient direction
    before accepting estimated EDM. A failed check also tests bounded local
    gradient hulls for clipping surfaces, with the existing gradient tolerance
    at two radii. Otherwise it resets the inverse search metric and continues
    inside the same optimizer. Sampled stationarity is reported separately from
    smooth curvature; neither is a global/covariance certificate. No full
    Hessian is stored; check/repair/sample counters are in the result.
    An optional ``edm_curvature_function`` is a separately scheduled evaluation
    of the same physical objective for HVPs and local gradient-hull samples. It must be validated as
    equivalent; the main objective/gradient and requested final Hessian keep
    their original implementation.
    Optional ``inverse_update_block_size`` streams dense BFGS update temporaries;
    zero retains the original implementation and no convergence setting changes.
    ``rescale_small_secants`` is the optimizer's opt-in algebraically invariant
    secant scaling for near-stationary restarts; it leaves EDM tolerances intact.
    ``errors`` and ``curvature_errors`` are covariance diagonal square roots;
    ``reported_errors`` separately applies Minuit's bounded finite-step convention.
    ``curvature_linearization='recompute'`` rematerializes gradient intermediates
    for each Hessian column batch instead of retaining the linearization tape.
    It preserves exact AD curvature and all convergence thresholds.
    ``edm_guard_patience`` (directional validation only) and ``progress_every``
    are passed to the optimizer; see ``make_bfgs``. ``progress_path=True``
    adds the physical values of all parameters to every progress record,
    for ``combine_jax.fit_path``; it never changes the fit. ``time_limit`` is ``make_bfgs``'s.
    ``seed_metric=True`` declares the coordinate ``scale`` to be Migrad's seed
    1/sqrt(g2) (``multidim_profile.make_seed_scale``), so the initial identity
    metric is diag(1/g2): the estimated EDM may then stop the fit after its
    first accepted step instead of its first secant update, never at
    iteration 0 (see ``make_bfgs``). Exact-Hessian refinements are unchanged.
    ``edm_validation='minuit'`` is Minuit2's strategy 1 with the exact AD
    Hessian in place of MnHesse's finite differences: a converged fit is
    checked only while Migrad's covariance estimate is uncertain (its Dcovar,
    ``inverse_uncertainty``, above 0.05). The Hessian then goes through
    MnPosDef (``minuit_posdef``) to give the EDM and the metric of a continued
    search, which starts with Dcovar 0; the continued fit is checked by the
    same rule. A fit still above 10 times the EDM tolerance after
    ``max_edm_refinements`` fails, as Minuit2's final MnAboveMaxEdm check.
    The reported covariance stays the raw inverse, never the MnPosDef matrix.
    ``'exact_hessian'`` checks every converged fit, as Minuit2's strategy 2.
    ``hessian_seed`` (None: with ``'exact_hessian'`` EDM stopping, which the
    profilers pass so that strategy 2 gets it; default False) starts
    the search from the exact Hessian at the start, as Minuit2's strategy 2
    MnSeedGenerator runs MnHesse when no covariance is given: the Hessian in
    the fit's coordinates, bound-blocked and ``free_mask``-inactive rows set
    to the identity, MnPosDef, inverted, with Dcovar 0 (1 if MnPosDef changed
    it). The first EDM test still follows one step (Migrad's do-while). A
    caller's ``initial_inverse`` takes precedence, and a Hessian whose inverse
    is not finite leaves the identity (the diagonal seed) with Dcovar 1. The
    result's ``hessian_seed`` and ``hessian_seed_made_posdef`` say what was
    used; the seed Hessian counts in ``hessian_evaluations``.
    ``free_mask(data)``, if given, returns the free coordinates the objective
    depends on (``data`` holds ``coordinates`` and the ``model`` arrays). The
    others, such as the parameters of RooMultiPdf alternatives a discrete fit
    has not chosen, have zero gradient and zero Hessian rows; the exact-Hessian
    checks give them identity rows, as bound-blocked coordinates, so that
    MnPosDef and the inverse see only the coordinates that move the NLL.
    ``lanes(thetas, model, batched, gradient)``, if given, evaluates the
    objectives of several fits at once when ``fit`` is vmapped: it takes the
    physical parameter vectors of the lanes (rows of ``thetas``), their
    ``model`` data (``batched`` says which leaves have the lane axis) and
    returns the lanes' values, with their gradients by ``thetas`` if
    ``gradient``. The minimizer's evaluations then go through it (the exact
    Hessians of the EDM checks do not); unbatched, the objective is evaluated
    as usual. ``discrete_fit`` runs independent RooMultiPdf candidate fits
    this way, one evaluation of the shared channels for all of them.
    """
    import jax
    import jax.numpy as jnp
    if free_mask is not None and not callable(free_mask):
        raise ValueError('free_mask must be callable or None')
    if type(covariance) is not bool:raise ValueError('covariance must be boolean')
    if type(return_matrices) is not bool:raise ValueError('return_matrices must be boolean')
    if edm_curvature_function is not None and not callable(edm_curvature_function):
        raise ValueError('edm_curvature_function must be callable or None')
    if type(max_edm_refinements) is not int or max_edm_refinements<0:
        raise ValueError('max_edm_refinements must be a nonnegative integer')
    if edm_validation not in ('exact_hessian','minuit','estimated','directional'):
        raise ValueError('edm_validation must be exact_hessian, minuit, directional or estimated')
    hessian_check=stopping_criterion=='edm' and edm_validation in ('exact_hessian','minuit')
    minuit=stopping_criterion=='edm' and edm_validation=='minuit'
    if hessian_seed is None:
        hessian_seed=stopping_criterion=='edm' and edm_validation=='exact_hessian'
    if type(hessian_seed) is not bool:raise ValueError('hessian_seed must be boolean or None')
    if type(progress_path) is not bool:raise ValueError('progress_path must be boolean')

    def objective(z, data):return function(physical_parameters(z,data['coordinates']),data['model'])
    value_function,value_and_gradient=(objective,None) if lanes is None else lane_objectives(objective,lanes)
    def guard_objective(z, data):
        return edm_curvature_function(physical_parameters(z,data['coordinates']),data['model'])
    optimize=make_bfgs(value_function,value_and_gradient=value_and_gradient,
        max_iterations=max_iterations,max_linesearch=max_linesearch,
        gradient_tolerance=gradient_tolerance,armijo_roundoff_multiplier=armijo_roundoff_multiplier,
        stopping_criterion=stopping_criterion,edm_tolerance=edm_tolerance,
        inverse_update_block_size=inverse_update_block_size,
        inverse_transpose_gather=inverse_transpose_gather,
        rescale_small_secants=rescale_small_secants,
        edm_directional_check=edm_validation=='directional',
        edm_curvature_function=guard_objective if edm_curvature_function is not None else None,
        edm_guard_patience=edm_guard_patience,progress_every=progress_every,seed_metric=seed_metric,migrad=migrad,
        time_limit=time_limit,
        migrad_internal_scale=(lambda z,data:minuit_internal_scale(z,data['coordinates'])) if migrad else None,
        progress_parameters=(lambda z,data:physical_parameters(z,data['coordinates'])) if progress_path else None)
    curvature=make_value_gradient_hessian(objective,column_batch_size=column_batch_size,
        linearization=curvature_linearization)

    def fit(coordinates,arrays):
        c=coordinates;n=c['free_indices'].shape[0];total=c['reference'].shape[0]
        data=dict(coordinates=c,model=arrays)
        # Optional run-time fields (--cminFallbackAlgo, ``profile_compiler``): ``edm_target`` replaces
        # edm_tolerance, and ``dcovar_limit`` the Dcovar above which strategy 1 computes the
        # Hessian (infinity: never, as strategy 0).
        target=c.get('edm_target');edm_target=edm_tolerance if target is None else target
        dcovar_limit=c.get('dcovar_limit',MINUIT_DCOVAR_LIMIT)
        # An optional initial_inverse field (free x free, scaled coordinates)
        # seeds the BFGS search metric, e.g. from a nearby exact covariance.
        # Estimated-EDM acceptance still needs one accepted secant update
        # (with seed_metric, one accepted step).
        start=jnp.zeros(n,dtype=jnp.float64)
        seeded=hessian_seed and n>0 and c.get('initial_inverse') is None
        if seeded:
            # Strategy 2: MnSeedGenerator's MnHesse at the start.
            _,g0,h0=curvature(start,data)
            if free_mask is not None:
                depends=free_mask(data)
                h0=jnp.where(depends[:,None]&depends[None,:],h0,jnp.eye(n,dtype=h0.dtype))
            eps0=32*jnp.finfo(jnp.float64).eps
            blocked0=((start<=c['lower']+eps0)&(g0>0))|((start>=c['upper']-eps0)&(g0<0))
            h0=jnp.where(blocked0[:,None]|blocked0[None,:],jnp.eye(n,dtype=h0.dtype),(h0+h0.T)/2)
            posdef,seed_made=minuit_posdef(h0)
            seed_inverse=jnp.linalg.inv(posdef)
            usable=jnp.all(jnp.isfinite(seed_inverse))
            result=optimize(start,data,c['lower'],c['upper'],
                            initial_inverse=jnp.where(usable,seed_inverse,jnp.eye(n,dtype=h0.dtype)),
                            initial_inverse_uncertainty=jnp.where(usable&~seed_made,0.,1.),first_step=True,edm_target=target)
        else:
            result=optimize(start,data,c['lower'],c['upper'],initial_inverse=c.get('initial_inverse'),edm_target=target)
        if n and (covariance or hessian_check):
            def evaluate(state):
                _,_,h=curvature(state['x'],data)
                if free_mask is not None:
                    depends=free_mask(data)
                    h=jnp.where(depends[:,None]&depends[None,:],h,jnp.eye(n,dtype=h.dtype))
                finite=jnp.all(jnp.isfinite(h))
                asymmetry=jnp.max(jnp.abs(h-h.T))/jnp.maximum(1.,jnp.max(jnp.abs(h)))
                symmetric=asymmetry<=1e-8
                cholesky=jnp.linalg.cholesky(h,symmetrize_input=False)
                positive=jnp.all(jnp.isfinite(cholesky))&jnp.all(jnp.diag(cholesky)>0)
                inverse=jnp.linalg.inv(h)
                residual=jnp.max(jnp.abs(h@inverse-jnp.eye(n,dtype=h.dtype)))
                valid_inverse=jnp.all(jnp.isfinite(inverse))&(residual<=1e-6)&jnp.all(jnp.diag(inverse)>0)
                code=jnp.where(~finite,2,jnp.where(~symmetric,3,jnp.where(~positive,4,jnp.where(~valid_inverse,5,0))))
                # EDM concerns feasible motion: bound-blocked coordinates are
                # fixed in this search metric. The reported covariance remains
                # the unmodified inverse of the full physical Hessian.
                eps=32*jnp.finfo(jnp.float64).eps*(1+jnp.abs(state['x']))
                blocked=((state['x']<=c['lower']+eps)&(state['gradient']>0))|((state['x']>=c['upper']-eps)&(state['gradient']<0))
                reduced=jnp.where(blocked[:,None]|blocked[None,:],jnp.eye(n,dtype=h.dtype),h)
                made=jnp.array(False)
                if minuit:
                    # MnHesse: the search metric and EDM use MnPosDef's matrix.
                    reduced,made=minuit_posdef(reduced)
                metric=jnp.linalg.inv(reduced) if stopping_criterion=='edm' else inverse
                return h,inverse,code,asymmetry,residual,metric,made
            invalid=jnp.full((n,n),jnp.nan,dtype=jnp.float64)
            def uncertain(state):
                # Minuit2 strategy 1: MnHesse only while Dcovar > 0.05.
                return (state['status']==0)&(state['inverse_uncertainty']>dcovar_limit)
            def computes(state):
                return uncertain(state) if minuit and not covariance else state['status']==0
            def check(state):
                return jax.lax.cond(computes(state),evaluate,
                    lambda _:(invalid,invalid,jnp.int64(1),jnp.float64(jnp.nan),jnp.float64(jnp.nan),invalid,
                              jnp.array(False)),state)
            checked=check(result)
            refinements=jnp.int32(0)
            hessian_evaluations=computes(result).astype(jnp.int32)
            if hessian_check:
                def exact_edm(state, matrix):
                    pg=state['projected_gradient']
                    return .5*jnp.dot(pg,matrix@pg)
                def needs_refinement(state, curvature_result, factor=1.):
                    edm=exact_edm(state,curvature_result[5])
                    if minuit:
                        return uncertain(state)&jnp.all(jnp.isfinite(curvature_result[5]))&(
                            (edm>=factor*edm_target)|~jnp.isfinite(edm))
                    return (state['status']==0)&(curvature_result[2]==0)&((edm>=edm_target)|(edm<0)|~jnp.isfinite(edm))
                def condition(state):
                    current,matrices,count,calls=state
                    return (count<max_edm_refinements)&(current['iteration']<max_iterations)&needs_refinement(current,matrices)
                def body(state):
                    previous,matrices,count,calls=state
                    current=optimize(previous['x'],data,c['lower'],c['upper'],
                        initial_inverse=matrices[5],initial_inverse_uncertainty=0.,
                        iteration_budget=max_iterations-previous['iteration'],
                        progress_offset=previous['iteration'],edm_target=target)
                    for key in ('iteration','function_evaluations','gradient_evaluations','line_search_evaluations',
                                'resets','skipped_updates','accepted_steps','roundoff_accepts'):
                        current[key]=current[key]+previous[key]
                    current['maximum_roundoff_allowance']=jnp.maximum(current['maximum_roundoff_allowance'],previous['maximum_roundoff_allowance'])
                    return current,check(current),count+1,calls+computes(current).astype(jnp.int32)
                result,checked,refinements,hessian_evaluations=jax.lax.while_loop(condition,body,
                    (result,checked,refinements,hessian_evaluations))
                # Minuit2 fails a fit whose final EDM is above 10 times its target.
                failed=needs_refinement(result,checked,10. if minuit else 1.)
                result['status']=jnp.where(failed,5,result['status'])
            h,inv,code,asymmetry,residual,metric,made=checked
            result['hessian_made_posdef']=made
            result['hessian_edm']=.5*jnp.dot(result['projected_gradient'],metric@result['projected_gradient'])
            result['edm_curvature_validated']=(code==0)&jnp.isfinite(result['hessian_edm'])&(result['hessian_edm']>=0)&(result['hessian_edm']<edm_target)
            result['edm_refinements']=refinements
            result['hessian_evaluations']=hessian_evaluations
            code=jnp.where(result['status']==0,code,1)
            result['hessian']=h/c['scale'][:,None]/c['scale'][None,:]
            physical_cov=inv*c['scale'][:,None]*c['scale'][None,:]
            full=jnp.zeros((total,total),dtype=jnp.float64).at[
                c['free_indices'][:,None],c['free_indices'][None,:]].set(physical_cov,unique_indices=True)
            result['covariance']=jnp.where(code==0,full,jnp.full_like(full,jnp.nan))
            result['covariance_status']=code if covariance else jnp.int64(6)
            if not covariance:result['covariance']=jnp.full_like(full,jnp.nan)
            result['hessian_relative_asymmetry']=asymmetry
            result['inverse_residual']=residual
        else:
            result['hessian']=jnp.full((n,n),jnp.nan,dtype=jnp.float64)
            result['covariance']=jnp.full((total,total),jnp.nan,dtype=jnp.float64) if n or not covariance else jnp.zeros((total,total),dtype=jnp.float64)
            result['covariance_status']=jnp.int64(6) if not covariance else jnp.where(result['status']==0,7,1)
            if covariance:result['covariance']=jnp.where(result['status']==0,result['covariance'],jnp.nan)
            result['hessian_relative_asymmetry']=jnp.float64(jnp.nan)
            result['inverse_residual']=jnp.float64(jnp.nan)
        result['values']=physical_parameters(result['x'],c)
        raw=c['reference'][c['free_indices']]+result['x']*c['scale']
        result['final_coordinate_roundoff_correction']=result['values'][c['free_indices']]-raw
        result['free_gradient']=result['gradient']/c['scale']
        eps=32*jnp.finfo(jnp.float64).eps*(1+jnp.abs(result['x']))
        result['active_bounds']=(result['x']<=c['lower']+eps)|(result['x']>=c['upper']-eps)
        # The diagonal of the search metric (the BFGS or Davidon inverse Hessian) in physical units,
        # Migrad's covariance estimate without Hesse; zero for fixed parameters.
        result['inverse_diagonal']=jnp.zeros(total,dtype=jnp.float64).at[c['free_indices']].set(
            jnp.diag(result['inverse'])*c['scale']**2,unique_indices=True)
        result={k:v for k,v in result.items() if k!='inverse'}
        result.setdefault('hessian_edm',jnp.float64(0. if not n else jnp.nan))
        result.setdefault('edm_curvature_validated',(result['status']==0)&(n==0))
        result.setdefault('edm_refinements',jnp.int32(0))
        result.setdefault('hessian_evaluations',jnp.int32(0))
        result.setdefault('hessian_made_posdef',jnp.array(False))
        result['edm_refinement_enabled']=jnp.array(hessian_check)
        result['hessian_seed']=jnp.array(False) if not seeded else usable
        result['hessian_seed_made_posdef']=jnp.array(False) if not seeded else seed_made&usable
        if seeded:result['hessian_evaluations']=result['hessian_evaluations']+1
        result['errors']=jnp.sqrt(jnp.diag(result['covariance']))
        result['curvature_errors']=result['errors']
        result['converged']=result['status']==0
        result['valid_covariance']=(result['covariance_status']==0)|(result['covariance_status']==7)
        values=result['values'][c['free_indices']]
        reported,status=minuit_reported_errors(values,result['errors'][c['free_indices']],
            c['physical_lower'],c['physical_upper'],xp=jnp)
        full_reported=jnp.zeros(total,dtype=jnp.float64).at[c['free_indices']].set(reported,unique_indices=True)
        full_status=jnp.ones(total,dtype=status.dtype).at[c['free_indices']].set(status,unique_indices=True)
        result['reported_errors']=jnp.where(result['valid_covariance'],full_reported,jnp.nan)
        result['reported_error_status']=jnp.where(result['valid_covariance'],full_status,3)
        return result if return_matrices else {k:v for k,v in result.items() if k not in ('hessian','covariance')}
    return fit


def prepare_fit(model, *, initial=None, fixed=None, **options):
    """Validate neutral metadata, prepare numeric arguments, and return a JIT.

    Returns ``(compiled_function, coordinates, model_arrays)``. Dispatch with
    ``compiled_function(coordinates, model_arrays)``; results remain device arrays.
    Executable-cache policy and synchronization belong to the caller.
    """
    import jax
    from .model import make_model_function
    from .parameter_info import model_parameter_info,fit_coordinates
    c=fit_coordinates(model_parameter_info(model),initial=initial,fixed=fixed)
    coordinates={n:c[n] for n in COORDINATE_FIELDS}
    # Fit metadata is transported with the model but is not an NLL operand.
    arrays={n:a for n,a in model.arrays.items() if not n.startswith('parameter_info__')}
    function=jax.jit(make_fit_function(make_model_function(model),**options))
    return function,jax.device_put(coordinates),jax.device_put(arrays)
