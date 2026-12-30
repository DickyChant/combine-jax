"""MultiDimFit profiles with reusable conditional executables and device starts."""
import math
import time

from .profile_compiler import ProfileCompiler, fallback_plan, fallback_program, fit_controls

# EDM validations whose fit executables contain an exact AD Hessian.
HESSIAN_EDM_VALIDATIONS = ('minuit', 'exact_hessian')


class NonconvergedFit(RuntimeError):
    """A fit that ended with a nonzero status, after its fallbacks. ``record`` is its last record."""

    def __init__(self, record):
        super().__init__('Nonconverged MultiDimFit profile: '+repr(record))
        self.record = record


def _executable_kind(edm_validation):
    """What a fit executable differentiates, for the memory guard's fallback."""
    return 'hessian' if edm_validation in HESSIAN_EDM_VALIDATIONS else 'gradient'


def discrete_scan(fit):
    """Wrap a discrete fit(coordinates, short, arrays) as a one-row profile scan."""
    from .parameter_info import COORDINATE_FIELDS

    def scan(c, a):
        result = fit({n: v[0] for n, v in c.items()},
                     {n: a['discrete_fit__'+n] for n in COORDINATE_FIELDS}, a)
        return {n: v[None, ...] for n, v in result.items()}
    return scan


# A seed second difference within this many units of rounding of the NLL (eps*|NLL|) is
# rounding, not curvature: such a g2 is unusable, as a nonpositive one. Near a bound the
# step shrinks with the room (step 1e-7 on an NLL of 1.2e8 gives +-2 units in the last place).
SEED_ROUNDOFF_ULPS = 32


def unusable_seed_scale(scale, step, usable):
    """The scale of a free parameter whose seed g2 is unusable: its own, or 10x a bound-shortened step.

    The line search caps its first step where a coordinate meets its bound, so a
    parameter 1e-7 from its bound with its full scale throttles every
    coordinate's step (by room/(gradient*scale^2)), and secant updates from such
    steps are rounding (HIG-23-006: line search failed at iteration 3). Where the
    room shortened the step below 0.1*scale, the scale becomes 10x that step
    (5x the room), so the step is the one the seed took; the metric updates can
    grow it if the parameter leaves its bound.
    """
    import jax.numpy as jnp
    return jnp.where(usable & (step < .1*scale), jnp.minimum(scale, 10*step), scale)


def make_seed_scale(function, free, *, batch_size=1):
    """Migrad's starting metric V0 = diag(1/g2) (MnSeedGenerator), as coordinate scales 1/sqrt(g2).

    Returns ``evaluate(inputs, arrays)``; ``inputs`` rows are the full
    parameter vector, its lower and upper bounds and the current scales. g2
    is the central second difference of the NLL along each ``free``
    parameter, with step 0.1*scale shortened to half the room to the nearer
    bound (Minuit's Numerical2PGradientCalculator takes g2 the same way, with
    its own step). Without room for a step, with g2 <= 0 or not finite, or
    with a second difference within ``SEED_ROUNDOFF_ULPS`` units of rounding
    of the NLL, a parameter keeps its scale, or takes 10x its step where a
    bound shortened it (``unusable_seed_scale``). That costs 2n NLL evaluations for n free
    parameters, ``batch_size`` of them vectorized at a time (one: in
    sequence). Returns the full scale vector.
    """
    import jax
    import jax.numpy as jnp
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Seed batch size must be a positive integer')

    def evaluate(inputs, arrays):
        point, lower, upper, scale = inputs
        step = jnp.minimum(.1*scale, .5*jnp.minimum(point-lower, upper-point))[free]
        usable = step > 0
        step = jnp.where(usable, step, 1.)
        center = function(point, arrays)

        def pair(column):
            index, h = column
            shift = jnp.zeros_like(point).at[index].set(h)
            return function(point+shift, arrays)+function(point-shift, arrays)
        sums = jax.lax.map(pair, (jnp.asarray(free), step), batch_size=batch_size if batch_size > 1 else None)
        difference = sums-2*center
        g2 = difference/step**2
        resolved = jnp.abs(difference) > SEED_ROUNDOFF_ULPS*jnp.finfo(center.dtype).eps*jnp.maximum(1., jnp.abs(center))
        good = usable & jnp.isfinite(g2) & (g2 > 0) & resolved
        seeded = jnp.where(good, 1/jnp.sqrt(jnp.where(good, g2, 1.)), unusable_seed_scale(scale[free], step, usable))
        return scale.at[free].set(seeded)
    return evaluate


def seeded(coordinates, reference, scale):
    """One coordinate row around ``reference``, its free parameters scaled by the full ``scale`` vector."""
    free = coordinates['free_indices'][0]
    scale = scale[free][None, :]
    return {**coordinates, 'reference': reference, 'scale': scale,
            'lower': (coordinates['physical_lower']-reference[:, free])/scale,
            'upper': (coordinates['physical_upper']-reference[:, free])/scale}


def scaled_eigen(hessian, scale):
    """Ascending eigenvalues and eigenvectors of the symmetrized Hessian in optimization-scale units."""
    import jax
    import jax.numpy as jnp
    return jax.jit(lambda h, d: jnp.linalg.eigh(d[:, None]*(h+h.T)/2*d[None, :]))(hessian, jnp.asarray(scale))


def saddle_free_covariance(values, vectors, scale):
    """Inverse Hessian with every nonpositive scaled eigenvalue replaced by its magnitude.

    ``values`` and ``vectors`` come from ``scaled_eigen``. Positive
    eigen-directions keep their exact curvature; a negative eigenvalue gives
    way to |lambda| and an exactly flat one to n eps max|lambda|. This is a
    covariance for ranking parameters and seeding fits only, never for
    reported uncertainties. Minuit's MnPosDef instead inflates the whole
    diagonal by 0.001 lambda_max - lambda_min, which changes every direction.
    Returns the covariance in physical units and how many eigenvalues changed.
    """
    import jax
    import jax.numpy as jnp

    def build(values, vectors, scale):
        floor = values.shape[0]*jnp.finfo(values.dtype).eps*jnp.maximum(jnp.max(jnp.abs(values)), 1.)
        magnitude = jnp.where(values > 0, values, jnp.maximum(-values, floor))
        inverse = (vectors/magnitude[None, :])@vectors.T
        return scale[:, None]*(inverse+inverse.T)/2*scale[None, :], jnp.sum(values <= 0)
    covariance, replaced = jax.jit(build)(values, vectors, jnp.asarray(scale))
    return covariance, int(replaced)


def curvature_diagnostics(hessian, names, scale, *, count=5, members=6, eigen=None):
    """Why a Hessian is not a covariance: its nonpositive diagonal and smallest eigen-directions.

    Eigenvalues are those of the Hessian in units of each parameter's
    optimization scale (``scaled_eigen``, or ``eigen`` when already
    computed), so directions of different parameters compare. Each of the
    ``count`` smallest lists the ``members`` parameters that dominate its
    eigenvector.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    values, vectors = scaled_eigen(hessian, scale) if eigen is None else eigen
    values = np.asarray(jax.device_get(values))
    smallest = []
    for k in range(min(count, len(values))):
        vector = np.asarray(jax.device_get(vectors[:, k]))
        order = np.argsort(-np.abs(vector))[:members]
        smallest.append(dict(eigenvalue=float(values[k]),
                             parameters={names[i]: float(vector[i]) for i in order}))
    diagonal = np.asarray(jax.device_get(jnp.diagonal(hessian)))
    bad = np.flatnonzero(~(diagonal > 0))
    lead = smallest[0] if smallest else None
    summary = (f'{int(np.sum(values <= 0))} nonpositive of {len(values)} scaled eigenvalues, '
               f'{len(bad)} nonpositive diagonal entries'
               +(f'; smallest {lead["eigenvalue"]:.3g} along '+', '.join(
                   f'{n} {v:+.2f}' for n, v in list(lead['parameters'].items())[:3]) if lead else ''))
    return dict(summary=summary, nonpositive_eigenvalues=int(np.sum(values <= 0)),
                largest_eigenvalue=float(values[-1]) if len(values) else None, smallest=smallest,
                nonpositive_diagonal={names[i]: float(diagonal[i]) for i in bad[:50]},
                nonpositive_diagonal_count=int(len(bad)))


class MultiDimProfiler(ProfileCompiler):
    """Global fit and fixed-parameter profiles, without limit-specific bounds.

    Each conditional fit starts from the saved global solution, as native grid
    and impact fits do. Runtime coordinate indices let different nuisances share
    a single executable. Only the number of fixed parameters affects its shape.
    The full minimizer loop and the saved parameter vectors stay on the device.

    BFGS starts from Migrad's seed metric diag(1/g2) (``make_seed_scale``,
    2n NLL evaluations, timed as ``timings['seed_seconds']``). The global fit
    of a model without RooMultiPdf indices takes g2 at its start, also when
    restarted from another point (``global_seed_scale``); conditional fits
    take g2 at the global minimum, once per global fit (``seed_scale``),
    reusing the start's g2 only when the global fit ended exactly there.
    Those fits run with ``seed_metric``: the estimated EDM may stop them
    after one accepted step, never at iteration 0 unless the gradient is
    exactly zero. Models with RooMultiPdf indices keep the identity in the
    imported scales and the usual rule (one secant update) for every fit:
    their driver also runs short fits in its own coordinates and refits
    after index switches, and seeded conditional fits changed which of two
    nearly tied choices they ended on. Batched impact lanes keep their
    conditional-covariance metric.
    ``seed_batch_size`` vectorizes that many seed evaluations at a time.
    ``seed_method='compressed'`` (opt-in; ``'direct'`` is the default) takes the same g2 from 2K+1
    evaluations of the model's term vector, K colours of parameters that share
    no channel or constraint term (``seed.py``); ``'direct'`` takes the 2n NLL
    evaluations. ``seed_report`` records the method, K and why a compressed
    seed fell back to the direct one.
    """

    def __init__(self, model, *, conditional_parameters, max_iterations=10000,
                 compiler_memory_limit_gib=8., release_compile_cache=True,
                 compile_progress=None, fit_progress=None, defer_compile=False,
                 edm_validation='estimated', global_edm_validation=None, progress_every=0,
                 progress_path=False, hessian_batch_size=1, minimizer_tolerance=.1, discrete_tolerance=.001,
                 seed_batch_size=1, minimizer='bfgs', seed_method='direct', fallback_algorithms=(),
                 all_discrete_combinations=False, fit_seconds=None):
        """``minimizer_tolerance`` is Combine's --cminDefaultMinimizerTolerance T: fits
        stop at EDM < 0.002*T*Up, as Migrad. ``discrete_tolerance`` is
        --cminDiscreteMinTol, the RooMultiPdf iteration tolerance on the NLL.
        ``minimizer`` 'migrad' (the CLI's default) takes Migrad's steps
        (``make_bfgs(migrad=True)``) in continuous fits, 'bfgs' BFGS's; discrete fits
        keep BFGS. With Migrad, as with Minuit2, the estimated EDM can pass far from the
        minimum of a near-degenerate valley; strategy 1's check
        (``edm_validation='minuit'``) catches it. ``fallback_algorithms`` are the parsed
        --cminFallbackAlgo entries: a fit that fails is continued with each in turn until one
        converges, as Combine's CascadeMinimizer (``profile_compiler.fallback_plan``); a
        fallback whose strategy needs another executable compiles it when first needed. Every attempt is in ``records``; a failed one
        that a fallback rescued says ``rescued_by_fallback``."""
        import jax
        import numpy as np
        from .model import make_model_function, make_profile_values
        from .parameter_info import model_parameter_info, fit_coordinates, COORDINATE_FIELDS

        if not jax.config.x64_enabled:
            raise ValueError('MultiDimFit requires float64')
        if not 0 < compiler_memory_limit_gib <= 16:
            raise ValueError('Static memory guard must be positive and at most 16 GiB')
        if type(hessian_batch_size) is not int or hessian_batch_size < 1:
            raise ValueError('Hessian batch size must be a positive integer')
        if minimizer not in ('bfgs', 'migrad'):
            raise ValueError('minimizer must be bfgs or migrad')
        if not (math.isfinite(minimizer_tolerance) and minimizer_tolerance > 0):
            raise ValueError('Minimizer tolerance must be positive and finite')
        # Columns of the global covariance's Hessian per vmapped batch; halved if
        # the static memory guard trips. The value is the same for every width.
        self.hessian_batch_size = hessian_batch_size
        if type(seed_batch_size) is not int or seed_batch_size < 1:
            raise ValueError('Seed batch size must be a positive integer')
        self.seed_batch_size = seed_batch_size
        self.discrete_tolerance = discrete_tolerance
        if seed_method not in ('compressed', 'direct'):
            raise ValueError('seed_method must be compressed or direct')
        started = time.perf_counter()
        self.info = model_parameter_info(model)
        self.names = self.info.metadata['names']
        self.discrete = 'discrete_profile' in model.metadata
        # The RooCategory of each entry of the profiled index vectors (``global_indices``, records).
        self.categories = ([c['name'] for c in model.metadata['discrete_profile']['categories']]
                           if self.discrete else [])
        if edm_validation not in ('estimated', 'minuit', 'exact_hessian'):
            raise ValueError('Unknown EDM validation policy')
        global_edm_validation = global_edm_validation or edm_validation
        if global_edm_validation not in ('estimated', 'minuit', 'exact_hessian'):
            raise ValueError('Unknown global EDM validation policy')
        self.union = (model.arrays['discrete_profile__parameter_union'].copy()
                      if self.discrete else np.zeros(len(self.names), dtype=bool))
        self.release_compile_cache = release_compile_cache
        self.compile_progress, self.fit_progress = compile_progress, fit_progress
        self.compiler_memory, self.executables, self.records = {}, {}, []
        self.timings = dict(prepare_seconds=0., lower_seconds=0., compile_seconds=0.,
                            cache_release_seconds=0., execution_seconds=0.)
        self._compiler_memory_limit_gib = compiler_memory_limit_gib
        self._pending_compile = {}
        self.arrays = jax.device_put({n: a for n, a in model.arrays.items()
                                     if not n.startswith('parameter_info__')})
        self.start_profiles = None  # the start values of ``profile_names``; the runtime sets them
        self._first_arrays = None  # the first dataset's, once another is loaded (``load_data``)
        self.initial = jax.device_put(self.info.arrays['initial'])
        self.global_point = self.global_value = self.global_indices = None
        # Values of parameters the model holds constant that outputs still name, such as POIs
        # fixed by --floatOtherPOIs 0; the runtime sets them.
        self.constants = {}
        # The analytic Barlow-Beeston parameters are solved, not fitted; outputs that name them
        # take their solution at the fit (profile_values).
        self.profile_names, self._profile_values = make_profile_values(model)
        # None: a conditional fit below the global fit raises BelowGlobalMinimum (a global restart);
        # a list (--jax-global-restarts 0): it is listed there and written as it is (methods.multidim).
        self.below_global = None
        # Gradients pull back through all instances of a shape operator at once,
        # and exact AD Hessians (strategy 1 and 2 EDM checks, the global
        # covariance) reuse the gradient's linearization for every column. The
        # first executable to trip the static guard switches this driver to the
        # memory-saving pair, sequential shape pullbacks with Hessian
        # intermediates recomputed per column (``_economize``): on HIG-21-012
        # a gradient takes 32 ms instead of 2.4 ms and a Hessian 69 s instead of
        # 2 s, the same to 1e-11. Discrete fits are built here for both pairs.
        self._functions = {policy: make_model_function(model, binned_gradient=policy)
                           for policy in ('structural', 'structural_sequential')}
        self.gradient_policy = next(iter(self._functions))
        self.curvature_linearization = 'reuse'
        function = self._function = self._functions[self.gradient_policy]
        # Native cached-NLL minimization recreates RooMinimizer and
        # resets the requested global delta68 error definition to 0.5.
        up = .5
        self._minimizer_tolerance, self._up = minimizer_tolerance, up
        self._global_edm_validation = global_edm_validation
        self._fallbacks = list(fallback_algorithms or ())
        # The nominal EDM check of each fit executable: its fallbacks' strategy -1.
        self._validations = {}
        self._fit_options = dict(max_iterations=max_iterations, stopping_criterion='edm',
                                 edm_tolerance=.002*minimizer_tolerance*up, edm_validation=edm_validation,
                                 # Strategy 2 ('exact_hessian') starts from the exact Hessian (Minuit2's seed).
                                 hessian_seed=None,
                                 column_batch_size=1, curvature_linearization='reuse',
                                 migrad=minimizer == 'migrad' and not self.discrete,
                                 progress_every=progress_every, progress_path=progress_path)
        # --jax-max-fit-seconds: a global or conditional fit (its RooMultiPdf search included) past it
        # ends not converged, and no fallback continues it. Not the batched impact lanes.
        self._fit_seconds = fit_seconds
        if fit_seconds is not None:
            if not (math.isfinite(fit_seconds) and fit_seconds > 0):
                raise ValueError('The time limit of a fit must be positive and finite')
            self._fit_options['time_limit'] = True
        self._curvature = self.curvature_record = self._curvature_failure = self._saddle_free = None
        self.global_hessian = None
        self.failed_lanes, self.impact_seed_covariance = [], None
        self._pending_compile['objective'] = (lambda: jax.jit(function), self.initial, None)
        # Migrad's seed: the global fit's at its start, the conditional fits' at the global point.
        self.global_seed_scale = self.seed_scale = self._seed_point = None
        self.common_seed = None  # a discrete search's scales (``seed.common_scale``)
        seed = fit_coordinates(self.info)
        scale = np.ones(len(self.names))
        scale[seed['free_indices']] = seed['scale']
        a = self.info.arrays
        self._seed_free = seed['free_indices']
        self._seed_inputs = jax.device_put(np.stack([a['initial'], a['lower'], a['upper'], scale]))
        # 'compressed' (``seed.py``) takes the same g2 from per-term second differences of
        # parameters that share no term; 'direct' from 2n full-NLL evaluations.
        self.seed_method, self.seed_report = seed_method, {}
        self._seed_terms = self._seed_plan = None
        if seed_method == 'compressed' and not self.discrete:
            from .model import make_model_terms, LIKELIHOOD_KINDS
            if model.metadata.get('kind') in LIKELIHOOD_KINDS:
                self._seed_terms = make_model_terms(model, binned_gradient=self.gradient_policy)
            else:
                self.seed_report['reason'] = 'model has no term decomposition'
        self._coordinates = {}
        groups = [tuple(group) for group in conditional_parameters]
        for group in groups:
            self._check_parameters(group)
        representatives = {len(group): group for group in groups}
        representatives[0] = ()
        self.discrete_driver = None
        if self.discrete:
            from .discrete import make_discrete_channels_function
            channel_functions = {policy: make_discrete_channels_function(model, gradient=policy)
                                 for policy in self._functions}
            # Independent shapes use the sequential native ordering; shared
            # shapes (e.g. HIG-23-006) need the native masking replay driver.
            self.discrete_driver = model.metadata['discrete_profile'].get('driver', 'independent')
            if all_discrete_combinations:
                self.discrete_driver = 'all_combinations'
                from .discrete_combinations import make_all_combinations_fit_function as factory
            elif self.discrete_driver == 'native_batched':
                from .discrete_batched_fit import make_batched_discrete_fit_function as factory
            elif self.discrete_driver == 'independent':
                from .discrete_fit import make_discrete_fit_function as factory
            else:
                raise ValueError('Unknown imported discrete profile driver: '+repr(self.discrete_driver))

            def discrete_fit(policy, options, **variant):
                return factory(model, _full_function=self._functions[policy],
                               _channel_function=channel_functions[policy],
                               discrete_tolerance=discrete_tolerance, **variant, **options)
            short = fit_coordinates(self.info, fixed={n: float(v) for n, v, used in
                zip(self.names, self.info.arrays['initial'], self.union, strict=True) if not used})
            self.arrays.update(jax.device_put({'discrete_fit__'+n: short[n] for n in COORDINATE_FIELDS}))
            # Built now, for every memory policy (``_economize``), so that the
            # returned closures hold no reference to the host model. The
            # strategy 1 and 2 checks see only the active parameters (``active_free``).
            # The EDM checks of fallbacks that need a program of their own (``fallback_program``).
            extra = {fallback_program(nominal, plan['edm_validation']) for nominal in {edm_validation, global_edm_validation}
                     for plan in fallback_plan(self._fallbacks, minimizer_tolerance, nominal)}
            self._discrete_fits = {(validation, policy, linearization): discrete_fit(policy, dict(
                self._fit_options, edm_validation=validation, curvature_linearization=linearization))
                for validation in {edm_validation, global_edm_validation, *extra} for policy in self._functions
                for linearization in ('reuse', 'recompute')}
            # Impact lanes run the fit inside a vmap (``make_discrete_fit_function``'s ``vmapped``).
            self._lane_discrete_fits = self._discrete_fits if self.discrete_driver != 'independent' else {
                (edm_validation, policy, linearization): discrete_fit(policy, dict(
                    self._fit_options, edm_validation=edm_validation, curvature_linearization=linearization), vmapped=True)
                for policy in self._functions for linearization in ('reuse', 'recompute')}
        for count, group in representatives.items():
            self._register(count, group, global_edm_validation if not count else edm_validation)
        # The global fit takes Migrad's seed (g2) at its start, so the direct seed
        # compiles with the fits; a compressed seed is planned at its first point
        # (``seed.py``). Discrete fits take no seed: only conditional fits at the
        # global choices do, and those compile at their first use (``_fixed_choice_executable``).
        if not self.discrete and seed_method == 'direct':
            self._pending_compile['seed_scale'] = self._seed_entry()
        jax.block_until_ready(self.arrays)
        self.timings['prepare_seconds'] = time.perf_counter()-started
        if not defer_compile:
            self.compile()

    def _register(self, count, group, validation):
        """Queue the fit executable with ``group`` (``count`` parameters) fixed, the global fit
        for none; with RooMultiPdf indices also the conditional fit at the global choices."""
        import jax
        key = 'global' if count == 0 else 'conditional_'+str(count)
        self._coordinates[key] = jax.device_put(self._coordinate_template(
            {n: float(self.info.arrays['initial'][self.names.index(n)]) for n in group}))
        kind = _executable_kind(validation)
        builder = self._discrete_builder if self.discrete else self._scan_builder
        self._validations[key] = validation
        self._pending_compile[key] = (builder(validation), self._coordinates[key], kind)

    def _seed_entry(self):
        """The direct seed as a queued executable: halved past the static guard (``seed.py``)."""
        from .seed import direct_seed_function, halve_seed_batch
        return (lambda: direct_seed_function(self), (self.initial, self._seed_inputs), lambda: halve_seed_batch(self))

    def _check_parameters(self, names):
        if not names or len(set(names)) != len(names):
            raise ValueError('Conditional parameters must be distinct and nonempty')
        for name in names:
            if name not in self.names:
                raise ValueError('Unknown profile parameter '+name)
            i = self.names.index(name)
            if self.info.arrays['lower'][i] == self.info.arrays['upper'][i]:
                raise ValueError('Cannot profile imported fixed parameter '+name)
            if self.union[i]:
                raise NotImplementedError('Profiling a discrete component shape parameter requires a restricted short fit: '+name)

    def _coordinate_template(self, fixed):
        from .parameter_info import fit_coordinates, COORDINATE_FIELDS
        coordinates = fit_coordinates(self.info, fixed=fixed)
        validation = self._fit_options['edm_validation'] if fixed else self._global_edm_validation
        return {**{n: coordinates[n][None, ...] for n in COORDINATE_FIELDS},
                **fit_controls(self._minimizer_tolerance, self._up, validation)}

    def _seed(self, point, arrays):
        """Migrad's seed scales at ``point`` (a full parameter vector), compiled on first use (``seed.py``)."""
        from .seed import seed_scale
        return seed_scale(self, point, arrays)

    def _common_scale(self, point, arrays):
        """A discrete search's scales, taken once per dataset (``seed.common_scale``)."""
        from .seed import common_scale
        return common_scale(self, point, arrays)

    def _conditional_seed(self, arrays):
        """Migrad's seed at the global point, taken once per global point."""
        if self._seed_point is not self.global_point:
            self.seed_scale = self._seed(self.global_point, arrays)
            self._seed_point = self.global_point
        return self.seed_scale

    def _scan_builder(self, edm_validation):
        """The profile scan for the driver's current memory policies: built now, and
        again only if a guard trip switches them before it compiles."""
        import jax
        from .profiling import make_profile_scan_function
        built = {}

        def current():
            policy = self.gradient_policy, self.curvature_linearization
            if policy not in built:
                built[policy] = jax.jit(make_profile_scan_function(self._function, seed_metric=True, **dict(
                    self._fit_options, edm_validation=edm_validation, curvature_linearization=policy[1])))
            return built[policy]
        current()
        return current

    def _discrete_builder(self, edm_validation):
        """The discrete profile scan for the current Hessian linearization, as ``_scan_builder``."""
        import jax
        built = {}

        def current():
            key = edm_validation, self.gradient_policy, self.curvature_linearization
            if key not in built:
                built[key] = jax.jit(discrete_scan(self._discrete_fits[key]))
            return built[key]
        return current

    def _economize(self, kind):
        """After an executable of ``kind`` ('gradient', 'hessian' or None for NLL
        only) trips the static guard: switch this and every later executable to
        sequential shape pullbacks and recomputed Hessian intermediates. Returns
        False if nothing is left to change for that kind."""
        if kind is None:
            return False
        if self.gradient_policy == 'structural':
            self.gradient_policy = 'structural_sequential'
            self._function = self._functions[self.gradient_policy]
            self.curvature_linearization = self._fit_options['curvature_linearization'] = 'recompute'
            return True
        if kind == 'hessian' and self.curvature_linearization == 'reuse':
            self.curvature_linearization = self._fit_options['curvature_linearization'] = 'recompute'
            return True
        return False

    def compile(self):
        """Compile the queued executables (``_compile_all``); a guard trip economizes (``_economize``)."""
        pending, self._pending_compile = self._pending_compile, {}
        entries = {name: (build, argument, kind if callable(kind) else (lambda kind=kind: self._economize(kind)))
                   for name, (build, argument, kind) in pending.items()}
        fits = {name: entries.pop(name) for name in list(entries) if name in self._validations}
        if self.low_memory:
            self._compile_fits(fits)
            fits = {}
        self.executables.update(self._compile_all({**entries, **fits}, self._compiler_memory_limit_gib))
        self._fit_entries = {**(self._fit_entries or {}), **fits}

    def _fit(self, key, coordinates, fixed, arrays):
        """Run the ``key`` fit, then its fallbacks (``fallback_plan``) while it fails. A fallback runs in the
        fit's own executable unless its strategy needs another (``fallback_program``)."""
        import jax
        result, record = self._attempt(key, coordinates, fixed, arrays)
        used = key, coordinates, None
        failed = []
        plans = fallback_plan(self._fallbacks, self._minimizer_tolerance, self._validations[key]) \
            if self._fallbacks and record['status'] != 0 and not record.get('time_limit') else []
        for plan in plans:
            if record['status'] == 0:
                break
            failed.append(record)
            # A discrete search (global and --robustFit-like conditional fits) or a continuous fit
            # (no RooMultiPdf, or at the global choices: ``_fixed_choice_executable``).
            search = self.discrete and not key.endswith('_fixed_choice')
            program = fallback_program(self._validations[key], plan['edm_validation'])
            name = key if program == self._validations[key] else f'{key}_fallback_{program}'
            if name not in self._validations:
                builder = self._discrete_builder if search else self._scan_builder
                kind = _executable_kind(program)
                template = self._coordinates[key.removesuffix('_fixed_choice')]
                self._compile_fits({name: (builder(program), template, lambda kind=kind: self._economize(kind))})
                self._validations[name] = program
            # Combine continues the failed minimization from where it stopped, RooMultiPdf
            # indices included; a fresh Migrad seeds there.
            reference = result['values']
            if self.discrete and 'discrete_indices' in result:
                arrays = {**arrays, 'binned__discrete_indices': result['discrete_indices'][0]}
            c = self._coordinates[key.removesuffix('_fixed_choice')]
            if search:
                restart = seeded(c, reference, self._common_scale(reference[0], arrays))
            else:
                restart = seeded(c, reference, self._seed(reference[0], arrays))
            restart.update(jax.device_put(fit_controls(plan['tolerance'], self._up, plan['edm_validation'])))
            result, record = self._attempt(name, restart, fixed, arrays, fallback=plan)
            used = name, restart, plan
        if record['status'] != 0:
            raise NonconvergedFit(record)
        result, record = self._continue_stalled(result, record, used, fixed, arrays)
        for earlier in failed:
            earlier['rescued_by_fallback'] = record['fallback']
        return result, record

    def _continue_stalled(self, result, record, used, fixed, arrays):
        """Continue a converged fit whose exact curvature along single parameters shows that its estimated EDM
        was false (``stalled.py``), from its end point, those parameters rescaled by that curvature. The
        record of the fit left behind lists them as ``stalled``, its continuation's as ``continues_stalled``. A continuation that fails keeps the lowest
        fit found. After a RooMultiPdf search the check is at the chosen indices, and the continuation
        searches again from them. Not with an exact-Hessian EDM."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from .stalled import (CANDIDATES, MAX_CONTINUATIONS, STALLED_DROP, make_second_derivatives,
                              single_parameter_drop, steep_parameters)
        name, coordinates, plan = used
        if 'projected_gradient' not in result or self._validations[name] == 'exact_hessian':
            return result, record
        free = np.asarray(jax.device_get(coordinates['free_indices'][0]))
        for _ in range(MAX_CONTINUATIONS):
            steep = steep_parameters(jax.device_get(result['projected_gradient'][0]))
            if not steep or record.get('time_limit'):
                break
            point = result['values'][0]
            if self.discrete and 'discrete_indices' in result:
                arrays = {**arrays, 'binned__discrete_indices': result['discrete_indices'][0]}
            indices = np.full(CANDIDATES, free[steep[0]], dtype=np.int32)
            indices[:len(steep)] = free[steep]
            arguments = (point, jnp.asarray(indices), arrays)
            while 'second_derivatives' not in self.executables:
                try:
                    self.executables['second_derivatives'] = self._compile(
                        jax.jit(make_second_derivatives(self._function)), arguments, 'second_derivatives',
                        self._compiler_memory_limit_gib)
                except MemoryError:
                    if not self._economize('gradient'):
                        record['stalled_check'] = 'skipped: static memory guard'
                        return result, record
            second = np.asarray(jax.device_get(self.executables['second_derivatives'](*arguments)))
            slope, values = (np.asarray(jax.device_get(v)) for v in (result['free_gradient'][0], point))
            low, high = (np.asarray(jax.device_get(coordinates[n][0])) for n in ('physical_lower', 'physical_upper'))
            found = []
            scale = np.ones(len(self.names))
            scale[free] = np.asarray(jax.device_get(coordinates['scale'][0]))
            for position, h in zip(steep, second):
                i = int(free[position])
                drop = single_parameter_drop(values[i], slope[position], h, low[position], high[position])
                if h > 0:
                    scale[i] = 1/np.sqrt(h)
                if drop > STALLED_DROP:
                    found.append(dict(parameter=self.names[i], value=float(values[i]), gradient=float(slope[position]),
                                      second_derivative=float(h), expected_drop=drop))
            if not found:
                break
            record['stalled'] = found
            coordinates = seeded(coordinates, result['values'], jnp.asarray(scale))
            continued, new = self._attempt(name, coordinates, fixed, arrays, fallback=plan,
                                           note=dict(continues_stalled=found))
            if new['status'] != 0 or new['value'] > record['value']:
                new['rescued_by_fallback'] = 'the fit it continued'  # which is kept
                self.records.append(self.records.pop(self.records.index(record)))
                break
            result, record = continued, new
        return result, record

    def _attempt(self, key, coordinates, fixed, arrays, fallback=None, note=None):
        import jax
        from .progress import deadline, fit_finished, task
        executable = self._fit_executable(key)  # with --jax-low-memory it may compile here
        name = ','.join(f'{n}={v:g}' for n, v in fixed.items()) or 'global fit'
        if fallback is not None:
            name += ' (fallback '+fallback['option']+')'
        start = time.perf_counter()
        with task(name), deadline(self._fit_seconds):
            result = jax.block_until_ready(executable(coordinates, arrays))
        elapsed = time.perf_counter()-start
        self.timings['execution_seconds'] += elapsed
        fields = ('status', 'value', 'iteration', 'function_evaluations',
                  'gradient_evaluations', 'corrected_estimated_edm',
                  'hessian_edm', 'edm_curvature_validated', 'hessian_evaluations')
        fields += tuple(n for n in ('inverse_uncertainty', 'hessian_made_posdef') if n in result)
        record = {n: v.item() for n, v in jax.device_get({n: result[n][0] for n in fields}).items()}
        record.update(kind=key.split('_fallback')[0], fixed=dict(fixed), execution_seconds=elapsed, **(note or {}))
        if fallback is not None:
            record.update(fallback=fallback['option'], fallback_tolerance=fallback['tolerance'],
                          fallback_edm_validation=fallback['edm_validation'],
                          fallback_substituted=fallback['substituted'])
        if self._fit_seconds is not None and record['status'] != 0 and elapsed >= self._fit_seconds:
            record['time_limit'] = self._fit_seconds
        if 'edm_close_to_limit' in result:
            record['edm_close_to_limit'] = bool(jax.device_get(result['edm_close_to_limit'][0]))
        if self.discrete and 'discrete_indices' in result:
            record.update({n: jax.device_get(result[n][0]).tolist() for n in
                ('discrete_indices', 'candidate_failures', 'continuous_fits', 'short_fits')})
            if 'discrete_pass_limit' in result:
                record['discrete_pass_limit'] = bool(jax.device_get(result['discrete_pass_limit'][0]))
        elif self.discrete:  # a fit at the global choice of every RooMultiPdf
            record['discrete_indices'] = jax.device_get(arrays['binned__discrete_indices']).tolist()
        self.records.append(record)
        with task(name):
            fit_finished(record, self._fit_options)
        if self.fit_progress:
            self.fit_progress(dict(record))
        return result, record

    def profile_values(self, point):
        """The analytic Barlow-Beeston parameters ``profile_names`` solved at the fit ``point``."""
        import numpy as np
        return dict(zip(self.profile_names, np.asarray(self._profile_values(point, self.arrays)).tolist()))

    def load_data(self, changes):
        """Take another dataset of the same layout (a toy): ``changes`` are its arrays that differ from
        the first model's. The compiled fits stay; everything measured on the previous data is dropped."""
        import jax
        if self._first_arrays is None:
            self._first_arrays = dict(self.arrays)
        unknown = set(changes)-set(self._first_arrays)
        if unknown:
            raise ValueError('Not arrays of the compiled model: '+', '.join(sorted(unknown)))
        self.arrays = {**self._first_arrays, **jax.device_put(dict(changes))}
        self.global_point = self.global_value = self.global_indices = None
        # The common scales (``seed.common_scale``) stay: a starting metric, of the same model.
        self.global_seed_scale = self.seed_scale = self._seed_point = None
        self._curvature = self.curvature_record = self._curvature_failure = self._saddle_free = None
        self.global_hessian = None
        self.failed_lanes, self.impact_seed_covariance = [], None

    def global_minimum(self, start=None, indices=None):
        """The global fit, from the imported initial values or from ``start``.

        ``start`` is a full parameter vector, e.g. that of a conditional fit
        that went below the global fit; parameters frozen in the global fit
        must keep their values, and ``indices`` that fit's RooMultiPdf choices, from which the
        discrete search then starts. The same executable runs, with its reference
        point and scaled bounds moved there. Without RooMultiPdf indices the
        fit starts from Migrad's seed taken at its start point.
        """
        import jax.numpy as jnp
        self.initial_nll = float(self.executables['objective'](self.initial, self.arrays))
        if self.start_profiles is not None and self.profile_names:
            # Combine's NLL before the fit has the autoMCStats parameters at their start values, not solved.
            self.initial_nll = float(self._function(self.initial, self.arrays, jnp.asarray(self.start_profiles)))
        c = self._coordinates['global']
        reference = c['reference']
        if start is not None:
            reference = jnp.asarray(start)[None, :]
            if reference.shape != c['reference'].shape:
                raise ValueError('A global restart needs a full parameter vector')
            free = c['free_indices'][0]
            frozen = jnp.ones(reference.shape[1], dtype=bool).at[free].set(False)
            if bool(jnp.any(frozen & (reference[0] != c['reference'][0]))):
                raise ValueError('A global restart cannot move parameters frozen in the global fit')
        if not self.discrete:
            # A fresh Migrad seeds at its start (MnSeedGenerator).
            self.global_seed_scale = self._seed(reference[0], self.arrays)
            c = seeded(c, reference, self.global_seed_scale)
        else:
            c = seeded(c, reference, self._common_scale(reference[0], self.arrays))
        arrays = self.arrays
        if self.discrete and indices is not None:
            initial = self.arrays['binned__discrete_indices']
            arrays = {**arrays, 'binned__discrete_indices': jnp.asarray(indices, dtype=initial.dtype)}
        result, record = self._fit('global', c, {}, arrays)
        if start is not None:
            record['restart'] = True
        self.global_point = result['values'][0]
        self.global_value = record['value']
        # Conditional fits take g2 at the global minimum: the start's when the fit ended there.
        if not self.discrete and bool(jnp.all(self.global_point == reference[0])):
            self.seed_scale, self._seed_point = self.global_seed_scale, self.global_point
        else:
            self.seed_scale = self._seed_point = None
        self.failed_lanes, self.impact_seed_covariance = [], None
        self._curvature = self.curvature_record = self._curvature_failure = self._saddle_free = None
        self.global_hessian = None
        self.global_indices = result['discrete_indices'][0] if self.discrete else None
        return record

    def profile(self, fixed, *, search=True):
        """The conditional fit with ``fixed`` parameters held, from the global point.

        With RooMultiPdf indices, ``search`` runs the discrete search in the fit (Combine's
        minimizer with its discrete loop, as in --robustFit 1 and at impact edges); without it
        the fit keeps the global choice of every index, as Combine's Minos does, and starts from
        Migrad's seed there.
        """
        import jax
        import jax.numpy as jnp
        self._check_parameters(tuple(fixed))
        if self.global_point is None:
            raise RuntimeError('Run a converged global fit before profiles')
        key = 'conditional_'+str(len(fixed))
        if key not in self._validations:
            raise ValueError('This fixed-parameter count was not compiled')
        # Host validation uses the small immutable metadata, never copies the
        # current nuisance vector from the accelerator.
        c = jax.device_put(self._coordinate_template(fixed))
        indices = jnp.asarray([self.names.index(n) for n in fixed], dtype=jnp.int32)
        reference = self.global_point.at[indices].set(jnp.asarray(list(fixed.values())))[None, :]
        if self.discrete and search:
            arrays = {**self.arrays, 'binned__discrete_indices': self.global_indices}
            c = seeded(c, reference, self._common_scale(reference[0], arrays))
        else:
            arrays = ({**self.arrays, 'binned__discrete_indices': self.global_indices} if self.discrete
                      else self.arrays)
            if self.discrete:
                key = self._fixed_choice_executable(key)
            c = seeded(c, reference, self._conditional_seed(arrays))
        result, record = self._fit(key, c, fixed, arrays)
        return result['values'][0], record

    def _fixed_choice_executable(self, key):
        """The continuous conditional fit of a RooMultiPdf model at fixed indices, compiled
        at first use together with the seed it starts from (``_compile_all``)."""
        name = key+'_fixed_choice'
        if name not in self._validations:
            validation = self._fit_options['edm_validation']
            self._validations[name] = validation
            kind = _executable_kind(validation)
            entries = {name: (self._scan_builder(validation), self._coordinates[key],
                              lambda: self._economize(kind))}
            if self.seed_method == 'direct' or self._seed_terms is None:
                entries.setdefault('seed_scale', self._seed_entry())
            if self.low_memory:
                self._compile_fits({name: entries.pop(name)})
            self.executables.update(self._compile_all(
                {n: e for n, e in entries.items() if n not in self.executables}, self._compiler_memory_limit_gib))
            self._fit_entries.update({name: entries[name]} if name in entries else {})
        return name

    def ensure_conditional(self, count):
        """Compile the executable for ``count`` fixed parameters if it is missing."""
        key = 'conditional_'+str(count)
        if key in self._validations:
            return
        a = self.info.arrays
        group = [n for n, lo, hi in zip(self.names, a['lower'], a['upper'], strict=True) if lo != hi][:count]
        if len(group) != count:
            raise ValueError('Fewer floating parameters than the fixed-parameter count')
        self._register(count, group, self._fit_options['edm_validation'])
        self.compile()

    def _require_global(self):
        if self.global_point is None:
            raise RuntimeError('Run a converged global fit first')

    def global_covariance(self, *, saddle_free=False):
        """Exact AD Hessian of the NLL in the global free parameters at the global minimum, inverted.

        Returns ``dict(free=<global free indices>, covariance=<device matrix>,
        saddle_free=False)``. Computed once per global fit; a Hessian that is
        not positive definite raises, since Hesse uncertainties are then
        undefined. A finite, symmetric one with nonpositive eigenvalues still
        ranks parameters and seeds profile fits: with ``saddle_free`` its
        ``saddle_free_covariance`` is returned instead, marked
        ``saddle_free=True``. A failure is remembered, so a later call never
        recomputes the Hessian.

        With profiled discrete choices it is the curvature at the global
        choice of every RooMultiPdf: the Hessian covers the parameters active
        for that choice, and each inactive shape parameter (flat there) gets a
        decoupled variance of its squared optimization scale. That Hessian and
        its parameters stay in ``global_hessian``, also when it is no covariance.
        """
        import jax
        import jax.numpy as jnp
        import numpy as np
        from .fitting import COVARIANCE_STATUS
        from .parameter_info import fit_coordinates
        self._require_global()
        if self._curvature is not None:
            return self._curvature
        if self._curvature_failure is not None:
            if saddle_free and self._saddle_free is not None:
                return self._saddle_free
            raise RuntimeError(self._curvature_failure)
        coordinates = fit_coordinates(self.info)
        free = coordinates['free_indices']
        active_free, arrays = free, self.arrays
        if self.discrete:
            from .discrete import active_parameters
            arrays = {**self.arrays, 'binned__discrete_indices': self.global_indices}
            active = np.asarray(jax.device_get(active_parameters(self.global_indices, self.arrays)))
            active_free = free[active[free]]
        arguments = (self.global_point, jax.device_put(active_free), arrays)

        def embed(covariance, active_free):
            if len(active_free) == len(free):
                return covariance
            position = {int(j): k for k, j in enumerate(free)}
            rows = np.array([position[int(j)] for j in active_free])
            embedded = jnp.diag(jnp.asarray(coordinates['scale'])**2)
            return embedded.at[rows[:, None], rows[None, :]].set(covariance)
        key, width = self._curvature_executable(
            lambda: self._function, arguments, len(active_free),
            'curvature' if len(active_free) == len(free) else f'curvature_{len(active_free)}')
        start = time.perf_counter()
        result = jax.block_until_ready(self.executables[key](*arguments))
        elapsed = time.perf_counter()-start
        self.global_hessian = dict(active=active_free, hessian=result['hessian'])
        self.timings['execution_seconds'] += elapsed
        summary = {n: jax.device_get(result[n]).item() for n in ('status', 'value', 'asymmetry', 'inverse_residual')}
        status = int(summary['status'])
        self.curvature_record = dict(summary, kind='curvature', covariance_status=COVARIANCE_STATUS[status],
                                     free_parameters=int(len(free)), execution_seconds=elapsed,
                                     column_batch_size=width, linearization=self.curvature_linearization,
                                     gradient_policy=self.gradient_policy)
        if self.discrete:
            self.curvature_record.update(active_parameters=int(len(active_free)),
                                         discrete_indices=np.asarray(jax.device_get(self.global_indices)).tolist())
        if status != 0:
            message = 'Global Hessian is not a valid covariance: '+COVARIANCE_STATUS[status]
            if status in (3, 4, 5):
                try:
                    names = [self.names[int(j)] for j in active_free]
                    slot = {int(j): k for k, j in enumerate(free)}
                    scale = np.asarray(coordinates['scale'])[[slot[int(j)] for j in active_free]]
                    eigen = scaled_eigen(result['hessian'], scale)
                    diagnostics = curvature_diagnostics(result['hessian'], names, scale, eigen=eigen)
                    self.curvature_record['diagnostics'] = diagnostics
                    message += '; '+diagnostics['summary']
                    if status == 4:
                        covariance, replaced = saddle_free_covariance(*eigen, scale)
                        self._saddle_free = dict(free=free, saddle_free=True,
                                                 covariance=embed(covariance, active_free))
                        self.curvature_record['saddle_free'] = dict(replaced_eigenvalues=replaced)
                except Exception as error:  # never mask the failure itself
                    self.curvature_record['diagnostics_error'] = repr(error)
            self._curvature_failure = message
            if saddle_free and self._saddle_free is not None:
                return self._saddle_free
            raise RuntimeError(message)
        self._curvature = dict(free=free, covariance=embed(result['covariance'], active_free), saddle_free=False)
        return self._curvature

    def _curvature_executable(self, function, arguments, columns, name):
        """Compile ``make_global_curvature(function())`` for ``arguments`` within the static guard: the
        memory-saving pair first (``_economize``, which changes ``function()``), then fewer Hessian
        columns at a time. Returns the executable's key and its column batch."""
        import jax
        from .batched_impacts import make_global_curvature
        width = min(self.hessian_batch_size, max(columns, 1))
        while True:
            key = name+(f'_columns{width}' if width > 1 else '')
            if key in self.executables:
                break
            self._evict_fits()
            try:
                self.executables[key] = self._compile(
                    jax.jit(make_global_curvature(function(), column_batch_size=width,
                                                  linearization=self.curvature_linearization)),
                    arguments, key, self._compiler_memory_limit_gib)
                break
            except MemoryError:
                if self._economize('hessian'):
                    continue
                if width == 1:
                    raise
                width //= 2
        self.hessian_batch_size = width
        return key, width

    def hesse_hessian(self):
        """The exact Hessian of Combine's Hesse at the global minimum: ``dict(active, profiles, hessian)``.

        CascadeMinimizer::hesse turns the analytic Barlow-Beeston minimization off and runs Migrad again
        before Hesse (CascadeMinimizer.cc:308-318): its matrix covers the global free parameters
        (``active``, those of ``global_hessian``) and the analytic parameters ``profile_names`` at their
        solution there (``profiles``), the joint minimum. Without such parameters it is
        ``global_hessian``'s matrix, also when that is no covariance.
        """
        import jax
        import jax.numpy as jnp
        import numpy as np
        if self.global_hessian is None:
            try:
                self.global_covariance()
            except RuntimeError:
                if self.global_hessian is None:
                    raise
        active = np.asarray(jax.device_get(self.global_hessian['active']))
        if not self.profile_names:
            return dict(active=active, profiles=np.zeros(0), hessian=self.global_hessian['hessian'])
        profiles = self._profile_values(self.global_point, self.arrays)
        size = len(self.names)

        def joint():
            function = self._function
            return lambda point, arrays: function(point[:size], arrays, point[size:])
        arrays = ({**self.arrays, 'binned__discrete_indices': self.global_indices} if self.discrete
                  else self.arrays)
        free = np.concatenate((active, size+np.arange(len(self.profile_names))))
        arguments = (jnp.concatenate((self.global_point, profiles)), jax.device_put(free), arrays)
        key, _ = self._curvature_executable(joint, arguments, len(free),
                                            f'hesse_curvature_{len(active)}_{len(self.profile_names)}')
        result = jax.block_until_ready(self.executables[key](*arguments))
        return dict(active=active, profiles=np.asarray(jax.device_get(profiles)), hessian=result['hessian'])

    def impact_crossings(self, parameters, *, delta_nll, batch_size=8, tolerance=5e-4, max_rounds=12,
                         lane_count=None, discrete_every_fit=True):
        """Both profile-interval ends of every parameter, as lanes of one device call.

        Returns one dict per (parameter, side), lower first: the fixed value,
        its DeltaNLL, the lane status (``batched_impacts.LANE_STATUS``), the
        conditional fit's parameter vector and work counters. Accepted lanes
        are added to ``records``; the others go to ``failed_lanes`` for the
        caller to redo sequentially. A MemoryError from the static guard
        halves the batch width and recompiles. ``lane_count`` pads the call
        with copies of its last lane to at least that many lanes, so that
        calls of different sizes share one executable.
        """
        import jax
        import jax.numpy as jnp
        import numpy as np
        from .batched_impacts import make_impact_lanes, LANE_STATUS, ACCEPTED, LANE_FIELDS
        from .parameter_info import fit_coordinates
        if not parameters or len(set(parameters)) != len(parameters):
            raise ValueError('Distinct impact parameters required')
        for name in parameters:
            self._check_parameters((name,))
        # The covariance only seeds each lane's crossing guess and BFGS metric; every
        # end is still a converged conditional fit at the target DeltaNLL.
        curvature = self.global_covariance(saddle_free=True)
        self.impact_seed_covariance = 'saddle_free' if curvature['saddle_free'] else 'exact'
        coordinates = fit_coordinates(self.info)
        free = coordinates['free_indices']
        position = {int(j): k for k, j in enumerate(free)}
        specs = []
        for name in parameters:
            i = self.names.index(name)
            keep = np.array([k for k in range(len(free)) if k != position[i]], dtype=np.int32)
            for side in (-1., 1.):
                specs.append(dict(index=np.int32(i), side=np.float64(side), free=free[keep].astype(np.int32),
                                  slot=np.int32(position[i]), keep=keep))
        scale = np.ones(len(self.names))
        scale[free] = coordinates['scale']
        a = self.info.arrays
        shared = dict(point=self.global_point, minimum=jnp.float64(self.global_value),
                      covariance=curvature['covariance'], free=jax.device_put(free),
                      lower=jax.device_put(a['lower']), upper=jax.device_put(a['upper']),
                      scale=jax.device_put(scale), delta=jnp.float64(delta_nll),
                      coupled=jax.device_put(~self.union),
                      indices=(self.global_indices if self.discrete else jnp.zeros(1, dtype=jnp.int32)))
        if lane_count is not None and (type(lane_count) is not int or lane_count < 1):
            raise ValueError('lane_count must be a positive integer')
        count = len(specs)
        target = max(count, lane_count or 0)
        width = min(batch_size, target)
        # Each lane holds its dense conditional seed and BFGS inverse. A width
        # whose arguments and those two matrices per lane already exceed the
        # guard is not compiled: XLA can run out of memory while autotuning it.
        resident = sum(getattr(x, 'nbytes', 0) for x in jax.tree_util.tree_leaves((shared, self.arrays)))
        while width > 1 and resident+width*2*8*(len(free)-1)**2 > self._compiler_memory_limit_gib*2**30:
            width //= 2
        while True:
            padded = specs+[specs[-1]]*(target-count)
            padded += [specs[-1]]*(-len(padded) % width)
            lanes = jax.device_put({n: np.stack([s[n] for s in padded]) for n in LANE_FIELDS})
            key = f'impact_lanes_{len(padded)}x{width}'+('' if discrete_every_fit or not self.discrete else '_edges')
            if key in self.executables:
                break
            self._evict_fits()
            run = make_impact_lanes(self._function, batch_size=width, tolerance=tolerance,
                                    max_rounds=max_rounds, discrete_every_fit=discrete_every_fit,
                                    discrete_fit=(self._lane_discrete_fits[self._fit_options['edm_validation'],
                                                                      self.gradient_policy, self.curvature_linearization]
                                        if self.discrete else None),
                                    **self._fit_options)
            try:
                self.executables[key] = self._compile(jax.jit(run), (lanes, shared, self.arrays), key,
                                                      self._compiler_memory_limit_gib)
                break
            except MemoryError:
                if self._economize(_executable_kind(self._fit_options['edm_validation'])):
                    continue
                if width == 1:
                    raise
                width //= 2
        self.impact_batch_size = width
        start = time.perf_counter()
        result = jax.device_get(jax.block_until_ready(self.executables[key](lanes, shared, self.arrays)))
        elapsed = time.perf_counter()-start
        self.timings['execution_seconds'] += elapsed
        output = []
        for k, spec in enumerate(specs):
            name = self.names[int(spec['index'])]
            lane = dict(parameter=name, side='lower' if spec['side'] < 0 else 'upper',
                        value=float(result['t'][k]), delta_nll=float(result['delta_nll'][k]),
                        status=LANE_STATUS[int(result['status'][k])], rounds=int(result['rounds'][k]),
                        slope=float(result['slope'][k]), fit_status=int(result['fit_status'][k]),
                        **{n: int(result[n][k]) for n in ('iterations', 'function_evaluations',
                                                          'gradient_evaluations')})
            if self.discrete:
                lane['discrete_indices'] = np.asarray(result['indices'][k]).tolist()
            record = dict(lane, kind='impact_lane', fixed={name: lane['value']},
                          value=self.global_value+lane['delta_nll'], iteration=lane['iterations'],
                          status=0 if lane['status'] in ACCEPTED else lane['fit_status'] or 1,
                          batch_size=width, execution_seconds=elapsed/count, amortized_seconds=True)
            if lane['status'] in ACCEPTED:
                self.records.append(record)
                if self.fit_progress:
                    self.fit_progress(dict(record))
            else:
                self.failed_lanes.append(record)
            output.append(dict(lane, values=np.asarray(result['values'][k])))
        return output
