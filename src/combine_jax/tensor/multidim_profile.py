"""MultiDimFit profiles with reusable conditional executables and device starts."""
import time

from .profile_compiler import ProfileCompiler


def make_seed_scale(function, free):
    """Migrad's starting metric V0 = diag(1/g2) (MnSeedGenerator), as coordinate scales 1/sqrt(g2).

    g2: central second differences of the NLL along each free parameter, step 0.1*scale within the
    bounds (Minuit's Numerical2PGradientCalculator); without room for the step, or with g2 <= 0 or
    not finite, a parameter keeps its scale. ``inputs`` rows: point, lower, upper, scale.
    """
    import jax
    import jax.numpy as jnp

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
        g2 = (jax.lax.map(pair, (jnp.asarray(free), step))-2*center)/step**2
        seeded = jnp.where(usable & jnp.isfinite(g2) & (g2 > 0), 1/jnp.sqrt(g2), scale[free])
        return scale.at[free].set(seeded)
    return evaluate


def seeded(coordinates, reference, scale):
    """One coordinate row around ``reference``, its free parameters scaled by the seed ``scale``."""
    free = coordinates['free_indices'][0]
    scale = scale[free][None, :]
    return {**coordinates, 'reference': reference, 'scale': scale,
            'lower': (coordinates['physical_lower']-reference[:, free])/scale,
            'upper': (coordinates['physical_upper']-reference[:, free])/scale}


class MultiDimProfiler(ProfileCompiler):
    """Global fit and fixed-parameter profiles, without limit-specific bounds.

    Each conditional fit starts from the saved global solution, as native grid
    and impact fits do. Runtime coordinate indices let different nuisances share
    a single executable. Only the number of fixed parameters affects its shape.
    The full minimizer loop and the saved parameter vectors stay on the device.
    The fits start BFGS from Migrad's seed diag(1/g2) (``make_seed_scale``), so the
    EDM counts from iteration 0: the global fit of a model without RooMultiPdf indices
    with g2 at its start, the conditional fits with g2 at the global minimum (the start's
    g2 when the global fit stayed there). Global fits with indices start from the identity.
    """

    def __init__(self, model, *, conditional_parameters, max_iterations=10000,
                 compiler_memory_limit_gib=8., release_compile_cache=True,
                 compile_progress=None, fit_progress=None, defer_compile=False,
                 edm_validation='estimated', global_edm_validation=None, progress_every=0,
                 minimizer_tolerance=.1):
        import jax
        import numpy as np
        from .model import make_model_function
        from .parameter_info import model_parameter_info, fit_coordinates, COORDINATE_FIELDS
        from .profiling import make_profile_scan_function

        if not jax.config.x64_enabled:
            raise ValueError('MultiDimFit requires float64')
        if not 0 < compiler_memory_limit_gib <= 8:
            raise ValueError('Static memory guard must be positive and at most 8 GiB')
        started = time.perf_counter()
        self.info = model_parameter_info(model)
        self.names = self.info.metadata['names']
        self.discrete = 'discrete_profile' in model.metadata
        if edm_validation not in ('estimated', 'exact_hessian'):
            raise ValueError('Unknown EDM validation policy')
        global_edm_validation = global_edm_validation or edm_validation
        if global_edm_validation not in ('estimated', 'exact_hessian'):
            raise ValueError('Unknown global EDM validation policy')
        if self.discrete and 'exact_hessian' in (edm_validation, global_edm_validation):
            raise NotImplementedError('Inactive discrete-shape curvature cannot certify an exact full-space EDM')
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
        self.initial = jax.device_put(self.info.arrays['initial'])
        self.global_point = self.global_value = self.global_indices = None
        function = make_model_function(model, binned_gradient='structural_sequential')
        self._pending_compile['objective'] = (jax.jit(function), self.initial)
        self._coordinates = {}
        groups = [tuple(group) for group in conditional_parameters]
        for group in groups:
            self._check_parameters(group)
        self.seed_scale = None
        if groups or not self.discrete:
            seed = fit_coordinates(self.info)
            scale = np.ones(len(self.names))
            scale[seed['free_indices']] = seed['scale']
            a = self.info.arrays
            self._seed_inputs = jax.device_put(np.stack([a['initial'], a['lower'], a['upper'], scale]))
            self._pending_compile['seed_scale'] = (jax.jit(make_seed_scale(function, seed['free_indices'])),
                                                   self._seed_inputs)
        representatives = {len(group): group for group in groups}
        representatives[0] = ()
        if self.discrete:
            from .discrete import make_discrete_channels_function
            from .discrete_fit import make_discrete_fit_function
            small = make_discrete_channels_function(model)
            short = fit_coordinates(self.info, fixed={n: float(v) for n, v, used in
                zip(self.names, self.info.arrays['initial'], self.union, strict=True) if not used})
            self.arrays.update(jax.device_put({'discrete_fit__'+n: short[n] for n in COORDINATE_FIELDS}))
        for count, group in representatives.items():
            coordinates = self._coordinate_template({n: float(self.info.arrays['initial'][self.names.index(n)])
                                                      for n in group})
            # Native cached-NLL minimization recreates RooMinimizer and
            # resets the requested global delta68 error definition to 0.5.
            up = .5
            options = dict(max_iterations=max_iterations, stopping_criterion='edm',
                           edm_tolerance=.002*minimizer_tolerance*up,
                           edm_validation=global_edm_validation if not count else edm_validation,
                           column_batch_size=1, curvature_linearization='recompute',
                           progress_every=progress_every)
            if self.discrete:
                fit = make_discrete_fit_function(model, _full_function=function,
                    _channel_function=small, **options)
                def scan(c, a, fit=fit):
                    result = fit({n: v[0] for n, v in c.items()},
                        {n: a['discrete_fit__'+n] for n in COORDINATE_FIELDS}, a)
                    return {n: v[None, ...] for n, v in result.items()}
            else:
                scan = make_profile_scan_function(function, seed_metric=True, **options)
            key = 'global' if count == 0 else 'conditional_'+str(count)
            self._coordinates[key] = jax.device_put(coordinates)
            self._pending_compile[key] = (jax.jit(scan), self._coordinates[key])
        jax.block_until_ready(self.arrays)
        self.timings['prepare_seconds'] = time.perf_counter()-started
        if not defer_compile:
            self.compile()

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
        return {n: coordinates[n][None, ...] for n in COORDINATE_FIELDS}

    def compile(self):
        for name in tuple(self._pending_compile):
            function, argument = self._pending_compile.pop(name)
            self.executables[name] = self._compile(function, (argument, self.arrays),
                                                  name, self._compiler_memory_limit_gib)

    def _fit(self, key, coordinates, fixed, arrays):
        import jax
        from .progress import task
        start = time.perf_counter()
        name = ','.join(f'{n}={v:g}' for n, v in fixed.items()) or 'global fit'
        with task(name):
            result = jax.block_until_ready(self.executables[key](coordinates, arrays))
        elapsed = time.perf_counter()-start
        self.timings['execution_seconds'] += elapsed
        fields = ('status', 'value', 'iteration', 'function_evaluations',
                  'gradient_evaluations', 'corrected_estimated_edm',
                  'hessian_edm', 'edm_curvature_validated', 'hessian_evaluations')
        record = {n: v.item() for n, v in jax.device_get({n: result[n][0] for n in fields}).items()}
        record.update(kind=key, fixed=dict(fixed), execution_seconds=elapsed)
        if self.discrete:
            record.update({n: jax.device_get(result[n][0]).tolist() for n in
                ('discrete_indices', 'candidate_failures', 'continuous_fits', 'short_fits')})
        self.records.append(record)
        if self.fit_progress:
            self.fit_progress(dict(record))
        if record['status'] != 0:
            raise RuntimeError('Nonconverged MultiDimFit profile: '+repr(record))
        return result, record

    def _seed(self, point, arrays):
        import jax
        start = time.perf_counter()
        scale = jax.block_until_ready(self.executables['seed_scale'](self._seed_inputs.at[0].set(point), arrays))
        self.timings['seed_seconds'] = self.timings.get('seed_seconds', 0.)+time.perf_counter()-start
        return scale

    def global_minimum(self):
        self.initial_nll = float(self.executables['objective'](self.initial, self.arrays))
        c = self._coordinates['global']
        if not self.discrete:  # a fresh Migrad seeds at its start (MnSeedGenerator)
            self.seed_scale = self._seed(self.initial, self.arrays)
            c = seeded(c, c['reference'], self.seed_scale)
        result, record = self._fit('global', c, {}, self.arrays)
        self.global_point = result['values'][0]
        self.global_value = record['value']
        self.global_indices = result['discrete_indices'][0] if self.discrete else None
        if self.discrete or record['iteration']:
            self.seed_scale = None
        return record

    def profile(self, fixed):
        import jax
        import jax.numpy as jnp
        self._check_parameters(tuple(fixed))
        if self.global_point is None:
            raise RuntimeError('Run a converged global fit before profiles')
        key = 'conditional_'+str(len(fixed))
        if key not in self.executables:
            raise ValueError('This fixed-parameter count was not compiled')
        # Host validation uses the small immutable metadata, never copies the
        # current nuisance vector from the accelerator.
        c = jax.device_put(self._coordinate_template(fixed))
        indices = jnp.asarray([self.names.index(n) for n in fixed], dtype=jnp.int32)
        reference = self.global_point.at[indices].set(jnp.asarray(list(fixed.values())))[None, :]
        arrays = ({**self.arrays, 'binned__discrete_indices': self.global_indices}
                  if self.discrete else self.arrays)
        if self.seed_scale is None:
            self.seed_scale = self._seed(self.global_point, arrays)
        result, record = self._fit(key, seeded(c, reference, self.seed_scale), fixed, arrays)
        return result['values'][0], record
