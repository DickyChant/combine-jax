"""Reusable conditional profiles for expected limits, with device-resident starts."""
import math
import time


from .profile_compiler import ProfileCompiler


class LimitProfiler(ProfileCompiler):
    """Compile global/conditional fits once; copy only scalar diagnostics per fit.

    The outer crossing controller is framework-neutral Python. Each minimizer
    loop remains inside JIT, and the nuisance warm-start vector stays on device.
    No host likelihood accumulation or final dense Hessian is used.
    ``compile_kinds`` omits executables a stage will never use. Opting into
    ``release_compile_cache`` clears process-wide JAX tracing caches; explicit
    executables and the persistent disk compilation cache remain usable.
    """

    def __init__(self, model, poi, *, r_max=None, confidence_level=.95,
                 compiler_memory_limit_gib=8., max_iterations=10000,
                 global_up=None, global_start_fraction=.01,
                 compile_kinds=('global', 'conditional', 'unprofiled'),
                 release_compile_cache=False, compile_progress=None, fit_progress=None,
                 defer_compile=False, progress_every=0, progress_path=False,
                 minimizer_tolerance=.1, discrete_tolerance=.001):
        """``minimizer_tolerance`` is Combine's --cminDefaultMinimizerTolerance T: fits
        stop at EDM < 0.002*T*Up, as Migrad. ``discrete_tolerance`` is
        --cminDiscreteMinTol, the RooMultiPdf iteration tolerance on the NLL."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from .model import make_model_function
        from .parameter_info import model_parameter_info, fit_coordinates, COORDINATE_FIELDS
        from .profiling import make_profile_scan_function

        if not jax.config.x64_enabled:
            raise ValueError('Expected limits require JAX float64')
        if not (math.isfinite(minimizer_tolerance) and minimizer_tolerance > 0):
            raise ValueError('Minimizer tolerance must be positive and finite')
        if not 0 < compiler_memory_limit_gib <= 8:
            raise ValueError('The expected-limit static guard must not exceed 8 GiB')
        if (not compile_kinds or len(set(compile_kinds)) != len(compile_kinds)
                or set(compile_kinds) - {'global', 'conditional', 'unprofiled'}):
            raise ValueError('Select distinct global, conditional or unprofiled executables')
        # Explicit executables survive cache release. This opt-in mode bounds
        # host tracing/compiler memory without changing the numerical program.
        self.release_compile_cache = release_compile_cache
        self.compile_progress = compile_progress
        self.fit_progress = fit_progress
        start = time.perf_counter()
        info = model_parameter_info(model)
        names = info.metadata['names']
        if poi not in names:
            raise ValueError(f'Unknown POI {poi}')
        self.index = names.index(poi)
        self.names = names
        i = self.index
        if info.arrays['lower'][i] == info.arrays['upper'][i]:
            raise ValueError('Expected-limit POI must be floating in the imported model')
        if info.arrays['lower'][i] > 0 or info.arrays['upper'][i] <= 0:
            raise ValueError('POI bounds must include zero and a positive search interval')
        self.r_max = float(info.arrays['upper'][i] if r_max is None else r_max)
        if not np.isfinite(self.r_max) or self.r_max <= 0:
            raise ValueError('A finite positive rMax is required')
        point = info.arrays['initial'].copy()
        point[i] = 0.
        conditional = fit_coordinates(info, initial=point, fixed={poi: 0.})
        global_c = fit_coordinates(info, initial=point)
        k = list(global_c['free_indices']).index(i)
        if not 0 <= global_start_fraction <= 1:
            raise ValueError('Global start fraction must lie in [0, 1]')
        global_c['reference'][i] = global_start_fraction * self.r_max
        global_c['scale'][k] = .1 * self.r_max
        global_c['physical_lower'][k] = 0.
        global_c['physical_upper'][k] = self.r_max
        for c in (global_c, conditional):
            free = c['free_indices']
            c['lower'] = (c['physical_lower'] - c['reference'][free]) / c['scale']
            c['upper'] = (c['physical_upper'] - c['reference'][free]) / c['scale']
        self.coordinates = {
            'global': jax.device_put({n: global_c[n][None, ...] for n in COORDINATE_FIELDS}),
            'conditional': jax.device_put({n: conditional[n][None, ...] for n in COORDINATE_FIELDS})}
        self.arrays = jax.device_put({n: a for n, a in model.arrays.items() if not n.startswith('parameter_info__')})
        self.discrete = 'discrete_profile' in model.metadata
        if self.discrete:
            union=model.arrays['discrete_profile__parameter_union']
            short=fit_coordinates(info,initial=point,fixed={n:float(v) for n,v,use in
                zip(names,point,union,strict=True) if not use})
            self.arrays.update(jax.device_put({'discrete_fit__'+n:short[n] for n in COORDINATE_FIELDS}))
        self.warm = jax.device_put(point)
        function = make_model_function(model, binned_gradient='structural_sequential')
        if self.discrete:
            from .discrete import make_discrete_channels_function
            short_function = make_discrete_channels_function(model)
        self.executables = {}
        self._pending_compile = {}
        self._compiler_memory_limit_gib = compiler_memory_limit_gib
        self.compiler_memory = {}
        self.timings = dict(prepare_seconds=time.perf_counter()-start, compile_seconds=0., lower_seconds=0.,
                            cache_release_seconds=0.)
        self.records = []
        self.global_seed_checks = []
        self._global_point = None
        self._global_indices = None
        self._global_value = None
        self.poi = poi
        # AsymptoticLimits requests the median-crossing Up, but native
        # CascadeMinimizer::improve recreates RooMinimizer for CachingSimNLL
        # and resets Up to its default 0.5, even without bin-stat parameters.
        # Match that measured effective setting, independently of the CL.
        up_global = .5 if global_up is None else float(global_up)
        if not np.isfinite(up_global) or up_global <= 0:
            raise ValueError('Global error definition must be positive and finite')
        self.fit_error_definitions = dict(global_fit=up_global, conditional=.5)
        for name, up in [('global', up_global), ('conditional', .5)]:
            if name not in compile_kinds:
                continue
            options=dict(max_iterations=max_iterations,stopping_criterion='edm',
                edm_tolerance=.002*minimizer_tolerance*up,edm_validation='estimated',progress_every=progress_every,
                progress_path=progress_path)
            if self.discrete:
                from .discrete_fit import make_discrete_fit_function
                discrete_fit=make_discrete_fit_function(model,_full_function=function,
                    _channel_function=short_function,discrete_tolerance=discrete_tolerance,**options)
                def scan(coordinates,arrays,discrete_fit=discrete_fit):
                    result=discrete_fit({n:v[0] for n,v in coordinates.items()},
                        {n:arrays['discrete_fit__'+n] for n in COORDINATE_FIELDS},arrays)
                    return {n:v[None,...] for n,v in result.items()}
            else:scan = make_profile_scan_function(function,**options)
            self._pending_compile[name] = (jax.jit(scan), self.coordinates[name])
        if 'unprofiled' in compile_kinds:
            self._pending_compile['unprofiled'] = (jax.jit(function), self.warm)
        self.initial = jax.device_put(info.arrays['initial'])
        self._jax, self._jnp = jax, jnp
        jax.block_until_ready(self.arrays)
        self.timings['prepare_seconds'] = time.perf_counter()-start
        if not defer_compile:
            self.compile()

    def compile(self):
        """Compile prepared objectives after the caller can release host arrays.

        The default constructor still compiles immediately. Deferred preparation
        lets a GPU-only owner discard its neutral NumPy model before compiler
        workers are created, while device buffers and objective metadata remain.
        """
        for name in tuple(self._pending_compile):
            function, coordinates = self._pending_compile.pop(name)
            self.executables[name] = self._compile(function,
                (coordinates, self.arrays), name, self._compiler_memory_limit_gib)

    def _accept(self, result, kind, mu):
        jax = self._jax
        fields = ('status', 'value', 'iteration', 'function_evaluations',
                  'gradient_evaluations', 'corrected_estimated_edm')
        if self.discrete:
            fields+=('discrete_iteration','discrete_delta','candidate_failures','continuous_fits','short_fits')
        summary = {k: v.item() for k, v in jax.device_get({k: result[k][0] for k in fields}).items()}
        if self.discrete:
            summary.update({k:jax.device_get(result[k][0]).tolist() for k in
                ('discrete_indices','candidate_status','candidate_iterations','candidate_edm','candidate_indices')})
        if kind == 'global':
            # Export once after the global loop finishes. A failed or unresolved
            # later crossing can then be diagnosed from this exact starting
            # point, rather than reconstructing it with another fit.
            summary['parameter_names'] = list(self.names)
            summary['parameter_values'] = jax.device_get(result['values'][0]).tolist()
        summary.update(kind=kind, mu=mu)
        self.records.append(summary)
        if self.fit_progress is not None:
            self.fit_progress(dict(summary))
        if summary['status'] != 0:
            raise RuntimeError(f'{kind} fit failed at {self.poi}={mu}: {summary}')
        self.warm = result['values'][0]
        if self.discrete:
            self.arrays['binned__discrete_indices']=result['discrete_indices'][0]
        if kind == 'global':
            self._global_point = self.warm
            self._global_indices = self.arrays.get('binned__discrete_indices')
            self._global_value = float(summary['value'])
        return float(summary['value'])

    def global_minimum(self, initial=None):
        c = self.coordinates['global']
        if initial is not None:
            reference = self._jnp.asarray(initial)[None, :]
            if reference.shape != c['reference'].shape:
                raise ValueError('Global initial point has the wrong shape')
            free = c['free_indices'][0]
            c = {**c, 'reference': reference,
                'lower': (c['physical_lower']-reference[:, free])/c['scale'],
                'upper': (c['physical_upper']-reference[:, free])/c['scale']}
        from .progress import task
        with task('global fit'):
            result = self._jax.block_until_ready(self.executables['global'](c, self.arrays))
        return self._accept(result, 'global', None)

    def __call__(self, mu):
        value = self._conditional(mu)
        if self._global_point is None or 'unprofiled' not in self.executables:
            return value
        # A converged warm start can remain in a worse local basin. Its NLL
        # must not exceed a known feasible point: the saved global nuisance
        # vector with this POI fixed. Check that certificate without moving
        # parameters off device; only the scalar decision reaches the host.
        arrays = ({**self.arrays, 'binned__discrete_indices': self._global_indices}
                  if self.discrete else self.arrays)
        seed_value = float(self.executables['unprofiled'](
            self._global_point.at[self.index].set(mu), arrays))
        import math
        allowance = 64*math.ulp(max(abs(value), abs(seed_value), 1.))
        restart = math.isfinite(seed_value) and value > seed_value+allowance
        self.global_seed_checks.append(dict(mu=float(mu), warm_nll=value,
            seed_nll=seed_value if math.isfinite(seed_value) else None,
            roundoff_allowance=allowance if math.isfinite(allowance) else None,
            restarted=restart))
        if not restart:
            return value
        self.warm = self._global_point
        if self.discrete:
            self.arrays['binned__discrete_indices'] = self._global_indices
        recovered = self._conditional(mu, kind='conditional_global_restart')
        if recovered > seed_value+allowance:
            raise RuntimeError('Conditional restart worsened its feasible global seed')
        return recovered

    def _conditional(self, mu, kind='conditional'):
        c = self.coordinates['conditional']
        reference = self.warm.at[self.index].set(mu)[None, :]
        free = c['free_indices'][0]
        dynamic = {**c, 'reference': reference,
            'lower': (c['physical_lower']-reference[:, free])/c['scale'],
            'upper': (c['physical_upper']-reference[:, free])/c['scale']}
        from .progress import task
        name = f'{self.poi}={float(mu):g}'+(' (restart from global)' if kind != 'conditional' else '')
        with task(name):
            result = self._jax.block_until_ready(self.executables['conditional'](dynamic, self.arrays))
        return self._accept(result, kind, float(mu))

    def diagnose_global_baseline(self):
        """Probe an unresolved crossing from the saved global solution.

        These conditional fits do not replace the statistical result or its
        baseline. Each starts independently at the global nuisance vector and
        category choices. Restore the ordinary warm start afterwards. Reuse
        existing executables, with unchanged bounds, EDM and iteration budget.
        """
        if self._global_point is None:
            raise RuntimeError('A converged global fit is required for baseline diagnostics')
        saved_point = self.warm
        saved_indices = self.arrays.get('binned__discrete_indices')
        mu_hat = float(self._global_point[self.index])
        report = dict(global_mu=mu_hat, global_nll=self._global_value,
            status='complete', points=[], used_for_limits=False)
        try:
            for label, mu in [('global_poi', mu_hat), ('zero_poi', 0.)]:
                self.warm = self._global_point
                if self.discrete:
                    self.arrays['binned__discrete_indices'] = self._global_indices
                row = dict(label=label, mu=mu, seed='saved_global_solution',
                           seed_nll=self.unprofiled(mu))
                report['points'].append(row)
                try:
                    value = self._conditional(mu, kind='diagnostic_'+label)
                    row.update(status='converged', nll=value,
                        delta_from_global=value-self._global_value,
                        fit_record=len(self.records)-1)
                except RuntimeError as exc:
                    row.update(status='failed', error=str(exc))
                    report['status'] = 'failed'
                    break
        finally:
            self.warm = saved_point
            if self.discrete:
                self.arrays['binned__discrete_indices'] = saved_indices
        return report

    def unprofiled(self, mu):
        return float(self.executables['unprofiled'](self.warm.at[self.index].set(mu), self.arrays))

    def point(self):
        """Explicit export boundary, used only for Asimov construction/reporting."""
        return self._jax.device_get(self.warm)
