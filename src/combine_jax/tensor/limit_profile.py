"""Reusable conditional profiles for expected limits, with device-resident starts."""
import math
import time


from .profile_compiler import ProfileCompiler, fallback_plan, fallback_program, fit_controls


class LimitProfiler(ProfileCompiler):
    """Compile global/conditional fits once; copy only scalar diagnostics per fit.

    The outer crossing controller is framework-neutral Python. Each minimizer
    loop remains inside JIT, and the nuisance warm-start vector stays on device.
    No host likelihood accumulation is used, and a dense Hessian only inside
    the strategy-1 and 2 EDM checks (``edm_validation``).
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
                 minimizer_tolerance=.1, discrete_tolerance=.001, edm_validation='estimated',
                 minimizer='bfgs', seed_batch_size=1, seed_method='direct', fallback_algorithms=(),
                 all_discrete_combinations=False):
        """``minimizer_tolerance`` is Combine's --cminDefaultMinimizerTolerance T: fits
        stop at EDM < 0.002*T*Up, as Migrad. ``discrete_tolerance`` is
        --cminDiscreteMinTol, the RooMultiPdf iteration tolerance on the NLL.
        ``edm_validation`` is the strategy's EDM check, as in MultiDimFit:
        'estimated' (strategy 0), 'minuit' (1: the exact AD Hessian while
        Migrad's covariance estimate is uncertain) or 'exact_hessian' (2). The
        Hessian columns reuse the gradient's linearization, recomputed instead
        if that executable trips the static guard. ``minimizer='migrad'`` takes
        Migrad's steps from Migrad's seed, at the start of the global fit and at
        the global minimum for the conditional fits (``make_seed_scale``,
        ``seed_batch_size`` NLL pairs at a time); discrete fits keep BFGS steps,
        and their strategy-1 and 2 checks cover the full continuous fits over
        the active parameters. ``fallback_algorithms`` are the parsed
        --cminFallbackAlgo entries: a fit that fails is continued with each in
        turn until one converges, as Combine's CascadeMinimizer
        (``profile_compiler.fallback_plan``); their executables compile when
        first needed. Every attempt is in ``records``; a failed one that a
        fallback rescued says ``rescued_by_fallback``."""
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
        if edm_validation not in ('estimated', 'minuit', 'exact_hessian'):
            raise ValueError('Unknown EDM validation policy')
        if minimizer not in ('bfgs', 'migrad'):
            raise ValueError('minimizer must be bfgs or migrad')
        if seed_method not in ('compressed', 'direct'):
            raise ValueError('seed_method must be compressed or direct')
        if type(seed_batch_size) is not int or seed_batch_size < 1:
            raise ValueError('Seed batch size must be a positive integer')
        if not 0 < compiler_memory_limit_gib <= 16:
            raise ValueError('The expected-limit static guard must not exceed 16 GiB')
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
        self.global_start_fraction = global_start_fraction
        self._set_poi_range(global_c, k, self.r_max)
        for c in (global_c, conditional):
            free = c['free_indices']
            c['lower'] = (c['physical_lower'] - c['reference'][free]) / c['scale']
            c['upper'] = (c['physical_upper'] - c['reference'][free]) / c['scale']
        self.coordinates = {
            'global': jax.device_put({n: global_c[n][None, ...] for n in COORDINATE_FIELDS}),
            'conditional': jax.device_put({n: conditional[n][None, ...] for n in COORDINATE_FIELDS})}
        self.arrays = jax.device_put({n: a for n, a in model.arrays.items() if not n.startswith('parameter_info__')})
        self.discrete = 'discrete_profile' in model.metadata
        # The RooCategory of each entry of the profiled index vector (binned__discrete_indices).
        self.categories = ([c['name'] for c in model.metadata['discrete_profile']['categories']]
                           if self.discrete else [])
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
        self.edm_validation, self.minimizer = edm_validation, minimizer
        self.migrad = minimizer == 'migrad' and not self.discrete
        # Exact-Hessian checks reuse the gradient's linearization for every column;
        # an executable that trips the static guard is rebuilt with the
        # intermediates recomputed per column (``compile``). Both variants are
        # built now, so no closure keeps the host model.
        self.curvature_linearization = 'reuse'
        self.fallback_plan = fallback_plan(fallback_algorithms, minimizer_tolerance, edm_validation)
        self._fallback_variants, self._up = {}, {}
        self._fit_options = dict(progress_every=progress_every, max_iterations=max_iterations,
                                 edm_tolerance=.002*minimizer_tolerance*.5)

        def build(up, validation):
            variants = {}
            linearizations = ('reuse', 'recompute') if validation != 'estimated' else ('reuse',)
            for linearization in linearizations:
                options=dict(max_iterations=max_iterations,stopping_criterion='edm',
                    edm_tolerance=.002*minimizer_tolerance*up,edm_validation=validation,hessian_seed=None,column_batch_size=1,
                    curvature_linearization=linearization,progress_every=progress_every,progress_path=progress_path)
                if self.discrete:
                    if all_discrete_combinations:
                        from .discrete_combinations import make_all_combinations_fit_function as make_discrete_fit_function
                    else:
                        from .discrete_fit import make_discrete_fit_function
                    discrete_fit=make_discrete_fit_function(model,_full_function=function,
                        _channel_function=short_function,discrete_tolerance=discrete_tolerance,**options)
                    def scan(coordinates,arrays,discrete_fit=discrete_fit):
                        result=discrete_fit({n:v[0] for n,v in coordinates.items()},
                            {n:arrays['discrete_fit__'+n] for n in COORDINATE_FIELDS},arrays)
                        return {n:v[None,...] for n,v in result.items()}
                else:scan = make_profile_scan_function(function,seed_metric=self.migrad,migrad=self.migrad,**options)
                variants[linearization] = jax.jit(scan)
            return variants
        for name, up in [('global', up_global), ('conditional', .5)]:
            if name not in compile_kinds:
                continue
            self._up[name] = up
            self.coordinates[name].update(jax.device_put(fit_controls(minimizer_tolerance, up, edm_validation)))
            self._pending_compile[name] = (build(up, edm_validation), self.coordinates[name])
            # Built now (not compiled), so that no closure keeps the host model.
            for program in {fallback_program(edm_validation, plan['edm_validation'])
                            for plan in self.fallback_plan}-{edm_validation}:
                self._fallback_variants[name, program] = build(up, program)
        if 'unprofiled' in compile_kinds:
            self._pending_compile['unprofiled'] = ({'reuse': jax.jit(function)}, self.warm)
        # Migrad's seed (MnSeedGenerator): the global fit's at its start, the
        # conditional fits' at the global minimum, over the global fit's box.
        self.global_seed_scale = self.seed_scale = self._seed_point = None
        self.seed_method, self.seed_report = seed_method, {}
        self._seed_terms = self._seed_plan = None
        self.common_seed = None  # a discrete search's scales (``seed.common_scale``)
        self.union = (np.asarray(model.arrays['discrete_profile__parameter_union']).copy() if self.discrete
                      else np.zeros(len(names), dtype=bool))
        if self.migrad or self.discrete:
            if self.migrad and seed_method == 'compressed':
                from .model import make_model_terms, LIKELIHOOD_KINDS
                if model.metadata.get('kind') in LIKELIHOOD_KINDS:
                    self._seed_terms = make_model_terms(model, binned_gradient='structural_sequential')
                else:
                    self.seed_report['reason'] = 'model has no term decomposition'
            self._function, self.seed_batch_size = function, seed_batch_size
            self._seed_free = global_c['free_indices']
            seed_scale = np.ones(len(names))
            seed_scale[global_c['free_indices']] = global_c['scale']
            lower, upper = info.arrays['lower'].copy(), info.arrays['upper'].copy()
            lower[i], upper[i] = 0., self.r_max
            self._seed_inputs = jax.device_put(np.stack([info.arrays['initial'], lower, upper, seed_scale]))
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
        pending, self._pending_compile = self._pending_compile, {}
        entries = {name: self._entry(*value) for name, value in pending.items()}
        fits = {name: entry for name, entry in entries.items() if name != 'unprofiled'}
        if self.low_memory:
            self._compile_fits(fits)
            entries = {name: entry for name, entry in entries.items() if name not in fits}
        else:
            self._fit_entries = {**(self._fit_entries or {}), **fits}
        self.executables.update(self._compile_all(entries, self._compiler_memory_limit_gib))

    def _entry(self, variants, coordinates):
        def retry():
            if self.curvature_linearization != 'reuse' or 'recompute' not in variants:
                return False
            self.curvature_linearization = 'recompute'
            return True
        return (lambda: variants.get(self.curvature_linearization, variants['reuse']), coordinates, retry)

    def _seed(self, point):
        """Migrad's seed scales at ``point`` (a full parameter vector), compiled on first use (``seed.py``)."""
        from .seed import seed_scale
        return seed_scale(self, point, self.arrays)

    def _conditional_seed(self, reference):
        """Migrad's seed at the global minimum (at the start before a global fit), once per point."""
        anchor = self._global_point if self._global_point is not None else reference[0]
        if self._seed_point is not anchor:
            self.seed_scale, self._seed_point = self._seed(anchor), anchor
        return self.seed_scale

    def _start(self, c, reference):
        """BFGS coordinates around ``reference``; with RooMultiPdf indices on Migrad's seed scales for the
        parameters common to every choice (``seed.common_scale``)."""
        if self.discrete:
            from .multidim_profile import seeded
            from .seed import common_scale
            return seeded(c, reference, common_scale(self, reference[0], self.arrays))
        free = c['free_indices'][0]
        return {**c, 'reference': reference,
                'lower': (c['physical_lower']-reference[:, free])/c['scale'],
                'upper': (c['physical_upper']-reference[:, free])/c['scale']}

    def _execute(self, name, coordinates, kind, mu):
        """Run the ``name`` fit, then its fallbacks while it fails; accept the converged result."""
        jax = self._jax
        result = jax.block_until_ready(self._fit_executable(name)(coordinates, self.arrays))
        summary = self._record(result, kind, mu)
        failed = []
        for plan in self.fallback_plan:
            if summary['status'] == 0:
                break
            failed.append(summary)
            # The fit's own executable at the fallback's tolerance, unless its strategy needs another.
            program = fallback_program(self.edm_validation, plan['edm_validation'])
            key = name if program == self.edm_validation else f'{name}_fallback_{program}'
            if key not in (self._fit_entries or {}):
                self._compile_fits({key: self._entry(self._fallback_variants[name, program], self.coordinates[name])})
            # Combine continues the failed minimization from where it stopped, RooMultiPdf
            # indices included, with the fallback's tolerance and strategy.
            reference = result['values']
            arrays = ({**self.arrays, 'binned__discrete_indices': result['discrete_indices'][0]}
                      if self.discrete else self.arrays)
            c = self.coordinates[name]
            if self.migrad:
                from .multidim_profile import seeded
                restart = seeded(c, reference, self._seed(reference[0]))
            else:
                restart = self._start(c, reference)
            restart.update(jax.device_put(fit_controls(plan['tolerance'], self._up[name], plan['edm_validation'])))
            result = jax.block_until_ready(self._fit_executable(key)(restart, arrays))
            summary = self._record(result, kind, mu, fallback=plan)
        if summary['status'] != 0:
            raise RuntimeError(f'{kind} fit failed at {self.poi}={mu}: {summary}')
        for record in failed:
            record['rescued_by_fallback'] = summary['fallback']
        return self._accept(result, kind, summary)

    def _record(self, result, kind, mu, fallback=None):
        jax = self._jax
        fields = ('status', 'value', 'iteration', 'function_evaluations',
                  'gradient_evaluations', 'corrected_estimated_edm', 'hessian_evaluations',
                  'inverse_uncertainty', 'hessian_edm', 'edm_curvature_validated', 'hessian_made_posdef')
        if self.discrete:
            fields+=('discrete_iteration','discrete_delta','candidate_failures','continuous_fits','short_fits')
        summary = {k: v.item() for k, v in jax.device_get({k: result[k][0] for k in fields}).items()}
        # The POI's variance in the search metric (Migrad's covariance estimate, without Hesse).
        summary['poi_inverse_variance'] = float(jax.device_get(result['inverse_diagonal'][0][self.index]))
        # A fit that took no exact Hessian has no Hessian EDM: None, as the JSON receipts allow no NaN.
        for k in ('hessian_edm', 'inverse_uncertainty'):
            if not math.isfinite(summary[k]):
                summary[k] = None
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
        if fallback is not None:
            summary.update(fallback=fallback['option'], fallback_tolerance=fallback['tolerance'],
                           fallback_edm_validation=fallback['edm_validation'],
                           fallback_substituted=fallback['substituted'])
        if 'discrete_pass_limit' in result:
            summary['discrete_pass_limit'] = bool(jax.device_get(result['discrete_pass_limit'][0]))
        if 'edm_close_to_limit' in result:
            summary['edm_close_to_limit'] = bool(jax.device_get(result['edm_close_to_limit'][0]))
        self.records.append(summary)
        from .progress import fit_finished
        fit_finished(summary, self._fit_options)
        if self.fit_progress is not None:
            self.fit_progress(dict(summary))
        return summary

    def _accept(self, result, kind, summary):
        self.warm = result['values'][0]
        if self.discrete:
            self.arrays['binned__discrete_indices']=result['discrete_indices'][0]
        if kind == 'global':
            self._global_point = self.warm
            self._global_indices = self.arrays.get('binned__discrete_indices')
            self._global_value = float(summary['value'])
        return float(summary['value'])

    def _set_poi_range(self, c, k, r_max):
        """The POI (free coordinate ``k``) in [0, r_max], started at the start fraction of r_max."""
        c['reference'][self.index] = self.global_start_fraction * r_max
        c['scale'][k] = .1 * r_max
        c['physical_lower'][k], c['physical_upper'][k] = 0., r_max

    def set_global_range(self, r_max):
        """The global fit's POI range at a later fit: runLimit takes the r range the expected crossing
        searches widened. The executables are unchanged."""
        import numpy as np
        if r_max == self.r_max:
            return
        c = {n: np.array(v[0]) for n, v in self._jax.device_get(self.coordinates['global']).items()}
        free = c['free_indices']
        self._set_poi_range(c, list(free).index(self.index), r_max)
        c['lower'] = (c['physical_lower'] - c['reference'][free]) / c['scale']
        c['upper'] = (c['physical_upper'] - c['reference'][free]) / c['scale']
        self.coordinates['global'] = self._jax.device_put({n: v[None, ...] for n, v in c.items()})
        if self.migrad:
            inputs = np.array(self._jax.device_get(self._seed_inputs))
            inputs[2, self.index] = r_max
            inputs[3, self.index] = .1*r_max
            self._seed_inputs = self._jax.device_put(inputs)
        self.r_max = r_max

    def global_minimum(self, initial=None, indices=None):
        """The global fit, from the imported values with the POI at the start fraction of rMax, or from
        ``initial`` (a full parameter vector) and the profiled RooMultiPdf ``indices``."""
        c = self.coordinates['global']
        reference = c['reference']
        if indices is not None:
            self.arrays['binned__discrete_indices'] = indices
        if initial is not None:
            reference = self._jnp.asarray(initial)[None, :]
            if reference.shape != c['reference'].shape:
                raise ValueError('Global initial point has the wrong shape')
        if self.migrad:
            # A fresh Migrad seeds at its start (MnSeedGenerator).
            from .multidim_profile import seeded
            self.global_seed_scale = self._seed(reference[0])
            c = seeded(c, reference, self.global_seed_scale)
        else:
            c = self._start(c, reference)
        from .progress import task
        with task('global fit'):
            return self._execute('global', c, 'global', None)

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
        if self.migrad:
            from .multidim_profile import seeded
            dynamic = seeded(c, reference, self._conditional_seed(reference))
        else:
            dynamic = self._start(c, reference)
        from .progress import task
        name = f'{self.poi}={float(mu):g}'+(' (restart from global)' if kind != 'conditional' else '')
        with task(name):
            return self._execute('conditional', dynamic, kind, float(mu))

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
