"""Shared guarded compilation for statistical profile drivers."""
import math
import os
import threading
import time

# Progress callbacks (which may write reports) run one at a time, also from concurrent compilations.
_PROGRESS = threading.Lock()


def _cgroup_room(root='/sys/fs/cgroup', membership='/proc/self/cgroup'):
    """Bytes left below the tightest cgroup v2 memory limit of this process (batch jobs, containers,
    systemd-run), or None without one. Reclaimable file cache does not count as used."""
    try:
        with open(membership) as f:
            path = next(line.strip()[3:] for line in f if line.startswith('0::'))
    except (OSError, StopIteration):
        return None
    room = None
    parts = [p for p in path.split('/') if p]
    for depth in range(len(parts), -1, -1):
        directory = os.path.join(root, *parts[:depth])
        try:
            with open(os.path.join(directory, 'memory.max')) as f:
                limit = int(f.read())  # 'max': no limit here
            with open(os.path.join(directory, 'memory.current')) as f:
                used = int(f.read())
            with open(os.path.join(directory, 'memory.stat')) as f:
                used -= next((int(line.split()[1]) for line in f if line.startswith('inactive_file ')), 0)
        except (OSError, ValueError):
            continue
        room = limit-used if room is None else min(room, limit-used)
    return room


def _host_memory():
    """(resident bytes of this process, bytes the host or its cgroup has available), or None where unknown."""
    try:
        with open('/proc/self/statm') as f:
            rss = int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
        with open('/proc/meminfo') as f:
            available = next(int(line.split()[1])*1024 for line in f if line.startswith('MemAvailable:'))
    except (OSError, ValueError, StopIteration):
        return None
    room = _cgroup_room()
    return rss, available if room is None else min(available, max(room, 0))


# --cminDefaultMinimizerStrategy -> the EDM check of a fit (``combine_args.edm_validation``).
STRATEGY_EDM_VALIDATION = ('estimated', 'minuit', 'exact_hessian')


def fallback_plan(fallbacks, minimizer_tolerance, edm_validation):
    """The fits Combine's CascadeMinimizer::improve runs after a failed minimization.

    ``fallbacks`` are the parsed --cminFallbackAlgo entries (``combine_args.fallback_algorithm``),
    tried in order until one converges. As in Combine, a fallback tolerance equal to
    ``Algo::default_tolerance()`` (0.1 as a float, also when none is given) means the nominal
    tolerance, strategy -1 the nominal strategy, and a fallback whose type, algorithm, tolerance
    and strategy all equal the nominal ones is skipped. Each fallback continues from the point
    where the failed fit stopped. combine-jax has one minimizer, Migrad's rule on BFGS or Migrad
    steps: a fallback naming another algorithm (Simplex, ...) runs it with its tolerance and
    strategy, and its entry says ``substituted``.
    """
    import numpy as np
    plan = []
    for entry in fallbacks or ():
        strategy, tolerance = entry['strategy'], entry['tolerance']
        if strategy not in (-1, 0, 1, 2):
            raise ValueError(f"--cminFallbackAlgo {entry['option']}: strategy {strategy} is not 0, 1 or 2")
        if np.float32(tolerance) == np.float32(.1):
            tolerance = minimizer_tolerance
        if not (math.isfinite(tolerance) and tolerance > 0):
            raise ValueError(f"--cminFallbackAlgo {entry['option']}: the tolerance must be positive and finite")
        validation = edm_validation if strategy < 0 else STRATEGY_EDM_VALIDATION[strategy]
        nominal = (entry['type'], entry['algo']) == ('Minuit2', 'Migrad')
        if nominal and np.float32(tolerance) == np.float32(minimizer_tolerance) and validation == edm_validation:
            continue
        plan.append(dict(option=entry['option'], tolerance=float(tolerance), edm_validation=validation,
                         substituted=entry['algo'] != 'Migrad'))
    return plan


def fit_controls(tolerance, up, edm_validation):
    """A fit's run-time stopping rule, one row of its coordinates (``make_fit_function``): the EDM
    threshold 0.002*T*Up, and the Dcovar above which strategy 1's program computes the Hessian."""
    import numpy as np
    from .fitting import MINUIT_DCOVAR_LIMIT
    return dict(edm_target=np.array([.002*tolerance*up]),
                dcovar_limit=np.array([math.inf if edm_validation == 'estimated' else MINUIT_DCOVAR_LIMIT]))


def fallback_program(nominal, edm_validation):
    """The EDM check whose compiled fit runs a fallback with ``edm_validation``. The tolerance is a
    run-time value, and strategy 1's program with no Dcovar limit is strategy 0's, so those need no
    executable of their own; strategy 2 (it also seeds from the Hessian) and a stricter check do."""
    return nominal if edm_validation == nominal or (nominal, edm_validation) == ('minuit', 'estimated') \
        else edm_validation


# Host memory of one compilation over what the process holds (``ProfileCompiler._compile_workers``).
COMPILE_MEMORY = 3.5


class _Lowered:
    """An executable lowered ahead of ``_compile``, which then only compiles it."""

    def __init__(self, lowered):
        self.lowered = lowered


class ProfileCompiler:
    # Executables ``_compile_all`` compiles at once: None chooses from the host
    # (``_compile_workers``), 1 compiles them one after another.
    compile_workers = None
    # The RSS limit the runtime enforces on this process, if any (GiB).
    host_memory_limit_gib = None
    # --jax-low-memory: one compilation at a time, and one fit executable loaded at a time
    # (``_fit_executable``). A stage's fit is compiled when it first runs, and again after
    # another one took its place.
    low_memory = False
    # The fit executables this driver can (re)compile: name -> its ``_compile_all`` entry.
    _fit_entries = None

    def _evict_fits(self, keep=None):
        """With --jax-low-memory, unload every fit executable but ``keep``."""
        if not self.low_memory:
            return
        loaded = [n for n in (self._fit_entries or {}) if n in self.executables and n != keep]
        for name in loaded:
            del self.executables[name]
        if loaded:
            import gc
            gc.collect()
            self.evictions = getattr(self, 'evictions', 0)+len(loaded)

    def _compile_fits(self, entries):
        """Compile fit executables now, or with --jax-low-memory when they first run."""
        if self._fit_entries is None:
            self._fit_entries = {}
        self._fit_entries.update(entries)
        if not self.low_memory:
            self.executables.update(self._compile_all(entries, self._compiler_memory_limit_gib))

    def _fit_executable(self, name):
        if name not in self.executables:
            self._evict_fits()
            self.executables.update(self._compile_all({name: self._fit_entries[name]},
                                                      self._compiler_memory_limit_gib))
        return self.executables[name]

    def _progress(self, name, stage):
        if self.compile_progress is not None:
            with _PROGRESS:
                self.compile_progress(name, stage, dict(self.timings), dict(self.compiler_memory))

    def _release(self):
        if self.release_compile_cache:
            from ..local import release_compilation_cache
            start = time.perf_counter()
            release_compilation_cache()
            self.timings['cache_release_seconds'] += time.perf_counter()-start

    def _lower(self, function, arguments, name):
        self._progress(name, 'lowering')
        start = time.perf_counter()
        lowered = function.lower(*arguments)
        self.timings['lower_seconds'] += time.perf_counter()-start
        self._progress(name, 'lowered')
        return lowered

    def _compile(self, function, arguments, name, limit):
        # A ``_Lowered`` function comes from ``_compile_all``, which times the
        # concurrent compilations as one and releases the caches around them.
        prepared = isinstance(function, _Lowered)
        lowered = function.lowered if prepared else self._lower(function, arguments, name)
        if not prepared:
            self._release()
        self._progress(name, 'compiling')
        start = time.perf_counter()
        try:
            compiled = lowered.compile()
        except Exception as exc:
            # XLA's autotuner can run out of device memory before any memory
            # analysis exists; callers treat that like the static guard.
            if 'RESOURCE_EXHAUSTED' not in str(exc):
                raise
            if not prepared:
                self.timings['compile_seconds'] += time.perf_counter()-start
            error = MemoryError(f'{name} compilation ran out of device memory: '
                                +str(exc).strip().splitlines()[0][:300])
            error.device_exhausted = True
            raise error from exc
        if not prepared:
            self.timings['compile_seconds'] += time.perf_counter()-start
        memory = compiled.memory_analysis()
        if memory is None:
            raise RuntimeError('Compiler memory analysis unavailable; cannot apply the static guard')
        fields = {key: int(getattr(memory, key)) for key in ('argument_size_in_bytes',
            'output_size_in_bytes', 'temp_size_in_bytes', 'alias_size_in_bytes')}
        total = fields['argument_size_in_bytes']+fields['output_size_in_bytes']+fields['temp_size_in_bytes']-fields['alias_size_in_bytes']
        self.compiler_memory[name] = dict(**fields, total_bytes=total)
        if total > limit*2**30:
            raise MemoryError(f'{name} executable needs {total/2**30:.3f} GiB, above {limit:g} GiB guard')
        del lowered, function
        if not prepared:
            self._release()
        self._progress(name, 'compiled')
        return compiled

    def _memory_policy(self):
        """What a retry after a guard trip changes (``_compile_all``)."""
        return tuple(getattr(self, n, None) for n in ('gradient_policy', 'curvature_linearization',
                                                         'seed_batch_size', 'hessian_batch_size'))

    def _compile_workers(self, count):
        """Concurrent compilations for ``count`` executables.

        A compilation of a discrete fit takes up to COMPILE_MEMORY times the host memory
        the process holds (3-5 GB each at 1.5 GB for 500-parameter discrete models on jax 0.10.1), so they stay
        within the RSS limit and what the host has free; at most four, and half the CPUs
        this process may run on.
        """
        if count < 2 or self.low_memory:
            return 1
        if self.compile_workers is not None:
            return max(1, min(count, int(self.compile_workers)))
        memory = _host_memory()
        if memory is None:
            return 1
        rss, room = memory
        if self.host_memory_limit_gib is not None:
            room = min(room, self.host_memory_limit_gib*2**30-rss)
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        return max(1, min(count, 4, cpus//2, int(room//max(COMPILE_MEMORY*rss, 2**30))))

    def _compile_all(self, entries, limit):
        """Compile ``entries``, name -> (build, argument, retry), under the static guard.

        ``build()`` gives the jitted function for the current memory policy,
        called on ``(argument, self.arrays)``; after a guard trip ``retry()``
        changes the policy and says whether to build again. With one worker each
        executable is lowered and compiled in turn, releasing the caches in
        between, and a trip changes the policy of every later one. With more,
        all are lowered first (the objective is traced once for all of them) and
        then compiled concurrently: jaxlib releases the GIL while XLA compiles,
        and XLA's passes over one module are mostly serial. Executables that
        pass the guard keep their policy; one that trips is lowered again with
        the policy its retry sets, and one whose device ran out of memory while
        others compiled (autotuning) first gets the device to itself.
        """
        from concurrent.futures import ThreadPoolExecutor
        entries, compiled = dict(entries), {}
        while entries:
            workers = self._compile_workers(len(entries))
            if workers == 1:
                for name, (build, argument, retry) in entries.items():
                    while True:
                        try:
                            compiled[name] = self._compile(build(), (argument, self.arrays), name, limit)
                            break
                        except MemoryError:
                            if not retry():
                                raise
                return compiled
            policy = self._memory_policy()
            lowered = {name: self._lower(build(), (argument, self.arrays), name)
                       for name, (build, argument, _) in entries.items()}
            self._release()

            def attempt(name):
                try:
                    return self._compile(_Lowered(lowered[name]), (), name, limit)
                except MemoryError as error:
                    return error
            start = time.perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                outcomes = dict(zip(lowered, pool.map(attempt, lowered)))
            for name, outcome in outcomes.items():
                if getattr(outcome, 'device_exhausted', False):
                    outcomes[name] = attempt(name)
            self.timings['compile_seconds'] += time.perf_counter()-start
            del lowered
            self._release()
            for name, outcome in outcomes.items():
                if not isinstance(outcome, MemoryError):
                    compiled[name] = outcome
                    del entries[name]
                # Each executable that tripped takes its own retry (a seed halves while a fit
                # economizes); one with nothing left to change stops the job only if no retry
                # this round changed the policy.
                elif not entries[name][2]() and self._memory_policy() == policy:
                    raise outcome
        return compiled
