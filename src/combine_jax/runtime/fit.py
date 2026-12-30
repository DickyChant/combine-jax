"""ROOT-free execution and measurement of the AsymptoticLimits fits: the expected limits on the
background Asimov, the observed limit with the data, and the r = 0 fit to the data that the post-fit
Asimov is generated at (``--fit-background-only``)."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time

from .resources import Resources, provenance, save_json, sha


def low_memory(config):
    """--jax-low-memory, or the controller's second attempt after the first ran out of memory."""
    return bool(config.get('low_memory') or os.environ.get('COMBINE_JAX_LOW_MEMORY'))


def verify(backend, *, threads=None):
    from .cpu_threads import configure_cpu_threads
    configure_cpu_threads(backend, threads)
    if backend == 'gpu' and 'MIG-' in os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise RuntimeError('MIG allocations are unsupported; request a full GPU')
    import jax
    devices = jax.devices()
    if not jax.config.x64_enabled or 'ROOT' in sys.modules:
        raise RuntimeError('Fitting requires float64 and an isolated ROOT-free interpreter')
    if backend == 'gpu':
        if len(devices) != 1 or devices[0].platform != 'gpu':
            raise RuntimeError('Exactly one assigned GPU is required')
    elif any(d.platform != 'cpu' for d in devices):
        raise RuntimeError('CPU backend selected but non-CPU devices found')
    print('Devices verified:', [(d.platform,d.device_kind) for d in devices],
          'JAX',jax.__version__,'float64',jax.config.x64_enabled,flush=True)
    return devices


def resolve_backend(path):
    """--backend auto: gpu when JAX's default devices are GPUs, else cpu, written to ``path``.

    Run without JAX_PLATFORMS, JAX tries every platform it has and falls back
    to the CPU. The device check then applies the resolved backend's rules."""
    import jax
    devices = jax.devices()
    backend = 'gpu' if devices[0].platform == 'gpu' else 'cpu'
    Path(path).write_text(json.dumps(dict(backend=backend, devices=[dict(platform=d.platform, kind=d.device_kind)
                                                                    for d in devices]))+'\n')
    return backend


def load_preparation(path):
    """An import stage's preparation and its checksum-verified model directory."""
    preparation = json.loads(Path(path).read_text())
    model_path = Path(preparation['model'])
    for name, checksum in preparation['model_sha256'].items():
        if sha(model_path/name) != checksum:
            raise ValueError('Model checksum mismatch: '+name)
    return preparation, model_path


def limit_rows(config, result):
    """The tree rows, as Combine writes them: the expected quantiles, then the observed row (-1)."""
    from ..methods.root_output import OBSERVED_QUANTILE, audit_crossings
    rows = audit_crossings(result) if config['run'] != 'observed' else []
    if config['run'] in ('both', 'observed'):
        observed = result['observed']
        rows.append(dict(quantile=OBSERVED_QUANTILE, limit=float(observed['observed_limit']),
                         limit_error=float(observed['limit_error']), status=observed['status']))
    return rows


def main(request_path, preparation_path, output, data_preparation_path=None, *, background_only=False):
    """The fit stage on the imported models: ``preparation_path`` is the background Asimov's
    (``data_preparation_path`` the data's, for --run both and observed), or with ``background_only``
    the data's, for the r = 0 fit."""
    started = time.perf_counter()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    stack = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK,(stack[1],stack[1]))
    config = json.loads(Path(request_path).read_text())
    if config['backend'] == 'gpu':
        from .cpu_threads import idle_cpus
        os.sched_setaffinity(0, idle_cpus(8))
    devices = verify(config['backend'], threads=config.get('cpu_threads'))
    import jax
    from ..tensor.bundle import TensorBundle
    from ..methods.runner import run_background_fit, run_expected_model
    from ..methods.asymptotic import LimitOptions
    preparation, model_path = load_preparation(preparation_path)
    data_preparation, data_path = (load_preparation(data_preparation_path) if data_preparation_path
                                   else (None, None))
    observed = config['run'] in ('both', 'observed') and not background_only
    if observed != (data_path is not None):
        raise ValueError('--run both and observed take the data model, the other runs none')
    report = dict(provenance(), status='running', config=config, preparation=preparation,
        data_preparation=data_preparation, stage='background_only_fit' if background_only else 'limits',
        devices=[dict(platform=d.platform,kind=d.device_kind) for d in devices],
        versions={name:version(name) for name in ('jax','jaxlib','numpy','scipy')},
        profiles=[], jax_allocator_samples=[], float64=True, static_guard_gib=config['static_guard_gib'])
    if config['backend'] == 'gpu':
        report['versions']['jax-cuda12-plugin'] = version('jax-cuda12-plugin')
    monitor = Resources(config['backend']=='gpu', output,
        rss_limit_mib=config.get('host_memory_limit_gib',11.)*1024)
    def save():
        report['resources'] = monitor.snapshot()
        save_json(output, report)
    def compile_progress(name, stage, timings, memory):
        monitor.stage = name+'_'+stage
        report.update(timings=timings,compiler_memory=memory)
        print('compile',name,stage,flush=True)
        save()
    def fit_progress(record):
        monitor.stage = 'profiles'
        report['profiles'].append(record)
        report['jax_allocator_samples'].append(devices[0].memory_stats())
        print('profile',{k:v for k,v in record.items()
            if k not in ('parameter_names','parameter_values')},flush=True)
        save()
    save()
    try:
        options = LimitOptions(confidence_level=config['confidence_level'],
            r_abs_accuracy=config['r_abs_accuracy'],r_rel_accuracy=config['r_rel_accuracy'],
            minimizer_tolerance=config.get('minimizer_tolerance',.1))
        settings = dict(max_iterations=config.get('max_iterations',10000),low_memory=low_memory(config),
            all_discrete_combinations=config.get('all_discrete_combinations',False),
            compiler_memory_limit_gib=config['static_guard_gib'],
            discrete_policy='fixed' if config['discrete_policy']=='fixed' else 'profile',
            discrete_tolerance=config.get('discrete_tolerance',.001),
            edm_validation=config.get('edm_validation','estimated'),minimizer=config.get('minimizer','bfgs'),
            seed_method=config.get('seed_method','direct'),
            fallback_algorithms=config.get('fallback_algorithms',()),
            # Concurrent compilations stay within the RSS limit the controller enforces.
            host_memory_limit_gib=config.get('host_memory_limit_gib',11.),
            release_compile_cache=True,compile_progress=compile_progress,fit_progress=fit_progress,
            progress_every=config.get('progress_every',0),progress_path=config.get('progress_path',False))
        if background_only:
            result = run_background_fit(TensorBundle.load(model_path), config['poi'], options=options, **settings)
            report.update(result, all_fits_converged=all(r['status']==0 for r in result['profile_fits']),
                          status='complete')
            return
        result = run_expected_model(TensorBundle.load(model_path), config['poi'], options=options,
            data_model=TensorBundle.load(data_path) if observed else None, expected=config['run']!='observed',
            r_max=config['r_max'], **settings)
        rows = limit_rows(config, result)
        expected_resolved = all(r['status']=='resolved' for r in rows if r['quantile'] != -1)
        observed_status = rows[-1]['status'] if observed else 'resolved'
        report.update(result, rows=rows, all_fits_converged=all(r['status']==0 for r in result['profile_fits']),
            status=('complete' if expected_resolved and observed_status == 'resolved' else
                    'unresolved_crossing' if not expected_resolved else 'observed_'+observed_status))
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        monitor.close()
        report.update(process_seconds=time.perf_counter()-started,
            jax_allocator_final=devices[0].memory_stats(), root_imported='ROOT' in sys.modules)
        save()


if __name__ == '__main__':
    if sys.argv[1] == '--verify':
        verify(sys.argv[2])
    elif sys.argv[1] == '--resolve-backend':
        resolve_backend(sys.argv[2])
    elif sys.argv[1] == '--fit-background-only':
        main(*sys.argv[2:], background_only=True)
    else:
        main(*sys.argv[1:])
