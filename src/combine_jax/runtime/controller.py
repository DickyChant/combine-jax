"""Sequence independent native ROOT, importer ROOT and CUDA processes."""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time

from .options import request
from .resources import process_group_memory, save_json, sha


def stage(command, environment, log, *, rss_limit_mib=11264, on_poll=None):
    """Bound aggregate process-group RSS, preserving logs on any failure.

    ``on_poll()``, if given, is called at every RSS sample (twice a second).
    """
    started = time.perf_counter()
    process = None
    report = dict(status='running', sampled_group_peak_rss_mib=0.,
        rss_limit_mib=rss_limit_mib, log=str(log), processes_at_peak=[], samples=0)
    resource_path = log.with_suffix('.resources.json')
    try:
        with log.open('w') as stream:
            process = subprocess.Popen(command, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT,start_new_session=True)
            while process.poll() is None:
                rows = process_group_memory(process.pid)
                rss = sum(row['rss_mib'] for row in rows)
                report['samples'] += 1
                if rss > report['sampled_group_peak_rss_mib']:
                    # Keep the RSS sample that triggered the decision. Detailed
                    # counters are a subsequent sample; processes may exit in
                    # between, which must not erase the recorded peak.
                    report.update(sampled_group_peak_rss_mib=rss, processes_at_peak=rows,
                        detailed_process_sample=process_group_memory(process.pid, details=True))
                    report['wall_seconds'] = time.perf_counter()-started
                    save_json(resource_path, report)
                if rss > rss_limit_mib:
                    raise MemoryError(f'Process group RSS {rss:.1f} MiB exceeds {rss_limit_mib} MiB')
                if on_poll is not None:
                    on_poll()
                time.sleep(.5)
            if on_poll is not None:
                on_poll()
            if process.returncode:
                tail = '\n'.join(log.read_text(errors='replace').splitlines()[-20:])
                raise RuntimeError(f'Stage exited {process.returncode}; log {log}\n{tail}')
        report['status'] = 'complete'
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
        report.update(wall_seconds=time.perf_counter()-started,
            returncode=process.returncode if process is not None else None,
            log_sha256=sha(log) if log.exists() else None)
        save_json(resource_path, report)
    return report


def run_limits(args, *, method='AsymptoticLimits'):
    started = time.perf_counter()
    if socket.gethostname().split('.')[0] == 'lxplus905':
        raise RuntimeError('Execution on lxplus905 is prohibited')
    multidim = method == 'MultiDimFit'
    if multidim:
        from .multidim_options import request as multidim_request
        config = multidim_request(args)
    else:
        if method != 'AsymptoticLimits':
            raise ValueError('Unsupported statistical method '+method)
        config = request(args)
        from ..methods.asymptotic import LimitOptions
        LimitOptions(confidence_level=config['confidence_level'],
            r_abs_accuracy=config['r_abs_accuracy'],r_rel_accuracy=config['r_rel_accuracy'],
            minimizer_tolerance=config['minimizer_tolerance'])
    source = Path(config['workspace'])
    if not source.exists():
        raise FileNotFoundError(f'File {source} does not exist')
    text_datacard = source.suffix != '.root'
    prefix = args.runtime or os.environ.get('DHI_COMBINE_JAX')
    if not prefix:
        raise ValueError('Set DHI_COMBINE_JAX or use --runtime with scripts/setup_runtime.sh output')
    prefix = Path(prefix).resolve()
    runtime = json.loads((prefix/'runtime.json').read_text())
    config.update(native_version=runtime['native_version'],
                  native_library_sha256=runtime['native_library_sha256'])
    for name, checksum in runtime['files'].items():
        if sha(prefix/name) != checksum:
            raise ValueError('Runtime source checksum mismatch: '+name)
    native = os.environ.get('COMBINE_JAX_NATIVE_CMSSW',runtime['native_cmssw'])
    module = prefix/'code/src/combine_jax/runtime'
    # Combine adds the seed to the file name only for a non-default seed (-t -1 is not a toy run).
    seed_name = f'{args.seed}.' if args.seed != 123456 else ''
    output = (args.output or Path(f'higgsCombine{args.name}.{method}.mH{args.mass:g}.{seed_name}root')).resolve()
    sidecar = output.with_suffix('.json')
    if output.exists() or sidecar.exists():
        raise FileExistsError('Output or JSON sidecar already exists')
    if args.workdir:
        workdir = args.workdir.resolve()
        workdir.mkdir(parents=True,exist_ok=False)
    else:
        workdir = Path(tempfile.mkdtemp(prefix='combine-jax-',dir=Path.cwd()))
    config_path = workdir/'request.json'
    save_json(config_path,config)
    report = dict(status='running',request=config,runtime=runtime,workdir=str(workdir),stages={})
    output.parent.mkdir(parents=True,exist_ok=True)
    save_json(sidecar,report)
    environment = dict(os.environ)
    # cuda stays the default platform; progress records need the host CPU platform too.
    environment.update(JAX_ENABLE_X64='true',JAX_PLATFORMS='cuda,cpu' if args.backend=='gpu' else 'cpu',
                       XLA_PYTHON_CLIENT_PREALLOCATE='false')
    if args.backend == 'cpu' and config.get('cpu_threads') is not None:
        environment['COMBINE_JAX_CPU_THREADS'] = str(config['cpu_threads'])
    lcg = ['bash',str(module/'run_lcg.sh'),str(prefix),runtime['lcg_view']]
    def run(name,command,env,on_poll=None):
        print('Starting',name,flush=True)
        try:
            # Without progress, call stage() exactly as before.
            extra = dict(on_poll=on_poll) if on_poll else {}
            report['stages'][name] = stage(command,env,workdir/(name+'.log'),
                rss_limit_mib=config['host_memory_limit_gib']*1024,**extra)
        finally:
            evidence = workdir/(name+'.resources.json')
            if name not in report['stages'] and evidence.exists():
                report['stages'][name] = json.loads(evidence.read_text())
            save_json(sidecar,report)
    try:
        # Fail a bad CUDA allocation before spending time generating/importing.
        run('device_check',lcg+['-m','combine_jax.runtime.fit','--verify',args.backend],environment)
        if text_datacard:
            # As Combine.cc: convert with the native stack's text2workspace.py, then fit the binary.
            from .combine_args import text2workspace_command
            scripts = sorted(Path(native).glob('bin/*/text2workspace.py'))
            if len(scripts) != 1:
                raise RuntimeError(f'Expected one text2workspace.py in the native CMSSW {native}, found {len(scripts)}')
            converted = workdir/'text2workspace.root'
            command = text2workspace_command(scripts[0], source, converted, mass=config['mass'],
                verbose=getattr(args, 'verbose', 0), multidim=multidim, extra=getattr(args, 'text2workspace', ''))
            report['text_datacard'] = dict(path=str(source), sha256=sha(source), command=command)
            try:
                run('text2workspace',['bash',str(module/'run_native.sh'),native,*command],environment)
                converted.stat()
            except (RuntimeError, OSError) as error:
                raise RuntimeError('Failed to convert the input datacard from LandS to RooStats format. '
                                   'The lines above probably contain more information about the error.') from error
            config['workspace'] = str(converted)
            save_json(config_path,config)
        native_stage = 'native_dataset' if config.get('dataset') else 'native_asimov'
        run(native_stage,['bash',str(module/'run_native.sh'),native,
            str(module/'native_asimov.py'),str(config_path),str(workdir/'native')],environment)
        importer_env = {k:v for k,v in environment.items() if k in
            ('HOME','USER','TMPDIR','LANG','CUDA_VISIBLE_DEVICES')}
        importer_env.update(PATH=str(prefix/'venv-import/bin')+':/usr/bin:/bin',
            PYTHONPATH=str(prefix/'code/src'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
            JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',XLA_FLAGS='--xla_cpu_multi_thread_eigen=false')
        run('import',[str(prefix/'venv-import/bin/python'),'-m','combine_jax.runtime.import_model',
            str(config_path),str(workdir/'native/generation.json'),str(workdir/'import')],importer_env)
        fit_environment, follow = environment, None
        if config.get('progress_every'):
            from .progress_follow import ProgressFollower
            fit_environment = dict(environment, COMBINE_JAX_PROGRESS=str(workdir/'progress.jsonl'))
            recorder = None
            if getattr(args, 'save_fit_path', None):
                from ..fit_path import FitPath
                recorder = FitPath()
            follow = ProgressFollower(workdir/'progress.jsonl', show=bool(args.show_progress), recorder=recorder,
                lanes=args.show_progress == 'lanes',
                total=1+len(config['points']) if config.get('algo') in ('none', 'grid') else None)
        try:
            run('fit',lcg+['-m','combine_jax.runtime.multidim_fit' if multidim else 'combine_jax.runtime.fit',str(config_path),
                str(workdir/'import/preparation.json'),str(workdir/'fit.json')],fit_environment,
                on_poll=follow.poll if follow else None)
        finally:
            if follow:
                follow.close()
                # Saved for failed fits too: that is when the path is most useful.
                if follow.recorder:
                    from ..fit_path import model_parameter_names
                    preparation = json.loads((workdir/'import/preparation.json').read_text())
                    follow.recorder.parameter_names = model_parameter_names(preparation['model'])
                    follow.recorder.save(args.save_fit_path)
        fit = json.loads((workdir/'fit.json').read_text())
        if not fit['all_fits_converged']:
            raise RuntimeError('Failed profile fit; refusing a successful ROOT output')
        elapsed = time.perf_counter()-started
        # iToy as Combine writes it: -1 for -t -1, else 0.
        toy = config.get('toys') or 0
        def rows_for(rows, parameter):
            # --saveInactivePOI 0 (impacts only; grid and singles have no inactive POI).
            if multidim and config['algo'] in ('impact','batch-impacts') and not config.get('save_inactive_poi',True):
                from ..methods.multidim_output import drop_inactive_poi
                return drop_inactive_poi(rows,config['poi'],parameter)
            return rows
        if multidim and config['algo'] == 'batch-impacts':
            from ..methods.multidim_output import write_multidim_tree
            output.mkdir()
            output_files = {}
            for i, (parameter, result) in enumerate(fit['impact_results'].items()):
                target = output/('fit_'+str(i)+'.root')
                write_multidim_tree(target,rows_for(result['rows'],parameter),mass=args.mass,seed=args.seed,
                                    wall_seconds=elapsed,toy=toy)
                output_files[parameter] = dict(path=str(target),sha256=sha(target))
            report['output_files'] = output_files
            checksum = None
        else:
            if multidim:
                from ..methods.multidim_output import write_multidim_tree as writer
            else:
                from ..methods.root_output import write_limit_tree as writer
            rows = rows_for(fit['rows'],(config.get('impact_parameters') or [None])[0])
            if config.get('save_workspace'):
                # Combine's layout: the limit tree and workspace w in one file. Assemble
                # it in the workdir, so a failed save never leaves a partial output.
                staged = workdir/output.name
                writer(staged,rows,mass=args.mass,seed=args.seed,wall_seconds=elapsed,toy=toy)
                run('save_workspace',['bash',str(module/'run_native.sh'),native,
                    str(module/'native_save_workspace.py'),str(workdir/'native/generation.json'),
                    str(workdir/'fit.json'),str(staged),str(workdir/'save_workspace.json')],environment)
                report['saved_workspace'] = json.loads((workdir/'save_workspace.json').read_text())
                shutil.move(staged,output)
            else:
                writer(output,rows,mass=args.mass,seed=args.seed,wall_seconds=elapsed,toy=toy)
            checksum = sha(output)
        report.update(status=fit['status'],fit=fit,output=str(output),output_sha256=checksum,
            total_wall_seconds=elapsed,setup_wall_seconds=sum(report['stages'][n]['wall_seconds']
                for n in ('device_check','text2workspace',native_stage,'import') if n in report['stages']),
            receipt=dict(expected_only=config.get('dataset') is None or config['dataset']['kind']=='asimov',
                         dataset=config.get('dataset'),root_sha256=checksum,
                         source_workspace_sha256=sha(config['workspace'])))
        if not multidim:
            print('Expected quantiles:',[(r['quantile'],r['limit'],r['status']) for r in fit['rows']],flush=True)
        else:
            print('MultiDimFit complete:',config['algo'],flush=True)
            if 'saved_workspace' in report:
                saved = report['saved_workspace']
                print('Saved workspace w with snapshot',saved['snapshot']+'; start Combine from it with:',
                      f"combine -M MultiDimFit -d {output} -w w --snapshotName {saved['snapshot']} -D {saved['dataset']} ...",
                      flush=True)
    except BaseException as exc:
        report.update(status='failed',error=repr(exc),total_wall_seconds=time.perf_counter()-started)
        # A batch worker's temporary directory disappears after failure. Keep
        # the last fit checkpoint in the transferred receipt, including partial
        # profile convergence and memory measurements. Never replace the primary
        # exception if termination interrupted an evidence write.
        checkpoint = workdir/'fit.json'
        if checkpoint.exists():
            try:
                report['fit'] = json.loads(checkpoint.read_text())
            except (OSError, ValueError) as evidence_error:
                report['fit_checkpoint_error'] = repr(evidence_error)
        raise
    finally:
        save_json(sidecar,report)
