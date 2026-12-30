"""Sequence independent native ROOT, importer ROOT and CUDA processes."""
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

from .options import check_cpu_memory_guards, request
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


class CmsswRuntime:
    """A runtime made by scripts/setup_runtime.py: native Combine from a CMSSW release
    (``native_library.CMSSW_NATIVE``), the importer in its own venv, and JAX from an LCG view, each
    stage a separate process."""
    mode = 'cmssw'

    def __init__(self, prefix):
        self.prefix = prefix
        self.record = json.loads((prefix/'runtime.json').read_text())
        for name, checksum in self.record['files'].items():
            if sha(prefix/name) != checksum:
                raise ValueError('Runtime source checksum mismatch: '+name)
        self.cmssw = os.environ.get('COMBINE_JAX_NATIVE_CMSSW', self.record['native_cmssw'])
        self.module = prefix/'code/src/combine_jax/runtime'

    def text2workspace(self):
        scripts = sorted(Path(self.cmssw).glob('bin/*/text2workspace.py'))
        if len(scripts) != 1:
            raise RuntimeError(f'Expected one text2workspace.py in the native CMSSW {self.cmssw}, found {len(scripts)}')
        return scripts[0]

    def native(self, command, environment):
        """A command of the native stack and its environment."""
        return ['bash', str(self.module/'run_native.sh'), self.cmssw, *command], environment

    def native_script(self, name, *arguments):
        """A runtime/ Python script run by the native stack's Python."""
        return [str(self.module/name), *arguments]

    def importer(self, arguments, environment):
        env = {k: v for k, v in environment.items() if k in ('HOME', 'USER', 'TMPDIR', 'LANG', 'CUDA_VISIBLE_DEVICES')}
        env.update(PATH=str(self.prefix/'venv-import/bin')+':/usr/bin:/bin',
            PYTHONPATH=str(self.prefix/'code/src'), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
            JAX_PLATFORMS='cpu', JAX_ENABLE_X64='true', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false')
        return [str(self.prefix/'venv-import/bin/python'), '-m', 'combine_jax.runtime.import_model', *arguments], env

    def jax(self, arguments, environment):
        """A ROOT-free JAX stage (device check, fit)."""
        return ['bash', str(self.module/'run_lcg.sh'), str(self.prefix), self.record['lcg_view'], *arguments], environment


class PipRuntime:
    """``pip install combine-jax``: every stage runs in this interpreter's installation, still each stage in
    its own process, the JAX stages without ROOT. Native Combine is the higgs-combine-tool wheel
    (``native_library.PIP_NATIVE``) with pip ROOT, else, in a CMSSW environment (cmsenv, e.g. its
    scram-venv), the area's Combine build (``native_library.CMSSW_NATIVE``) with the release's ROOT."""
    mode = 'pip'
    # As run_lcg.sh: one BLAS thread and XLA's single-threaded Eigen unless the caller sets them. pip
    # JAX 0.12's XLA no longer has run_lcg.sh's --xla_gpu_enable_llvm_module_compilation_parallelism.
    JAX_DEFAULTS = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        XLA_FLAGS='--xla_cpu_multi_thread_eigen=false --xla_gpu_force_compilation_parallelism=1')

    def __init__(self):
        import sys
        from importlib.metadata import PackageNotFoundError, version
        from .native_library import CMSSW_NATIVE, PIP_NATIVE, cmssw_combine_version
        try:
            import cms_combine
        except ImportError:
            cms_combine = None
        base = os.environ.get('CMSSW_BASE')
        if cms_combine is None and base:
            self.mode = 'cmssw'
            native_version = cmssw_combine_version(base)
            if native_version not in CMSSW_NATIVE:
                raise RuntimeError(f'The CMSSW area {base} has Combine {native_version}; combine-jax takes '
                                   +' or '.join(CMSSW_NATIVE))
            library = Path(base)/'lib'/os.environ['SCRAM_ARCH']/'libHiggsAnalysisCombinedLimit.so'
        elif cms_combine is None:
            raise RuntimeError('No runtime: pass --runtime (or set DHI_COMBINE_JAX) to a CMSSW runtime from '
                               'scripts/setup_runtime.py, run in a CMSSW area with Combine (cmsenv), or install '
                               'the pip stack with `pip install "combine-jax[standalone]"` (higgs-combine-tool, root, '
                               'jax)')
        elif cms_combine.__version__ not in PIP_NATIVE:
            raise RuntimeError(f'pip Combine {cms_combine.__version__} is not supported; combine-jax needs '
                               +' or '.join(PIP_NATIVE)+' (it carries the createHistogram fix of '
                               'cms-analysis/HiggsAnalysis-CombinedLimit#1345)')
        else:
            native_version = cms_combine.__version__
            library = Path(cms_combine.__file__).resolve().parent/'lib'/'libHiggsAnalysisCombinedLimit.so'
        self.python = sys.executable
        self.module = Path(__file__).resolve().parent
        def installed(name):
            try:
                return version(name)
            except PackageNotFoundError:
                return None
        self.record = dict(mode=self.mode, python=self.python, combine_jax=installed('combine-jax'),
            native_version=native_version, native_library_sha256=sha(library),
            cmssw=base if self.mode == 'cmssw' else None,
            root=installed('root'), jax=installed('jax'), jaxlib=installed('jaxlib'), code=str(self.module.parent))

    def text2workspace(self):
        script = Path(self.python).parent/'text2workspace.py'
        if not script.is_file():
            found = shutil.which('text2workspace.py')
            if not found:
                raise RuntimeError('text2workspace.py of the native Combine not found')
            script = Path(found)
        return script

    def native(self, command, environment):
        env = dict(environment, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1')
        if self.mode == 'pip':
            # The wheel's own launcher environment: ROOTSYS, its library and include paths, CMSSW_BASE.
            from cms_combine.cli import runtime_environment
            wheel = runtime_environment()
            for key in ('ROOTSYS', 'COMBINE_SRC', 'CMSSW_BASE', 'PATH', 'LD_LIBRARY_PATH', 'ROOT_INCLUDE_PATH'):
                if key in wheel:
                    env[key] = wheel[key]
        return list(command), env

    def native_script(self, name, *arguments):
        return [self.python, str(self.module/name), *arguments]

    def importer(self, arguments, environment):
        env = dict(environment, JAX_PLATFORMS='cpu', JAX_ENABLE_X64='true', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false',
                   PYTHONDONTWRITEBYTECODE='1')
        return [self.python, '-m', 'combine_jax.runtime.import_model', *arguments], env

    def jax(self, arguments, environment):
        env = dict(environment)
        for key, value in self.JAX_DEFAULTS.items():
            env.setdefault(key, value)
        return [self.python, *arguments], env


def resolve_backend(config, backend):
    """--backend auto, once JAX found ``backend``: the request records both, and the widths
    left to the backend's defaults take them."""
    config.update(backend=backend, backend_requested='auto')
    if 'hessian_batch' in config:
        from .multidim_options import device_widths
        device_widths(config)
    return config


def out_of_memory(error, log):
    """Whether the fit stage stopped on host memory: its RSS limit, or XLA out of memory maps
    (vm.max_map_count, which JAX before 0.12 reaches with several large executables loaded)."""
    if isinstance(error, MemoryError):
        return True
    text = log.read_text(errors='replace')[-200000:] if log.exists() else ''
    return any(message in text for message in ('Host RSS guard exceeded', 'Unable to allocate section memory', 'Failed to materialize symbols',
                                               'LLVM compilation error: Cannot allocate memory'))


def select_runtime(args):
    """--runtime or DHI_COMBINE_JAX names a CMSSW runtime; without either, pip mode."""
    prefix = args.runtime or os.environ.get('DHI_COMBINE_JAX')
    return CmsswRuntime(Path(prefix).resolve()) if prefix else PipRuntime()


def run_generate_only(argv):
    """-M GenerateOnly: native Combine's own generation, with the arguments as they are.

    combine-jax reads its toys with --toysFile, or with -D toys/toy_asimov from the file."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--runtime', type=Path)
    options, rest = parser.parse_known_args(argv)
    launcher = select_runtime(options)
    command, environment = launcher.native(launcher.native_script('native_combine.py', str(Path.cwd()),
                                                                  '-M', 'GenerateOnly', *rest), dict(os.environ))
    code = subprocess.run(command, env=environment).returncode
    if code:
        raise SystemExit(code)


def postfit_arguments(args, config, workspace, workdir):
    """The fit to data of -t -1 --toysFrequentist as a MultiDimFit command of its own, from this command's ``args``.

    Combine.cc:943-958 and asimovutils::asimovDatasetWithFit: every POI constant at its value, the rest
    fitted at --cminDefaultMinimizerStrategy (CascadeMinimizer::improve resets the strategy 1 that
    asimovDatasetWithFit sets) in the workspace's ranges, before FitterAlgoBase::optimizeBounds removes any. The
    snapshot MultiDimFit of its --saveWorkspace holds every value the Asimov is generated from.
    """
    values = [args.setParameters] if args.setParameters else []
    if config['expect_signal'] is not None:
        # Without -t the fit ignores --expectSignal, which sets r here (default 0).
        values.append(f'r={config["expect_signal"]!r}')
    fit = copy.copy(args)
    for name, value in dict(
            workspace=Path(workspace), input=None, backend=config['backend'], setParameters=','.join(values),
            freezeParameters=','.join(filter(None, (args.freezeParameters, args.poi))),
            runtime_definitions=[*args.runtime_definitions, 'OPTIMIZE_BOUNDS=0'],
            toys=None, toysFrequentist=False, bypassFrequentistFit=False, toysFile=None, saveToys=False, expectSignal=None,
            algo='none', parameters=[], floatOtherPOIs=None, saveInactivePOI=None, gridPoints='', trackParameters='',
            saveSpecifiedNuis='', saveSpecifiedIndex='', saveNLL=True, saveWorkspace=True, saveFitResult=False, robustFit=0,
            fit_records=False, save_fit_path=None, impact_method='auto', impact_top=None, impact_top_max=None,
            impact_top_chunk=None, impact_top_ratio=3.5, name='PostFit', output=workdir/'postfit.root',
            workdir=workdir/'postfit').items():
        setattr(fit, name, value)
    return fit


def toy_command(args, config, workspace, postfit=False):
    """The native Combine call that generates -t N's toys: the generation options of this command line.

    ``postfit``: ``workspace`` is that of ``postfit_arguments``' fit, whose snapshot has every value, r included."""
    if postfit:
        args = copy.copy(args)
        args.snapshotName, args.bypassFrequentistFit = 'MultiDimFit', True
        args.setParameters, args.expectSignal = '', None
    command = ['-M', 'GenerateOnly', str(workspace), '-t', str(config['toys']), '-s', str(args.seed), '-n', args.name,
               '-m', repr(float(args.mass)), '--saveToys']
    for option, value in (('--redefineSignalPOIs', args.poi if args.poi_given else ''), ('--setParameters', args.setParameters),
                          ('--setParameterRanges', args.setParameterRanges), ('--freezeParameters', args.freezeParameters),
                          ('--freezeNuisanceGroups', args.freezeNuisanceGroups), ('--freezeWithAttributes', args.freezeWithAttributes),
                          ('--snapshotName', args.snapshotName), ('-D', args.dataset)):
        if value:
            command += [option, value]
    if args.expectSignal is not None:
        command += ['--expectSignal', repr(args.expectSignal)]
    for option in ('toysFrequentist', 'bypassFrequentistFit', 'toysNoSystematics'):
        command += ['--'+option]*getattr(args, option)
    if args.toysFrequentist:
        # The state every toy fit starts from: snapshot 'clean' of the saved workspace (native_asimov.toy_state).
        command.append('--saveWorkspace')
        # The minimizer of the fit to data.
        command += ['--cminDefaultMinimizerStrategy', str(args.cminDefaultMinimizerStrategy),
                    '--cminDefaultMinimizerTolerance', repr(args.cminDefaultMinimizerTolerance)]
        for algorithm in args.cminFallbackAlgo:
            command += ['--cminFallbackAlgo', algorithm]
    for definition in args.runtime_definitions:
        command += ['--X-rtd', definition]
    return command


def run_limits(args, *, method='AsymptoticLimits'):
    started = time.perf_counter()
    goodness = method == 'GoodnessOfFit'
    # GoodnessOfFit runs MultiDimFit's stages: a global fit per dataset, against the saturated likelihood.
    multidim = goodness or method == 'MultiDimFit'
    args.poi_given = bool(getattr(args, 'poi', None))
    given = copy.copy(args)  # as given: request() fills in defaults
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
    launcher = select_runtime(args)
    runtime = launcher.record
    config.update(native_version=runtime['native_version'],
                  native_library_sha256=runtime['native_library_sha256'], native_mode=launcher.mode)
    # Combine adds the seed to the file name for toys and for a non-default seed (-t -1 is not a toy run).
    seed_name = f'{args.seed}.' if args.seed != 123456 or (config.get('toys') or 0) > 0 else ''
    output = (args.output or Path(f'higgsCombine{args.name}.{method}.mH{args.mass:g}.{seed_name}root')).resolve()
    # As Combine, a rerun replaces the output (written to a temporary file, then renamed) and its sidecar.
    sidecar = output.with_suffix('.json')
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
    environment.update(JAX_ENABLE_X64='true',XLA_PYTHON_CLIENT_PREALLOCATE='false')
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
        if config['backend'] == 'auto':
            # Without JAX_PLATFORMS JAX takes a GPU it sees, else the CPU. Every later stage,
            # the device check included, gets the resolved backend.
            probe = {k: v for k, v in environment.items() if k != 'JAX_PLATFORMS'}
            run('backend_probe',*launcher.jax(['-m','combine_jax.runtime.fit','--resolve-backend',
                                               str(workdir/'backend.json')],probe))
            resolve_backend(config,json.loads((workdir/'backend.json').read_text())['backend'])
            save_json(config_path,config)
            print('Backend auto:',config['backend'],flush=True)
        # The compiler guard is checked against the RSS guard once the backend is known.
        check_cpu_memory_guards(config)
        if config.get('cache_dir'):
            # Every compilation, also the short ones: the many small programs add up to seconds.
            Path(config['cache_dir']).mkdir(parents=True,exist_ok=True)
            environment.update(JAX_COMPILATION_CACHE_DIR=config['cache_dir'],JAX_ENABLE_COMPILATION_CACHE='true',
                JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='0',JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES='-1')
        # cuda stays the default platform; progress records need the host CPU platform too.
        environment['JAX_PLATFORMS'] = 'cuda,cpu' if config['backend']=='gpu' else 'cpu'
        if config['backend'] == 'cpu' and config.get('cpu_threads') is not None:
            environment['COMBINE_JAX_CPU_THREADS'] = str(config['cpu_threads'])
        # Fail a bad CUDA allocation before spending time generating/importing.
        run('device_check',*launcher.jax(['-m','combine_jax.runtime.fit','--verify',config['backend']],environment))
        if text_datacard:
            # As Combine.cc: convert with the native stack's text2workspace.py, then fit the binary.
            from .combine_args import text2workspace_command
            converted = workdir/'text2workspace.root'
            command = text2workspace_command(launcher.text2workspace(), source, converted, mass=config['mass'],
                verbose=getattr(args, 'verbose', 0), multidim=multidim, extra=getattr(args, 'text2workspace', ''))
            report['text_datacard'] = dict(path=str(source), sha256=sha(source), command=command)
            try:
                run('text2workspace',*launcher.native(command,environment))
                converted.stat()
            except (RuntimeError, OSError) as error:
                raise RuntimeError('Failed to convert the input datacard from LandS to RooStats format. '
                                   'The lines above probably contain more information about the error.') from error
            config['workspace'] = str(converted)
            save_json(config_path,config)
        if config.get('toys_generated'):
            # GoodnessOfFit takes the workspace's own POIs, not known here: native Combine fits the data.
            postfit = method == 'MultiDimFit' and config['toys'] == -1 and not args.bypassFrequentistFit
            start = config['workspace']
            if postfit:
                print('Fit to data for the post-fit Asimov, with',args.poi,'fixed',flush=True)
                fit_args = postfit_arguments(given,config,start,workdir)
                run_limits(fit_args,method='MultiDimFit')
                start = str(fit_args.output)
                data = json.loads(fit_args.output.with_suffix('.json').read_text())
                report['fit_to_data'] = dict(output=start,output_sha256=data['output_sha256'],
                    nll=data['fit']['rows'][0]['nll0']+data['fit']['rows'][0]['nll'],wall_seconds=data['total_wall_seconds'])
                save_json(sidecar,report)
                print('Fit to data complete; scanning its Asimov' if config['algo'] == 'grid' else
                      'Fit to data complete; fitting its Asimov',flush=True)
            run('native_toys',*launcher.native(launcher.native_script('native_combine.py',str(workdir),
                *toy_command(args,config,start,postfit)),environment))
            generated = sorted(workdir.glob(f'higgsCombine{args.name}.GenerateOnly.*.root'))
            if len(generated) != 1:
                raise RuntimeError('Native Combine wrote no toy file; see '+str(workdir/'native_toys.log'))
            config['toys_file'] = str(generated[0])
            save_json(config_path,config)
        native_stage = 'native_dataset' if config.get('dataset') else 'native_asimov'
        phase = []
        # AsymptoticLimits with the data (--run both, observed, or the post-fit Asimov, which native Combine
        # generates at the values of the r = 0 fit to the data in JAX).
        observed_data = not multidim and config.get('observed_dataset') is not None
        postfit = not multidim and not config['no_fit_asimov']
        if observed_data:
            run('native_observed',*launcher.native(launcher.native_script('native_asimov.py',
                str(config_path),str(workdir/'native_observed'),'observed'),environment))
            run('import_data',*launcher.importer([str(config_path),str(workdir/'native_observed/generation.json'),
                str(workdir/'import_data')],environment))
        if postfit:
            run('fit_bonly_data',*launcher.jax(['-m','combine_jax.runtime.fit','--fit-background-only',
                str(config_path),str(workdir/'import_data/preparation.json'),str(workdir/'fit_bonly_data.json')],
                environment))
            report['background_only_fit'] = json.loads((workdir/'fit_bonly_data.json').read_text())
            if not report['background_only_fit']['all_fits_converged']:
                raise RuntimeError('Failed background-only fit to the data; no post-fit Asimov')
            native_stage, phase = 'native_postfit_asimov', ['postfit',str(workdir/'fit_bonly_data.json')]
        run(native_stage,*launcher.native(launcher.native_script('native_asimov.py',
            str(config_path),str(workdir/'native'),*phase),environment))
        run('import',*launcher.importer([str(config_path),str(workdir/'native/generation.json'),
            str(workdir/'import')],environment))
        fit_environment, follow = environment, None
        if config.get('cache_dir') and config.get('progress_path'):
            print('--save-fit-path: the fits call back to the host at each update, and JAX does not keep such '
                  'programs in --jax-cache-dir; they are compiled again in every run', flush=True)
        if config.get('cache_dir') and config.get('fit_seconds'):
            print('--jax-max-fit-seconds: the fits read the host clock, and JAX does not keep such programs in '
                  '--jax-cache-dir; they are compiled again in every run', flush=True)
        if config.get('progress_every') or config.get('progress_fits'):
            from .progress_follow import ProgressFollower
            fit_environment = dict(environment, COMBINE_JAX_PROGRESS=str(workdir/'progress.jsonl'))
            recorder = None
            if getattr(args, 'save_fit_path', None):
                from ..fit_path import FitPath
                recorder = FitPath()
            follow = ProgressFollower(workdir/'progress.jsonl', show=bool(args.show_progress), recorder=recorder,
                lanes=args.show_progress == 'lanes',
                total=(1+len(config['points']))*max(config.get('toys') or 1, 1)
                if config.get('algo') in ('none', 'grid') else None)
        # AsymptoticLimits with an observed limit takes the data model too.
        data = ([str(workdir/'import_data/preparation.json')]
                if not multidim and config['run'] in ('both', 'observed') else [])
        def run_fit(env):
            run('fit',*launcher.jax(['-m','combine_jax.runtime.multidim_fit' if multidim else 'combine_jax.runtime.fit',
                str(config_path),str(workdir/'import/preparation.json'),str(workdir/'fit.json'),*data],env),
                on_poll=follow.poll if follow else None)
        try:
            try:
                run_fit(fit_environment)
            except (RuntimeError, MemoryError) as error:
                if config.get('low_memory') or not out_of_memory(error,workdir/'fit.log'):
                    raise
                print('The fit stage ran out of memory or memory maps while compiling; running it again with '
                      '--jax-low-memory',flush=True)
                report['low_memory_retry'] = repr(error)[:1000]
                (workdir/'fit.log').rename(workdir/'fit_first_attempt.log')
                report['stages']['fit_first_attempt'] = report['stages'].pop('fit',None)
                run_fit(dict(fit_environment,COMBINE_JAX_LOW_MEMORY='1'))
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
            from ..methods.multidim_output import write_multidim_tree, impact_file_name
            output.mkdir(exist_ok=True)
            output_files = {}
            for i, (parameter, result) in enumerate(fit['impact_results'].items()):
                # combineTool's names: its collect step (-M Impacts ... -o impacts.json) reads them.
                target = output/impact_file_name(parameter, poi=config['poi'], name=config.get('impact_name', args.name),
                                                 mass=args.mass, seed=args.seed)
                write_multidim_tree(target,rows_for(result['rows'],parameter),mass=args.mass,seed=args.seed,
                                    wall_seconds=elapsed,toy=toy)
                # The earlier fit_<i>.root names, in the same order, as links to the same file:
                # the inference repo's JAX impact task moves fit_<i>.root by index.
                legacy = output/('fit_'+str(i)+'.root')
                try:
                    os.link(target, legacy)
                except OSError:
                    shutil.copyfile(target, legacy)
                output_files[parameter] = dict(path=str(target),sha256=sha(target),legacy_path=str(legacy))
            report['output_files'] = output_files
            checksum = None
        else:
            if goodness:
                from ..methods.multidim_output import write_test_statistic_tree
                def writer(path,rows,*,toy,**fields):
                    write_test_statistic_tree(path,rows,**fields)
            elif multidim:
                from ..methods.multidim_output import write_multidim_tree as writer
            else:
                from ..methods.root_output import write_limit_tree as writer
            rows = rows_for(fit['rows'],(config.get('impact_parameters') or [None])[0])
            if config.get('save_workspace'):
                # Combine's layout: the limit tree and workspace w in one file. Assemble
                # it in the workdir, so a failed save never leaves a partial output.
                staged = workdir/output.name
                writer(staged,rows,mass=args.mass,seed=args.seed,wall_seconds=elapsed,toy=toy)
                run('save_workspace',*launcher.native(launcher.native_script('native_save_workspace.py',
                    str(workdir/'native/generation.json'),str(workdir/'fit.json'),str(staged),
                    str(workdir/'save_workspace.json')),environment))
                report['saved_workspace'] = json.loads((workdir/'save_workspace.json').read_text())
                shutil.move(staged,output)
            else:
                writer(output,rows,mass=args.mass,seed=args.seed,wall_seconds=elapsed,toy=toy)
            checksum = sha(output)
        if multidim and config.get('save_fit_result'):
            # Combine's multidimfit<name>.root, beside the output, assembled in the workdir so a failed
            # write never leaves a partial file.
            target = output.parent/('multidimfit'+args.name+'.root')
            staged = workdir/target.name
            run('save_fit_result',*launcher.native(launcher.native_script('native_fit_result.py',
                str(workdir/'native/generation.json'),str(workdir/'fit.json'),str(staged),
                str(workdir/'fit_result.json')),environment))
            report['saved_fit_result'] = dict(json.loads((workdir/'fit_result.json').read_text()),file=str(target))
            shutil.move(staged,target)
            report['saved_fit_result']['sha256'] = sha(target)
        if config.get('save_toys'):
            # Combine's name for them, beside the output.
            toys_target = output.parent/Path(config['toys_file']).name
            shutil.copyfile(config['toys_file'],toys_target)
            report['saved_toys'] = dict(path=str(toys_target),sha256=sha(toys_target))
        report.update(status=fit['status'],fit=fit,output=str(output),output_sha256=checksum,
            total_wall_seconds=elapsed,setup_wall_seconds=sum(report['stages'][n]['wall_seconds']
                for n in ('backend_probe','device_check','text2workspace','native_toys',native_stage,'import','native_observed',
                          'import_data','fit_bonly_data')
                if n in report['stages']),
            receipt=dict(expected_only=(config.get('dataset') is None or config['dataset']['kind']=='asimov')
                         and config.get('observed_dataset') is None,
                         dataset=config.get('dataset') or config.get('observed_dataset'),root_sha256=checksum,
                         source_workspace_sha256=sha(config['workspace'])))
        limited = sum(bool(r.get('discrete_pass_limit')) for r in fit.get('profiles') or fit.get('profile_fits') or ())
        if limited:
            print(f'{limited} fits ended at the last pass of the RooMultiPdf index search with the NLL still falling '
                  '(kept, as Combine; discrete_pass_limit in the JSON report)',flush=True)
        if not multidim:
            expected = [(r['quantile'],r['limit'],r['status']) for r in fit['rows'] if r['quantile'] != -1]
            if expected:
                print('Expected quantiles:',expected,flush=True)
            for r in fit['rows']:
                if r['quantile'] == -1:
                    print('Observed limit:',r['limit'],'+/-',r['limit_error'],r['status'],flush=True)
        else:
            skipped = fit.get('nonconverged_points') or ()
            if skipped:
                print(f'{len(skipped)} grid points did not converge and have no row, as in Combine '
                      '(nonconverged_points in the JSON report):',[p['parameters'] for p in skipped][:20],flush=True)
            failed = [t['toy'] for t in fit.get('toys') or () if t['status'] != 'complete']
            if failed:
                print(f'{len(failed)} of {config["toys"]} toy fits failed and have no entry:',failed,flush=True)
            if goodness:
                for row in fit['rows'][:5]:
                    print('Test statistic, iToy',str(row['toy'])+':',row['limit'],flush=True)
            print(method+' complete:',config['goodness_of_fit'] or config['algo'],flush=True)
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
