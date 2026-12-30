"""Strict Combine-style configuration of the public entrypoint's AsymptoticLimits command."""
import argparse
import math

from ..progress_display import add_progress_options, per_fit, progress_every


def host_memory_limit_gib(value):
    """Validate an explicit host RSS budget without changing device guards."""
    value = float(value)
    if not math.isfinite(value*1024) or value <= 0:
        raise ValueError('Host memory limit must be positive and finite, in GiB')
    return value


def add_host_memory_option(parser):
    parser.add_argument('--host-memory-limit-gib', type=host_memory_limit_gib, default=11.,
        help='Host RSS guard in GiB (default: 11); independent of the compiler guard '
             '(--jax-static-memory-limit-gib)')


def static_memory_limit_gib(value):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 16:
        raise argparse.ArgumentTypeError('must be positive and at most 16 GiB')
    return value


def check_cpu_memory_guards(config):
    """On the CPU an executable's memory is host memory: a compiler guard at or above the RSS guard
    passes executables the RSS monitor kills before the guard can economize them."""
    if config['backend'] == 'cpu' and config['static_guard_gib'] >= config['host_memory_limit_gib']:
        raise ValueError(f"--jax-static-memory-limit-gib {config['static_guard_gib']:g} must stay below "
                         f"--host-memory-limit-gib {config['host_memory_limit_gib']:g} on the CPU: raise the "
                         'host limit to what the job may use, or lower the compiler guard')


def add_static_memory_option(parser):
    parser.add_argument('--jax-static-memory-limit-gib', dest='static_memory_limit_gib',
                        type=static_memory_limit_gib, default=8.,
                        help='XLA compiler memory guard per executable in GiB (default 8, at most 16, on '
                             'either backend; on the CPU it must stay below --host-memory-limit-gib)')


def assignments(text):
    """--setParameters NAME=VALUE,...; NAME may be Combine's rgx{regex}, applied by the native stage."""
    from .combine_args import regex
    result = {}
    for item in filter(None, text.split(',')):
        name, value = item.split('=', 1)
        value = float(value)
        if not name or not math.isfinite(value):
            raise ValueError('Parameter assignments must have a name and finite value')
        regex(name, '--setParameters')
        # Combine/dhi can repeat a scanned parameter; the final assignment wins.
        # Combine applies them in order, and an rgx{} can overlap a name: keep
        # each at its last position, which gives every parameter its last value.
        result.pop(name, None)
        result[name] = value
    return result


def ranges(text):
    result = {}
    for item in filter(None, text.split(':')):
        name, values = item.split('=', 1)
        if name.startswith(('rgx{', 'var{')):
            raise ValueError('--setParameterRanges: '+name+' is not supported; name the parameters')
        low, high = map(float, values.split(','))
        if not name or not math.isfinite(low) or not math.isfinite(high) or low >= high:
            raise ValueError('Parameter ranges must be finite, increasing pairs')
        result[name] = [low, high]
    return result


def add_limits_command(commands):
    from pathlib import Path
    from .cpu_threads import add_threads_option
    from .combine_args import (add_backend, add_discrete_policy, add_execution, add_input, add_minimizer, add_pois,
                               add_runtime_definitions, non_native)
    parser = commands.add_parser('limits', help='AsymptoticLimits, as combine -M AsymptoticLimits')
    add_input(parser)
    add_pois(parser)
    parser.add_argument('--toys', '-t', type=int, choices=(-1,),
                        help='-1 only, with --run blind or --run expected --noFitAsimov: accepted and written as '
                             'iToy -1. The pre-fit expected limits never read the data, so the Asimov data set '
                             'changes nothing. The limits that read it (on the Asimov in place of data_obs) are not '
                             'implemented')
    parser.add_argument('--expectSignal', type=float,
                        help='With -t -1 and a POI named r: recorded, as Combine generates that Asimov at r = X. '
                             'The expected limits of --run blind and --run expected --noFitAsimov use the pre-fit '
                             'background-only Asimov (AsymptoticLimits::asimovDataset), so X changes nothing')
    parser.add_argument('--mass', '-m', type=float, default=120., help='Mass (default 120, as Combine)')
    parser.add_argument('--setParameters', default='')
    parser.add_argument('--setParameterRanges', default='')
    parser.add_argument('--freezeParameters', default='')
    parser.add_argument('--freezeNuisanceGroups', default='')
    parser.add_argument('--run', choices=('blind', 'expected', 'both', 'observed'), default='both',
                        help='both (default, as Combine): the expected limits and the observed limit on data_obs; '
                             'observed: the observed limit; expected: the expected limits; blind: the pre-fit '
                             'expected limits. The expected limits and the observed limit\'s q_A take the post-fit '
                             'background Asimov, fitted to data_obs at r = 0, or with --noFitAsimov (and blind) the '
                             'pre-fit one')
    parser.add_argument('--noFitAsimov', action='store_true',
                        help='The pre-fit background Asimov in place of the post-fit one, as Combine')
    parser.add_argument('--rMax', type=float)
    parser.add_argument('--cl', '-C', type=float, default=.95)
    parser.add_argument('--rAbsAcc', type=float, default=.0005)
    parser.add_argument('--rRelAcc', type=float, default=.005)
    parser.add_argument('--seed', '-s', type=int, default=123456)
    parser.add_argument('--name', '-n', default='Test')
    add_minimizer(parser)
    add_runtime_definitions(parser, '. On AsymptoticLimits REMOVE_CONSTANT_ZERO_POINT and OPTIMIZE_BOUNDS '
                            'change nothing: limits use NLL differences, and Combine reads OPTIMIZE_BOUNDS in '
                            'its fit methods only')
    extra = non_native(parser)
    add_host_memory_option(extra)
    add_static_memory_option(extra)
    add_execution(extra)
    add_threads_option(extra)
    extra.add_argument('--jax-channel-card', dest='datacard', type=Path,
                       help='Datacard used only to cross-check the workspace channel set')
    add_backend(extra)
    add_discrete_policy(extra)
    extra.add_argument('--jax-minimizer', dest='minimizer', choices=('bfgs', 'migrad'), default='bfgs',
                       help="bfgs (default) or migrad: Migrad's steps from Migrad's seed in the continuous fits, as "
                            "MultiDimFit's default; discrete fits take BFGS steps. With --cminDefaultMinimizerStrategy "
                            '1, migrad follows Combine')
    extra.add_argument('--jax-seed-method', dest='seed_method', choices=('compressed', 'direct'),
                       default='direct',
                       help='Migrad\'s seed g2 (the starting metric): direct (default) from 2n NLL evaluations; '
                            'compressed (experimental) takes them from per-term second '
                            'differences, shifting together parameters that share no channel or constraint '
                            '(2K+1 evaluations of the term vector for K such groups), after a one-time probe of '
                            'which terms each parameter enters. The same g2 to rounding; compressed falls back to direct when it '
                            'saves nothing or cannot be planned, and the JSON report records why')
    extra.add_argument('--output', type=Path, help='Output path (default: Combine file name)')
    extra.add_argument('--workdir', type=Path, help='Directory for stage logs and receipts')
    extra.add_argument('--runtime', type=Path, help='Runtime prefix created by scripts/setup_runtime.sh')
    add_progress_options(extra)


def request(args):
    from .combine_args import (edm_validation, execution_request, freeze_patterns, minimizer_request, resolve_input,
                               resolve_strategy, split_runtime_definitions, threads_backend)
    from ..datasets import dataset_selection
    resolve_input(args)
    threads_backend(args)
    resolve_strategy(args, 1)  # Combine's default
    minimizer = minimizer_request(args)
    # OPTIMIZE_BOUNDS is recorded with the native settings; AsymptoticLimits never reads it.
    runtime_definitions, discrete_definitions, native_definitions, _, discrete_policy = split_runtime_definitions(
        args.runtime_definitions, args.discrete_policy, 'AsymptoticLimits')
    # As AsymptoticLimits::applyOptions: blind is expected with the pre-fit Asimov.
    no_fit_asimov = args.noFitAsimov or args.run == 'blind'
    observed = args.run in ('both', 'observed')
    if args.toys is not None and (observed or not no_fit_asimov):
        raise ValueError(f'-t -1 with --run {args.run}'+('' if no_fit_asimov else ' without --noFitAsimov')
                         +': limits that read the generated Asimov in place of data_obs are not implemented; '
                         'use --run blind or --run expected --noFitAsimov')
    if ',' in args.poi or not args.poi:
        raise ValueError('AsymptoticLimits currently supports exactly one POI')
    if not math.isfinite(args.mass):
        raise ValueError('Mass must be finite')
    if '/' in args.name or '\\' in args.name:
        raise ValueError('Output name must not contain a path')
    if args.rMax is not None and (not math.isfinite(args.rMax) or args.rMax <= 0):
        raise ValueError('rMax must be positive and finite')
    expect_signal = args.expectSignal if args.toys is not None and args.poi == 'r' else None
    if expect_signal is not None and not math.isfinite(expect_signal):
        raise ValueError('--expectSignal must be finite')
    return dict(workspace=str(args.workspace.resolve()),
        datacard=str(args.datacard.resolve()) if args.datacard else None,
        poi=args.poi, mass=args.mass, parameters=assignments(args.setParameters),
        ranges=ranges(args.setParameterRanges),
        freeze=freeze_patterns(args.freezeParameters),
        freeze_groups=[s for s in args.freezeNuisanceGroups.split(',') if s],
        r_max=args.rMax, run=args.run, no_fit_asimov=no_fit_asimov, signal_strength=0., toys=args.toys,
        # The data: the observed limit's, and the post-fit Asimov's fit (Combine's -D default).
        observed_dataset=(dataset_selection('data_obs', kind='observed') if observed or not no_fit_asimov
                          else None),
        expect_signal=expect_signal,
        backend=args.backend, discrete_policy=discrete_policy, runtime_definitions=runtime_definitions,
        discrete_definitions=discrete_definitions, native_definitions=native_definitions, **minimizer,
        edm_validation=edm_validation(args), minimizer=args.minimizer, seed_method=args.seed_method,
        cpu_threads=getattr(args, 'threads', None),
        template_convention='v10_density', float64=True, static_guard_gib=args.static_memory_limit_gib,
        host_memory_limit_gib=host_memory_limit_gib(args.host_memory_limit_gib),
        seed=args.seed, confidence_level=args.cl, r_abs_accuracy=args.rAbsAcc,
        r_rel_accuracy=args.rRelAcc, **execution_request(args), progress_every=progress_every(args), progress_fits=per_fit(args),
        progress_path=bool(getattr(args, 'save_fit_path', None)))
