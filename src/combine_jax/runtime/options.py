"""Strict Combine-style configuration for the expected-only public entrypoint."""
import math
from pathlib import Path

from ..progress_display import add_progress_options, progress_every


def host_memory_limit_gib(value):
    """Validate an explicit host RSS budget without changing device guards."""
    value = float(value)
    if not math.isfinite(value*1024) or value <= 0:
        raise ValueError('Host memory limit must be positive and finite, in GiB')
    return value


def add_host_memory_option(parser):
    parser.add_argument('--host-memory-limit-gib', type=host_memory_limit_gib, default=11.,
        help='Host RSS guard in GiB (default: 11); independent of the 8 GiB compiler guard')


def add_input_options(parser):
    """Combine's input: a workspace (.root) or a text datacard, converted by text2workspace.py."""
    parser.add_argument('input', nargs='?', type=Path, help="Combine's positional input, as -d")
    parser.add_argument('--datacard', '-d', dest='workspace', type=Path, help='Workspace (.root) or text datacard')
    parser.add_argument('--t2w-options', '--text2workspace', dest='text2workspace', default='',
                        help='Options appended to the text2workspace.py command')
    parser.add_argument('--verbose', '-v', type=int, default=0, help='Above 1: text2workspace.py --verbose <v-1>')


def input_path(args):
    if (args.input is None) == (args.workspace is None):
        raise ValueError('Give the input once: positional or -d/--datacard')
    return args.input or args.workspace


# Combine's --X-rtd definitions read by limits and multidim, with the implemented values.
RUNTIME_DEFINITIONS = dict(REMOVE_CONSTANT_ZERO_POINT=(0, 1), TMCSO_AdaptivePseudoAsimov=(0,), TMCSO_PseudoAsimov=(0,),
    MINIMIZER_freezeDisassociatedParams=(0, 1), MINIMIZER_multiMin_hideConstants=(0, 1),
    MINIMIZER_multiMin_maskConstraints=(0, 1), MINIMIZER_multiMin_maskChannels=(0, 1, 2),
    MINIMIZER_skipDiscreteIterations=(0, 1))


def add_combine_options(parser):
    """Combine's minimizer, --X-rtd and discrete options of limits and multidim; other values stop."""
    parser.add_argument('--cminDefaultMinimizerType', choices=('Minuit2',), help="BFGS with Migrad's EDM stopping rule")
    parser.add_argument('--cminDefaultMinimizerStrategy', type=int, choices=(0, 1), default=1,
                        help='0: estimated EDM check; 1 (default): exact EDM check (final Hessian)')
    parser.add_argument('--cminDefaultMinimizerTolerance', type=float, default=.1,
                        help="T: fits stop at EDM < 0.001*T (Migrad's 0.002*T*Up, Up 0.5)")
    parser.add_argument('--cminFallbackAlgo', action='append', default=[], help='Recorded, not run')
    parser.add_argument('--cminDiscreteMinTol', type=float, choices=(.001,))
    parser.add_argument('--X-rtd', action='append', default=[], dest='runtime_definitions',
                        help='NAME[=VALUE]: '+', '.join(RUNTIME_DEFINITIONS))
    parser.add_argument('--discrete-policy', choices=('reject', 'fixed', 'profile'),
                        help='RooMultiPdf indices; default reject, fixed with MINIMIZER_skipDiscreteIterations')


def combine_request(args):
    definitions = {}
    for item in args.runtime_definitions:
        name, _, value = item.partition('=')
        if (value or '1') not in map(str, RUNTIME_DEFINITIONS.get(name, ())):
            raise ValueError('Unsupported runtime definition --X-rtd '+item)
        definitions[name] = int(value or 1)
    if not 0 < args.cminDefaultMinimizerTolerance < math.inf:
        raise ValueError('--cminDefaultMinimizerTolerance must be positive and finite')
    # Combine skips the index iterations: one continuous fit at the current indices.
    skip = definitions.get('MINIMIZER_skipDiscreteIterations') and args.discrete_policy != 'reject'
    # Strategy 0 makes no Hessian during the minimization: the EDM estimated by BFGS; multidim's --edm-validation first.
    strategy = 'estimated' if args.cminDefaultMinimizerStrategy == 0 else 'exact_hessian'
    return dict(runtime_definitions=definitions, minimizer_tolerance=args.cminDefaultMinimizerTolerance,
                edm_validation=getattr(args, 'edm_validation', None) or strategy,
                fallbacks=args.cminFallbackAlgo, discrete_policy='fixed' if skip else args.discrete_policy or 'reject')


def assignments(text):
    result = {}
    for item in filter(None, text.split(',')):
        name, value = item.split('=', 1)
        value = float(value)
        if not name or not math.isfinite(value):
            raise ValueError('Parameter assignments must have a name and finite value')
        # Combine/dhi can repeat a scanned parameter; the final assignment wins.
        result[name] = value
    return result


def ranges(text):
    result = {}
    for item in filter(None, text.split(':')):
        name, values = item.split('=', 1)
        low, high = map(float, values.split(','))
        if not name or not math.isfinite(low) or not math.isfinite(high) or low >= high:
            raise ValueError('Parameter ranges must be finite, increasing pairs')
        result[name] = [low, high]
    return result


def add_limits_command(commands):
    from .cpu_threads import add_threads_option
    parser = commands.add_parser('limits', help='End-to-end blinded limits with standard Combine ROOT output')
    add_host_memory_option(parser)
    add_threads_option(parser)
    add_input_options(parser)
    parser.add_argument('--check-datacard', dest='datacard', type=Path, help='Optional additional channel-set check')
    parser.add_argument('--poi', '--pois', '--redefineSignalPOIs', dest='poi', required=True)
    parser.add_argument('--toys', '-t', type=int, choices=(-1,), help='Expected limits only')
    parser.add_argument('--mass', '-m', type=float, default=125.)
    parser.add_argument('--setParameters', default='')
    parser.add_argument('--setParameterRanges', default='')
    parser.add_argument('--freezeParameters', default='')
    parser.add_argument('--freezeNuisanceGroups', default='')
    parser.add_argument('--run', choices=('blind','expected'), default='blind')
    parser.add_argument('--noFitAsimov', action='store_true')
    parser.add_argument('--rMax', type=float)
    parser.add_argument('--cl', type=float, default=.95)
    parser.add_argument('--rAbsAcc', type=float, default=.0005)
    parser.add_argument('--rRelAcc', type=float, default=.005)
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--name', '-n', default='Test')
    parser.add_argument('--backend', choices=('cpu','gpu'), default='gpu')
    add_combine_options(parser)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--runtime', type=Path, help='Runtime prefix created by scripts/setup_runtime.sh')
    add_progress_options(parser)


def request(args):
    if args.run == 'expected' and not args.noFitAsimov:
        raise ValueError('This end-to-end command is pre-fit only: use --run blind or --run expected --noFitAsimov')
    if ',' in args.poi or not args.poi:
        raise ValueError('AsymptoticLimits currently supports exactly one POI')
    if not math.isfinite(args.mass):
        raise ValueError('Mass must be finite')
    if '/' in args.name or '\\' in args.name:
        raise ValueError('Output name must not contain a path')
    if args.rMax is not None and (not math.isfinite(args.rMax) or args.rMax <= 0):
        raise ValueError('rMax must be positive and finite')
    return dict(**combine_request(args), workspace=str(input_path(args).resolve()),
        datacard=str(args.datacard.resolve()) if args.datacard else None,
        poi=args.poi, mass=args.mass, parameters=assignments(args.setParameters),
        ranges=ranges(args.setParameterRanges),
        freeze=[s for s in args.freezeParameters.split(',') if s],
        freeze_groups=[s for s in args.freezeNuisanceGroups.split(',') if s],
        r_max=args.rMax, run=args.run, no_fit_asimov=True, signal_strength=0.,
        backend=args.backend, cpu_threads=getattr(args, 'threads', None),
        template_convention='v10_density', float64=True, static_guard_gib=8.,
        host_memory_limit_gib=host_memory_limit_gib(args.host_memory_limit_gib),
        seed=args.seed, confidence_level=args.cl, r_abs_accuracy=args.rAbsAcc,
        r_rel_accuracy=args.rRelAcc, progress_every=progress_every(args))
