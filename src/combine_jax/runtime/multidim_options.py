"""Strict, explicit Asimov MultiDimFit command configuration."""
import argparse
import math
from pathlib import Path

from .options import assignments, ranges, add_host_memory_option, host_memory_limit_gib
from ..progress_display import add_progress_options, progress_every

# methods.multidim.IMPACT_METHODS; not imported here to keep the CLI free of SciPy.
IMPACT_METHODS = ('profile', 'batched', 'hesse')
DISCRETE_MODES = ('independent', 'native-batched')
# Native discrete-profiling minimizer settings and the values combine-jax's
# discrete fit follows; they do not change Asimov generation.
DISCRETE_DEFINITIONS = {'MINIMIZER_freezeDisassociatedParams': 1, 'MINIMIZER_multiMin_hideConstants': 1,
                        'MINIMIZER_multiMin_maskConstraints': 1, 'MINIMIZER_multiMin_maskChannels': 2}


def static_memory_limit_gib(value):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 16:
        raise argparse.ArgumentTypeError('must be positive and at most 16 GiB')
    return value


def add_static_memory_option(parser):
    parser.add_argument('--jax-static-memory-limit-gib', dest='static_memory_limit_gib',
                        type=static_memory_limit_gib, default=8.,
                        help='XLA compiler memory guard per executable in GiB (default 8, at most 16; '
                             'above 8 needs --backend gpu, which runs only on a full A100/H100)')


def add_multidim_command(commands):
    from .cpu_threads import add_threads_option
    from .combine_args import add_input, add_pois, add_strategy, non_native
    parser = commands.add_parser('multidim', help='MultiDimFit on Asimov data, as combine -M MultiDimFit -t -1')
    add_input(parser)
    add_pois(parser)
    parser.add_argument('--algo', choices=('grid', 'singles', 'impact', 'batch-impacts'), required=True,
                        help='Combine algorithms; batch-impacts is non-native (many impacts in one job)')
    parser.add_argument('-P', '--parameters', default='',
                        help='Parameters to scan or fit: the POIs for grid/singles, the nuisance for impact')
    parser.add_argument('--mass', '-m', type=float, default=125.)
    parser.add_argument('--setParameters', default='')
    parser.add_argument('--setParameterRanges', default='')
    parser.add_argument('--freezeParameters', default='')
    parser.add_argument('--freezeNuisanceGroups', default='')
    parser.add_argument('--toys', '-t', type=int, choices=(-1,), required=True)
    parser.add_argument('--points', type=int, default=50)
    parser.add_argument('--gridPoints', default='', help='Points per POI; when set, --points is ignored')
    parser.add_argument('--alignEdges', type=int, choices=(0, 1), default=0)
    parser.add_argument('--firstPoint', type=int, default=0)
    parser.add_argument('--lastPoint', type=int)
    parser.add_argument('--saveNLL', action='store_true')
    parser.add_argument('--saveWorkspace', action='store_true',
                        help='Write workspace w with a MultiDimFit snapshot of the global fit, as Combine does')
    parser.add_argument('--X-rtd', action='append', default=[], dest='runtime_definitions',
                        help='Supported native conventions: REMOVE_CONSTANT_ZERO_POINT=0 or 1; with '
                             '--discrete-policy profile, the discrete-profiling minimizer settings '
                             'MINIMIZER_freezeDisassociatedParams, MINIMIZER_multiMin_hideConstants, '
                             'MINIMIZER_multiMin_maskConstraints and MINIMIZER_multiMin_maskChannels=2')
    parser.add_argument('--robustFit', type=int, choices=(0, 1), default=0)
    add_strategy(parser)
    parser.add_argument('--seed', '-s', type=int, default=123456)
    parser.add_argument('--name', '-n', default='Test')
    extra = non_native(parser)
    add_host_memory_option(extra)
    add_threads_option(extra)
    extra.add_argument('--jax-channel-card', dest='datacard', type=Path,
                       help='Datacard used only to cross-check the workspace channel set')
    extra.add_argument('--edm-validation', choices=('estimated', 'exact_hessian'),
                       help='Overrides the EDM check chosen by --cminDefaultMinimizerStrategy')
    extra.add_argument('--global-edm-validation', choices=('estimated', 'exact_hessian'),
                       help='Explicit separate global-fit policy for models with unidentified POI directions')
    extra.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu', help='Execution device')
    extra.add_argument('--discrete-policy', choices=('reject', 'fixed', 'profile'), default='reject',
                       help='RooMultiPdf handling: reject, keep nominal choices, or profile')
    extra.add_argument('--jax-discrete-mode', choices=DISCRETE_MODES, default='independent',
                       help='Profiled RooMultiPdf driver: independent (alternatives share no shape '
                            'parameters), or native-batched (shared shapes, as native '
                            'MINIMIZER_multiMin_maskChannels=2; needs the workspace discreteParams order)')
    add_static_memory_option(extra)
    extra.add_argument('--impact-method', choices=('auto',)+IMPACT_METHODS, default='auto',
                       help='Impact and singles intervals: profile (sequential root search, as Combine), '
                            'batched (all crossing searches as vmapped lanes of one device call, seeded '
                            'from the global covariance), or hesse (from the global covariance, no '
                            'conditional fits, as combineTool --approx hesse; impacts only). auto '
                            '(default): batched for impact and batch-impacts, else profile; profile also '
                            'if the global covariance is invalid')
    extra.add_argument('--impact-batch', type=int,
                       help='Lanes vmapped together by --impact-method batched: default 1 on cpu, where '
                            'wider lanes ran slower, and 16 on gpu; halved if the memory guard trips')
    extra.add_argument('--output', type=Path, help='Output path (default: Combine file name)')
    extra.add_argument('--workdir', type=Path, help='Directory for stage logs and receipts')
    extra.add_argument('--runtime', type=Path, help='Runtime prefix created by scripts/setup_runtime.sh')
    add_progress_options(extra)


def grid_counts(args, pois):
    """Combine: --gridPoints per axis, else --points (2D: ceil(sqrt(points)) per axis)."""
    counts = [int(v) for v in args.gridPoints.split(',') if v]
    if counts:
        return counts
    if args.points < 1:
        raise ValueError('--points must be positive')
    if len(pois) == 1:
        return [args.points]
    if len(pois) == 2:
        return [math.ceil(math.sqrt(args.points))]*2
    raise ValueError('Grids over more than two POIs need --gridPoints')


def request(args):
    from ..methods.multidim import grid_points
    from .combine_args import edm_validation, resolve_input
    resolve_input(args)
    pois = args.poi.split(',')
    values = assignments(args.setParameters)
    bounds = ranges(args.setParameterRanges)
    runtime_definitions, discrete_definitions = {}, {}
    for definition in args.runtime_definitions:
        name, _, value = definition.partition('=')
        if name == 'REMOVE_CONSTANT_ZERO_POINT' and value in ('', '0', '1'):
            runtime_definitions[name] = int(value or '1')
        elif name in DISCRETE_DEFINITIONS and value in ('', str(DISCRETE_DEFINITIONS[name])):
            if args.discrete_policy != 'profile':
                raise ValueError(name+' applies with --discrete-policy profile')
            discrete_definitions[name] = DISCRETE_DEFINITIONS[name]
        else:
            raise ValueError('Unsupported MultiDimFit runtime definition: '+definition)
    discrete_mode = args.jax_discrete_mode.replace('-', '_')
    if discrete_mode != 'independent' and args.discrete_policy != 'profile':
        raise ValueError('--jax-discrete-mode '+args.jax_discrete_mode+' requires --discrete-policy profile')
    if args.static_memory_limit_gib > 8 and args.backend != 'gpu':
        raise ValueError('--jax-static-memory-limit-gib above 8 requires --backend gpu')
    if not all(pois) or len(set(pois)) != len(pois):
        raise ValueError('Distinct nonempty POIs required')
    if set(pois)-values.keys():
        raise ValueError('Explicit nominal Asimov --setParameters values required for every POI')
    if not math.isfinite(args.mass) or '/' in args.name or '\\' in args.name:
        raise ValueError('Invalid mass or output name')
    if args.algo == 'grid':
        if args.parameters and args.parameters.split(',') != pois:
            raise ValueError('-P must name the --redefineSignalPOIs for a grid; scanning a subset is not supported')
        points = grid_points(pois, bounds, grid_counts(args, pois), args.firstPoint, args.lastPoint,
                             align_edges=bool(args.alignEdges))
        parameters = []
    else:
        if len(pois) != 1:
            raise ValueError('Impacts and singles currently require one POI')
        parameters = args.parameters.split(',') if args.parameters else list(pois)
        if len(set(parameters)) != len(parameters) or not all(parameters):
            raise ValueError('Distinct impact parameters required')
        if args.algo == 'singles' and parameters != pois:
            raise ValueError('Singles supports the requested POI only')
        if args.algo == 'impact' and (len(parameters) != 1 or parameters == pois):
            raise ValueError('Impact requires one nuisance parameter')
        points = []
    if args.saveWorkspace and args.algo == 'batch-impacts':
        raise ValueError('--saveWorkspace needs a single output file; batch-impacts writes a directory')
    if args.saveWorkspace and args.discrete_policy == 'profile':
        raise ValueError('--saveWorkspace does not yet record profiled RooMultiPdf choices')
    impact_method_default = args.impact_method == 'auto'
    if impact_method_default:
        args.impact_method = 'batched' if args.algo in ('impact', 'batch-impacts') else 'profile'
    elif args.impact_method != 'profile':
        if args.algo == 'grid' or (args.impact_method == 'hesse' and args.algo == 'singles'):
            raise ValueError(f'--impact-method {args.impact_method} applies to '
                             +('impacts' if args.impact_method == 'hesse' else 'impacts and singles'))
    if args.impact_batch is None:
        args.impact_batch = 1 if args.backend == 'cpu' else 16
    if args.impact_batch < 1:
        raise ValueError('--impact-batch must be positive')
    return dict(method='MultiDimFit', algo=args.algo, pois=pois, poi=pois[0],
        workspace=str(args.workspace.resolve()), datacard=str(args.datacard.resolve()) if args.datacard else None,
        mass=args.mass, parameters=values, ranges=bounds, points=points, impact_parameters=parameters,
        freeze=list(filter(None, args.freezeParameters.split(','))),
        freeze_groups=list(filter(None, args.freezeNuisanceGroups.split(','))),
        run='expected', no_fit_asimov=True, signal_strength=values[pois[0]],
        backend=args.backend, discrete_policy=args.discrete_policy, template_convention='v10_density',
        discrete_profile_mode=discrete_mode, discrete_definitions=discrete_definitions,
        cpu_threads=getattr(args, 'threads', None),
        float64=True, static_guard_gib=args.static_memory_limit_gib, seed=args.seed, r_max=None,
        host_memory_limit_gib=host_memory_limit_gib(args.host_memory_limit_gib),
        edm_validation=edm_validation(args), global_edm_validation=args.global_edm_validation,
        robust_fit=bool(args.robustFit), runtime_definitions=runtime_definitions,
        save_workspace=args.saveWorkspace, impact_method=args.impact_method, impact_method_default=impact_method_default,
        impact_batch=args.impact_batch,
        progress_every=progress_every(args), progress_path=bool(getattr(args, 'save_fit_path', None)))
