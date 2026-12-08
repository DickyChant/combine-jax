"""Strict, explicit MultiDimFit command configuration: generated Asimov or a selected dataset."""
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
# Native minimizer and caching settings with no combine-jax counterpart: applied
# to the native stage (initial NLL and data preparation) and recorded. None
# accepts any positive integer.
NATIVE_DEFINITIONS = {'MINIMIZER_MaxCalls': None, 'MINIMIZER_analytic': 1, 'FAST_VERTICAL_MORPH': 1,
                      'SIMNLL_GROUPCONSTRAINTS': None, 'CACHINGPDF_NOCLONE': 1}
ANALYSES = ('blind', 'hig23006', 'synthetic')


def split_runtime_definitions(texts, discrete_policy):
    """Split --X-rtd NAME[=VALUE] into the groups each stage uses.

    Returns (runtime, discrete, native, optimize_bounds, discrete_policy).
    MINIMIZER_skipDiscreteIterations is Combine's way to keep the RooMultiPdf
    choices fixed, so it selects --discrete-policy fixed.
    """
    runtime, discrete, native, optimize_bounds = {}, {}, {}, True
    for definition in texts:
        name, _, value = definition.partition('=')
        if name == 'REMOVE_CONSTANT_ZERO_POINT' and value in ('', '0', '1'):
            runtime[name] = int(value or '1')
        elif name in DISCRETE_DEFINITIONS and value in ('', str(DISCRETE_DEFINITIONS[name])):
            discrete[name] = DISCRETE_DEFINITIONS[name]
        elif name == 'MINIMIZER_skipDiscreteIterations' and value in ('', '1'):
            if discrete_policy == 'profile':
                raise ValueError(name+' keeps the RooMultiPdf choices fixed; it cannot be used with '
                                 '--discrete-policy profile')
            discrete_policy = 'fixed'
            native[name] = 1
        elif name == 'OPTIMIZE_BOUNDS' and value in ('0', '1'):
            optimize_bounds = value == '1'
            native[name] = int(value)
        elif name in NATIVE_DEFINITIONS and (value.isdigit() and int(value) > 0 if NATIVE_DEFINITIONS[name] is None
                                             else value in ('', str(NATIVE_DEFINITIONS[name]))):
            native[name] = int(value or NATIVE_DEFINITIONS[name])
        else:
            raise ValueError('Unsupported MultiDimFit runtime definition: '+definition)
    return runtime, discrete, native, optimize_bounds, discrete_policy


def dataset_kind(name):
    """Selected datasets count as observed unless named as an Asimov toy (toys/toy_asimov)."""
    return 'asimov' if 'asimov' in name.lower() else 'observed'


def static_memory_limit_gib(value):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 16:
        raise argparse.ArgumentTypeError('must be positive and at most 16 GiB')
    return value


def add_static_memory_option(parser):
    parser.add_argument('--jax-static-memory-limit-gib', dest='static_memory_limit_gib',
                        type=static_memory_limit_gib, default=8.,
                        help='XLA compiler memory guard per executable in GiB (default 8, at most 16; '
                             'above 8 needs --backend gpu)')


def add_multidim_command(commands):
    from .cpu_threads import add_threads_option
    from .combine_args import add_input, add_pois, add_strategy, non_native
    parser = commands.add_parser('multidim', help='MultiDimFit on a generated Asimov (-t -1) or a selected dataset (-D)')
    add_input(parser)
    add_pois(parser)
    parser.add_argument('--algo', choices=('grid', 'singles', 'impact', 'batch-impacts'), required=True,
                        help='Combine algorithms; batch-impacts is non-native (many impacts in one job)')
    parser.add_argument('-P', '--parameters', action='append', default=[],
                        help='Parameters to scan or fit: the POIs for grid/singles, the nuisance for impact, '
                             'the parameters for batch-impacts (default: the POI and every floating '
                             'parameter). Comma-separated; may be repeated, as in Combine')
    parser.add_argument('--mass', '-m', type=float, default=125.)
    parser.add_argument('--setParameters', default='')
    parser.add_argument('--setParameterRanges', default='')
    parser.add_argument('--freezeParameters', default='')
    parser.add_argument('--freezeNuisanceGroups', default='')
    parser.add_argument('--toys', '-t', type=int, choices=(-1,),
                        help='-1: fit the Asimov dataset generated from the starting values')
    parser.add_argument('--dataset', '-D',
                        help='Fit this dataset instead of generating one: a workspace dataset, or an object '
                             'path in the input file such as toys/toy_asimov. Exactly one of -t -1 and -D')
    parser.add_argument('--snapshotName', help='Load this workspace snapshot before --setParameters')
    parser.add_argument('--freezeWithAttributes', default='',
                        help='Freeze every parameter carrying one of these attributes')
    parser.add_argument('--points', type=int, default=50)
    parser.add_argument('--gridPoints', default='', help='Points per POI; when set, --points is ignored')
    parser.add_argument('--alignEdges', type=int, choices=(0, 1), default=0)
    parser.add_argument('--firstPoint', type=int, default=0)
    parser.add_argument('--lastPoint', type=int)
    parser.add_argument('--saveNLL', action='store_true')
    parser.add_argument('--saveWorkspace', action='store_true',
                        help='Write workspace w with a MultiDimFit snapshot of the global fit, as Combine does')
    parser.add_argument('--X-rtd', action='append', default=[], dest='runtime_definitions',
                        help='Supported native settings: REMOVE_CONSTANT_ZERO_POINT=0 or 1; OPTIMIZE_BOUNDS=0 '
                             'or 1 (0 keeps the stored nuisance ranges); MINIMIZER_skipDiscreteIterations '
                             '(fixed RooMultiPdf choices, as --discrete-policy fixed); the discrete-profiling '
                             'settings MINIMIZER_freezeDisassociatedParams, MINIMIZER_multiMin_hideConstants, '
                             'MINIMIZER_multiMin_maskConstraints and MINIMIZER_multiMin_maskChannels=2; and '
                             'MINIMIZER_MaxCalls, MINIMIZER_analytic, FAST_VERTICAL_MORPH, '
                             'SIMNLL_GROUPCONSTRAINTS and CACHINGPDF_NOCLONE, which have no combine-jax '
                             'counterpart and apply to the native stage only')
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
    extra.add_argument('--jax-hessian-batch', dest='hessian_batch', type=int,
                       help='Hessian columns computed together for the global covariance that Hesse '
                            'and batched impacts use: default 1 on cpu and 16 on gpu; halved if the '
                            'memory guard trips. It changes the speed, not the covariance')
    extra.add_argument('--jax-impact-top', dest='impact_top', type=int,
                       help='batch-impacts with no -P: Hesse impacts for every floating parameter, then '
                            '--impact-method batched (or profile) for the POI and the N parameters with '
                            'the largest Hesse impact, reusing one global fit and covariance')
    extra.add_argument('--jax-analysis', choices=ANALYSES, default='blind',
                       help='Data policy for -D: an observed (non-Asimov) dataset is allowed only for '
                            'hig23006 or synthetic; blind (default) allows Asimov datasets only')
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
    (runtime_definitions, discrete_definitions, native_definitions, optimize_bounds,
     args.discrete_policy) = split_runtime_definitions(args.runtime_definitions, args.discrete_policy)
    if (args.toys is None) == (args.dataset is None):
        raise ValueError('Give exactly one of -t -1 (generated Asimov) and -D/--dataset')
    selection = None
    if args.dataset is not None:
        from ..datasets import dataset_selection
        selection = dataset_selection(args.dataset, analysis=args.jax_analysis, kind=dataset_kind(args.dataset))
        if args.saveWorkspace:
            raise ValueError('--saveWorkspace is not yet supported with -D')
    discrete_mode = args.jax_discrete_mode.replace('-', '_')
    if discrete_mode != 'independent' and args.discrete_policy != 'profile':
        raise ValueError('--jax-discrete-mode '+args.jax_discrete_mode+' requires --discrete-policy profile')
    if args.static_memory_limit_gib > 8 and args.backend != 'gpu':
        raise ValueError('--jax-static-memory-limit-gib above 8 requires --backend gpu')
    if not all(pois) or len(set(pois)) != len(pois):
        raise ValueError('Distinct nonempty POIs required')
    if selection is None and set(pois)-values.keys():
        raise ValueError('Explicit nominal Asimov --setParameters values required for every POI')
    if not math.isfinite(args.mass) or '/' in args.name or '\\' in args.name:
        raise ValueError('Invalid mass or output name')
    names = [name for text in args.parameters for name in text.split(',')]
    if not all(names):
        raise ValueError('Empty -P parameter name')
    if args.algo == 'grid':
        if names and names != pois:
            raise ValueError('-P must name the --redefineSignalPOIs for a grid; scanning a subset is not supported')
        points = grid_points(pois, bounds, grid_counts(args, pois), args.firstPoint, args.lastPoint,
                             align_edges=bool(args.alignEdges))
        parameters = []
    else:
        if len(pois) != 1:
            raise ValueError('Impacts and singles currently require one POI')
        # None: batch-impacts on the POI and every floating parameter, resolved after import.
        parameters = names or (None if args.algo == 'batch-impacts' else list(pois))
        if parameters is not None and len(set(parameters)) != len(parameters):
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
    if args.impact_top is not None:
        if args.algo != 'batch-impacts' or names:
            raise ValueError('--jax-impact-top applies to batch-impacts without -P')
        if args.impact_method == 'hesse':
            raise ValueError('--jax-impact-top ranks by Hesse, then needs --impact-method batched or profile')
        if args.impact_top < 1:
            raise ValueError('--jax-impact-top must be positive')
    if args.hessian_batch is None:
        args.hessian_batch = 1 if args.backend == 'cpu' else 16
    if args.hessian_batch < 1:
        raise ValueError('--jax-hessian-batch must be positive')
    if args.impact_batch is None:
        args.impact_batch = 1 if args.backend == 'cpu' else 16
    if args.impact_batch < 1:
        raise ValueError('--impact-batch must be positive')
    return dict(method='MultiDimFit', algo=args.algo, pois=pois, poi=pois[0],
        workspace=str(args.workspace.resolve()), datacard=str(args.datacard.resolve()) if args.datacard else None,
        mass=args.mass, parameters=values, ranges=bounds, points=points, impact_parameters=parameters,
        freeze=list(filter(None, args.freezeParameters.split(','))),
        freeze_groups=list(filter(None, args.freezeNuisanceGroups.split(','))),
        run='expected' if selection is None else 'selected', no_fit_asimov=selection is None,
        signal_strength=values.get(pois[0]), dataset=selection, snapshot=args.snapshotName,
        freeze_attributes=list(filter(None, args.freezeWithAttributes.split(','))),
        optimize_bounds=optimize_bounds, native_definitions=native_definitions, impact_top=args.impact_top,
        backend=args.backend, discrete_policy=args.discrete_policy, template_convention='v10_density',
        discrete_profile_mode=discrete_mode, discrete_definitions=discrete_definitions,
        cpu_threads=getattr(args, 'threads', None),
        float64=True, static_guard_gib=args.static_memory_limit_gib, seed=args.seed, r_max=None,
        host_memory_limit_gib=host_memory_limit_gib(args.host_memory_limit_gib),
        edm_validation=edm_validation(args), global_edm_validation=args.global_edm_validation,
        robust_fit=bool(args.robustFit), runtime_definitions=runtime_definitions,
        save_workspace=args.saveWorkspace, impact_method=args.impact_method, impact_method_default=impact_method_default,
        impact_batch=args.impact_batch, hessian_batch=args.hessian_batch,
        progress_every=progress_every(args), progress_path=bool(getattr(args, 'save_fit_path', None)))
