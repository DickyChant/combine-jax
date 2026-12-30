"""Strict, explicit MultiDimFit command configuration: generated Asimov or a selected dataset."""
import math
import time
from pathlib import Path

# static_memory_limit_gib and add_static_memory_option are shared with AsymptoticLimits; kept importable from here.
from .options import (assignments, ranges, add_host_memory_option, host_memory_limit_gib,  # noqa: F401
                      add_static_memory_option, static_memory_limit_gib)
# Shared with AsymptoticLimits; kept importable from here.
from .combine_args import DISCRETE_DEFINITIONS, NATIVE_DEFINITIONS, split_runtime_definitions  # noqa: F401
from ..progress_display import add_progress_options, per_fit, progress_every

# methods.multidim.IMPACT_METHODS; not imported here to keep the CLI free of SciPy.
IMPACT_METHODS = ('profile', 'batched', 'hesse')
# Global refits allowed after conditional fits that went below the global fit (--jax-global-restarts).
MAX_GLOBAL_RESTARTS = 3
DISCRETE_MODES = ('independent', 'native-batched')
# Combine's MultiDimFit: --floatOtherPOIs and --saveInactivePOI default to 1 for --algo impact, else 0.
IMPACT_ALGOS = ('impact', 'batch-impacts')
# MultiDimFit::runSpecific writes fit_mdf for these algorithms only (MultiDimFit.cc:306, 308).
FIT_RESULT_ALGOS = ('none', 'singles')


def dataset_kind(name):
    """Selected datasets count as observed unless named as an Asimov toy (toys/toy_asimov)."""
    return 'asimov' if 'asimov' in name.lower() else 'observed'


def add_multidim_command(commands):
    add_fit_command(commands)


def add_goodness_command(commands):
    """-M GoodnessOfFit: MultiDimFit's options, with GoodnessOfFit's --algo."""
    add_fit_command(commands, goodness=True)


def add_fit_command(commands, goodness=False):
    from .cpu_threads import add_threads_option
    from .combine_args import (add_backend, add_discrete_policy, add_execution, add_input, add_minimizer, add_pois,
                               add_runtime_definitions, non_native)
    parser = (commands.add_parser('goodness', help='GoodnessOfFit: the saturated test statistic on data, an Asimov or toys')
              if goodness else commands.add_parser('multidim', help='MultiDimFit on a dataset (-D), an Asimov (-t -1) or toys (-t N)'))
    add_input(parser)
    add_pois(parser, required=not goodness)
    if goodness:
        parser.add_argument('--algorithm', '--algo', dest='gof_algo', choices=('saturated',), required=True,
                            help='saturated: 2(NLL of the fit - NLL of the saturated model), as Combine. KS and AD are '
                                 'not implemented')
        parser.add_argument('--fixedSignalStrength', type=float, metavar='R',
                            help='Fix the first POI at R in the fit, as Combine; by default it floats')
    parser.add_argument('--algo' if not goodness else '--jax-fit-algo', dest='algo',
                        choices=('none', 'grid', 'singles', 'impact', 'batch-impacts') if not goodness else ('none',), default='none',
                        help='Combine algorithms; none (default, as Combine) is the global fit only; '
                             'batch-impacts is non-native (many impacts in one job)')
    parser.add_argument('-P', '--parameters', action='append', default=[],
                        help='Parameters to scan or fit: the POIs for grid (default all; a subset is scanned '
                             'with the other POIs profiled or, with --floatOtherPOIs 0, fixed) and singles, '
                             'the nuisance for impact, '
                             'the parameters for batch-impacts (default: the POI and every floating '
                             'parameter but the shape parameters of profiled RooMultiPdf alternatives, '
                             'which the JSON report lists). Comma-separated; may be repeated, as in Combine')
    parser.add_argument('--floatOtherPOIs', type=int, choices=(0, 1),
                        help='POIs of --redefineSignalPOIs not in -P float (1) or are fixed at their current '
                             'values in every fit, the global fit included (0). Default as Combine: 1 for impact, '
                             '0 otherwise')
    parser.add_argument('--saveInactivePOI', type=int, choices=(0, 1),
                        help='Write the POIs not in -P in the output tree (1) or not (0). Default as Combine: 1 '
                             'for impact, 0 otherwise; grid and singles have no such POI')
    parser.add_argument('--mass', '-m', type=float, default=120., help='Mass (default 120, as Combine)')
    parser.add_argument('--setParameters', default='')
    parser.add_argument('--setParameterRanges', default='')
    parser.add_argument('--freezeParameters', default='')
    parser.add_argument('--freezeNuisanceGroups', default='')
    parser.add_argument('--toys', '-t', type=int,
                        help='-1: fit the Asimov dataset generated from the starting values. N > 0: fit N toys, '
                             'generated by native Combine (-M GenerateOnly, the same toys as combine -t N with this '
                             'seed) or read from --toysFile; one import and one compiled fit serve all. Without -t '
                             'or with 0, the dataset of -D, or the observed data_obs, as Combine')
    parser.add_argument('--toysFrequentist', action='store_true',
                        help='-t N: draw the global observables of each toy around the nuisance parameters of a fit '
                             'to the data (-D, default data_obs), as Combine; the toy fits start from that fit. '
                             '-t -1: the post-fit Asimov, generated at that fit, with the global observables moved to it')
    parser.add_argument('--bypassFrequentistFit', action='store_true',
                        help='--toysFrequentist without the fit to data: the current values (--snapshotName, '
                             '--setParameters) are taken, as Combine')
    parser.add_argument('--toysNoSystematics', action='store_true',
                        help='-t N: generate every toy at the central nuisance values, as Combine')
    parser.add_argument('--toysFile', type=Path,
                        help='Read the toys, or with -t -1 toys/toy_asimov, from this file (combine --saveToys or '
                             '-M GenerateOnly)')
    parser.add_argument('--saveToys', action='store_true',
                        help='Keep the generated toys (or post-fit Asimov), as toys/toy_<i> of higgsCombine<name>.GenerateOnly.mH<m>.<seed>.root')
    parser.add_argument('--trackParameters', default='',
                        help='Write these workspace parameters at each fit in branches trackedParam_<name>, as '
                             "Combine: comma-separated names, or rgx{regex}")
    parser.add_argument('--dataset', '-D',
                        help='Fit this dataset instead of generating one: a workspace dataset, or an object '
                             'path in the input file such as toys/toy_asimov. With --toysFrequentist: the data '
                             'of its fit. Not with the pre-fit Asimov of -t -1')
    parser.add_argument('--snapshotName', help='Load this workspace snapshot before --setParameters')
    parser.add_argument('--freezeWithAttributes', default='',
                        help='Freeze every parameter carrying one of these attributes')
    parser.add_argument('--points', type=int, default=50)
    parser.add_argument('--gridPoints', default='', help='Points per POI; when set, --points is ignored')
    parser.add_argument('--alignEdges', type=int, choices=(0, 1), default=0)
    parser.add_argument('--firstPoint', type=int, default=0)
    parser.add_argument('--lastPoint', type=int)
    parser.add_argument('--saveNLL', action='store_true')
    parser.add_argument('--saveSpecifiedNuis', default='',
                        help='Write these nuisance parameters at each fit, as Combine: comma-separated names and '
                             'groups, or all (also allConstrainedNuisances) for every nuisance not frozen. '
                             'grid and none')
    parser.add_argument('--saveSpecifiedIndex', default='',
                        help='Write these RooCategory indices at each fit (int branches), as Combine: the '
                             'profiled RooMultiPdf choice, or the fixed value. grid and none')
    parser.add_argument('--expectSignal', type=float,
                        help='With -t -1: generate the Asimov at r = X, over --setParameters (as Combine, for a '
                             'POI named r only; otherwise, or without -t, it changes nothing). The fits start there')
    parser.add_argument('--saveWorkspace', action='store_true',
                        help='Write workspace w with a MultiDimFit snapshot of the global fit, as Combine does')
    parser.add_argument('--saveFitResult', action='store_true',
                        help='Write RooFitResult fit_mdf (the global fit and its Hesse covariance from the exact '
                             'Hessian) in multidimfit<name>.root, as Combine does: for --algo none and singles; '
                             'the other algorithms write none')
    add_runtime_definitions(parser)
    parser.add_argument('--robustFit', type=int, choices=(0, 1), default=0)
    add_minimizer(parser)
    parser.add_argument('--seed', '-s', type=int, default=123456)
    parser.add_argument('--name', '-n', default='Test',
                        help="Output name, as Combine (default Test). For batch-impacts it is combineTool's "
                             "-n (default Test there too): the files are higgsCombine_initialFit_NAME and "
                             "higgsCombine_paramFit_NAME_PARAM")
    extra = non_native(parser)
    add_host_memory_option(extra)
    add_threads_option(extra)
    extra.add_argument('--jax-channel-card', dest='datacard', type=Path,
                       help='Datacard used only to cross-check the workspace channel set')
    extra.add_argument('--edm-validation', choices=('estimated', 'minuit', 'exact_hessian'),
                       help='Overrides the EDM check chosen by --cminDefaultMinimizerStrategy')
    extra.add_argument('--global-edm-validation', choices=('estimated', 'minuit', 'exact_hessian'),
                       help='Explicit separate global-fit policy for models with unidentified POI directions')
    extra.add_argument('--jax-minimizer', dest='minimizer', choices=('bfgs', 'migrad'), default='migrad',
                       help="The fits' steps: migrad (default; Minuit2 Migrad's parabolic line search and "
                            "Davidon/BFGS update, with its EDM and Dcovar) or bfgs (Armijo line search, BFGS "
                            "update). Both stop at Migrad's EDM threshold; discrete fits use bfgs")
    add_backend(extra)
    add_discrete_policy(extra)
    extra.add_argument('--jax-discrete-mode', choices=DISCRETE_MODES, default='independent',
                       help='Profiled RooMultiPdf driver: independent (alternatives share no shape '
                            'parameters), or native-batched (shared shapes, as native '
                            'MINIMIZER_multiMin_maskChannels=2; needs the workspace discreteParams order)')
    add_static_memory_option(extra)
    add_execution(extra)
    extra.add_argument('--jax-max-fit-seconds', dest='fit_seconds', type=float, default=None, metavar='S',
                       help='Seconds after which one global or conditional fit, its RooMultiPdf search included, '
                            'stops as not converged; no fallback continues it. A grid point then has no row, '
                            'as any that does not converge. Default: no limit')
    extra.add_argument('--jax-max-scan-seconds', dest='scan_seconds', type=float, default=None, metavar='S',
                       help='--algo grid: start no point that would end more than S seconds after the command '
                            'started, as judged by the longest point so far; the output then has the points '
                            'finished. Default: no limit')
    extra.add_argument('--jax-grid-indices', dest='grid_indices', metavar='I,J,...',
                       type=lambda text: [int(i) for i in text.split(',')],
                       help='--algo grid: fit these points of the grid, in this order, instead of '
                            '--firstPoint/--lastPoint')
    extra.add_argument('--jax-save-fit-records', dest='fit_records', action='store_true',
                       help='--algo none and grid: add to each row of the tree its fit, as the branches '
                            'jaxFitStatus, jaxFitIterations, jaxFitEDM, jaxFitSeconds and jaxFitAttempts '
                            '(fallbacks included). The JSON report has them in any case')
    extra.add_argument('--jax-global-restarts', dest='global_restarts', type=int, default=MAX_GLOBAL_RESTARTS,
                       help='Global refits allowed when a grid point, impact lane or interval fit ends more than '
                            '0.01 below the global fit (default %(default)s); each restarts the method from the '
                            'lower point. 0 writes such points as they are, as Combine, and lists them in the JSON '
                            'report (below_global_minimum)')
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
    extra.add_argument('--jax-seed-method', dest='seed_method', choices=('compressed', 'direct'),
                       default='direct',
                       help='Migrad\'s seed g2 (the starting metric): direct (default) from 2n NLL evaluations; '
                            'compressed (experimental) takes them from per-term second '
                            'differences, shifting together parameters that share no channel or constraint '
                            '(2K+1 evaluations of the term vector for K such groups), after a one-time probe of '
                            'which terms each parameter enters. The same g2 to rounding; compressed falls back to direct when it '
                            'saves nothing or cannot be planned, and the JSON report records why')
    extra.add_argument('--jax-impact-top', dest='impact_top', type=int,
                       help='batch-impacts with no -P: Hesse impacts for every floating parameter, then '
                            '--impact-method batched (or profile) for the POI and the Hesse leaders, '
                            'extended until the N largest profile impacts are settled: a parameter not '
                            'fitted would need a profile/Hesse impact ratio above the bound (the larger '
                            'of --jax-impact-ratio and 1.2 x the largest ratio seen) to enter them. '
                            'One global fit and covariance')
    extra.add_argument('--jax-impact-top-max', dest='impact_top_max', type=int,
                       help='At most this many parameters fitted for --jax-impact-top (default 10 x N); '
                            'the JSON report says when the cap, not the bound, stopped the search')
    extra.add_argument('--jax-impact-ratio', dest='impact_top_ratio', type=float, default=3.5,
                       help='Smallest profile/Hesse impact ratio assumed for parameters not fitted by '
                            '--jax-impact-top (default 3.5)')
    extra.add_argument('--jax-impact-chunk', dest='impact_top_chunk', type=int,
                       help='Parameters per --jax-impact-top call (default N + 1, the POI and the N '
                            'Hesse leaders first); batched calls share one executable')
    extra.add_argument('--impact-batch', type=int,
                       help='Lanes vmapped together by --impact-method batched: default 1 on cpu, where '
                            'wider lanes ran slower, and 16 on gpu; halved if the memory guard trips')
    extra.add_argument('--output', type=Path, help='Output path (default: Combine file name)')
    extra.add_argument('--workdir', type=Path, help='Directory for stage logs and receipts')
    extra.add_argument('--runtime', type=Path, help='Runtime prefix created by scripts/setup_runtime.sh')
    add_progress_options(extra)


def device_widths(config):
    """--jax-hessian-batch and --impact-batch not given: 1 on cpu, where wider lanes ran slower, 16 on gpu.

    With --backend auto the controller calls it once the device is known."""
    for key in ('hessian_batch', 'impact_batch'):
        if config[key] is None:
            config[key] = 1 if config['backend'] == 'cpu' else 16
    return config


def toy_request(args):
    """The request fields of -t and its options; ``toys`` is N > 0 for toys and -1 for an Asimov.

    With --toysFrequentist the Asimov (Combine.cc:943-958), as the toys, is generated by native Combine at a
    fit to data and read from its toy file, as is that of --toysFile. The Asimov's fit to data is
    combine-jax's (controller.postfit_arguments), the toys' is native Combine's.
    """
    count = args.toys if args.toys and args.toys > 0 else 0
    if args.toys is not None and args.toys < -1:
        raise ValueError('-t takes -1 (Asimov), 0 or a number of toys')
    asimov = args.toys == -1
    for option in ('toysNoSystematics', 'toysFile', 'saveToys', 'bypassFrequentistFit', 'toysFrequentist'):
        if getattr(args, option) and not count and (not asimov or option == 'toysNoSystematics'):
            raise ValueError(f'--{option} needs -t N with N > 0'+(
                '' if option == 'toysNoSystematics' else ', or -t -1'))
    from_file = asimov and bool(args.toysFrequentist or args.toysFile)
    if asimov and not from_file and (args.saveToys or args.bypassFrequentistFit):
        raise ValueError('--saveToys and --bypassFrequentistFit with -t -1 need --toysFrequentist')
    if args.toysNoSystematics and args.toysFrequentist:
        raise ValueError("You can't set toysNoSystematics and toysFrequentist options at the same time")
    if count and args.algo not in ('none', 'grid', 'singles'):
        raise ValueError('--toys N is implemented for --algo none, grid and singles')
    if count and (args.saveFitResult or args.saveWorkspace):
        raise ValueError('--saveFitResult and --saveWorkspace hold one fit: not with -t N')
    return dict(toys=count or args.toys or None, toys_frequentist=args.toysFrequentist,
                toys_file=str(args.toysFile.resolve()) if args.toysFile else None,
                toys_generated=not args.toysFile, save_toys=args.saveToys,
                ) if count or from_file else dict(toys=args.toys)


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
    from .combine_args import (assigned_value, edm_validation, execution_request, freeze_patterns, minimizer_request, resolve_input,
                               resolve_strategy, threads_backend)
    resolve_input(args)
    threads_backend(args)
    # Combine's default strategy 1, also for profiled RooMultiPdf indices: the checks cover the full
    # continuous fits over their active parameters.
    resolve_strategy(args, 1)
    minimizer = minimizer_request(args)
    goodness = getattr(args, 'gof_algo', None)
    workspace_pois = bool(goodness and not args.poi)
    if workspace_pois:
        args.poi = 'r'  # a name for the report: the workspace's own POIs float
    pois = args.poi.split(',')
    values = assignments(args.setParameters)
    bounds = ranges(args.setParameterRanges)
    (runtime_definitions, discrete_definitions, native_definitions, optimize_bounds,
     args.discrete_policy) = split_runtime_definitions(args.runtime_definitions, args.discrete_policy)
    toys = toy_request(args)
    toy_run = (toys['toys'] or 0) > 0
    if args.toys == 0:
        args.toys = None
    # The Asimov of a toy file: the post-fit one (--toysFrequentist) or --toysFile's.
    asimov_file = args.toys == -1 and 'toys_file' in toys
    if args.toys == -1 and args.dataset is not None and not asimov_file:
        raise ValueError('Give at most one of -t -1 (generated Asimov) and -D/--dataset')
    # -D names the data of the frequentist fit; the fits take the Asimov, or toy 1, then the others.
    dataset = 'toys/toy_1' if toy_run else 'toys/toy_asimov' if asimov_file else args.dataset
    if args.toys is None and dataset is None:
        dataset = 'data_obs'  # Combine's default: the observed data
    selection = None
    if dataset is not None:
        from ..datasets import dataset_selection
        selection = (dict(name=dataset, kind='toys', observed_data_accessed=False) if toy_run else
                     dataset_selection(dataset, kind=dataset_kind(dataset)))
        if asimov_file and toys['toys_generated'] and not args.bypassFrequentistFit:
            selection['observed_data_accessed'] = dataset_kind(args.dataset or 'data_obs') == 'observed'
    discrete_mode = args.jax_discrete_mode.replace('-', '_')
    if discrete_mode != 'independent' and args.discrete_policy != 'profile':
        raise ValueError('--jax-discrete-mode '+args.jax_discrete_mode+' requires --discrete-policy profile')
    if not all(pois) or len(set(pois)) != len(pois):
        raise ValueError('Distinct nonempty POIs required')
    # Combine.cc: --expectSignal sets r for the toys only, and only a POI named r.
    expect_signal = args.expectSignal if args.toys is not None and 'r' in pois else None
    if expect_signal is not None and not math.isfinite(expect_signal):
        raise ValueError('--expectSignal must be finite')
    # Combine.cc generates from the background-only ModelConfig when neither --setParameters nor
    # --expectSignal is given.
    background_only = selection is None and not values and args.expectSignal is None
    generated = selection is None or toy_run or asimov_file
    if (generated and expect_signal is None and 'r' in pois and 'r' not in values
            and not args.snapshotName):
        # Combine.cc: a POI r that neither --expectSignal nor a literal r= in --setParameters sets is
        # generated at --expectSignal's default, 0 (also over an rgx{} assignment). The other POIs
        # --setParameters leaves unset keep their workspace values.
        expect_signal = 0.
    if not math.isfinite(args.mass) or '/' in args.name or '\\' in args.name:
        raise ValueError('Invalid mass or output name')
    names = [name for text in args.parameters for name in text.split(',')]
    if not all(names):
        raise ValueError('Empty -P parameter name')
    scanned = []
    if args.algo in ('grid', 'none'):
        # -P names the POIs to scan (all by default); MultiDimFit::runSpecific floats the others with
        # --floatOtherPOIs 1 and fixes them with 0. --algo none, Combine's default, is the global fit,
        # written as the best-fit row, and nothing else.
        scanned = names or list(pois)
        if len(set(scanned)) != len(scanned) or not set(scanned) <= set(pois):
            raise ValueError(f'-P must name distinct POIs of --redefineSignalPOIs for --algo {args.algo}')
        points = (grid_points(scanned, bounds, grid_counts(args, scanned), args.firstPoint, args.lastPoint,
                              align_edges=bool(args.alignEdges)) if args.algo == 'grid' else [])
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
    if args.grid_indices is not None:
        if args.algo != 'grid' or args.firstPoint or args.lastPoint is not None:
            raise ValueError('--jax-grid-indices is for --algo grid, without --firstPoint/--lastPoint')
        if len(set(args.grid_indices)) != len(args.grid_indices) or not all(
                0 <= i < len(points) for i in args.grid_indices):
            raise ValueError(f'--jax-grid-indices must be distinct indices of the {len(points)} grid points')
        points = [points[i] for i in args.grid_indices]
    impact = args.algo in IMPACT_ALGOS
    float_other_pois = bool(impact if args.floatOtherPOIs is None else args.floatOtherPOIs)
    save_inactive_poi = bool(impact if args.saveInactivePOI is None else args.saveInactivePOI)
    # MultiDimFit::runSpecific: with --floatOtherPOIs 0 the POIs not in -P are constant in every fit.
    # Without -P, batch-impacts takes the POI first.
    listed = scanned if args.algo in ('grid', 'none') else parameters
    if listed is None and args.floatOtherPOIs == 0:
        raise ValueError('--floatOtherPOIs 0 has no POI to fix: without -P batch-impacts fits the POI too; '
                         'name the parameters with -P to fix the POI in every fit')
    fixed_pois = [] if float_other_pois or listed is None else [p for p in pois if p not in listed]
    for option in ('saveSpecifiedNuis', 'saveSpecifiedIndex'):
        if getattr(args, option) and args.algo not in ('grid', 'none'):
            raise ValueError(f'--{option} is implemented for --algo none and grid')
    # Combine keeps a POI that --freezeParameters names constant in the fit; a generation from a fit to
    # data releases every POI (Combine.cc:957).
    freeze_pois = args.algo == 'none' and not goodness and not args.toysFrequentist and not args.saveFitResult
    if args.saveWorkspace and args.algo == 'batch-impacts':
        raise ValueError('--saveWorkspace needs a single output file; batch-impacts writes a directory')
    impact_method_default = args.impact_method == 'auto'
    if impact_method_default:
        args.impact_method = 'batched' if args.algo in ('impact', 'batch-impacts') else 'profile'
    elif args.impact_method != 'profile':
        if args.algo in ('none', 'grid') or (args.impact_method == 'hesse' and args.algo == 'singles'):
            raise ValueError(f'--impact-method {args.impact_method} applies to '
                             +('impacts' if args.impact_method == 'hesse' else 'impacts and singles'))
    if args.impact_top is not None:
        if args.algo != 'batch-impacts' or names:
            raise ValueError('--jax-impact-top applies to batch-impacts without -P')
        if args.impact_method == 'hesse':
            raise ValueError('--jax-impact-top ranks by Hesse, then needs --impact-method batched or profile')
        if args.impact_top < 1:
            raise ValueError('--jax-impact-top must be positive')
        if args.impact_top_max is not None and args.impact_top_max < args.impact_top:
            raise ValueError('--jax-impact-top-max must be at least --jax-impact-top')
        if not math.isfinite(args.impact_top_ratio) or args.impact_top_ratio < 1:
            raise ValueError('--jax-impact-ratio must be at least 1')
        if args.impact_top_chunk is not None and args.impact_top_chunk < 2:
            raise ValueError('--jax-impact-chunk must be at least 2')
    elif args.impact_top_max is not None or args.impact_top_chunk is not None or args.impact_top_ratio != 3.5:
        raise ValueError('--jax-impact-top-max, --jax-impact-ratio and --jax-impact-chunk need --jax-impact-top')
    if args.fit_seconds is not None and not (math.isfinite(args.fit_seconds) and args.fit_seconds > 0):
        raise ValueError('--jax-max-fit-seconds must be positive')
    if args.scan_seconds is not None and not (math.isfinite(args.scan_seconds) and args.scan_seconds > 0
                                              and args.algo == 'grid' and not toy_run):
        raise ValueError('--jax-max-scan-seconds must be positive, for --algo grid without -t N')
    if args.global_restarts < 0:
        raise ValueError('--jax-global-restarts must not be negative')
    if args.hessian_batch is not None and args.hessian_batch < 1:
        raise ValueError('--jax-hessian-batch must be positive')
    if args.impact_batch is not None and args.impact_batch < 1:
        raise ValueError('--impact-batch must be positive')
    config = dict(method='MultiDimFit', algo=args.algo, pois=pois, poi=pois[0],
        workspace=str(args.workspace.resolve()), datacard=str(args.datacard.resolve()) if args.datacard else None,
        mass=args.mass, parameters=values, ranges=bounds, points=points, scan_pois=scanned,
        impact_parameters=parameters,
        freeze=freeze_patterns(args.freezeParameters),
        freeze_groups=list(filter(None, args.freezeNuisanceGroups.split(','))),
        goodness_of_fit=goodness, workspace_pois=workspace_pois,
        run='expected' if selection is None else 'selected', no_fit_asimov=selection is None,
        signal_strength=expect_signal if expect_signal is not None and pois[0] == 'r' else assigned_value(
            values, pois[0]), expect_signal=expect_signal, save_specified_nuisances=args.saveSpecifiedNuis,
        save_specified_index=list(filter(None, args.saveSpecifiedIndex.split(','))),
        dataset=selection, snapshot=args.snapshotName, freeze_pois=freeze_pois,
        **toys, track_parameters=args.trackParameters, float_other_pois=float_other_pois, save_inactive_poi=save_inactive_poi,
        fixed_pois=fixed_pois, **minimizer,
        freeze_attributes=list(filter(None, args.freezeWithAttributes.split(','))),
        optimize_bounds=optimize_bounds, native_definitions=native_definitions, impact_top=args.impact_top,
        impact_top_max=args.impact_top_max, impact_top_ratio=args.impact_top_ratio,
        impact_top_chunk=args.impact_top_chunk, impact_name=args.name,
        backend=args.backend, discrete_policy=args.discrete_policy, template_convention='v10_density',
        discrete_profile_mode=discrete_mode, discrete_definitions=discrete_definitions,
        cpu_threads=getattr(args, 'threads', None),
        float64=True, static_guard_gib=args.static_memory_limit_gib, seed=args.seed, r_max=None,
        host_memory_limit_gib=host_memory_limit_gib(args.host_memory_limit_gib),
        edm_validation=edm_validation(args), global_edm_validation=args.global_edm_validation,
        robust_fit=bool(args.robustFit), runtime_definitions=runtime_definitions,
        global_restarts=args.global_restarts, fit_seconds=args.fit_seconds, fit_records=args.fit_records,
        scan_deadline=None if args.scan_seconds is None else time.time()+args.scan_seconds,
        save_workspace=args.saveWorkspace, save_fit_result=args.saveFitResult and args.algo in FIT_RESULT_ALGOS,
        impact_method=args.impact_method, impact_method_default=impact_method_default,
        impact_batch=args.impact_batch, hessian_batch=args.hessian_batch, minimizer=args.minimizer,
        seed_method=args.seed_method, background_only=background_only, **execution_request(args),
        progress_every=progress_every(args), progress_fits=per_fit(args), progress_path=bool(getattr(args, 'save_fit_path', None)))
    if config['goodness_of_fit']:
        # GoodnessOfFit.cc fits every POI (--fixedSignalStrength: but the first) within the stored ranges.
        if args.saveFitResult or args.saveWorkspace:
            raise ValueError('--saveFitResult and --saveWorkspace are MultiDimFit options')
        config.update(float_other_pois=True, optimize_bounds=False, gof_fixed_poi=args.fixedSignalStrength,
                      fixed_pois=[], scan_pois=[])
    return config if args.backend == 'auto' else device_widths(config)
