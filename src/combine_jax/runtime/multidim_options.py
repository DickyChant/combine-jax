"""Strict, explicit Asimov MultiDimFit command configuration."""
import math
from pathlib import Path

from .options import (assignments, ranges, add_host_memory_option, add_input_options, host_memory_limit_gib,
                      input_path, add_combine_options, combine_request)
from ..progress_display import add_progress_options, progress_every


def add_multidim_command(commands):
    from .cpu_threads import add_threads_option
    parser = commands.add_parser('multidim', help='Asimov MultiDimFit grids and batched profile impacts')
    add_host_memory_option(parser)
    add_threads_option(parser)
    add_input_options(parser)
    parser.add_argument('--check-datacard', dest='datacard', type=Path)
    parser.add_argument('--poi', '--pois', '--redefineSignalPOIs', dest='poi', required=True)
    parser.add_argument('--algo', choices=('grid', 'singles', 'impact', 'batch-impacts'), required=True)
    parser.add_argument('--parameters', '-P', action='append', default=[])
    parser.add_argument('--floatOtherPOIs', type=int, choices=(0, 1), default=1,
                        help='0: the POI fixed at its --setParameters value in the fits of the other parameters')
    parser.add_argument('--saveInactivePOI', type=int, choices=(0, 1), default=1,
                        help='0: the POI not written in the rows of the other parameters')
    parser.add_argument('--mass', '-m', type=float, default=125.)
    parser.add_argument('--setParameters', default='')
    parser.add_argument('--setParameterRanges', default='')
    parser.add_argument('--freezeParameters', default='')
    parser.add_argument('--freezeNuisanceGroups', default='')
    parser.add_argument('--toys', '-t', type=int, choices=(-1,), required=True)
    parser.add_argument('--gridPoints', default='')
    parser.add_argument('--alignEdges', type=int, choices=(1,), default=1)
    parser.add_argument('--firstPoint', type=int, default=0)
    parser.add_argument('--lastPoint', type=int)
    parser.add_argument('--saveNLL', action='store_true')
    parser.add_argument('--saveWorkspace', action='store_true',
                        help='Write workspace w with a MultiDimFit snapshot of the global fit, as Combine does')
    parser.add_argument('--robustFit', type=int, choices=(0, 1), default=0)
    parser.add_argument('--edm-validation', choices=('estimated', 'exact_hessian'),
                        help='Default: estimated with --cminDefaultMinimizerStrategy 0, else exact_hessian; '
                             'both policies keep the 8 GiB guard')
    parser.add_argument('--global-edm-validation', choices=('estimated', 'exact_hessian'),
                        help='Explicit separate global-fit policy for models with unidentified POI directions')
    parser.add_argument('--seed', '-s', type=int, default=0)
    parser.add_argument('--name', '-n', default='Test')
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu')
    add_combine_options(parser)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--runtime', type=Path)
    add_progress_options(parser)


def request(args):
    from ..methods.multidim import grid_points
    pois = args.poi.split(',')
    values = assignments(args.setParameters)
    bounds = ranges(args.setParameterRanges)
    requested = ','.join(args.parameters)
    combine = combine_request(args)
    if not all(pois) or len(set(pois)) != len(pois):
        raise ValueError('Distinct nonempty POIs required')
    if set(pois)-values.keys():
        raise ValueError('Explicit nominal Asimov --setParameters values required for every POI')
    if not math.isfinite(args.mass) or '/' in args.name or '\\' in args.name:
        raise ValueError('Invalid mass or output name')
    if args.algo == 'grid':
        counts = [int(v) for v in args.gridPoints.split(',') if v]
        points = grid_points(pois, bounds, counts, args.firstPoint, args.lastPoint)
        if requested and requested.split(',') != pois:
            raise ValueError('--algo grid: -P/--parameters, if given, must list the POIs of --redefineSignalPOIs')
        parameters = []
    else:
        if len(pois) != 1:
            raise ValueError('Impacts and singles currently require one POI')
        parameters = requested.split(',') if requested else list(pois)
        if len(set(parameters)) != len(parameters) or not all(parameters):
            raise ValueError('Distinct impact parameters required')
        if args.algo == 'singles' and parameters != pois:
            raise ValueError('Singles supports the requested POI only')
        if args.algo == 'impact' and (len(parameters) != 1 or parameters == pois):
            raise ValueError('Impact requires one nuisance parameter')
        points = []
    if args.saveWorkspace and args.algo == 'batch-impacts':
        raise ValueError('--saveWorkspace needs a single output file; batch-impacts writes a directory')
    if args.saveWorkspace and combine['discrete_policy'] == 'profile':
        raise ValueError('--saveWorkspace does not yet record profiled RooMultiPdf choices')
    return dict(method='MultiDimFit', algo=args.algo, pois=pois, poi=pois[0],
        workspace=str(input_path(args).resolve()), datacard=str(args.datacard.resolve()) if args.datacard else None,
        mass=args.mass, parameters=values, ranges=bounds, points=points, impact_parameters=parameters,
        freeze=list(filter(None, args.freezeParameters.split(','))),
        freeze_groups=list(filter(None, args.freezeNuisanceGroups.split(','))),
        run='expected', no_fit_asimov=True, signal_strength=values[pois[0]],
        backend=args.backend, **combine, template_convention='v10_density',
        cpu_threads=getattr(args, 'threads', None),
        float64=True, static_guard_gib=8., seed=args.seed, r_max=None,
        host_memory_limit_gib=host_memory_limit_gib(args.host_memory_limit_gib),
        global_edm_validation=args.global_edm_validation,
        robust_fit=bool(args.robustFit), save_workspace=args.saveWorkspace,
        float_other_pois=bool(args.floatOtherPOIs), save_inactive_poi=bool(args.saveInactivePOI),
        progress_every=progress_every(args))
