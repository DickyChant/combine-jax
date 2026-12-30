"""Combine's own argument names for the public -M methods.

Combine takes the workspace or datacard as a positional argument or with
-d/--datacard, and the POIs with --redefineSignalPOIs. Older combine-jax
spellings (--workspace, --poi) stay accepted as aliases, so existing callers
such as the inference jax backend keep working.

--cminDefaultMinimizerStrategy picks the convergence check. Both methods
default to 1, as Combine, and implement 0, 1 and 2, discrete fits included
(their checks cover the active parameters of the full continuous fits). The
other CascadeMinimizer options,
--X-rtd and the rgx{} syntax of --setParameters and --freezeParameters are read
here for both methods, with the values combine-jax implements; other values stop.
"""
import math
from pathlib import Path
import re

NON_NATIVE_TITLE = 'Non-native combine-jax options (no Combine equivalent)'


def add_input(parser):
    parser.add_argument('input', nargs='?', type=Path, metavar='WORKSPACE',
                        help='Compiled workspace (.root) or text datacard, as for combine')
    parser.add_argument('-d', '--datacard', '--workspace', dest='workspace', type=Path,
                        help='Same as the positional WORKSPACE')
    parser.add_argument('--text2workspace', default='',
                        help='Options appended to text2workspace.py when the input is a text datacard')
    parser.add_argument('-v', '--verbose', type=int, default=0,
                        help='Verbosity; above 1 it is passed to text2workspace.py as --verbose v-1')


def text2workspace_command(script, datacard, output, *, mass, verbose, multidim, extra):
    """Combine.cc's conversion of a text datacard (any input not ending in .root).

    text2workspace.py -m <mass> [--verbose v-1] [--for-fits] <card> -b -o <output> <--text2workspace>;
    Combine adds --for-fits for MultiDimFit and FitDiagnostics and splits the
    extra options as its shell does.
    """
    import shlex
    return [str(script), '-m', f'{mass:f}', *(['--verbose', str(verbose-1)] if verbose > 1 else []),
            *(['--for-fits'] if multidim else []), str(datacard), '-b', '-o', str(output), *shlex.split(extra)]


def add_pois(parser, required=True):
    parser.add_argument('--redefineSignalPOIs', '--poi', '--pois', dest='poi', required=required,
                        help='Comma-separated POIs')


def non_native(parser):
    return parser.add_argument_group(NON_NATIVE_TITLE)


def resolve_input(args):
    """Combine accepts the input positionally or with -d; require exactly one."""
    given = [p for p in (getattr(args, 'input', None), args.workspace) if p is not None]
    if len(given) != 1:
        raise ValueError('Give the workspace once: positionally or with -d/--datacard')
    args.workspace = given[0]
    return args.workspace


def add_strategy(parser):
    parser.add_argument('--cminDefaultMinimizerStrategy', type=int, choices=(0, 1, 2), default=None,
                        help='0: stop on the optimizer\'s estimated EDM, with no Hessian, as Minuit2 strategy 0. '
                             '1 (the default, as Combine): as Minuit2 strategy 1, check a converged fit '
                             'against the exact Hessian while Migrad\'s covariance estimate is uncertain '
                             '(Dcovar > 0.05). 2: check every converged fit against the exact Hessian, as Minuit2 '
                             'strategy 2 at the end of each fit. Discrete fits check their full continuous fits over '
                             'the active parameters; the short candidate fits that rank RooMultiPdf choices stay at 0')


def resolve_strategy(args, default):
    """--cminDefaultMinimizerStrategy, or the method's default when it is not given."""
    if args.cminDefaultMinimizerStrategy is None:
        args.cminDefaultMinimizerStrategy = default
    return args.cminDefaultMinimizerStrategy


def edm_validation(args):
    """The EDM check for --cminDefaultMinimizerStrategy, unless --edm-validation overrides it."""
    if getattr(args, 'edm_validation', None):
        return args.edm_validation
    return ('estimated', 'minuit', 'exact_hessian')[args.cminDefaultMinimizerStrategy]


# CascadeMinimizer's minimizerAlgoMap_: the types and algorithms --cminFallbackAlgo may name.
MINIMIZER_ALGORITHMS = {'Minuit': ('Migrad', 'Simplex', 'Combined', 'Scan'),
                        'Minuit2': ('Migrad', 'Simplex', 'Combined', 'Scan'),
                        'GSLMultiMin': ('ConjugateFR', 'ConjugatePR', 'BFGS', 'BFGS2', 'SteepestDescent')}


def add_minimizer(parser):
    """CascadeMinimizer's options, with Combine's names and defaults (the strategy's: resolve_strategy)."""
    parser.add_argument('--cminDefaultMinimizerType', choices=('Minuit2',), default='Minuit2',
                        help="Minuit2 only, Combine's default: MultiDimFit takes Migrad's steps (--jax-minimizer), "
                             "AsymptoticLimits BFGS's, both with Migrad's EDM stopping rule")
    add_strategy(parser)
    parser.add_argument('--cminDefaultMinimizerTolerance', type=float, default=.1, metavar='T',
                        help="T (default 0.1, as Combine): a fit stops at EDM < 0.002*T*Up, Migrad's rule; "
                             'AsymptoticLimits also ends its crossing search within 0.05*T of the target NLL')
    parser.add_argument('--cminFallbackAlgo', action='append', default=[], metavar='ALGO',
                        help='Type[,Algo],strategy[:tolerance], repeatable, as Combine: a fit that fails is '
                             'continued from where it stopped with each in turn until one converges (MultiDimFit '
                             'and AsymptoticLimits fits; not the batched impact lanes). A tolerance of 0.1 or none '
                             'keeps the nominal one, strategy -1 the nominal strategy. combine-jax has one '
                             "minimizer: another algorithm (Simplex, ...) runs as Migrad's rule with its tolerance "
                             'and strategy, recorded as substituted')
    parser.add_argument('--cminDiscreteMinTol', type=float, default=.001, metavar='TOL',
                        help='RooMultiPdf profiling (--discrete-policy profile): the index iterations stop once '
                             'the NLL changes by less than this (default 0.001, as Combine)')
    parser.add_argument('--cminRunAllDiscreteCombinations', action='store_true',
                        help='RooMultiPdf profiling: fit every combination of the indices with all parameters '
                             "floating, as Combine (alternatives more than 5 in NLL above the best are dropped), "
                             'instead of the default short combinations, which refit one index at a time')


def fallback_algorithm(text):
    """One --cminFallbackAlgo, read as CascadeMinimizer::applyOptions reads it.

    Type,strategy[:tolerance] takes the type's first algorithm,
    Type,Algo,strategy[:tolerance] names it, and Algo:tolerance takes the
    default type Minuit2. The tolerance defaults to 0.1, the strategy to -1.
    """
    algo, kind, tolerance, strategy = text, '', .1, -1
    cut = min((i for i in (text.find(';'), text.find(':')) if i >= 0), default=-1)
    try:
        if cut >= 0:
            algo, tolerance, kind = text[:cut], float(text[cut+1:]), 'Minuit2'
        comma = algo.find(',')
        if comma >= 0:
            if algo[comma+1:comma+2].isdigit():
                kind, strategy = algo[:comma], int(algo[comma+1:])
                algo = MINIMIZER_ALGORITHMS.get(kind, ('Migrad',))[0]
            else:
                kind, algo, strategy = algo.split(',')
                strategy = int(strategy)
    except ValueError:
        raise ValueError(f'--cminFallbackAlgo {text}: malformed; the syntax is Type[,Algo],strategy[:tolerance]') from None
    if algo not in MINIMIZER_ALGORITHMS.get(kind, ()):
        raise ValueError(f'--cminFallbackAlgo {text}: minimizer type/algorithm {kind}/{algo} is not recognized')
    return dict(option=text, type=kind, algo=algo, strategy=strategy, tolerance=tolerance)


def minimizer_request(args):
    """The request fields of add_minimizer's options. The EDM check comes from edm_validation()."""
    tolerance, discrete = args.cminDefaultMinimizerTolerance, args.cminDiscreteMinTol
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError('--cminDefaultMinimizerTolerance must be positive and finite')
    if not (math.isfinite(discrete) and discrete > 0):
        raise ValueError('--cminDiscreteMinTol must be positive and finite')
    return dict(minimizer_type=args.cminDefaultMinimizerType, minimizer_strategy=args.cminDefaultMinimizerStrategy,
                minimizer_tolerance=tolerance, discrete_tolerance=discrete,
                all_discrete_combinations=args.cminRunAllDiscreteCombinations,
                fallback_algorithms=[fallback_algorithm(text) for text in args.cminFallbackAlgo])


# Native discrete-profiling minimizer settings and the values combine-jax's
# discrete fit follows; they do not change Asimov generation.
DISCRETE_DEFINITIONS = {'MINIMIZER_freezeDisassociatedParams': 1, 'MINIMIZER_multiMin_hideConstants': 1,
                        'MINIMIZER_multiMin_maskConstraints': 1, 'MINIMIZER_multiMin_maskChannels': 2}
# Native minimizer and caching settings with no combine-jax counterpart: applied
# to the native stage (initial NLL and data preparation) and recorded. None
# accepts any positive integer.
NATIVE_DEFINITIONS = {'MINIMIZER_MaxCalls': None, 'MINIMIZER_analytic': 1, 'FAST_VERTICAL_MORPH': 1,
                      'SIMNLL_GROUPCONSTRAINTS': None, 'CACHINGPDF_NOCLONE': 1}
# ToyMCSamplerOpt's pseudo-Asimov switches: the native stage always generates with both at 0.
ASIMOV_DEFINITIONS = ('TMCSO_AdaptivePseudoAsimov', 'TMCSO_PseudoAsimov')
RUNTIME_DEFINITIONS_HELP = (
    'Supported native settings: REMOVE_CONSTANT_ZERO_POINT=0 or 1; OPTIMIZE_BOUNDS=0 or 1 (0 keeps the '
    'stored nuisance ranges in MultiDimFit); MINIMIZER_skipDiscreteIterations (fixed RooMultiPdf choices, '
    'as --discrete-policy fixed); the discrete-profiling settings MINIMIZER_freezeDisassociatedParams, '
    'MINIMIZER_multiMin_hideConstants, MINIMIZER_multiMin_maskConstraints and '
    'MINIMIZER_multiMin_maskChannels=2; TMCSO_AdaptivePseudoAsimov=0 and TMCSO_PseudoAsimov=0, the native '
    "Asimov generation's own settings; and MINIMIZER_MaxCalls, MINIMIZER_analytic, FAST_VERTICAL_MORPH, "
    'SIMNLL_GROUPCONSTRAINTS and CACHINGPDF_NOCLONE, which have no combine-jax counterpart and apply to the '
    'native stage only')


def add_execution(parser):
    """Execution options of the fit stage, shared by both methods; none changes a converged result."""
    from pathlib import Path
    parser.add_argument('--jax-cache-dir', dest='cache_dir', type=Path, metavar='DIR',
                        help='Keep compiled fits in DIR (created if missing) and reuse them in later runs: the '
                             'same model at other parameter values, points or tolerances compiles nothing again. '
                             'JAX keys them by program, version and CPU or GPU type. Default: none, or '
                             'JAX_COMPILATION_CACHE_DIR when it is set')
    parser.add_argument('--jax-low-memory', dest='low_memory', action='store_true',
                        help='Compile one executable at a time and keep one fit executable loaded: the global '
                             "fit's is unloaded before the conditional fit's compiles. Lowers the peak memory and "
                             'the number of memory maps; slower where the stages do not repeat')
    parser.add_argument('--jax-max-iterations', dest='max_iterations', type=int, default=10000, metavar='N',
                        help='Iterations after which one minimization stops as not converged (default %(default)s); '
                             '--cminFallbackAlgo then continues it, each fallback with N more')


def execution_request(args):
    """The request fields of add_execution's options."""
    if args.max_iterations < 1:
        raise ValueError('--jax-max-iterations must be positive')
    return dict(cache_dir=str(args.cache_dir.resolve()) if args.cache_dir else None, low_memory=args.low_memory,
                max_iterations=args.max_iterations)


def add_backend(parser):
    parser.add_argument('--backend', choices=('auto', 'cpu', 'gpu'), default='auto',
                        help='Execution device: auto (default) takes the GPU when JAX sees one, else the CPU, '
                             'and records which; gpu requires exactly one full GPU. --threads selects cpu')


def threads_backend(args):
    """--threads is CPU only: with --backend auto it selects cpu."""
    if getattr(args, 'backend', None) == 'auto' and getattr(args, 'threads', None) is not None:
        args.backend = 'cpu'


def add_discrete_policy(parser):
    parser.add_argument('--discrete-policy', choices=('reject', 'fixed', 'profile'),
                        help='RooMultiPdf indices: profile (default, as Combine: the indices of the workspace '
                             'set discreteParams, the card\'s discrete lines, that are not frozen), fixed (keep the workspace choices; the default with --X-rtd '
                             'MINIMIZER_skipDiscreteIterations), or reject (stop on any RooMultiPdf)')


def add_runtime_definitions(parser, note=''):
    parser.add_argument('--X-rtd', action='append', default=[], dest='runtime_definitions',
                        help=RUNTIME_DEFINITIONS_HELP+note)


def split_runtime_definitions(texts, discrete_policy, method='MultiDimFit'):
    """Split --X-rtd NAME[=VALUE] into the groups each stage uses.

    Returns (runtime, discrete, native, optimize_bounds, discrete_policy).
    A NAME without a value is 1, as in Combine. MINIMIZER_skipDiscreteIterations
    is Combine's way to keep the RooMultiPdf choices fixed, so it selects
    --discrete-policy fixed. A policy not given (None) is Combine's default,
    profile. TMCSO_*=0 joins the native group: the native stage sets both to 0
    anyway.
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
        elif name in ASIMOV_DEFINITIONS and value == '0':
            native[name] = 0
        elif name in NATIVE_DEFINITIONS and (value.isdigit() and int(value) > 0 if NATIVE_DEFINITIONS[name] is None
                                             else value in ('', str(NATIVE_DEFINITIONS[name]))):
            native[name] = int(value or NATIVE_DEFINITIONS[name])
        else:
            raise ValueError(f'Unsupported {method} runtime definition: '+definition)
    return runtime, discrete, native, optimize_bounds, discrete_policy or 'profile'


def regex(text, option):
    """The regex of Combine's rgx{regex} syntax, checked; None for any other text."""
    if not (text.startswith('rgx{') and text.endswith('}')):
        return None
    try:
        return re.compile(text[4:-1])
    except re.error as error:
        raise ValueError(f'{option}: invalid regex in {text}: {error}') from None


def freeze_patterns(text):
    """Split --freezeParameters as Combine's parseRegex does.

    An rgx{...} or var{...} runs to its first '}' and may contain commas; the
    rest is a comma-separated list of names. The native stage expands them.
    """
    patterns = []
    while text:
        starts = [i for i in (text.find('rgx{'), text.find('var{')) if i >= 0]
        if not starts:
            patterns += text.split(',')
            break
        start = min(starts)
        end = text.find('}', start)
        if end < 0:
            raise ValueError('--freezeParameters: '+text[start:start+4]+' without its closing }')
        patterns += text[:start].split(',')
        regex('rgx'+text[start+3:end+1], '--freezeParameters')
        patterns.append(text[start:end+1])
        text = text[end+1:]
    return [p for p in patterns if p]


def assigned_value(values, name):
    """The value --setParameters gives name, or None.

    The assignments apply in order, as in Combine, so the last one that names
    name, or whose rgx{} matches it in full, wins.
    """
    found = None
    for key, value in values.items():
        pattern = regex(key, '--setParameters')
        if key == name or (pattern and pattern.fullmatch(name)):
            found = value
    return found
