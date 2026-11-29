"""Combine's own argument names for the public -M methods.

Combine takes the workspace or datacard as a positional argument or with
-d/--datacard, and the POIs with --redefineSignalPOIs. Older combine-jax
spellings (--workspace, --poi) stay accepted as aliases, so existing callers
such as the inference jax backend keep working.

--cminDefaultMinimizerStrategy picks the convergence check. combine-jax
defaults to 0, where Combine defaults to 1.
"""
from pathlib import Path

NON_NATIVE_TITLE = 'Non-native combine-jax options (no Combine equivalent)'


def add_input(parser):
    parser.add_argument('input', nargs='?', type=Path, metavar='WORKSPACE',
                        help='Compiled workspace (.root), as for combine')
    parser.add_argument('-d', '--datacard', '--workspace', dest='workspace', type=Path,
                        help='Same as the positional WORKSPACE')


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
    parser.add_argument('--cminDefaultMinimizerStrategy', type=int, choices=(0, 1, 2), default=0,
                        help='0 (default here; Combine defaults to 1): stop on the optimizer\'s estimated EDM, '
                             'with no Hessian, as Minuit2 strategy 0. 1 or 2: also check the EDM against the '
                             'exact final Hessian')


def edm_validation(args):
    """The EDM check for --cminDefaultMinimizerStrategy, unless --edm-validation overrides it."""
    if getattr(args, 'edm_validation', None):
        return args.edm_validation
    return 'estimated' if args.cminDefaultMinimizerStrategy == 0 else 'exact_hessian'
