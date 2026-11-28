"""Combine's own argument names for the public -M methods.

Combine takes the workspace or datacard as a positional argument or with
-d/--datacard, and the POIs with --redefineSignalPOIs. Older combine-jax
spellings (--workspace, --poi) stay accepted as aliases, so existing callers
such as the inference jax backend keep working.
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
