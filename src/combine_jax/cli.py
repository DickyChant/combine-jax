"""Inspection and validation entry points."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time
import sys

from .graph import inspect_workspace
from .root_io import open_workspace, load_root


def method_argv(argv):
    """Combine's ``-M/--method NAME`` as the subcommand: AsymptoticLimits runs ``limits``, or ``limit``
    with ``--model`` or ``--workspace``; MultiDimFit runs ``multidim``. Without it argv is unchanged."""
    for index, token in enumerate(argv):
        option, equals, method = token.partition('=')
        if option not in ('-M', '--method'):
            continue
        method = method if equals else ''.join(argv[index+1:index+2])
        rest = argv[:index]+argv[index+(1 if equals else 2):]
        if method == 'AsymptoticLimits':
            return ['limit' if {'--model', '--workspace'} & {t.split('=')[0] for t in rest} else 'limits', *rest]
        if method == 'MultiDimFit':
            return ['multidim', *rest]
        raise ValueError(f'-M {method}: implemented methods AsymptoticLimits and MultiDimFit (Asimov)')
    return argv


def main():
    parser = argparse.ArgumentParser(prog="combine-jax")
    try:
        argv = method_argv(sys.argv[1:])
    except ValueError as error:
        parser.error(str(error))
    commands = parser.add_subparsers(dest="command", required=True)
    from .workflow_cli import add_commands,run as run_workflow
    add_commands(commands)
    from .methods.cli import add_limit_command, run_limit
    add_limit_command(commands)
    from .runtime.options import add_limits_command
    add_limits_command(commands)
    from .runtime.multidim_options import add_multidim_command
    add_multidim_command(commands)
    inspect = commands.add_parser("inspect", help="Inspect a workspace without fitting or modifying it")
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--workspace", default="w")
    inspect.add_argument("--data", default="data_obs")
    inspect.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ('fit', 'scan', 'limit', 'limits', 'multidim'):
        from .runtime.cpu_threads import configure_cpu_threads
        threading = configure_cpu_threads(getattr(args, 'device', getattr(args, 'backend', 'cpu')), args.threads)
        args.threads = threading['requested']
    if args.command in ('import','fit','scan'):
        return run_workflow(args)
    if args.command == 'limit':
        return run_limit(args)
    if args.command == 'limits':
        from .runtime.controller import run_limits
        return run_limits(args)
    if args.command == 'multidim':
        from .runtime.controller import run_limits
        return run_limits(args, method='MultiDimFit')
    if args.command == "inspect":
        start = time.perf_counter()
        root = load_root()
        with open_workspace(args.path, args.workspace) as workspace:
            report = inspect_workspace(workspace, data=args.data)
        report.update(source=str(args.path), root_version=str(root.gROOT.GetVersion()),
                      combine_version=version("higgs-combine-tool"),
                      elapsed_seconds=time.perf_counter() - start)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"{report['node_count']} nodes, {len(report['channels'])} channels; {args.output}")


if __name__ == "__main__":
    main()
