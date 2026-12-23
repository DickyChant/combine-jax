"""Inspection and validation entry points."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time
import sys

from .graph import inspect_workspace
from .root_io import open_workspace, load_root


# Combine method name -> internal subcommand.
METHODS = {'AsymptoticLimits': 'limits', 'MultiDimFit': 'multidim', 'GoodnessOfFit': 'goodness',
           'GenerateOnly': 'generate'}


def main():
    parser = argparse.ArgumentParser(prog="combine-jax", description=(
        'Run a Combine method on a JAX likelihood: combine-jax -M <Method> WORKSPACE [Combine options]. '
        'The other subcommands are internal tools.'))
    argv = sys.argv[1:]
    method = None
    for i, word in enumerate(argv):
        if word in ('-M', '--method'):
            if i+1 >= len(argv):
                parser.error(word+' needs a method name')
            method, argv = argv[i+1], argv[:i]+argv[i+2:]
            break
        if word.startswith(('-M=', '--method=')) or (word.startswith('-M') and len(word) > 2):
            method = word.split('=', 1)[1] if '=' in word else word[2:]
            argv = argv[:i]+argv[i+1:]
            break
    if method is not None:
        if method not in METHODS:
            parser.error(f'-M {method} is not implemented in combine-jax; available: '+', '.join(METHODS))
        if method == 'GenerateOnly':
            from .runtime.controller import run_generate_only
            return run_generate_only(argv)
        argv = [METHODS[method], *argv]
    commands = parser.add_subparsers(dest="command", required=True)
    from .workflow_cli import add_commands,run as run_workflow
    add_commands(commands)
    from .methods.cli import add_limit_command, run_limit
    add_limit_command(commands)
    from .runtime.options import add_limits_command
    add_limits_command(commands)
    from .runtime.multidim_options import add_goodness_command, add_multidim_command
    add_multidim_command(commands)
    add_goodness_command(commands)
    inspect = commands.add_parser("inspect", help="Inspect a workspace without fitting or modifying it")
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--workspace", default="w")
    inspect.add_argument("--data", default="data_obs")
    inspect.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ('fit', 'scan', 'limit', 'limits', 'multidim', 'goodness'):
        from .runtime.cpu_threads import configure_cpu_threads
        from .runtime.combine_args import threads_backend
        threads_backend(args)
        threading = configure_cpu_threads(getattr(args, 'device', getattr(args, 'backend', 'cpu')), args.threads)
        args.threads = threading['requested']
    if args.command in ('import','fit','scan'):
        return run_workflow(args)
    if args.command == 'limit':
        return run_limit(args)
    if args.command == 'limits':
        from .runtime.controller import run_limits
        return run_limits(args)
    if args.command in ('multidim', 'goodness'):
        from .runtime.controller import run_limits
        return run_limits(args, method='GoodnessOfFit' if args.command == 'goodness' else 'MultiDimFit')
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
