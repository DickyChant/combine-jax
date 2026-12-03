"""Fit a text2workspace workspace with the experimental PyTorch L-BFGS fit.

Prints each free parameter with its Hessian error, and with --compare-jax the
JAX global fit beside it: the NLL difference and the largest parameter
difference in units of the PyTorch error.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np


def parse_fixed(text):
    fixed = {}
    for item in filter(None, text.split(',')):
        name, separator, value = item.partition('=')
        if not separator:
            raise SystemExit(f'--fix takes name=value pairs, got {item!r}')
        fixed[name.strip()] = float(value)
    return fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('workspace', type=Path, help='text2workspace output')
    parser.add_argument('--card', type=Path, help='The datacard, when the import needs it')
    parser.add_argument('--dataset', default='data_obs')
    parser.add_argument('--fix', default='', help='name=value,... held fixed during the fit')
    parser.add_argument('--device', default='cpu', help='PyTorch device, e.g. cuda:0')
    parser.add_argument('--tolerance', type=float, default=1e-4, help='EDM tolerance (Combine default 1e-4)')
    parser.add_argument('--compare-jax', action='store_true', help='Also run the JAX global fit')
    parser.add_argument('--output', type=Path, help='Write a JSON summary here')
    args = parser.parse_args()
    fixed = parse_fixed(args.fix)

    from combine_jax.root_io import open_workspace
    from combine_jax.tensor.model import from_workspace
    from combine_jax.tensor.torch_fit import torch_fit
    with open_workspace(args.workspace) as workspace:
        model = from_workspace(workspace, args.card, data=args.dataset, fit_policy='combine_v11_default')
    fit = torch_fit(model, fixed=fixed, tolerance=args.tolerance, device=args.device)
    free = [fit['names'].index(n) for n in fit['free_names']]
    width = max([len(n) for n in fit['free_names']]+[9])
    print(f'{"parameter":<{width}}  {"value":>12}  {"error":>10}')
    for i in free:
        print(f'{fit["names"][i]:<{width}}  {fit["values"][i]:>12.6f}  {fit["errors"][i]:>10.6f}')
    print(f'NLL {fit["nll"]:.9f}  EDM {fit["edm"]:.3g}  status {fit["status"]} ({fit["message"]})  '
          f'{fit["iterations"]} L-BFGS iterations, {fit["evaluations"]} NLL evaluations, {fit["seconds"]:.2f} s')
    summary = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in fit.items()}
    if args.compare_jax:
        from combine_jax.tensor.multidim_profile import MultiDimProfiler
        started = time.perf_counter()
        driver = MultiDimProfiler(model, conditional_parameters=[tuple(fixed)] if fixed else [])
        record = driver.global_minimum()
        point = driver.global_point
        if fixed:
            point, record = driver.profile(fixed)
        point = np.asarray(point)
        seconds = time.perf_counter()-started
        shift = np.abs(fit['values'][free]-point[free])/np.where(fit['errors'][free] > 0, fit['errors'][free], 1.)
        print(f'JAX: NLL {float(record["value"]):.9f} status {record["status"]}, {seconds:.2f} s with compilation; '
              f'NLL difference {fit["nll"]-float(record["value"]):+.2e}, largest shift {shift.max():.3f} sigma '
              f'({fit["names"][free[int(np.argmax(shift))]]})')
        summary['jax'] = dict(nll=float(record['value']), status=int(record['status']), values=point.tolist(),
                              seconds=seconds)
    if args.output:
        args.output.write_text(json.dumps(summary, indent=1))
    return 0 if fit['status'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
