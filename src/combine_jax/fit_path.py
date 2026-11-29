"""Keep the path of fits from progress records, save it, summarise and plot it.

``FitPath`` is a progress sink (``combine_jax.tensor.progress.sink``). It keeps
every record: iteration, NLL, EDM, guard repairs and, when the fit was built
with ``progress_path=True``, the parameter values. Records of a batch become
one fit per lane. A new fit starts when the task changes, the batch width
changes, a record says ``start`` or the iteration goes backwards (the same
rule as the progress display). Other records are passed on to ``forward``.

The saved ``.npz`` holds one row per record and lane. ``python -m
combine_jax.fit_path summary FILE`` prints each fit's outcome and the
parameters that moved most; ``plot FILE... -o OUT`` draws NLL, EDM and those
parameters against iteration, with guard repairs marked.
"""
import argparse

import numpy as np

COLUMNS = ('iteration', 'value', 'edm', 'max_gradient', 'directional_edm', 'repairs',
           'validating', 'final', 'status', 'tolerance')


class FitPath:
    """Collect progress records; ``save(path)`` writes them."""

    def __init__(self, parameter_names=None, forward=None):
        self.parameter_names = None if parameter_names is None else [str(n) for n in parameter_names]
        self.forward = forward
        self.rows, self.parameters, self.tasks = [], [], []
        self.fit = -1
        self._last = None

    def update(self, record):
        record = dict(record)
        values = record.pop('parameters', None)
        batched = isinstance(record['iteration'], list)
        width = len(record['iteration']) if batched else 1
        lanes = [{n: (v[i] if isinstance(v, list) else v) for n, v in record.items()} for i in range(width)] \
            if batched else [record]
        task = record.get('task', 'fit')
        if (self._last is None or task != self._last[0] or width != self._last[1]
                or any(r['start'] or r['iteration'] < previous for r, previous in zip(lanes, self._last[2]))):
            self.fit += width
            self.tasks.extend([task]*width)
        first = self.fit-width+1
        for lane, r in enumerate(lanes):
            self.rows.append([first+lane, lane]+[float(r[c]) for c in COLUMNS])
            if values is not None:
                self.parameters.append(np.asarray(values[lane] if batched else values, dtype=np.float64))
        self._last = (task, width, [r['iteration'] for r in lanes])
        if self.forward:
            self.forward(record)

    def save(self, path):
        rows = np.asarray(self.rows, dtype=np.float64).reshape(-1, 2+len(COLUMNS))
        out = {c: rows[:, 2+i] for i, c in enumerate(COLUMNS)}
        out.update(fit=rows[:, 0].astype(np.int64), lane=rows[:, 1].astype(np.int64),
                   task=np.asarray(self.tasks, dtype=str))
        if self.parameters and len(self.parameters) == len(rows):
            # Reduced fits (for example discrete short fits) record fewer
            # parameters; their rows are left NaN rather than misaligned.
            size = len(self.parameter_names) if self.parameter_names is not None else len(self.parameters[0])
            out['parameters'] = np.stack([p if p.shape == (size,) else np.full(size, np.nan)
                                          for p in self.parameters])
            if self.parameter_names is not None:
                out['parameter_names'] = np.asarray(self.parameter_names, dtype=str)
        np.savez_compressed(path, **out)


def model_parameter_names(model_directory):
    """Parameter names of an imported model, in the order of recorded values."""
    import json
    from pathlib import Path
    with open(Path(model_directory)/'model.json') as stream:
        return json.load(stream)['metadata']['parameter_names']


def load(path):
    """Return a list of fits, each a dict of arrays in iteration order."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    names = data.get('parameter_names')
    fits = []
    for f in np.unique(data['fit']):
        rows = data['fit'] == f
        fit = {c: data[c][rows] for c in COLUMNS}
        fit.update(index=int(f), task=str(data['task'][f]) if f < len(data['task']) else 'fit',
                   source=str(path))
        if 'parameters' in data:
            fit['parameters'] = data['parameters'][rows]
            fit['parameter_names'] = names
        fits.append(fit)
    return fits


def moved(fit, count):
    """Indices of the ``count`` parameters that moved furthest, start to end.

    Net displacement, not the range, so early transient swings do not hide
    where the fit went. It is relative to max(1, largest |value|), so a yield
    of 10^5 that moved by 0.2% does not outrank a normalisation that went from 1 to 0.
    """
    p = fit.get('parameters')
    if p is None or not len(p):
        return []
    valid = np.flatnonzero(np.isfinite(p).all(axis=1))
    if not len(valid):
        return []
    first, last = p[valid[0]], p[valid[-1]]
    with np.errstate(all='ignore'):
        spread = np.abs(last-first)/np.maximum(1., np.nanmax(np.abs(p), axis=0))
    spread = np.nan_to_num(spread, nan=0.)
    return [int(i) for i in np.argsort(-spread)[:count] if spread[i] > 0]


def _name(fit, i):
    names = fit.get('parameter_names')
    return str(names[i]) if names is not None else f'p{i}'


def _status(fit):
    from .tensor.optimize import OPTIMIZER_STATUS
    if not fit['final'].any():
        return 'unfinished'
    code = int(fit['status'][fit['final'] > 0][-1])
    return OPTIMIZER_STATUS.get(code, str(code))


def summary(fits, count=10):
    lines = []
    for fit in fits:
        lines.append(f"{fit['source']} fit {fit['index']} ({fit['task']}): {_status(fit)} at iteration "
                     f"{int(fit['iteration'][-1])}, NLL {fit['value'][-1]:.6f}, EDM {fit['edm'][-1]:.2e}, "
                     f"repairs {int(fit['repairs'][-1])}")
        for i in moved(fit, count):
            p = fit['parameters'][:, i]
            lines.append(f'    {_name(fit, i):<60} {p[0]:+.4g} -> {p[-1]:+.4g} (range {np.nanmax(p)-np.nanmin(p):.3g})')
    return '\n'.join(lines)


def plot(fits, output, count=8):
    """Draw NLL above the lowest NLL of all fits, EDM, and the most-moved parameters."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with_parameters = any('parameters' in f for f in fits)
    panels = 3 if with_parameters else 2
    figure, axes = plt.subplots(panels, 1, sharex=True, figsize=(10, 3.2*panels), constrained_layout=True)
    lowest = min(float(np.min(f['value'])) for f in fits)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for k, fit in enumerate(fits):
        color = colors[k % len(colors)]
        it = fit['iteration']
        label = f"fit {fit['index']}: {_status(fit)}, NLL {fit['value'][-1]-lowest:.3g} above lowest"
        # Distance to the lowest NLL seen; the lowest point itself is drawn at 1e-6.
        axes[0].plot(it, np.maximum(fit['value']-lowest, 1e-6), color=color, label=label)
        axes[1].plot(it, fit['edm'], color=color)
        directional = fit['directional_edm']
        if np.isfinite(directional).any() and (directional > 0).any():
            axes[1].plot(it, np.where(directional > 0, directional, np.nan), color=color, ls=':', lw=1)
        steps = np.flatnonzero(np.diff(fit['repairs']) > 0)+1
        for ax in axes:
            for s in steps:
                ax.axvline(it[s], color=color, alpha=.25, lw=.8)
    tolerance = float(fits[0]['tolerance'][0])
    axes[1].axhline(tolerance, color='k', ls='--', lw=1, label=f'tolerance {tolerance:g}')
    axes[0].set_yscale('log')
    axes[0].set_ylabel('NLL − lowest NLL')
    axes[0].legend(fontsize=8)
    axes[1].set_yscale('log')
    axes[1].set_ylabel('EDM (dotted: guard)')
    axes[1].legend(fontsize=8)
    if with_parameters:
        reference = next(f for f in fits if 'parameters' in f)
        chosen = moved(reference, count)
        styles = ['-', '--', ':', '-.']
        for k, fit in enumerate(f for f in fits if 'parameters' in f):
            for j, i in enumerate(chosen):
                axes[2].plot(fit['iteration'], fit['parameters'][:, i], color=colors[j % len(colors)], ls=styles[k % len(styles)],
                             label=_name(fit, i) if k == 0 else None)
        axes[2].set_ylabel('parameter value')
        axes[2].legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel('iteration (vertical lines: guard repairs)')
    figure.savefig(output, dpi=120)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m combine_jax.fit_path', description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    s = commands.add_parser('summary', help='print each fit and its most-moved parameters')
    s.add_argument('paths', nargs='+')
    s.add_argument('--parameters', type=int, default=10)
    p = commands.add_parser('plot', help='draw NLL, EDM and the most-moved parameters')
    p.add_argument('paths', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--parameters', type=int, default=8)
    args = parser.parse_args(argv)
    fits = [fit for path in args.paths for fit in load(path)]
    if not fits:
        raise SystemExit('no fits in '+' '.join(args.paths))
    if args.command == 'summary':
        print(summary(fits, args.parameters))
    else:
        plot(fits, args.output, args.parameters)
        print(args.output)


if __name__ == '__main__':
    main()
