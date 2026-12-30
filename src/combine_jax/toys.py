"""Combine's toys at the import boundary: datasets, global observables, one layout, saturated NLL.

A toy file is Combine's own (--saveToys, -M GenerateOnly): ``toys/toy_<i>`` and, for
--toysFrequentist, the global observables drawn for it in ``toys/toy_<i>_snapshot``. Every toy is
lowered from one export of the model graph (``tensor.model.from_workspace``) and padded to one layout,
so that one compiled fit takes them all.
"""
from dataclasses import dataclass, field, replace
import itertools
import math
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class ToyData:
    name: str
    bindings: object
    constants: object = field(default_factory=dict)

    def set_constants(self, workspace):
        for name, value in self.constants.items():
            workspace.var(name).setVal(value)


def channel_axes(workspace):
    """({channel: its real observables}, the category's name) of the ModelConfig pdf."""
    config = workspace.obj('ModelConfig')
    pdf = config.GetPdf()
    category = pdf.indexCat().Clone()
    axes = {}
    for index in range(category.numTypes()):
        category.setBin(index)
        label = str(category.getLabel())
        channel = pdf.getPdf(label)
        if channel:
            axes[label] = tuple(sorted(str(v.GetName()) for v in channel.getObservables(config.GetObservables())
                                       if v.InheritsFrom('RooAbsReal')))
    return axes, str(pdf.indexCat().GetName())


def snapshot_values(collection):
    return {str(v.GetName()): float(v.getVal()) for v in collection if v.InheritsFrom('RooAbsReal')}


def read_toys(handle, workspace, count, *, frequentist):
    """The toys 1..count of an open toy file."""
    from .data import bind_channels, real_sum_channels
    axes, category = channel_axes(workspace)
    real_sum = real_sum_channels(workspace)
    toys = []
    for i in range(1, count+1):
        data = handle.Get(f'toys/toy_{i}')
        if not data:
            raise ValueError(f'Toy toy_{i} not found in {handle.GetName()}')
        constants = {}
        if frequentist:
            snapshot = handle.Get(f'toys/toy_{i}_snapshot')
            if not snapshot:
                raise ValueError(f'Snapshot of global observables toy_{i}_snapshot not found in {handle.GetName()}')
            constants = snapshot_values(snapshot)
        toys.append(ToyData(f'toys/toy_{i}', bind_channels(data, category, axes, real_sum), constants))
    return with_a_row(toys)


def with_a_row(toys):
    """A channel generated unbinned can hold no event in a toy: it gets one row of weight zero, at another
    toy's coordinates, so that its density keeps the common layout."""
    spare = {}
    for toy in toys:
        for label, binding in toy.bindings.items():
            if label not in spare and len(binding.weights):
                spare[label] = {n: v[:1] for n, v in binding.coordinates.items()}
    result = []
    for toy in toys:
        bindings = dict(toy.bindings)
        for label, binding in bindings.items():
            if not len(binding.weights) and label in spare:
                bindings[label] = replace(binding, coordinates=MappingProxyType(dict(spare[label])), weights=np.zeros(1))
        result.append(replace(toy, bindings=MappingProxyType(bindings)))
    return result


def minimum_rows(toys):
    """{channel: {axes: count}}: over the toys, the most rows with events (axes ()) and the most distinct
    points of each group of observables among them (``shape_data``, ``binned_channels.axis_grid``)."""
    result = {}
    for toy in toys:
        for label, binding in toy.bindings.items():
            filled = binding.weights > 0
            counts = result.setdefault(label, {(): 0})
            counts[()] = max(counts[()], int(np.count_nonzero(filled)))
            names = sorted(binding.coordinates)
            for size in range(1, len(names)+1):
                for axes in itertools.combinations(names, size):
                    points = np.stack([binding.coordinates[n][filled] for n in axes], axis=1)
                    distinct = len(np.unique(points, axis=0)) if len(points) else 0
                    counts[axes] = max(counts.get(axes, 0), distinct)
    return result


def saturated_channel_nll(coordinates, weights, edges):
    """The extended NLL of a channel under its saturated pdf, GoodnessOfFit::makeSaturatedPdf.

    That pdf is a RooHistPdf of the data in the observables' own binning (also for data that are not
    binned), normalized to the data: density W_b/(N V_b) in bin b, N events expected. With N observed
    the yield terms cancel, which leaves -sum_b W_b log(W_b/(N V_b)).
    """
    total = float(np.sum(weights))
    if total == 0:
        return 0.
    names = sorted(coordinates)
    index = [np.clip(np.searchsorted(edges[n], coordinates[n], side='right')-1, 0, len(edges[n])-2) for n in names]
    shape = tuple(len(edges[n])-1 for n in names)
    flat = np.ravel_multi_index(index, shape) if names else np.zeros(len(weights), dtype=int)
    contents = np.bincount(flat, weights=weights, minlength=int(np.prod(shape)) if names else 1)
    volume = np.ones(shape)
    for axis, n in enumerate(names):
        volume = volume*np.diff(edges[n]).reshape([-1 if i == axis else 1 for i in range(len(names))])
    filled = contents > 0
    return float(-np.sum(contents[filled]*np.log(contents[filled]/(total*volume.reshape(-1)[filled]))))


def binning_edges(workspace, axes):
    result = {}
    for n in {n for names in axes.values() for n in names}:
        binning = workspace.var(n).getBinning()
        result[n] = np.array([binning.binLow(i) for i in range(binning.numBins())]+[binning.binHigh(binning.numBins()-1)])
    return result


def saturated_nll(model, bindings, edges):
    """The minimum of the saturated likelihood: its channels, and the constraints at their own optimum
    (``constraints.constraint_minimum``). Masked channels leave both likelihoods."""
    from .tensor.constraints import constraint_minimum
    from .tensor.model import unpack_model
    from .tensor.scalar import evaluate_numpy
    masked = {name for name, mask in model.metadata['provenance']['channel_masks'].items() if mask['masked']}
    components = unpack_model(model)
    values = evaluate_numpy(components['scalars'], model.arrays['parameter_info__initial'])
    channels = {label: saturated_channel_nll(b.coordinates, b.weights, edges)
                for label, b in bindings.items() if label not in masked}
    constraints = constraint_minimum(components['constraints'], values)
    return dict(value=math.fsum(channels.values())+constraints, channels=channels, constraints=constraints)


def array_changes(reference, model):
    """The arrays of ``model`` that differ from ``reference``'s, or None when the layouts differ (a toy whose
    fit needs an executable of its own)."""
    a, b = reference.arrays, model.arrays
    if a.keys() != b.keys() or any(a[n].shape != b[n].shape or a[n].dtype != b[n].dtype for n in a):
        return None
    if program(reference.metadata) != program(model.metadata):
        return None
    return {n: b[n] for n in a if not np.array_equal(a[n], b[n], equal_nan=a[n].dtype.kind == 'f')}


def program(metadata):
    """The metadata a compiled fit depends on: every operator schedule and name, not the record of the data."""
    skipped = ('provenance', 'data_layouts', 'multidim_asimov', 'analytic_grid_queries')
    if isinstance(metadata, dict):
        return {k: program(v) for k, v in metadata.items() if k not in skipped}
    if isinstance(metadata, (list, tuple)):
        return [program(v) for v in metadata]
    return metadata
