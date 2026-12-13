"""Explicit dataset selection, recorded in the provenance.

combine-jax fits the dataset it is given, as Combine: the generated Asimov
dataset (-t -1), a named dataset (-D) or, by default, the observed data_obs.
Which data may be fitted (blinding) is the user's decision, not the tool's.
"""


def dataset_selection(dataset, *, kind):
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError('An explicit dataset name is required')
    if kind not in ('asimov', 'observed'):
        raise ValueError('Dataset kind must be asimov or observed')
    if dataset == 'data_obs' and kind != 'observed':
        raise ValueError('data_obs cannot be labelled Asimov')
    return dict(name=dataset, kind=kind, observed_data_accessed=kind == 'observed')
