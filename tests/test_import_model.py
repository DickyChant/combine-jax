"""The importer stage on a workspace as the native stage leaves it: RooMultiPdf indices and data policy."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from combine_jax.methods.workspace import digest
from combine_jax.root_io import open_workspace
from test_discrete_masks import multipdf_path  # noqa: F401  (fixture)

SOURCE = Path(__file__).resolve().parents[1]/'src'


def import_stage(tmp_path, workspace, **change):
    """Run the importer stage in its own process on ``workspace`` with data_obs selected.

    Returns (returncode, output, preparation or None)."""
    from combine_jax.runtime.native_asimov import discrete_snapshot
    with open_workspace(workspace) as w:
        data = w.data('data_obs')
        dataset = dict(name='data_obs', entries=data.numEntries(), sum_weights=data.sumEntries())
        discrete = discrete_snapshot(w)
    config = dict(method='MultiDimFit', poi='r', pois=['r'], run='selected', datacard=None, snapshot=None,
                  dataset=dict(name='data_obs', kind='observed', analysis='synthetic'),
                  discrete_policy='profile', discrete_profile_mode='independent', optimize_bounds=True)
    config.update(change)
    generation = dict(status='selected_native_v10_dataset', config=config, workspace=str(workspace),
                      workspace_sha256=digest(workspace), source_workspace_sha256=digest(workspace),
                      dataset=dataset, signal_strength=1., root_version='6.40.00', combine_version='11.0.0',
                      discrete=discrete, globals={})
    (tmp_path/'request.json').write_text(json.dumps(config))
    (tmp_path/'generation.json').write_text(json.dumps(generation))
    env = dict(os.environ, PYTHONPATH=str(SOURCE), JAX_PLATFORMS='cpu', JAX_ENABLE_X64='true')
    result = subprocess.run([sys.executable, '-m', 'combine_jax.runtime.import_model', str(tmp_path/'request.json'),
                             str(tmp_path/'generation.json'), str(tmp_path/'import')],
                            env=env, capture_output=True, text=True, timeout=300)
    preparation = tmp_path/'import'/'preparation.json'
    return (result.returncode, result.stdout+result.stderr,
            json.loads(preparation.read_text()) if preparation.exists() else None)


def test_save_workspace_stops_on_profiled_indices_at_import(multipdf_path, tmp_path):  # noqa: F811
    # --discrete-policy profile is the default, so the request cannot know whether a RooMultiPdf is
    # profiled; the importer does, and stops before any fit.
    code, output, _ = import_stage(tmp_path, multipdf_path, save_workspace=True)
    assert code and '--saveWorkspace does not yet record profiled RooMultiPdf choices' in output
