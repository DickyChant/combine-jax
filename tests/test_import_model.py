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


def import_stage(tmp_path, workspace, config=None, generation=None, **change):
    """Run the importer stage in its own process on ``workspace`` with data_obs selected.

    ``config`` is the request (default: a minimal one, updated by ``change``);
    ``generation`` adds native-stage results. Returns (returncode, output,
    preparation or None)."""
    from combine_jax.runtime.native_asimov import discrete_snapshot
    with open_workspace(workspace) as w:
        data = w.data('data_obs')
        dataset = dict(name='data_obs', entries=data.numEntries(), sum_weights=data.sumEntries())
        discrete = discrete_snapshot(w)
    config = config or dict(method='MultiDimFit', poi='r', pois=['r'], run='selected', datacard=None,
                            snapshot=None, dataset=dict(name='data_obs', kind='observed', analysis='synthetic'),
                            discrete_policy='profile', discrete_profile_mode='independent', optimize_bounds=True)
    config.update(change)
    tmp_path.mkdir(parents=True, exist_ok=True)
    generation = dict(status='selected_native_v10_dataset', config=config, workspace=str(workspace),
                      workspace_sha256=digest(workspace), source_workspace_sha256=digest(workspace),
                      dataset=dataset, signal_strength=1., root_version='6.40.00', combine_version='11.0.0',
                      discrete=discrete, globals={}, **(generation or {}))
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


@pytest.mark.parametrize('pattern', ['pdf_index', 'var{pdf_.*}'])
def test_a_frozen_index_keeps_its_value_and_is_not_profiled(multipdf_path, tmp_path, pattern):  # noqa: F811
    from combine_jax.root_io import load_root
    from combine_jax.runtime.native_asimov import discrete_snapshot, freeze_parameters
    from combine_jax.tensor.model import from_workspace
    R = load_root()
    handle = R.TFile.Open(str(multipdf_path))
    ws = handle.Get('w')
    ws.cat('pdf_index').setIndex(1)  # as --setParameters pdf_index=1 does before freezing
    nuisances = [v.GetName() for v in ws.obj('ModelConfig').GetNuisanceParameters()]
    config = dict(freeze=[pattern], freeze_groups=[])
    assert freeze_parameters(ws, config, nuisances, ['r']) == {'pdf_index'}
    path = tmp_path/'frozen.root'
    ws.writeToFile(str(path))
    handle.Close()
    # The native stage writes the workspace; the importer reads the frozen index back.
    with open_workspace(path) as w:
        assert w.cat('pdf_index').isConstant() and w.cat('pdf_index').getIndex() == 1
        (native,) = discrete_snapshot(w).values()
        assert native['category_constant'] and native['initial_index'] == 1
        model = from_workspace(w, fit_policy='combine_v11_default', discrete_policy='profile')
    assert 'discrete_profile' not in model.metadata
    (choice,) = model.metadata['provenance']['discrete_choices'].values()
    assert choice['index'] == 1 and not choice.get('profiled')
    names = model.metadata['parameter_names']
    assert 'multi_c1' in names and 'multi_slope' not in names
    # Nothing is profiled, so the importer stage takes it, also with --saveWorkspace.
    code, output, preparation = import_stage(tmp_path/'stage', path, save_workspace=True)
    assert code == 0, output[-2000:]
    assert preparation['parameters'] == len(names)


def test_a_poi_cannot_be_frozen(multipdf_path):  # noqa: F811
    from combine_jax.runtime.native_asimov import freeze_parameters
    with open_workspace(multipdf_path) as w:
        with pytest.raises(ValueError, match='Cannot freeze a requested POI'):
            freeze_parameters(w, dict(freeze=['var{r|lumi}'], freeze_groups=[]), [], ['r'])


def test_saved_outputs_resolve_as_multidimfit_initonce(multipdf_path):  # noqa: F811
    from combine_jax.runtime.native_asimov import apply_expect_signal, saved_outputs
    with open_workspace(multipdf_path) as w:
        nuisances = ['lumi', 'background_norm']
        w.cat('pdf_index').setIndex(1)
        for text in ('all', 'allConstrainedNuisances'):
            assert saved_outputs(w, dict(save_specified_nuisances=text), nuisances, ['r'])[0] == dict(
                lumi=0., background_norm=0.)
        names, indices = saved_outputs(w, dict(save_specified_nuisances='background_norm,r',
                                               save_specified_index=['pdf_index']), nuisances, ['r'])
        assert names == dict(background_norm=0.) and indices == dict(pdf_index=1)
        # Combine: a name that is not a nuisance (e.g. a frozen one) and an unknown category stop.
        with pytest.raises(ValueError, match='Nuisance parameter multi_c1 not in model'):
            saved_outputs(w, dict(save_specified_nuisances='multi_c1'), nuisances, ['r'])
        with pytest.raises(ValueError, match='missing_index not a RooCategory'):
            saved_outputs(w, dict(save_specified_index=['missing_index']), nuisances, ['r'])
        assert saved_outputs(w, {}, nuisances, ['r']) == ({}, {})
        # --expectSignal sets r for the Asimov generation, over --setParameters.
        w.var('r').setVal(.3)
        apply_expect_signal(w, 1.5)
        assert w.var('r').getVal() == 1.5
        with pytest.raises(ValueError, match='outside the range of r'):
            apply_expect_signal(w, 1e9)


def test_the_importer_applies_the_data_policy_with_the_workspace_parameters(counting_path, tmp_path):
    # The request checks the policy by name; the importer checks it again with the workspace's parameters.
    blind = dict(name='data_obs', kind='observed', analysis='blind')
    code, output, _ = import_stage(tmp_path/'blind', counting_path, dataset=blind)
    assert code and 'prohibited for this blind analysis' in output
    unblinded = dict(name='data_obs', kind='observed', analysis='unblinded')
    code, output, preparation = import_stage(tmp_path/'unblinded', counting_path, dataset=unblinded)
    assert code == 0, output[-2000:]
