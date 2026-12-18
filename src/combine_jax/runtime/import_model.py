"""Isolated pip ROOT import of the dataset the native stage prepared (generated Asimov or selected).

AsymptoticLimits imports up to two, by the native stage's recorded phase: the observed data and the
background Asimov, pre-fit or post-fit (with its fitted global observables).
"""
import json
import os
from pathlib import Path
import resource
import sys
import time

from .native_library import IMPORTER


def verify_discrete_penalties(choices,native_discrete):
    if not native_discrete:
        raise ValueError('Discrete profiling requires native-v10 category and penalty metadata')
    for pdf,choice in choices.items():
        native=native_discrete[pdf]
        if choice['category']!=native['category'] or choice['index']!=native['initial_index']:
            raise ValueError('Native/imported discrete category mismatch: '+pdf)
        penalties=choice.get('corrections',[choice['correction']])
        expected=([a['correction'] for a in native['alternatives']] if choice.get('profiled')
            else [native['alternatives'][native['initial_index']]['correction']])
        if list(penalties)!=expected:
            raise ValueError('Native/imported stored discrete penalties differ: '+pdf)


def native_conventions(root_version):
    """(RooCBShape convention, analytic-profile bounds policy) of the native reference's ROOT.

    Its RooCBShape formula, and what RooRealVar::setVal does with an analytic
    Barlow-Beeston solution outside its bounds: ROOT 6.30 and 6.36 clip it, 6.40 throws.
    CMSSW runtime: v10.3.3 on ROOT 6.30 or v11.1.0 on ROOT 6.36; pip mode: the
    higgs-combine-tool wheel on ROOT 6.40.
    """
    conventions = {'6.30': ('root630', 'clip'), '6.36': ('root636', 'clip'),
                   '6.40': ('root640', 'reject')}.get(root_version[:4])
    if conventions is None:
        raise RuntimeError('Native reference must be ROOT 6.30, 6.36 or 6.40; got '+root_version)
    return conventions


def check_importer(importer, native):
    """The importer's Combine reads the native release's workspace: same minor release or later.

    Class layouts change between minor releases: the 11.0 library reads the
    RooBernsteinFast<N> of a v11.1 workspace with empty object names.
    """
    def release(text):
        return tuple(int(part) for part in text.split('.')[:2])
    if release(importer) < release(native):
        raise RuntimeError('A workspace written by native Combine '+native+' needs an importer with Combine '
                           +'.'.join(native.split('.')[:2])+' or later; this runtime imports with higgs-combine-tool '
                           +importer+'. Rebuild the runtime with scripts/setup_runtime.py.')


def main(request_path, generation_path, directory):
    if os.environ.get('JAX_PLATFORMS') != 'cpu':
        raise RuntimeError('ROOT import requires CPU JAX')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stack = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (stack[1], stack[1]))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    import jax
    if not jax.config.x64_enabled or any(d.platform != 'cpu' for d in jax.devices()):
        raise RuntimeError('Importer requires float64 CPU JAX')
    from ..root_io import combine_version, load_caching_nll, open_workspace
    from ..tensor.model import from_workspace
    from ..dataset_identity import workspace_dataset_identity
    from ..methods.workspace import digest
    from .native_asimov import same_sum
    config = json.loads(Path(request_path).read_text())
    generation = json.loads(Path(generation_path).read_text())
    multidim = config.get('method') == 'MultiDimFit'
    phase = generation.get('phase', 'prefit')
    observed, postfit = phase == 'observed', phase == 'postfit'
    selected = config.get('dataset') is not None or observed
    assert generation['status'] == ('selected_dataset' if selected else
                                    'generated_nominal_asimov' if multidim
                                    else 'generated_postfit_asimov' if postfit
                                    else 'generated_background_asimov')
    assert generation['config'] == config
    if not multidim:
        assert generation['signal_strength'] == 0.
    assert digest(generation['workspace']) == generation['workspace_sha256']
    root = load_caching_nll()
    importer = combine_version()
    # Pip ROOT 6.40 with its Combine, or, in a CMSSW environment, the native stack itself.
    if ((root.gROOT.GetVersion() != '6.40.00' or importer not in IMPORTER)
            and (importer, root.gROOT.GetVersion()) != (generation['combine_version'], generation['root_version'])):
        raise RuntimeError('Importer must use pip Combine '+', '.join(IMPORTER)+' / ROOT 6.40.00, or the native stack')
    check_importer(importer, generation['combine_version'])
    cbshape, bounds = native_conventions(generation['root_version'])
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with open_workspace(generation['workspace']) as workspace:
        name = generation['dataset']['name']
        identity = workspace_dataset_identity(workspace, name)
        data = workspace.data(name)
        assert data.numEntries() == generation['dataset']['entries']
        assert same_sum(data.sumEntries(), generation['dataset']['sum_weights'])
        model = from_workspace(workspace, config['datacard'], data=name, template_convention='v10_density',
            fit_policy='combine_v11_default' if multidim else 'workspace',
            cbshape_convention=cbshape, profile_bounds_policy=bounds,
            optimize_bounds=config.get('optimize_bounds', True),
            discrete_policy='profile' if config['discrete_policy']=='profile' else 'fixed',
            discrete_profile_mode=config.get('discrete_profile_mode', 'independent'))
    assert model.metadata['provenance']['dataset']['identity'] == identity
    choices = model.metadata['provenance']['discrete_choices']
    if choices and config['discrete_policy'] == 'reject':
        raise NotImplementedError('RooMultiPdf requires explicit --discrete-policy profile or fixed')
    if config.get('save_workspace') and any(c.get('profiled') for c in choices.values()):
        raise NotImplementedError('--saveWorkspace does not yet record profiled RooMultiPdf choices: freeze the '
                                  'indices or pass --discrete-policy fixed')
    if choices and config['discrete_policy']=='profile':
        verify_discrete_penalties(choices,generation.get('discrete'))
    model.metadata['multidim_asimov' if multidim else 'asymptotic_data' if observed else 'asymptotic_asimov'] = dict(
        poi=config['poi'], signal_strength=generation['signal_strength'],
        mode='observed' if observed else 'selected' if selected else
             'conditional_background_fit' if postfit else 'prefit',
        selected_dataset=config.get('dataset'), snapshot=config.get('snapshot'),
        dataset=name, dataset_identity=identity, source_workspace_sha256=generation['source_workspace_sha256'],
        native_asimov_workspace_sha256=generation['workspace_sha256'],
        globals=generation['globals'], root_version=generation['root_version'],
        combine_version=generation['combine_version'],
        template_convention='v10_density', native_generation=not selected,
        cbshape_convention=cbshape, profile_bounds_policy=bounds,
        fit_bounds_policy=('optimize_bounds_multidimfit' if config.get('optimize_bounds', True)
                           else 'stored_ranges_multidimfit') if multidim else 'workspace_ranges_asymptotic',
        conditional_fit=generation.get('background_fit'),
        discrete_policy=config['discrete_policy'] if choices else 'profile',
        fixed_discrete_choices=choices if config['discrete_policy']=='fixed' else {},
        native_discrete=generation.get('discrete',{}), native_deviation=generation.get('native_deviation'))
    model.save(directory/'model')
    report = dict(status='imported_observed_data' if observed else 'imported_selected_dataset' if selected else
        'imported_nominal_asimov' if multidim else 'imported_postfit_asimov' if postfit
        else 'imported_background_asimov',
        model=str(directory/'model'),
        model_sha256={n: digest(directory/'model'/n) for n in ('model.json','arrays.npz')},
        dataset=dict(name=name, identity=identity), generation=generation,
        import_root_version=root.gROOT.GetVersion(), import_combine_version=importer,
        template_convention='v10_density', channels=len(model.metadata['channel_names']),
        parameters=len(model.metadata['parameter_names']), array_bytes=sum(a.nbytes for a in model.arrays.values()),
        import_seconds=time.perf_counter()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (directory/'preparation.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
