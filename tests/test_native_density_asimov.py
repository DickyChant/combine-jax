"""Native Combine without the createHistogram fix (#1345): the pre-fit Asimov of variable-width channels.

The pip Combine 11.0.0 on ROOT 6.40 lacks the fix, as CMSSW Combine v11.1.0 on ROOT 6.36 does.
"""
import array
import subprocess

import pytest

from combine_jax.runtime.native_asimov import createhistogram_probe, density_asimov, variable_width_channels

EDGES = (0., 1., 2., 4., 6., 10.)
SHAPES = dict(signal=(1., 3., 5., 2., 1.), background=(30., 25., 30., 20., 15.),
              background_shapeUp=(28., 24., 31., 22., 17.), background_shapeDown=(32., 26., 29., 18., 13.),
              data_obs=(31., 29., 36., 22., 16.))


def histogram_card(root, directory, systematic=''):
    """RooDataHist shapes on the variable-width axis EDGES; with a shape systematic, vertical morphing."""
    directory.mkdir()
    workspace = root.RooWorkspace('w')
    observable = root.RooRealVar('obs', '', 0., 10.)
    observable.setBinning(root.RooBinning(len(EDGES)-1, array.array('d', EDGES)))
    for name, values in SHAPES.items():
        histogram = root.TH1D('h_'+name, '', len(EDGES)-1, array.array('d', EDGES))
        for i, value in enumerate(values, 1):
            histogram.SetBinContent(i, value)
        getattr(workspace, 'import')(root.RooDataHist(name, '', root.RooArgList(observable), histogram))
    workspace.writeToFile(str(directory/'shapes.root'))
    (directory/'card.txt').write_text('imax 1\njmax 1\nkmax *\n'
        'shapes * vb shapes.root w:$PROCESS w:$PROCESS_$SYSTEMATIC\n'
        'bin vb\nobservation -1\nbin vb vb\nprocess signal background\nprocess 0 1\nrate 12 120\n'
        'lumi lnN 1.025 1.025\n'+systematic)
    subprocess.run(['text2workspace.py', 'card.txt', '-o', 'workspace.root'], cwd=directory, check=True,
                   capture_output=True)
    return directory/'workspace.root'


def test_variable_width_rows_take_the_createhistogram_fix(root, tmp_path):
    if not root.gInterpreter.Declare('#include "HiggsAnalysis/CombinedLimit/interface/AsimovUtils.h"'):
        pytest.fail('Cannot load Combine Asimov declarations')
    handle = root.TFile.Open(str(histogram_card(root, tmp_path/'histogram')))
    mc = handle.Get('w').obj('ModelConfig')
    channels = variable_width_channels(mc)
    assert channels == {'vb': ['obs']}
    data = root.asimovutils.asimovDatasetNominal(mc, 1., -1)
    corrected, report = density_asimov(root, mc, data, channels)
    rows = []
    for i in range(corrected.numEntries()):
        row = corrected.get(i)
        rows.append((row.find('obs').getVal(), corrected.weight()))
    # The expected yields, signal plus background, at the bin centers: v10.3.3's and #1345's Asimov.
    assert rows == [(.5, 31.), (1.5, 28.), (3., 35.), (5., 22.), (8., 16.)]
    record = report['vb']
    assert record['rows'] == 5 and record['corrected_sum_weights'] == 132.
    assert record['native_sum_weights'] == pytest.approx(132., rel=1e-12)
    handle.Close()


def test_vertical_morphing_on_variable_widths_is_refused(root, tmp_path, counting_path):
    handle = root.TFile.Open(str(histogram_card(root, tmp_path/'morph', 'shape shape - 1\n')))
    with pytest.raises(NotImplementedError, match='FastVerticalInterpHistPdf2 .* variable-width axis obs'):
        variable_width_channels(handle.Get('w').obj('ModelConfig'))
    handle.Close()
    handle = root.TFile.Open(str(counting_path))
    assert variable_width_channels(handle.Get('w').obj('ModelConfig')) == {}
    handle.Close()


def test_a_build_whose_morphing_has_the_fix_keeps_its_templates(root, tmp_path):
    # Only the pre-fit Asimov is corrected; vertical morphing on the variable-width axis is kept.
    handle = root.TFile.Open(str(histogram_card(root, tmp_path/'morph', 'shape shape - 1\n')))
    assert variable_width_channels(handle.Get('w').obj('ModelConfig'), refuse_morphing=False) == {'vb': ['obs']}
    handle.Close()


def test_the_createhistogram_probe_asks_the_library(root):
    # The library is asked, not its version. The test wheel (Combine 11.0.0 on ROOT 6.40) lacks #1345:
    # both code paths apply the bin volume twice. Measured with the same probe: CMSSW_17_0_0 with Combine
    # v11.1.0 also gives 4 and 4; with v11.1.0 plus the fix's src changes, and the 11.1.0.post1 wheel, 1 and 1.
    import cms_combine
    from combine_jax.runtime.native_library import PIP_NATIVE
    twice = cms_combine.__version__ not in PIP_NATIVE
    ratio = 4. if twice else 1.
    assert createhistogram_probe(root) == dict(asimov_width_ratio=ratio, asimov_bin_volume_twice=twice,
                                               morphing_width_ratio=ratio, morphing_bin_volume_twice=twice)
