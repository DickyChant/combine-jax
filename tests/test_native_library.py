"""The native Combine library binding shared by the native stages."""
import types

import pytest

from combine_jax.runtime.native_library import digest, load_library


def fake_root(version, loaded):
    return types.SimpleNamespace(gROOT=types.SimpleNamespace(GetVersion=lambda: version),
                                 gSystem=types.SimpleNamespace(Load=lambda path: loaded.append(path) or 0))


@pytest.mark.parametrize('version,root', [('10.3.3', '6.30/07'), ('11.1.0', '6.36/07')])
def test_a_cmssw_release_loads_on_its_root(tmp_path, monkeypatch, version, root):
    library = tmp_path/'lib'/'el9_amd64_gcc13'/'libHiggsAnalysisCombinedLimit.so'
    library.parent.mkdir(parents=True)
    library.write_bytes(b'stand-in library')
    monkeypatch.setenv('CMSSW_BASE', str(tmp_path))
    monkeypatch.setenv('SCRAM_ARCH', 'el9_amd64_gcc13')
    loaded = []
    assert load_library(fake_root(root, loaded), version, 'cmssw', digest(library)) == (library, tmp_path/'src')
    assert loaded == [str(library)]
    other = '6.36/07' if root.startswith('6.30') else '6.30/07'
    with pytest.raises(RuntimeError, match='10.3.3 / ROOT 6.30, 11.1.0 / ROOT 6.36 required; got '+version):
        load_library(fake_root(other, loaded), version, 'cmssw', digest(library))
    with pytest.raises(RuntimeError, match='required; got 11.0.0'):
        load_library(fake_root(root, loaded), '11.0.0', 'cmssw', digest(library))
    with pytest.raises(RuntimeError, match='differs from the runtime reference'):
        load_library(fake_root(root, loaded), version, 'cmssw', digest(library)[::-1])
    assert loaded == [str(library)]


def test_a_cmssw_area_declares_its_combine_release(tmp_path):
    from combine_jax.runtime.native_library import cmssw_combine_version
    assert cmssw_combine_version(tmp_path) is None
    source = tmp_path/'src'/'HiggsAnalysis'/'CombinedLimit'/'bin'/'combine.cpp'
    source.parent.mkdir(parents=True)
    source.write_text('#include "x.h"\nstd::string combineTagString = "v11.1.0";\n')
    assert cmssw_combine_version(tmp_path) == '11.1.0'
