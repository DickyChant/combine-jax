"""A failed gate must retain the values needed to diagnose its failure."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('capture_benchmark', scripts / 'benchmark_tensor.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nonfinite_capture_survives_failed_acceptance(tmp_path, benchmark):
    output = tmp_path / 'failed.npz'
    capture = dict(parameter_names=np.array(['a', 'b']),
                   points=np.array([[0., 1.], [1., 2.]]), values=np.array([3., np.nan]),
                   gradients=np.array([[1., 2.], [np.inf, -np.inf]]))
    report = {}
    with pytest.raises(ValueError, match='Nonfinite numeric capture saved'):
        benchmark.save_numeric_capture(output, capture, report, require_finite=True)
    with np.load(output) as arrays:
        for name, values in capture.items():
            np.testing.assert_array_equal(arrays[name], values)
    assert report['arrays_sha256'] == benchmark.sha(output)
    assert report['nonfinite_capture'] == {
        'values': {'count': 1, 'first_indices': [[1]]},
        'gradients': {'count': 2, 'first_indices': [[1, 0], [1, 1]]}}


def test_valid_capture_remains_unmodified(tmp_path, benchmark):
    output = tmp_path / 'passed.npz'; report = {}
    capture = dict(parameter_names=np.array(['a']), values=np.array([1.]))
    benchmark.save_numeric_capture(output, capture, report, require_finite=True)
    assert 'nonfinite_capture' not in report
    assert report['arrays_sha256'] == benchmark.sha(output)
