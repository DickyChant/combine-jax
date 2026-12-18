"""Standard Combine AsymptoticLimits output, without loading a second ROOT stack."""
import math
from pathlib import Path

from .asymptotic import QUANTILES, expected_nll_crossing


def audit_crossings(result):
    """Never publish a geometric midpoint without an evaluated crossing bracket."""
    rows = []
    for q, value, reason in zip(result['quantiles'], result['limits'],
                                result['crossing_reasons'], strict=True):
        trace = [row for row in result['trace'] if row['quantile'] == q]
        target = expected_nll_crossing(q, result['confidence_level'])
        deltas = [row['delta_nll'] for row in trace]
        bracketed = bool(deltas) and min(deltas) <= target <= max(deltas)
        accuracy = .05 * result['options']['minimizer_tolerance']
        nll_match = any(row['mu'] == value and abs(row['delta_nll']-target) < accuracy
                        for row in trace)
        resolved = (math.isfinite(value) and value >= 0 and
                    ((reason == 'nll_accuracy' and nll_match) or bracketed))
        rows.append(dict(quantile=q, limit=float(value) if resolved else None,
            status='resolved' if resolved else 'unresolved_crossing',
            crossing_reason=reason, evaluated_bracket=bracketed,
            nll_accuracy_passed=nll_match, target_delta_nll=target,
            diagnostic_candidate=float(value)))
    return rows


OBSERVED_QUANTILE = -1.


def write_limit_tree(path, rows, *, mass=125., seed=0, wall_seconds=0., toy=0):
    """Write a TTree (not an RNTuple) compatible with dhi's unchanged loader.

    The rows are ordered as native Combine: the five expected quantiles (--run
    both, expected, blind), then the observed row, quantileExpected -1 (--run
    both, observed), whose limitErr is the search's half-width. Unresolved
    expected rows are NaN, with reasons in the required caller's JSON sidecar;
    the expected rows' limitErr is NaN.
    ``toy`` is the iToy branch: -1 for -t -1, as Combine, else 0.
    """
    import numpy as np
    import uproot
    quantiles = tuple(row['quantile'] for row in rows)
    if quantiles not in (QUANTILES, QUANTILES+(OBSERVED_QUANTILE,), (OBSERVED_QUANTILE,)):
        raise ValueError('The five expected quantiles, then optionally the observed row, are required')
    count = len(rows)
    path = Path(path)
    fields = dict(limit='float64', limitErr='float64', mh='float64',
        syst='int32', iToy='int32', iSeed='int32', iChannel='int32',
        t_cpu='float32', t_real='float32', quantileExpected='float32')
    arrays = {name: np.zeros(count, dtype=dtype) for name, dtype in fields.items()}
    arrays.update(limit=np.array([r['limit'] if r['limit'] is not None else np.nan for r in rows]),
        limitErr=np.array([r['limit_error'] if r['quantile'] == OBSERVED_QUANTILE else np.nan for r in rows]),
        mh=np.full(count, float(mass)),
        syst=np.ones(count, dtype=np.int32), iSeed=np.full(count, seed, dtype=np.int32),
        iToy=np.full(count, toy, dtype=np.int32),
        t_real=np.full(count, wall_seconds, dtype=np.float32),
        quantileExpected=np.array(quantiles, dtype=np.float32))
    temporary = path.with_name(path.name+'.tmp')
    path.parent.mkdir(parents=True, exist_ok=True)
    with uproot.recreate(temporary) as handle:
        handle.mktree('limit', fields).extend(arrays)
    temporary.replace(path)
