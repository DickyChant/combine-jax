"""Framework-free provenance and resource sampling for tensor benchmark workers."""
import ctypes as C
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import threading
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clean(value):
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not (-float('inf') < value < float('inf')):
        return None
    return value


def save_json(path, report):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(report), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def provenance():
    return dict(started_utc=datetime.now(timezone.utc).isoformat(), host=platform.node(),
        workdir=str(Path.cwd()), cpu_affinity=sorted(os.sched_getaffinity(0)),
        cpu_model=next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')),
        environment={k: os.environ.get(k) for k in ('COMBINE_JAX_LCG_VIEW', 'CUDA_VISIBLE_DEVICES',
            'JAX_PLATFORMS', 'JAX_ENABLE_X64', 'XLA_FLAGS', 'XLA_PYTHON_CLIENT_PREALLOCATE',
            'XLA_PYTHON_CLIENT_ALLOCATOR', 'XLA_CLIENT_MEM_FRACTION', 'XLA_PYTHON_CLIENT_MEM_FRACTION',
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
        sources={str(p): sha(p) for p in sorted(Path('src/combine_jax/tensor').glob('*.py'))},
        common_script_sha256=sha(__file__))


def assigned_gpu_uuid(visible, candidates):
    """CUDA/Condor accepts UUID prefixes; NVML requires the complete UUID."""
    if not visible.startswith('GPU-'):
        raise ValueError(f'Expected a full-device GPU UUID or prefix: {visible!r}')
    matches = [uuid for uuid in candidates if uuid.startswith(visible)]
    if len(matches) != 1:
        raise RuntimeError(f'GPU assignment {visible!r} matches {len(matches)} physical devices')
    return matches[0]


# Share the tested public sampler; keep benchmark source-provenance formatting.
from combine_jax.runtime.resources import Resources
