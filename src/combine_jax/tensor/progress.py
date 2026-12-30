"""Throttled optimizer progress records sent from device loops to the host.

Fits stay inside one compiled while loop, so the host cannot see iterations
unless the loop sends them. ``emit`` is called by the optimizer with a small
dict of scalars. It sends nothing unless the record is due, and under ``vmap``
the whole batch is sent as one record of arrays (one callback per update, not
one per lane). Records go to the innermost ``sink`` on the host, or are
appended as JSON lines to ``$COMBINE_JAX_PROGRESS`` when that is set. The
current ``task`` name is attached on the host; it never enters the trace.
Progress is a diagnostic channel only and never changes a fit result.
"""
import contextlib
import json
import os
import threading
import time


# Process-wide, not thread-local: XLA runs host callbacks on its own threads.
_sinks = []
_task = None
_file_lock = threading.Lock()


@contextlib.contextmanager
def sink(function):
    """Deliver records to ``function(record)`` inside this context."""
    _sinks.append(function)
    try:
        yield function
    finally:
        _sinks.remove(function)


@contextlib.contextmanager
def task(name, **fields):
    """Attach ``task=name`` and ``fields`` to records produced in this context."""
    global _task
    previous, _task = _task, dict(fields, task=name)
    try:
        yield
    finally:
        _task = previous


# The time after which the fits of the current task end (``deadline``), on the host's clock.
_deadline = None


@contextlib.contextmanager
def deadline(seconds):
    """The fits compiled with ``time_limit`` that run in this context end, not converged, once
    ``seconds`` have passed (None: no limit)."""
    global _deadline
    previous, _deadline = _deadline, None if seconds is None else time.perf_counter()+seconds
    try:
        yield
    finally:
        _deadline = previous


def _host_expired(_):
    import numpy as np
    return np.asarray(_deadline is not None and time.perf_counter() > _deadline)


def _make_expired():
    import jax
    import jax.numpy as jnp
    from jax.custom_batching import custom_vmap
    from jax.experimental import io_callback
    shape = jax.ShapeDtypeStruct((), jnp.bool_)

    @custom_vmap
    def expired(iteration):
        return io_callback(_host_expired, shape, iteration)

    @expired.def_vmap
    def expired_batched(axis_size, in_batched, iteration):
        # One call for all lanes: they share the task and its deadline.
        answer = io_callback(_host_expired, shape, jnp.max(iteration) if in_batched[0] else iteration)
        return jnp.broadcast_to(answer, (axis_size,)), True
    return expired


_expired = None


def expired(iteration):
    """Whether the host's ``deadline`` has passed (a host call; ``iteration`` only orders it)."""
    global _expired
    require_host()
    if _expired is None:
        _expired = _make_expired()
    return _expired(iteration)


def _write_file(record):
    path = os.environ.get('COMBINE_JAX_PROGRESS')
    if not path:
        return
    if 'parameters' in record:
        record = dict(record, parameters=record['parameters'].tolist())
    with _file_lock, open(path, 'a') as stream:
        stream.write(json.dumps(record)+'\n')


def deliver(record):
    """Host side of ``emit``: convert to plain Python and pass to the sink.

    A ``parameters`` vector (fit-path records) stays a numpy array.
    """
    import numpy as np
    record = {name: np.array(value) if name == 'parameters' else np.asarray(value).tolist()
              for name, value in record.items()}
    record.update(_task or {})
    (_sinks[-1] if _sinks else _write_file)(record)


def fit_finished(record, options):
    """One record per finished fit, sent by the host when the fits themselves send none.

    JAX does not write a program that calls back to the host to its persistent compilation cache, so
    with --jax-cache-dir the fits carry no callback and --show-progress reports each fit as it ends.
    """
    if options.get('progress_every') or not (_sinks or os.environ.get('COMBINE_JAX_PROGRESS')):
        return
    edm = record.get('corrected_estimated_edm')
    deliver(dict(iteration=record['iteration'], value=record['value'], edm=float('nan') if edm is None else edm,
                 max_gradient=float('nan'), tolerance=options['edm_tolerance'], edm_criterion=True, repairs=0,
                 active=False, validating=False, budget=options['max_iterations'], final=True,
                 status=record['status']))


def _make_emit():
    import jax
    import jax.numpy as jnp
    from jax.custom_batching import custom_vmap

    @custom_vmap
    def emit(due, record):
        jax.lax.cond(due, lambda: jax.debug.callback(deliver, record), lambda: None)
        return due

    @emit.def_vmap
    def emit_batched(axis_size, in_batched, due, record):
        # A batched predicate would turn lax.cond into a select and run the
        # callback every iteration. Send the whole batch if any lane is due.
        due_batched, record_batched = in_batched
        if not due_batched:
            due = jnp.broadcast_to(due, (axis_size,))
        record = {name: value if record_batched[name] else
                  jnp.broadcast_to(value, (axis_size,)+jnp.shape(value))
                  for name, value in record.items()}
        jax.lax.cond(jnp.any(due), lambda: jax.debug.callback(deliver, record), lambda: None)
        return due, True
    return emit


_emit = None


def require_host():
    """Fail at trace time, before a fit runs, when no host CPU platform exists.

    Every JAX host callback places its inputs on a CPU device, so
    ``JAX_PLATFORMS=cuda`` alone would crash at the first record.
    """
    import jax
    try:
        jax.local_devices(backend='cpu')
    except RuntimeError as error:
        raise RuntimeError('Fit progress needs the host CPU platform; add cpu to JAX_PLATFORMS '
                           '(for example JAX_PLATFORMS=cuda,cpu)') from error


def emit(due, record):
    """Send ``record`` (a dict of scalars) to the host when ``due`` is true."""
    global _emit
    require_host()
    if _emit is None:
        _emit = _make_emit()
    return _emit(due, record)
