"""Fits with the optional PyTorch likelihood (experimental).

``torch.optim.LBFGS`` with a strong-Wolfe line search minimizes the NLL from
``make_torch_function`` in Minuit's internal coordinates: a sine for
parameters with two bounds, a square root for one bound, and the imported
scale for unbounded parameters. After each L-BFGS round the fit computes the
EDM, g^T H^-1 g / 2, with the exact autograd Hessian H, and stops below the
tolerance. That is the check Minuit strategy 1 makes after Migrad; the default
tolerance is Combine's, 0.002 * 0.1 * 0.5 = 1e-4. The covariance is the
inverse of the exact Hessian of the NLL in the physical free parameters.

Each Hessian takes one backward pass per free parameter, so this suits models
with up to a few hundred free parameters. The JAX fits remain the reference.
"""
import time

import numpy as np

from .parameter_info import fit_coordinates, model_parameter_info

EDM_TOLERANCE = .002*.1*.5
TWO_SIDED, LOWER, UPPER, UNBOUNDED = 0, 1, 2, 3
STATUS = {0: 'converged', 1: 'EDM above tolerance after the last round', 2: 'Hessian not positive definite',
          3: 'nonfinite NLL or gradient'}


def bound_kinds(lower, upper):
    """Minuit's transform for each parameter, from which bounds are finite."""
    low, high = np.isfinite(lower), np.isfinite(upper)
    return np.select([low & high, low, high], [TWO_SIDED, LOWER, UPPER], UNBOUNDED)


def to_internal(x, lower, upper, reference, scale):
    """Minuit's internal coordinates of physical values ``x``."""
    kinds = bound_kinds(lower, upper)
    with np.errstate(invalid='ignore', divide='ignore'):
        two = np.arcsin(np.clip(2*(x-lower)/(upper-lower)-1, -1., 1.))
        low = np.sqrt(np.maximum((x-lower+1)**2-1, 0.))
        high = np.sqrt(np.maximum((upper-x+1)**2-1, 0.))
    return np.select([kinds == TWO_SIDED, kinds == LOWER, kinds == UPPER], [two, low, high], (x-reference)/scale)


def make_external(lower, upper, reference, scale, *, device='cpu'):
    """Return the differentiable map from internal coordinates to physical values."""
    import torch
    kinds = bound_kinds(lower, upper)

    def tensor(values):
        return torch.as_tensor(np.asarray(values, dtype=np.float64), device=device)
    # Every branch is evaluated, so the unused ones get finite stand-ins:
    # an infinite bound would turn their zero gradients into NaN.
    low = tensor(np.where(np.isfinite(lower), lower, 0.))
    high = tensor(np.where(np.isfinite(upper), upper, 0.))
    span = tensor(np.where(kinds == TWO_SIDED, np.asarray(upper)-np.asarray(lower), 1.))
    kinds, reference, scale = tensor(kinds), tensor(reference), tensor(scale)

    def external(u):
        root = torch.sqrt(u*u+1)
        return torch.where(kinds == TWO_SIDED, low+span/2*(torch.sin(u)+1),
               torch.where(kinds == LOWER, low-1+root,
               torch.where(kinds == UPPER, high+1-root, reference+scale*u)))
    return external


def torch_fit(model, *, fixed=None, initial=None, tolerance=EDM_TOLERANCE, max_rounds=20, max_iterations=200,
              history_size=100, covariance=True, device='cpu', function=None, arrays=None):
    """Minimize the model NLL with PyTorch L-BFGS; return values, errors and fit status.

    ``fixed`` maps parameter names to values, as Combine's --setParameters with
    --freezeParameters. ``function`` and ``arrays`` default to the model's
    PyTorch NLL and buffers on ``device``.
    """
    import torch
    from .torch_backend import make_torch_function, to_torch_arrays
    started = time.perf_counter()
    info = model_parameter_info(model)
    names = list(info.metadata['names'])
    c = fit_coordinates(info, initial=initial, fixed=fixed)
    free = np.asarray(c['free_indices'], dtype=np.int64)
    function = make_torch_function(model) if function is None else function
    arrays = to_torch_arrays(model, device=device) if arrays is None else arrays
    reference = torch.as_tensor(c['reference'], dtype=torch.float64, device=device)
    free_t = torch.as_tensor(free, device=device)
    lower, upper = c['physical_lower'], c['physical_upper']
    external = make_external(lower, upper, c['reference'][free], c['scale'], device=device)
    evaluations = [0]

    def physical(x_free):
        return function(torch.index_copy(reference, 0, free_t, x_free), arrays)

    def objective(u):
        evaluations[0] += 1
        return physical(external(u))

    u0 = to_internal(c['reference'][free], lower, upper, c['reference'][free], c['scale'])
    u = torch.as_tensor(u0, dtype=torch.float64, device=device).clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([u], lr=1., max_iter=max_iterations, tolerance_grad=1e-10, tolerance_change=1e-12,
                                  history_size=history_size, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        value = objective(u)
        value.backward()
        return value

    def edm():
        point = u.detach().clone().requires_grad_(True)
        value = objective(point)
        gradient = torch.autograd.grad(value, point)[0]
        value = value.detach()
        hessian = torch.autograd.functional.hessian(objective, point.detach())
        factor, failed = torch.linalg.cholesky_ex(hessian)
        if not (torch.isfinite(value) and torch.isfinite(gradient).all()):
            return float(value), np.inf, 3
        if int(failed):
            return float(value), np.inf, 2
        step = torch.cholesky_solve(gradient[:, None], factor)[:, 0]
        return float(value), float(.5*gradient@step), 0

    rounds, status, distance = 0, 1, np.inf
    if len(free):
        for rounds in range(1, max_rounds+1):
            optimizer.step(closure)
            value, distance, status = edm()
            if status == 0 and distance < tolerance:
                break
            status = status or 1
    else:
        value, distance, status = float(physical(reference[free_t])), 0., 0
    with torch.no_grad():
        x_free = external(u.detach())
        values = torch.index_copy(reference, 0, free_t, x_free).cpu().numpy()
    result = dict(names=names, values=values, nll=value, edm=distance, status=status, message=STATUS[status],
                  rounds=rounds, free_names=[names[i] for i in free], fixed=dict(c['fixed']),
                  iterations=int(optimizer.state[u].get('n_iter', 0)) if len(free) else 0,
                  evaluations=evaluations[0], tolerance=tolerance, device=str(device), errors=np.zeros(len(names)))
    if covariance and len(free):
        hessian = torch.autograd.functional.hessian(physical, x_free)
        factor, failed = torch.linalg.cholesky_ex(hessian)
        if int(failed):
            result.update(status=2, message=STATUS[2])
        else:
            matrix = torch.cholesky_inverse(factor).cpu().numpy()
            result['covariance'] = matrix
            result['errors'][free] = np.sqrt(np.diag(matrix))
    result['seconds'] = time.perf_counter()-started
    return result
