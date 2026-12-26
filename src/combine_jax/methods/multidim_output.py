"""MultiDimFit TTrees read by unmodified dhi scan and impacts loaders."""
from pathlib import Path


def drop_inactive_poi(rows, poi, parameter):
    """Combine's --saveInactivePOI 0: the impact rows of a parameter other than the POI have no POI branch."""
    if parameter == poi:
        return rows
    return [dict(row, parameters={n: v for n, v in row['parameters'].items() if n != poi}) for row in rows]


def impact_file_name(parameter, *, poi, name='Test', mass=125., seed=123456):
    """The file combineTool's Impacts step writes and its collect step reads for ``parameter``.

    The POI's interval is the initial fit (``-n _initialFit_NAME --algo singles``),
    every other parameter's is ``-n _paramFit_NAME_PARAM --algo impact``. As
    Combine, the seed enters the name only when it is not the default 123456.
    """
    if '/' in parameter or '\\' in parameter or '/' in name or '\\' in name:
        raise ValueError('Invalid impact parameter or output name')
    stem = '_initialFit_'+name if parameter == poi else f'_paramFit_{name}_{parameter}'
    seed_name = f'{seed}.' if seed != 123456 else ''
    return f'higgsCombine{stem}.MultiDimFit.mH{mass:g}.{seed_name}root'


# --jax-save-fit-records: the branch of each field of a row's ``fit`` (``multidim.fit_summary``).
FIT_BRANCHES = dict(jaxFitStatus=('status', 'int32'), jaxFitIterations=('iterations', 'int32'),
                    jaxFitEDM=('edm', 'float64'), jaxFitSeconds=('seconds', 'float32'),
                    jaxFitAttempts=('attempts', 'int32'))


def write_multidim_tree(path, rows, *, mass=125., seed=0, wall_seconds=0., toy=0):
    """``toy`` is the iToy branch: -1 for -t -1, as Combine, else 0. A row's
    ``indices`` (--saveSpecifiedIndex) are int branches after the parameters, its ``tracked``
    values (--trackParameters) branches trackedParam_<name>; its own ``toy`` (-t N) replaces ``toy``.
    Rows with a ``fit`` (--jax-save-fit-records) add the branches of FIT_BRANCHES."""
    import numpy as np
    import uproot
    if not rows or rows[0]['quantile'] != -1 or rows[0]['deltaNLL'] != 0:
        raise ValueError('First row must be the global best fit')
    names = tuple(rows[0]['parameters'])
    categories = tuple(rows[0].get('indices', {}))
    tracked = tuple(rows[0].get('tracked', {}))
    fields = dict(limit='float64', limitErr='float64', mh='float64',
        syst='int32', iToy='int32', iSeed='int32', iChannel='int32',
        t_cpu='float32', t_real='float32', quantileExpected='float32',
        deltaNLL='float32', nll0='float64', nll='float64')
    if (set(names) | set(categories)) & set(fields) or set(names) & set(categories):
        raise ValueError('Parameter name collides with standard Combine output branch')
    fields.update({name: 'float32' for name in names})
    fields.update({name: 'int32' for name in categories})
    fields.update({'trackedParam_'+name: 'float64' for name in tracked})
    fitted = all('fit' in row for row in rows)
    if fitted:
        if set(FIT_BRANCHES) & set(fields):
            raise ValueError('Parameter name collides with a fit record branch')
        fields.update({branch: kind for branch, (_, kind) in FIT_BRANCHES.items()})
    count = len(rows)
    arrays = {n: np.zeros(count, dtype=d) for n, d in fields.items()}
    for i, row in enumerate(rows):
        if set(row['parameters']) != set(names) or set(row.get('indices', {})) != set(categories):
            raise ValueError('Inconsistent output parameters')
        for name, value in {**row['parameters'], **row.get('indices', {})}.items():
            arrays[name][i] = value
        for name in ('deltaNLL', 'nll0', 'nll'):
            arrays[name][i] = row[name]
        arrays['quantileExpected'][i] = row['quantile']
        for name in tracked:
            arrays['trackedParam_'+name][i] = row['tracked'][name]
        arrays['iToy'][i] = row.get('toy', toy)
        if fitted:
            for branch, (key, _) in FIT_BRANCHES.items():
                arrays[branch][i] = row['fit'][key]
    if any(not np.isfinite(a).all() for n, a in arrays.items() if n != 'jaxFitEDM'):
        raise ValueError('Nonfinite MultiDimFit output')
    arrays['mh'][:] = mass
    arrays['iSeed'][:] = seed
    arrays['syst'][:] = 1
    arrays['t_real'][:] = wall_seconds
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with uproot.recreate(temporary) as handle:
        handle.mktree('limit', fields).extend(arrays)
    temporary.replace(path)


def write_test_statistic_tree(path, rows, *, mass=125., seed=0, wall_seconds=0.):
    """GoodnessOfFit's limit tree: the test statistic in ``limit``, one entry per dataset (iToy)."""
    import numpy as np
    import uproot
    if not rows or any(not np.isfinite(row['limit']) for row in rows):
        raise ValueError('Nonfinite or missing test statistic')
    count, tracked = len(rows), tuple(rows[0].get('tracked', {}))
    arrays = dict(limit=np.array([row['limit'] for row in rows], dtype='float64'), limitErr=np.zeros(count),
        mh=np.full(count, mass, dtype='float64'), syst=np.ones(count, dtype='int32'),
        iToy=np.array([row['toy'] for row in rows], dtype='int32'), iSeed=np.full(count, seed, dtype='int32'),
        iChannel=np.zeros(count, dtype='int32'), t_cpu=np.zeros(count, dtype='float32'),
        t_real=np.full(count, wall_seconds, dtype='float32'), quantileExpected=np.full(count, -1., dtype='float32'),
        **{'trackedParam_'+n: np.array([row['tracked'][n] for row in rows], dtype='float64') for n in tracked})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with uproot.recreate(temporary) as handle:
        handle.mktree('limit', {n: a.dtype for n, a in arrays.items()}).extend(arrays)
    temporary.replace(path)
