"""I3: planted-similarity controlled benchmark (the manuscript's synthetic instance)."""
import numpy as np, json, time, sys
from core import viji, extragradient
from problems import PlantedSimilarity

T = 80
REAL = 15
BETAS = [0.02, 0.08, 0.2, 0.4, 0.8]
TOLS = [3e-2, 1e-4]
res = []


def first_at(h, tol):
    for r in h:
        if r['nres'] <= tol:
            return r
    return None


def rec_of(P, tag, beta, real, name, hh, secs, keep_trace=False):
    Q = sum(x.get('q', 0) for x in hh)
    d = dict(tag=tag, beta=beta, real=real, p=P.p, method=name,
             nres_end=hh[-1]['nres'], T_end=len(hh), scal_end=hh[-1]['scal'],
             sync_end=hh[-1]['sync'], Q_end=Q, nJ_end=hh[-1]['nJ'],
             inner_ok=float(np.mean([x.get('inner_ok', True) for x in hh])),
             forced=int(sum(x.get('forced', 0) for x in hh)), secs=secs)
    for tol in TOLS:
        r = first_at(hh, tol)
        key = f'{tol:g}'
        d['T_' + key] = (r['k'] + 1) if r else None
        d['scal_' + key] = r['scal'] if r else None
        d['sync_' + key] = r['sync'] if r else None
        d['jvp_' + key] = r['nJVP'] if r else None
    rr = [x['ratio0'] for x in hh if x.get('ratio0', float('nan')) == x.get('ratio0', float('nan'))]
    d['ratio0_med'] = float(np.median(rr)) if rr else None
    d['q_series'] = [x.get('q', 0) for x in hh]
    if keep_trace:
        d['trace'] = [dict(k=x['k'], nres=x['nres'], scal=x['scal'], sync=x['sync'],
                           q=x.get('q', 0), nJVP=x.get('nJVP', 0)) for x in hh]
    # instance-dependent bound check (Theorem on the JVP budget)
    d['bound_checks'] = [dict(k=x['k'], q=x['q'], fails=x['fails'],
                              H_fro=x.get('H_fro'), H_op=x.get('H_op'),
                              e_op=x.get('e_op'), e_dir=x.get('e_dir'), nsk=x['nsk'])
                         for x in hh if 'H_fro' in x]
    return d


CFG = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
       ('local', {}), ('damped', {}),
       ('cold', dict(model_delta='envelope')), ('hybrid', dict(model_delta='envelope')),
       ('cold-self', dict(model_delta='self')), ('hybrid-self', dict(model_delta='self'))]

# --------------------------------------------------------------- similarity sweep
for beta in BETAS:
    for real in range(REAL):
        P = PlantedSimilarity(p=18, M=8, beta=beta, seed=100 + real)
        for name, kw in CFG:
            mode = name.split('-')[0]
            t0 = time.time()
            hh = viji(P, mode, T, P.L1, beta=P.beta, Gamma=P.beta, mem=8,
                      diag_every=(1 if (mode in ('cold', 'hybrid') and real < 5) else 0), **kw)
            res.append(rec_of(P, 'sweep', beta, real, name, hh, time.time() - t0,
                              keep_trace=(real == 0)))
        if beta == BETAS[0]:                       # F, hence EG, does not depend on beta
            t0 = time.time()
            eg = extragradient(P, 60000, 1.0 / P.L0_hint(), tol=min(TOLS), every=1)
            res.append(rec_of(P, 'sweep', None, real, 'extragradient', eg,
                              time.time() - t0, keep_trace=(real == 0)))
        print(f'beta={beta} real={real} done', flush=True)
    json.dump(res, open('res_i3.json', 'w'))

# --------------------------------------------------------------- dimension sweep
for p in [18, 40, 80, 160]:
    for real in range(5):
        P = PlantedSimilarity(p=p, M=8, beta=0.2, seed=300 + real)
        for name, kw in [('exact', dict(refresh=1)),
                         ('cold', dict(model_delta='envelope')),
                         ('hybrid', dict(model_delta='envelope')),
                         ('hybrid-self', dict(model_delta='self'))]:
            mode = name.split('-')[0]
            t0 = time.time()
            hh = viji(P, mode, 40, P.L1, beta=P.beta, Gamma=P.beta, mem=8, **kw)
            res.append(rec_of(P, 'dim', 0.2, real, name, hh, time.time() - t0))
        print(f'p={p} real={real} done', flush=True)
    json.dump(res, open('res_i3.json', 'w'))

json.dump(res, open('res_i3.json', 'w'))
print('done')
