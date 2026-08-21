"""
I1: cubic-regularized bilinear saddle point -- the instance on which the
premise of the method fails.

  run_i1.py <method-list> <out.json>

Every method is run to the same outer horizon T_BUDGET and the first-order
baseline to EG_BUDGET operator reductions; communication is reported at the
first iterate reaching each tolerance in TOLS, and the residual attained at the
horizon is reported alongside.  The first-order step is tuned over EG_GRID, so
the baseline is the only method with a fitted scalar parameter.
"""
import numpy as np, json, sys, time

from core import viji
from problems import CubicBilinear
from constants import tune_eg, EG_GRID

T_BUDGET, EG_BUDGET = 600, 400000
TOLS = [1e-4, 1e-6]          # TOLS[0] is the tolerance the section reports
CFG = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
       ('local', {}), ('damped', {}), ('msec', {}),
       ('cold', dict(model_delta='envelope')), ('hybrid', dict(model_delta='envelope')),
       ('cold-self', dict(model_delta='self')), ('hybrid-self', dict(model_delta='self'))]

P = CubicBilinear(d=50, rho=1e-3, M=8, R=2.0, seed=0)
METHODS = sys.argv[1].split(',') if len(sys.argv) > 1 else \
    ['extragradient'] + [n for n, _ in CFG]
OUT = sys.argv[2] if len(sys.argv) > 2 else 'res_i1.json'
print('I1  p=%d  M=%d  L1=%.3e  D=%.1f  |A|op=%.3f  L_F=%.3f  beta=%.3f'
      % (P.p, P.M, P.L1, P.Z.D, np.linalg.norm(P.A, 2), P.L0_hint(), P.beta), flush=True)

res = [dict(method='params', T_BUDGET=T_BUDGET, EG_BUDGET=EG_BUDGET, TOLS=TOLS,
            p=P.p, M=P.M, L1=P.L1, D=P.Z.D, eta=P.eta_nres, rho=P.rho,
            A_op=float(np.linalg.norm(P.A, 2)), L_F=P.L0_hint(), beta=P.beta,
            EG_GRID=EG_GRID)]


def add(name, hh, secs, extra=None):
    d = dict(method=name, nres_end=hh[-1]['nres'], T_end=hh[-1]['k'] + 1,
             scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'],
             Q_end=sum(x.get('q', 0) for x in hh),
             q_series=[x.get('q', 0) for x in hh], secs=secs,
             nres_min=float(min(x['nres'] for x in hh)),
             trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'], sync=x['sync'],
                         q=x.get('q', 0)) for x in hh], **(extra or {}))
    for tol in TOLS:
        r, key = next((x for x in hh if x['nres'] <= tol), None), f'{tol:g}'
        d['T_' + key] = (r['k'] + 1) if r else None
        d['scal_' + key] = r['scal'] if r else None
        d['sync_' + key] = r['sync'] if r else None
        d['jvp_' + key] = r.get('nJVP', 0) if r else None
    res.append(d)
    print('%-14s nres_end=%.3e  T@1e-4=%s  scal@1e-4=%s  Q=%d  %.0fs'
          % (name, d['nres_end'], d['T_0.0001'], d['scal_0.0001'], d['Q_end'], secs),
          flush=True)


for name in METHODS:
    t0 = time.time()
    if name == 'extragradient':
        c, hh, table = tune_eg(P, EG_BUDGET, TOLS[0], every=20)
        add(name, hh, time.time() - t0, dict(eg_c=c, eg_gamma=c / P.L0_hint(),
                                             eg_table=table))
    else:
        kw = dict(CFG)[name]
        hh = viji(P, name.split('-')[0], T_BUDGET, P.L1, beta=P.beta, Gamma=P.beta,
                  mem=8, **kw)
        add(name, hh, time.time() - t0)
    json.dump(res, open(OUT, 'w'))
print('done')
