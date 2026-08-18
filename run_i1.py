"""I1: cubic-regularised bilinear saddle point -- the premise instance."""
import numpy as np, json, time
from core import viji, extragradient
from problems import CubicBilinear

TOL = 1e-6
res = []
P = CubicBilinear(d=50, rho=1e-3, M=8, R=2.0, seed=0)
print('I1  p=%d  M=%d  L1=%.3e  D=%.1f  L0=%.3f  beta_sim=%.3f'
      % (P.p, P.M, P.L1, P.Z.D, P.L0_hint(), P.beta), flush=True)


def first_at(h, tol):
    for r in h:
        if r['nres'] <= tol:
            return r
    return None


def add(name, hh, secs):
    r = first_at(hh, TOL)
    Q = sum(x.get('q', 0) for x in hh)
    d = dict(method=name, nres_end=hh[-1]['nres'], T_end=hh[-1]['k'] + 1,
             scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'], Q_end=Q,
             T_tol=(r['k'] + 1 if r else None), scal_tol=(r['scal'] if r else None),
             sync_tol=(r['sync'] if r else None), jvp_tol=(r['nJVP'] if r else None),
             q_series=[x.get('q', 0) for x in hh][:40], secs=secs,
             trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'], sync=x['sync'])
                    for x in hh])
    res.append(d)
    print('%-14s nres=%.3e T@1e-6=%s scal@1e-6=%.4g sync@1e-6=%s Q=%d  %.0fs'
          % (name, d['nres_end'], d['T_tol'],
             (d['scal_tol'] or float('nan')), d['sync_tol'], Q, secs), flush=True)


t0 = time.time()
eg = extragradient(P, 400000, 1.0 / P.L0_hint(), tol=TOL, every=100)
add('extragradient', eg, time.time() - t0)

for name, kw in [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
                 ('local', {}), ('damped', {}),
                 ('cold', dict(model_delta='envelope')),
                 ('hybrid', dict(model_delta='envelope')),
                 ('cold-self', dict(model_delta='self')),
                 ('hybrid-self', dict(model_delta='self'))]:
    mode = name.split('-')[0]
    t0 = time.time()
    hh = viji(P, mode, 60, P.L1, beta=P.beta, Gamma=P.beta, mem=8, **kw)
    add(name, hh, time.time() - t0)
    json.dump(res, open('res_i1.json', 'w'))

json.dump(res, open('res_i1.json', 'w'))
print('done')
