"""
The tolerance of Section 6 in the quantity the theorems bound.

Every count in Section 6 is taken at NRes <= 1e-3, and NRes is not the gap.  This
script re-runs each a9a method at the least biased partition and records the
closed-form dual gap at the iterate where NRes first crosses the tolerance, both
absolutely and normalized by Gap(z_0), so that the section can state what the
threshold corresponds to in the gap.

  check_gap.py <method-list> <out.json>

Constants and the tuned first-order step are taken from constants.dataset('a9a')
and from res_i2.json, so this cross-check runs exactly the configuration it is
cross-checking.
"""
import numpy as np, json, sys

from core import viji, extragradient
from problems import RobustLogistic, stratified_iid
from constants import dataset, beta_hat

TOL = 1e-3
# outer budgets: the free surrogates need thousands of iterations to reach the
# tolerance, the certified and exact ones tens
CAP = {'exact': 60, 'exact-lazy5': 60, 'cold': 60, 'hybrid': 60,
       'cold-self': 60, 'hybrid-self': 60, 'local': 6000, 'msec': 12000,
       'extragradient': 20000}
KW = {'exact': dict(refresh=1), 'exact-lazy5': dict(refresh=5),
      'cold': dict(model_delta='envelope'), 'hybrid': dict(model_delta='envelope'),
      'cold-self': dict(model_delta='self'), 'hybrid-self': dict(model_delta='self')}

A, y, base, C, CHK = dataset('a9a')
prob = RobustLogistic(A, y, stratified_iid(y, C['M'], np.random.default_rng(0)))
bh = beta_hat(prob, CHK)

METHODS = sys.argv[1].split(',') if len(sys.argv) > 1 else list(CAP)
OUT = sys.argv[2] if len(sys.argv) > 2 else 'res_gap.json'
print('L1=%.4f  L_F=%.4f  beta_hat=%.4f' % (C['L1'], C['L_F'], bh), flush=True)

out = []
for name in METHODS:
    if name == 'extragradient':
        eg_c = next(r['eg_c'] for r in json.load(open('res_i2.json'))
                    if r.get('method') == 'extragradient')
        hh = extragradient(prob, CAP[name], eg_c / C['L_F'], tol=TOL, every=1)
    else:
        hh = viji(prob, name.split('-')[0], CAP[name], C['L1'], beta=bh, Gamma=bh,
                  mem=C['mem'], tol=TOL, **KW.get(name, {}))
    r = next((x for x in hh if x['nres'] <= TOL), None)
    z = r or hh[-1]
    out.append(dict(method=name, T=z['k'] + 1, nres=z['nres'], gap=z['gap'],
                    gap0=hh[0]['gap'], gap_rel=z['gap'] / hh[0]['gap'],
                    scal=z['scal'], reached=r is not None))
    json.dump(out, open(OUT, 'w'))
    print('%-13s T=%6d nres=%.3e gap=%.4e gap/gap0=%.4e scal=%.4g'
          % (name, z['k'] + 1, z['nres'], z['gap'], out[-1]['gap_rel'], z['scal']),
          flush=True)
print('done')
