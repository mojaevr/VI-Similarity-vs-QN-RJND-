"""
Cross-check of the reported tolerance against the quantity the theorems bound.

Every count in Section 6 is taken at NRes <= 1e-3.  NRes is not the gap.  This
script re-runs the a9a methods at h = 0 and records the closed-form dual gap at
the iterate where NRes first crosses the tolerance, so that the section can state
what the threshold corresponds to in the quantity of the rate theorems.
Writes res_gap.json.
"""
import numpy as np, json
from core import viji, extragradient
from problems import RobustLogistic, load_libsvm, stratified_iid

A, y = load_libsvm('data/a9a.txt', 123)
B = {(r['h'], r['method']): r['beta'] for r in json.load(open('res_i2.json'))
     if r['tag'] == 'sweep' and r['seed'] == 0}
prob = RobustLogistic(A, y, stratified_iid(y, 25, np.random.default_rng(0)))
bh = B[(0.0, 'local')]
out = []
JOBS = [('exact', dict(refresh=1), 60), ('exact-lazy5', dict(refresh=5), 60),
        ('cold', dict(model_delta='envelope'), 60),
        ('hybrid', dict(model_delta='envelope'), 60),
        ('local', {}, 6000), ('msec', {}, 8000)]
for name, kw, T in JOBS:
    hh = viji(prob, name.split('-')[0], T, 0.3491, beta=bh, Gamma=bh, mem=20,
              tol=1e-3, **kw)
    r = next((x for x in hh if x['nres'] <= 1e-3), None)
    z = r or hh[-1]
    out.append(dict(method=name, T=z['k'] + 1, nres=z['nres'], gap=z['gap'],
                    gap0=hh[0]['gap'], scal=z['scal'], reached=r is not None))
    json.dump(out, open('res_gap.json', 'w'))
    print('%-12s T=%5d nres=%.3e gap=%.4e scal=%.4g' %
          (name, z['k'] + 1, z['nres'], z['gap'], z['scal']), flush=True)

hh = extragradient(prob, 8000, 1.0 / 1.0625, tol=1e-3, every=1)
r = next((x for x in hh if x['nres'] <= 1e-3), None)
z = r or hh[-1]
out.append(dict(method='extragradient', T=z['k'] + 1, nres=z['nres'],
                gap=z['gap'], gap0=hh[0]['gap'], scal=z['scal'],
                reached=r is not None))
json.dump(out, open('res_gap.json', 'w'))
print('extragradient T=%5d nres=%.3e gap=%.4e' % (z['k'] + 1, z['nres'], z['gap']),
      flush=True)
print('done')
