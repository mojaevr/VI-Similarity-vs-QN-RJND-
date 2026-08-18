"""w8a first-order baseline only (appends to res_w8a_eg.json)."""
import numpy as np, json, time
from core import extragradient
from problems import RobustLogistic, load_libsvm, stratified_iid

M, TOL = 25, 1e-3
A, y = load_libsvm('data/w8a.txt', 300)
base = RobustLogistic(A, y, stratified_iid(y, M, np.random.default_rng(0)))
rng = np.random.default_rng(0)
probe = [base.z0] + [base.Z.proj(np.concatenate(
    [rng.normal(size=300) * .5, rng.normal(size=300) * .1])) for _ in range(4)]
L0 = max(np.linalg.norm(base.F(z)) for z in probe)
t0 = time.time()
eg = extragradient(base, 20000, 1.0 / L0, tol=TOL, every=10)
r = next((x for x in eg if x['nres'] <= TOL), None)
rec = dict(h=None, beta=None, method='extragradient', nres_end=eg[-1]['nres'],
           T_tol=(r['k'] + 1 if r else None), scal_tol=(r['scal'] if r else None),
           sync_tol=(r['sync'] if r else None), jvp_tol=0, Q_end=0,
           T_end=eg[-1]['k'] + 1, p=600,
           trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'], sync=x['sync'])
                  for x in eg], secs=time.time() - t0)
json.dump([rec], open('res_w8a_eg.json', 'w'))
print('EG w8a T@tol=%s scal@tol=%s nres=%.2e %.0fs'
      % (rec['T_tol'], rec['scal_tol'], rec['nres_end'], rec['secs']), flush=True)
