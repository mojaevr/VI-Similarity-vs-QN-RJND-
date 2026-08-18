"""I2 reproducibility check on w8a (p = 600): tests the p-dependence on real data."""
import numpy as np, json, time
from core import viji, inner_solve
from problems import RobustLogistic, load_libsvm, stratified_iid, feature_shards

T_MAX, M, MEM, TOL = 80, 25, 20, 1e-3
A, y = load_libsvm('data/w8a.txt', 300)
print('w8a', A.shape, flush=True)
base = RobustLogistic(A, y, stratified_iid(y, M, np.random.default_rng(0)))
p = base.p
rng = np.random.default_rng(0)
probe = [base.z0] + [base.Z.proj(np.concatenate(
    [rng.normal(size=300) * .5, rng.normal(size=300) * .1])) for _ in range(4)]
L1 = max(np.linalg.norm(base.jac(a) - base.jac(b), 2) / np.linalg.norm(a - b)
         for i, a in enumerate(probe) for b in probe[i + 1:])
L0 = max(np.linalg.norm(base.F(z)) for z in probe)
L1_USE = max(L1, 0.05)
print('L1=%.4f L0=%.4f D=%.3f p=%d' % (L1, L0, base.Z.D, p), flush=True)

traj, _x0, _s, _x = [], base.z0.copy(), np.zeros(p), base.z0.copy()
for k in range(24):
    v = base.Z.proj(_x0 + _s); traj.append(v.copy())
    xk, _, _, _ = inner_solve(base, v, base.F(v), base.jac(v), 0.0, L1_USE, x_warm=_x)
    ns = np.linalg.norm(xk - v)
    _s = _s - ((1 / 27.) / (L1_USE * ns) if ns > 0 else 1e6) * base.F(xk); _x = xk
CHK = [traj[i] for i in (0, 3, 8, 15, 23)]

res = []
for h in (0.0, 1.0):
    rr = np.random.default_rng(int(100 * h))
    parts = stratified_iid(y, M, rr) if h == 0 else feature_shards(A, y, M, h, rr)
    prob = RobustLogistic(A, y, parts)
    bh = max(np.linalg.norm(prob.jac1(z) - prob.jac(z), 2) for z in CHK)
    print('[h=%g] beta_hat=%.4f' % (h, bh), flush=True)
    for name, kw in [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
                     ('local', {}), ('damped', {}),
                     ('cold', dict(model_delta='envelope')),
                     ('hybrid', dict(model_delta='envelope'))]:
        t0 = time.time()
        hh = viji(prob, name.split('-')[0], T_MAX, L1_USE, beta=bh, Gamma=bh, mem=MEM, **kw)
        r = next((x for x in hh if x['nres'] <= TOL), None)
        d = dict(h=h, beta=bh, method=name, nres_end=hh[-1]['nres'],
                 T_tol=(r['k'] + 1 if r else None), scal_tol=(r['scal'] if r else None),
                 sync_tol=(r['sync'] if r else None), jvp_tol=(r['nJVP'] if r else None),
                 Q_end=sum(x['q'] for x in hh), T_end=len(hh), p=p,
                 trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal']) for x in hh],
                 secs=time.time() - t0)
        res.append(d)
        print('  %-12s nres=%.2e T@tol=%s scal@tol=%s Q=%d %.0fs'
              % (name, d['nres_end'], d['T_tol'], d['scal_tol'], d['Q_end'], d['secs']),
              flush=True)
        json.dump(res, open('res_w8a.json', 'w'))
json.dump(res, open('res_w8a.json', 'w'))
print('done')
