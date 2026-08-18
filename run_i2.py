"""I2: robust logistic regression with a shared adversarial perturbation on a9a."""
import numpy as np, json, time, sys
from core import viji, extragradient
from problems import (RobustLogistic, load_libsvm, stratified_iid, feature_shards)

T_MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 45
SEEDS = [0, 1, 2, 3, 4]
HS = [0.0, 0.25, 0.5, 0.75, 1.0]
M = 25
MEM = 20
TOL = 1e-3

A, y = load_libsvm('data/a9a.txt', 123)
N, d = A.shape
print(f'a9a {A.shape}', flush=True)

base = RobustLogistic(A, y, stratified_iid(y, M, np.random.default_rng(0)))
p = base.p

# --------------------------------------------------------------- constants + reference
t0 = time.time()
rng = np.random.default_rng(0)


def est_L1(prob, pts):
    L = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dz = np.linalg.norm(pts[i] - pts[j])
            if dz > 1e-9:
                L = max(L, np.linalg.norm(prob.jac(pts[i]) - prob.jac(pts[j]), 2) / dz)
    return L


probe = [base.z0] + [base.Z.proj(np.concatenate(
    [rng.normal(size=d) * .5, rng.normal(size=d) * .1])) for _ in range(7)]
L1 = est_L1(base, probe)
L0 = max(np.linalg.norm(base.F(z)) for z in probe)
print(f'L1(lower est)={L1:.4f}  L0={L0:.4f}  D={base.Z.D:.3f}  ({time.time()-t0:.0f}s)', flush=True)
L1_USE = max(L1, 0.05)

# reference trajectory (partition independent: uses only global information)
ref = viji(base, 'exact', 60, L1_USE)
print('reference exact VIJI: nres=%.3e' % ref[-1]['nres'], flush=True)
# checkpoints along the reference path, recomputed by replaying the same run
traj = []
_x0, _s, _x = base.z0.copy(), np.zeros(p), base.z0.copy()
from core import inner_solve
for k in range(30):
    v = base.Z.proj(_x0 + _s)
    traj.append(v.copy())
    Fv = base.F(v)
    J = base.jac(v)
    xk, _, _, _ = inner_solve(base, v, Fv, J, 0.0, L1_USE, x_warm=_x)
    nsk = np.linalg.norm(xk - v)
    lam = (1.0 / 27.0) / (L1_USE * nsk) if nsk > 0 else 1e6
    _s = _s - lam * base.F(xk); _x = xk
CHK = [traj[i] for i in (0, 3, 7, 12, 20, 29)]
print('checkpoints: %d' % len(CHK), flush=True)


def beta_hat(prob):
    return max(np.linalg.norm(prob.jac1(z) - prob.jac(z), 2) for z in CHK)


def first_at(h, tol):
    for r in h:
        if r['nres'] <= tol:
            return r
    return None


def _nanmed(a):
    a = [x for x in a if x == x]
    return float(np.median(a)) if a else None


results = []


def run_all(prob, tag, h_lvl, seed, bh, do_self=False):
    out = []
    cfgs = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
            ('local', {}), ('damped', {}),
            ('cold', dict(model_delta='envelope')),
            ('hybrid', dict(model_delta='envelope'))]
    if do_self:
        cfgs += [('cold-self', dict(model_delta='self')),
                 ('hybrid-self', dict(model_delta='self'))]
    for name, kw in cfgs:
        mode = name.split('-')[0]
        t = time.time()
        hh = viji(prob, mode, T_MAX, L1_USE, beta=bh, Gamma=bh, mem=MEM, **kw)
        r = first_at(hh, TOL)
        Q = sum(x['q'] for x in hh)
        rec = dict(tag=tag, h=h_lvl, seed=seed, beta=bh, method=name,
                   nres_end=hh[-1]['nres'], T_end=len(hh),
                   scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'], Q_end=Q,
                   T_tol=(r['k'] + 1 if r else None),
                   scal_tol=(r['scal'] if r else None),
                   sync_tol=(r['sync'] if r else None),
                   jvp_tol=(r['nJVP'] if r else None),
                   nJ_end=hh[-1]['nJ'],
                   inner_ok=float(np.mean([x['inner_ok'] for x in hh])),
                   forced=int(sum(x['forced'] for x in hh)),
                   ratio0_med=_nanmed([x['ratio0'] for x in hh]),
                   secs=time.time() - t)
        if seed == 0:
            rec['trace'] = [dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                                 sync=x['sync'], q=x['q'], nJVP=x['nJVP'])
                            for x in hh]
        out.append(rec)
        print('  %-12s nres=%.2e T@tol=%s scal@tol=%s Q=%d ok=%.2f %.0fs'
              % (name, rec['nres_end'], rec['T_tol'], rec['scal_tol'], Q,
                 rec['inner_ok'], rec['secs']), flush=True)
    return out


# --------------------------------------------------------------- heterogeneity sweep
for h_lvl in HS:
    for seed in SEEDS:
        rr = np.random.default_rng(1000 * seed + int(100 * h_lvl))
        parts = stratified_iid(y, M, rr) if h_lvl == 0.0 else feature_shards(A, y, M, h_lvl, rr)
        prob = RobustLogistic(A, y, parts)
        bh = beta_hat(prob)
        print(f'[h={h_lvl} seed={seed}] beta_hat={bh:.4f}', flush=True)
        results += run_all(prob, 'sweep', h_lvl, seed, bh,
                           do_self=(seed == 0 and h_lvl in (0.0, 1.0)))
        json.dump(results, open('res_i2.json', 'w'))

# --------------------------------------------------------------- extragradient baseline
eg = extragradient(base, 20000, 1.0 / L0, tol=TOL, every=20)
r = first_at(eg, TOL)
results.append(dict(tag='eg', h=None, seed=None, beta=None, method='extragradient',
                    nres_end=eg[-1]['nres'], T_end=eg[-1]['k'] + 1,
                    scal_end=eg[-1]['scal'], sync_end=eg[-1]['sync'], Q_end=0,
                    T_tol=(r['k'] + 1 if r else None), scal_tol=(r['scal'] if r else None),
                    sync_tol=(r['sync'] if r else None), jvp_tol=0, nJ_end=0,
                    inner_ok=1.0, forced=0, ratio0_med=None, secs=0))
print('EG: T@tol=%s scal@tol=%s nres=%.2e' % (results[-1]['T_tol'],
      results[-1]['scal_tol'], results[-1]['nres_end']), flush=True)

# --------------------------------------------------------------- control: fixed IID server
rr = np.random.default_rng(4242)
iid_parts = stratified_iid(y, M, rr)
server = iid_parts[0]
rest = np.sort(np.concatenate(iid_parts[1:]))
for h_lvl in [0.0, 0.5, 1.0]:
    r2 = np.random.default_rng(99)
    sub = feature_shards(A[rest], y[rest], M - 1, h_lvl, r2)
    parts = [server] + [rest[q] for q in sub]
    prob = RobustLogistic(A, y, parts)
    bh = beta_hat(prob)
    print(f'[fixed-IID-server h={h_lvl}] beta_hat={bh:.4f}', flush=True)
    results += run_all(prob, 'fixedserver', h_lvl, 0, bh)
    json.dump(results, open('res_i2.json', 'w'))

json.dump(results, open('res_i2.json', 'w'))
print('done')
