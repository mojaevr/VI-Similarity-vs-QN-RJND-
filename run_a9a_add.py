"""
Additions to the a9a study (I2):
  * 'msec'  -- residual projected multisecant prior, uncertified: the quasi-Newton
              baseline that replaces residual damped L-Broyden;
  * directional Jacobian error e_dir along a run, for the mechanism figure.
Appends to res_i2.json and writes res_edir.json.  Partitions and beta_hat are
reproduced by the same deterministic recipe as run_i2.py.
"""
import numpy as np, json, time
from core import viji, inner_solve
from problems import RobustLogistic, load_libsvm, stratified_iid, feature_shards

T_MAX, M, MEM, TOL = 45, 25, 20, 1e-3
SEEDS = [0, 1, 2, 3, 4]
HS = [0.0, 0.25, 0.5, 0.75, 1.0]

A, y = load_libsvm('data/a9a.txt', 123)
N, d = A.shape
base = RobustLogistic(A, y, stratified_iid(y, M, np.random.default_rng(0)))
p = base.p
rng = np.random.default_rng(0)
probe = [base.z0] + [base.Z.proj(np.concatenate(
    [rng.normal(size=d) * .5, rng.normal(size=d) * .1])) for _ in range(7)]
L1 = max(np.linalg.norm(base.jac(a) - base.jac(b), 2) / np.linalg.norm(a - b)
         for i, a in enumerate(probe) for b in probe[i + 1:])
L1_USE = max(L1, 0.05)
print('a9a %s  L1=%.4f' % (A.shape, L1), flush=True)

traj, _x0, _s, _x = [], base.z0.copy(), np.zeros(p), base.z0.copy()
for k in range(30):
    v = base.Z.proj(_x0 + _s); traj.append(v.copy())
    xk, _, _, _ = inner_solve(base, v, base.F(v), base.jac(v), 0.0, L1_USE, x_warm=_x)
    ns = np.linalg.norm(xk - v)
    _s = _s - ((1 / 27.) / (L1_USE * ns) if ns > 0 else 1e6) * base.F(xk); _x = xk
CHK = [traj[i] for i in (0, 3, 7, 12, 20, 29)]


def beta_hat(prob):
    return max(np.linalg.norm(prob.jac1(z) - prob.jac(z), 2) for z in CHK)


def rec_of(hh, tag, h_lvl, seed, bh, name, secs, keep_trace):
    r = next((x for x in hh if x['nres'] <= TOL), None)
    out = dict(tag=tag, h=h_lvl, seed=seed, beta=bh, method=name,
               nres_end=hh[-1]['nres'], T_end=len(hh), scal_end=hh[-1]['scal'],
               sync_end=hh[-1]['sync'], Q_end=sum(x['q'] for x in hh),
               T_tol=(r['k'] + 1 if r else None), scal_tol=(r['scal'] if r else None),
               sync_tol=(r['sync'] if r else None), jvp_tol=(r['nJVP'] if r else None),
               nJ_end=hh[-1]['nJ'],
               inner_ok=float(np.mean([x['inner_ok'] for x in hh])),
               forced=int(sum(x['forced'] for x in hh)), ratio0_med=None, secs=secs)
    if keep_trace:
        out['trace'] = [dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                             sync=x['sync'], q=x['q'], nJVP=x['nJVP'],
                             gap=x['gap']) for x in hh]
    return out


res = json.load(open('res_i2.json'))
have = {(r['tag'], r['h'], r['seed'], r['method']) for r in res}

for h_lvl in HS:
    for seed in SEEDS:
        if ('sweep', h_lvl, seed, 'msec') in have:
            continue
        rr = np.random.default_rng(1000 * seed + int(100 * h_lvl))
        parts = stratified_iid(y, M, rr) if h_lvl == 0.0 else feature_shards(A, y, M, h_lvl, rr)
        prob = RobustLogistic(A, y, parts)
        bh = beta_hat(prob)
        t = time.time()
        hh = viji(prob, 'msec', T_MAX, L1_USE, beta=bh, Gamma=bh, mem=MEM)
        r = rec_of(hh, 'sweep', h_lvl, seed, bh, 'msec', time.time() - t, seed == 0)
        res.append(r)
        print('[h=%g s=%d] msec beta=%.4f nres=%.2e T@tol=%s %.0fs'
              % (h_lvl, seed, bh, r['nres_end'], r['T_tol'], r['secs']), flush=True)
        json.dump(res, open('res_i2.json', 'w'))

# fixed-i.i.d.-server control, msec row
rr = np.random.default_rng(4242)
iid_parts = stratified_iid(y, M, rr)
server, rest = iid_parts[0], np.sort(np.concatenate(iid_parts[1:]))
for h_lvl in [0.0, 0.5, 1.0]:
    if ('fixedserver', h_lvl, 0, 'msec') in have:
        continue
    r2 = np.random.default_rng(99)
    sub = feature_shards(A[rest], y[rest], M - 1, h_lvl, r2)
    prob = RobustLogistic(A, y, [server] + [rest[q] for q in sub])
    bh = beta_hat(prob)
    t = time.time()
    hh = viji(prob, 'msec', T_MAX, L1_USE, beta=bh, Gamma=bh, mem=MEM)
    res.append(rec_of(hh, 'fixedserver', h_lvl, 0, bh, 'msec', time.time() - t, False))
    print('[fix h=%g] msec beta=%.4f nres=%.2e' % (h_lvl, bh, res[-1]['nres_end']), flush=True)
    json.dump(res, open('res_i2.json', 'w'))
json.dump(res, open('res_i2.json', 'w'))

# ------------------------------------------------------------------ directional error
ed = []
for h_lvl in (0.0, 1.0):
    rr = np.random.default_rng(int(100 * h_lvl))
    parts = stratified_iid(y, M, rr) if h_lvl == 0.0 else feature_shards(A, y, M, h_lvl, rr)
    prob = RobustLogistic(A, y, parts)
    bh = beta_hat(prob)
    for name, kw in [('local', {}), ('damped', {}), ('msec', {}),
                     ('hybrid', dict(model_delta='envelope'))]:
        t = time.time()
        hh = viji(prob, name, T_MAX, L1_USE, beta=bh, Gamma=bh, mem=MEM,
                  diag_every=1, **kw)
        ed.append(dict(h=h_lvl, beta=bh, method=name,
                       e_dir=[x['e_dir'] for x in hh],
                       e_op=[x['e_op'] for x in hh],
                       nsk=[x['nsk'] for x in hh],
                       thr=[0.5 * L1_USE * x['nsk'] ** 2 for x in hh],
                       nres=[x['nres'] for x in hh], secs=time.time() - t))
        print('[edir h=%g] %-8s e_dir med=%.3e  e_op med=%.3e  %.0fs'
              % (h_lvl, name, np.median(ed[-1]['e_dir']), np.median(ed[-1]['e_op']),
                 ed[-1]['secs']), flush=True)
        json.dump(ed, open('res_edir.json', 'w'))
json.dump(ed, open('res_edir.json', 'w'))
print('done')
