"""
I2: robust logistic regression with a shared adversarial perturbation on a9a.

  run_i2.py sweep   <h-list> <seed-list> <out.json>   heterogeneity sweep
  run_i2.py control <out.json>                        fixed-IID-server control
  run_i2.py eg      <out.json>                        tuned first-order baseline

The three jobs are independent and write disjoint result files, which merge_i2.py
concatenates into res_i2.json.  Constants come from constants.dataset('a9a'), so
every shard uses the same L_1, the same checkpoint set and the same eta.
"""
import numpy as np, json, time, sys

from core import viji
from problems import RobustLogistic, stratified_iid, feature_shards
from constants import dataset, beta_hat, tune_eg, EG_GRID

T_MAX, TOL = 45, 1e-3
EG_CAP = 20000
HS_ALL, SEEDS_ALL = [0.0, 0.25, 0.5, 0.75, 1.0], [0, 1, 2, 3, 4]
CFG = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
       ('local', {}), ('damped', {}), ('msec', {}),
       ('cold', dict(model_delta='envelope')),
       ('hybrid', dict(model_delta='envelope')),
       ('cold-self', dict(model_delta='self')),
       ('hybrid-self', dict(model_delta='self'))]

A, y, base, C, CHK = dataset('a9a')
M, MEM, L1_USE, p = C['M'], C['mem'], C['L1'], C['p']


def first_at(h, tol):
    return next((r for r in h if r['nres'] <= tol), None)


def _nanmed(a):
    a = [x for x in a if x == x]
    return float(np.median(a)) if a else None


def run_all(prob, tag, h_lvl, seed, bh):
    out = []
    for name, kw in CFG:
        t = time.time()
        hh = viji(prob, name.split('-')[0], T_MAX, L1_USE, beta=bh, Gamma=bh,
                  mem=MEM, **kw)
        r = first_at(hh, TOL)
        rec = dict(tag=tag, h=h_lvl, seed=seed, beta=bh, method=name, p=p,
                   nres_end=hh[-1]['nres'], T_end=len(hh),
                   scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'],
                   Q_end=sum(x['q'] for x in hh),
                   T_tol=(r['k'] + 1 if r else None),
                   scal_tol=(r['scal'] if r else None),
                   sync_tol=(r['sync'] if r else None),
                   jvp_tol=(r['nJVP'] if r else None),
                   nJ_end=hh[-1]['nJ'],
                   inner_ok=float(np.mean([x['inner_ok'] for x in hh])),
                   forced=int(sum(x['forced'] for x in hh)),
                   ratio0_med=_nanmed([x['ratio0'] for x in hh]),
                   q_series=[x['q'] for x in hh],
                   trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                               sync=x['sync'], q=x['q'], nJVP=x['nJVP'])
                          for x in hh],
                   secs=time.time() - t)
        out.append(rec)
        print('  %-12s nres=%.2e T@tol=%s scal@tol=%s Q=%d ok=%.2f %.0fs'
              % (name, rec['nres_end'], rec['T_tol'], rec['scal_tol'],
                 rec['Q_end'], rec['inner_ok'], rec['secs']), flush=True)
    return out


def partition(h_lvl, seed):
    rr = np.random.default_rng(1000 * seed + int(100 * h_lvl))
    return (stratified_iid(y, M, rr) if h_lvl == 0.0
            else feature_shards(A, y, M, h_lvl, rr))


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else 'sweep'
    res = [dict(tag='params', T_MAX=T_MAX, TOL=TOL, EG_CAP=EG_CAP,
                EG_GRID=EG_GRID, seeds=SEEDS_ALL, hs=HS_ALL,
                methods=[n for n, _ in CFG], **C)]

    if job == 'sweep':
        HS = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else HS_ALL
        SEEDS = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else SEEDS_ALL
        out = sys.argv[4] if len(sys.argv) > 4 else 'res_i2.json'
        for h_lvl in HS:
            for seed in SEEDS:
                prob = RobustLogistic(A, y, partition(h_lvl, seed))
                bh = beta_hat(prob, CHK)
                print('[h=%g seed=%d] beta_hat=%.4f' % (h_lvl, seed, bh), flush=True)
                res += run_all(prob, 'sweep', h_lvl, seed, bh)
                json.dump(res, open(out, 'w'))

    elif job == 'control':
        # the server shard is pinned to a stratified i.i.d. sample and only the
        # other 24 workers are made heterogeneous: beta_hat, and with it the cost
        # of every free surrogate, must then be flat in h
        out = sys.argv[2] if len(sys.argv) > 2 else 'res_i2_control.json'
        iid_parts = stratified_iid(y, M, np.random.default_rng(4242))
        server, rest = iid_parts[0], np.sort(np.concatenate(iid_parts[1:]))
        for h_lvl in [0.0, 0.5, 1.0]:
            sub = feature_shards(A[rest], y[rest], M - 1, h_lvl,
                                 np.random.default_rng(99))
            prob = RobustLogistic(A, y, [server] + [rest[q] for q in sub])
            bh = beta_hat(prob, CHK)
            print('[fixed-IID-server h=%g] beta_hat=%.4f' % (h_lvl, bh), flush=True)
            res += run_all(prob, 'fixedserver', h_lvl, 0, bh)
            json.dump(res, open(out, 'w'))

    elif job == 'eg':
        out = sys.argv[2] if len(sys.argv) > 2 else 'res_i2_eg.json'
        print('tuning the first-order step, L_F=%.4f' % C['L_F'], flush=True)
        t = time.time()
        c, hh, table = tune_eg(base, EG_CAP, TOL, every=1)
        r = first_at(hh, TOL)
        res.append(dict(tag='eg', h=None, seed=None, beta=None, p=p,
                        method='extragradient', eg_c=c, eg_gamma=c / C['L_F'],
                        eg_table=table, nres_end=hh[-1]['nres'],
                        T_end=hh[-1]['k'] + 1, scal_end=hh[-1]['scal'],
                        sync_end=hh[-1]['sync'], Q_end=0,
                        T_tol=(r['k'] + 1 if r else None),
                        scal_tol=(r['scal'] if r else None),
                        sync_tol=(r['sync'] if r else None), jvp_tol=0, nJ_end=0,
                        inner_ok=1.0, forced=0, ratio0_med=None,
                        trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                                    sync=x['sync']) for x in hh],
                        secs=time.time() - t))
        print('EG best c=%g  T@tol=%s  scal@tol=%s' %
              (c, res[-1]['T_tol'], res[-1]['scal_tol']), flush=True)
        json.dump(res, open(out, 'w'))
    else:
        raise SystemExit(__doc__)
    print('done', job)


if __name__ == '__main__':
    main()
