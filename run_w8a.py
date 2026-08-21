"""
I2 at p = 600: the same instance and the same protocol on w8a.

  run_w8a.py sweep <h> <method-list> <out.json>
  run_w8a.py eg    <out.json>

The point of the data set is the dimension: the full-Jacobian payload grows like
p^2 while the certified payload grows like p, so the ratio the bandwidth-factor
corollary predicts is tested against a second real instance.
"""
import numpy as np, json, sys, time

from core import viji
from problems import RobustLogistic, stratified_iid, feature_shards
from constants import dataset, beta_hat, tune_eg, EG_GRID

T_MAX, TOL = 80, 1e-3
EG_CAP, EG_SCREEN = 40000, 3000
CFG = dict([('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
            ('local', {}), ('damped', {}), ('msec', {}),
            ('cold', dict(model_delta='envelope')),
            ('hybrid', dict(model_delta='envelope')),
            ('cold-self', dict(model_delta='self')),
            ('hybrid-self', dict(model_delta='self'))])

A, y, base, C, CHK = dataset('w8a')
M, MEM, L1_USE, p = C['M'], C['mem'], C['L1'], C['p']
print('w8a %s  L1=%.4f  L_F=%.4f  p=%d' % (A.shape, L1_USE, C['L_F'], p), flush=True)


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else 'sweep'
    res = [dict(tag='params', T_MAX=T_MAX, TOL=TOL, EG_CAP=EG_CAP,
                EG_GRID=EG_GRID, methods=list(CFG), **C)]
    if job == 'sweep':
        h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
        METHODS = sys.argv[3].split(',') if len(sys.argv) > 3 else list(CFG)
        out = sys.argv[4] if len(sys.argv) > 4 else 'res_w8a.json'
        rr = np.random.default_rng(int(100 * h))
        parts = stratified_iid(y, M, rr) if h == 0 else feature_shards(A, y, M, h, rr)
        prob = RobustLogistic(A, y, parts)
        bh = beta_hat(prob, CHK)
        print('[h=%g] beta_hat=%.4f' % (h, bh), flush=True)
        for name in METHODS:
            t0 = time.time()
            hh = viji(prob, name.split('-')[0], T_MAX, L1_USE, beta=bh, Gamma=bh,
                      mem=MEM, **CFG[name])
            r = next((x for x in hh if x['nres'] <= TOL), None)
            res.append(dict(tag='sweep', h=h, seed=0, beta=bh, method=name, p=p,
                            nres_end=hh[-1]['nres'], T_end=len(hh),
                            scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'],
                            Q_end=sum(x['q'] for x in hh), nJ_end=hh[-1]['nJ'],
                            T_tol=(r['k'] + 1 if r else None),
                            scal_tol=(r['scal'] if r else None),
                            sync_tol=(r['sync'] if r else None),
                            jvp_tol=(r['nJVP'] if r else None),
                            inner_ok=float(np.mean([x['inner_ok'] for x in hh])),
                            q_series=[x['q'] for x in hh],
                            trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                                        sync=x['sync'], q=x['q'], nJVP=x['nJVP'])
                                   for x in hh],
                            secs=time.time() - t0))
            print('  %-12s nres=%.2e T@tol=%s scal@tol=%s Q=%d %.0fs'
                  % (name, res[-1]['nres_end'], res[-1]['T_tol'],
                     res[-1]['scal_tol'], res[-1]['Q_end'], res[-1]['secs']),
                  flush=True)
            json.dump(res, open(out, 'w'))
    elif job == 'eg':
        out = sys.argv[2] if len(sys.argv) > 2 else 'res_w8a_eg.json'
        t0 = time.time()
        c, hh, table = tune_eg(base, EG_CAP, TOL, every=10, screen=EG_SCREEN)
        r = next((x for x in hh if x['nres'] <= TOL), None)
        res.append(dict(tag='eg', h=None, seed=None, beta=None, p=p,
                        method='extragradient', eg_c=c, eg_gamma=c / C['L_F'],
                        eg_table=table, nres_end=hh[-1]['nres'],
                        T_end=hh[-1]['k'] + 1, scal_end=hh[-1]['scal'],
                        sync_end=hh[-1]['sync'], Q_end=0,
                        T_tol=(r['k'] + 1 if r else None),
                        scal_tol=(r['scal'] if r else None),
                        sync_tol=(r['sync'] if r else None), jvp_tol=0, nJ_end=0,
                        trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                                    sync=x['sync']) for x in hh],
                        secs=time.time() - t0))
        print('EG best c=%g T@tol=%s scal@tol=%s nres=%.2e'
              % (c, res[-1]['T_tol'], res[-1]['scal_tol'], res[-1]['nres_end']),
              flush=True)
        json.dump(res, open(out, 'w'))
    else:
        raise SystemExit(__doc__)
    print('done', job)


if __name__ == '__main__':
    main()
