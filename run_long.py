"""
Full-trace extended-horizon runs of the communication-free surrogates, for the
convergence figure.

  run_long.py <dataset> <h> <method> <cap> <out.json>

Same methods, partitions and constants as the main sweep; only the horizon
differs.  The trace is thinned before it is written.
"""
import numpy as np, json, os, sys, time

from core import viji
from problems import RobustLogistic, stratified_iid, feature_shards
from constants import dataset, beta_hat

TOL = 1e-3


def thin(hh, keep_every):
    idx = sorted(set([0, len(hh) - 1] + list(range(0, len(hh), keep_every))))
    return [dict(k=hh[i]['k'], nres=hh[i]['nres'], scal=hh[i]['scal'],
                 sync=hh[i]['sync'], q=hh[i]['q'], nJVP=hh[i]['nJVP'])
            for i in idx]


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else 'a9a'
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    method = sys.argv[3] if len(sys.argv) > 3 else 'local'
    T = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
    OUT = sys.argv[5] if len(sys.argv) > 5 else 'res_long.json'

    A, y, base, C, CHK = dataset(ds)
    M, MEM, L1 = C['M'], C['mem'], C['L1']
    rr = np.random.default_rng(int(100 * h))
    parts = stratified_iid(y, M, rr) if h == 0.0 else feature_shards(A, y, M, h, rr)
    prob = RobustLogistic(A, y, parts)
    bh = beta_hat(prob, CHK)
    t = time.time()
    hh = viji(prob, method, T, L1, beta=bh, Gamma=bh, mem=MEM, tol=TOL)
    r = next((x for x in hh if x['nres'] <= TOL), None)
    ns = [x['nres'] for x in hh]
    rec = dict(tag='long', dataset=ds, h=h, seed=0, method=method, beta=bh,
               T_run=T, secs=time.time() - t, p=C['p'],
               nres_45=(ns[44] if len(ns) > 44 else None), nres_end=ns[-1],
               nres_min=float(np.min(ns)), argmin=int(np.argmin(ns)) + 1,
               scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'],
               T_tol=(r['k'] + 1 if r else None),
               scal_tol=(r['scal'] if r else None),
               sync_tol=(r['sync'] if r else None), T_end=len(hh),
               trace=thin(hh, 20))
    res = json.load(open(OUT)) if os.path.exists(OUT) else []
    res = [x for x in res if (x['dataset'], x['h'], x['method']) != (ds, h, method)]
    json.dump(res + [rec], open(OUT, 'w'))
    print('[%s h=%g] %-5s T=%d  nres@45=%s -> nres@end=%.4g  T@tol=%s scal@tol=%s '
          '%.0fs' % (ds, h, method, len(hh), rec['nres_45'], rec['nres_end'],
                     rec['T_tol'], rec['scal_tol'], rec['secs']), flush=True)


if __name__ == '__main__':
    main()
