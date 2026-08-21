"""
Payload to a fixed tolerance for the communication-free surrogates, over the same
25 a9a partitions as the main sweep.

  run_sweep_long.py <cap> <method-list> <h-list> <seed-list> <out.json>

The main sweep stops at the common outer budget, which for a free surrogate is
about one per cent of the payload axis: it measures the accuracy attainable in a
given number of iterations, not the cost of a given accuracy, which is what
Corollary~5 is about.  Here the same methods, partitions and constants are run
until NRes <= 1e-3 or until the cap.
"""
import numpy as np, json, os, sys, time

from core import viji
from problems import RobustLogistic, stratified_iid, feature_shards
from constants import dataset, beta_hat

TOL = 1e-3
A, y, base, C, CHK = dataset('a9a')
M, MEM, L1_USE = C['M'], C['mem'], C['L1']


def main():
    CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
    METHODS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['local']
    HS = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [0.0]
    SEEDS = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [0]
    OUT = sys.argv[5] if len(sys.argv) > 5 else 'res_sweeplong.json'
    res = json.load(open(OUT)) if os.path.exists(OUT) else []
    have = {(r['h'], r['seed'], r['method']) for r in res}

    for h in HS:
        for seed in SEEDS:
            rr = np.random.default_rng(1000 * seed + int(100 * h))
            parts = (stratified_iid(y, M, rr) if h == 0.0
                     else feature_shards(A, y, M, h, rr))
            prob = None
            for method in METHODS:
                if (h, seed, method) in have:
                    continue
                if prob is None:
                    prob = RobustLogistic(A, y, parts)
                    bh = beta_hat(prob, CHK)
                t = time.time()
                hh = viji(prob, method, CAP, L1_USE, beta=bh, Gamma=bh, mem=MEM,
                          tol=TOL)
                r = next((x for x in hh if x['nres'] <= TOL), None)
                res.append(dict(h=h, seed=seed, method=method, beta=bh, cap=CAP,
                                T_tol=(r['k'] + 1 if r else None),
                                scal_tol=(r['scal'] if r else None),
                                sync_tol=(r['sync'] if r else None),
                                nres_45=(hh[44]['nres'] if len(hh) > 44 else None),
                                nres_end=hh[-1]['nres'], T_end=len(hh),
                                scal_end=hh[-1]['scal'], secs=time.time() - t))
                json.dump(res, open(OUT, 'w'))
                print('[h=%.2g s=%d] %-5s beta=%.4f  T@tol=%s  scal@tol=%s  '
                      'nres_end=%.2e  %.0fs'
                      % (h, seed, method, bh, res[-1]['T_tol'],
                         ('%.3g' % res[-1]['scal_tol']) if res[-1]['scal_tol'] else '--',
                         res[-1]['nres_end'], res[-1]['secs']), flush=True)
    print('done')


if __name__ == '__main__':
    main()
