"""
Payload to a fixed tolerance for the two communication-free surrogates, over the
same 25 a9a partitions used for the fixed-budget panel.

The fixed-budget panel (residual after T = 45 against the measured similarity
radius) shows that the accuracy attainable in a given number of iterations
degrades with beta.  It cannot show what the corollary actually asserts, which
is that the *cost* of a fixed accuracy grows with beta, because at T = 45 no
free surrogate has reached the tolerance.  This script runs Local-J and the
residual multisecant to NRes <= 1e-3 (or to a hard cap) on every partition and
records the payload at which the crossing happens.

Writes res_sweeplong.json incrementally; safe to re-run (skips finished cells).
"""
import numpy as np, json, time, os, sys

from core import viji
from problems import RobustLogistic, load_libsvm, stratified_iid, feature_shards

M, MEM, TOL = 25, 20, 1e-3
L1_USE = max(0.3491, 0.05)
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
METHODS = (sys.argv[2].split(',') if len(sys.argv) > 2 else ['local', 'msec'])
HS = ([float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3
      else [0.0, 0.25, 0.5, 0.75, 1.0])
OUT = sys.argv[4] if len(sys.argv) > 4 else 'res_sweeplong.json'
SEEDS = [0, 1, 2, 3, 4]


def main():
    A, y = load_libsvm('data/a9a.txt', 123)
    B = {(r['h'], r['seed'], r['method']): r['beta']
         for r in json.load(open('res_i2.json')) if r['tag'] == 'sweep'}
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
                bh = B[(h, seed, method)]
                t = time.time()
                hh = viji(prob, method, CAP, L1_USE, beta=bh, Gamma=bh, mem=MEM,
                          tol=TOL)
                r = next((x for x in hh if x['nres'] <= TOL), None)
                rec = dict(h=h, seed=seed, method=method, beta=bh, cap=CAP,
                           T_tol=(r['k'] + 1 if r else None),
                           scal_tol=(r['scal'] if r else None),
                           sync_tol=(r['sync'] if r else None),
                           nres_45=(hh[44]['nres'] if len(hh) > 44 else None),
                           nres_end=hh[-1]['nres'], T_end=len(hh),
                           scal_end=hh[-1]['scal'], secs=time.time() - t)
                res.append(rec)
                json.dump(res, open(OUT, 'w'))
                print('[h=%.2g s=%d] %-5s beta=%.4f  T@tol=%s  scal@tol=%s  '
                      'nres_end=%.2e  %.0fs'
                      % (h, seed, method, bh, rec['T_tol'],
                         ('%.3g' % rec['scal_tol']) if rec['scal_tol'] else '--',
                         rec['nres_end'], rec['secs']), flush=True)
    print('done')


if __name__ == '__main__':
    main()
