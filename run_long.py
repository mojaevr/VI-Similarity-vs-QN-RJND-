"""
Extended-budget runs for the two communication-free surrogates (Local-J and the
residual projected multisecant prior).

Rationale.  In the v2 figure both free surrogates were stopped at the common
outer budget T = 45, which for them is only 5.5e5 transmitted scalars -- the
leftmost 1% of the payload axis.  A reader cannot distinguish "stalled" from
"ran out of budget".  Here the same two methods, with the same partitions, the
same constants and the same declared envelopes, are run to payload parity with
the first-order baseline: on a9a to T = 5341, at which they have transmitted the
6.57e7 scalars extragradient needs to reach NRes <= 1e-3, and on w8a to the
payload of the full-Jacobian method.

Nothing about the methods changes; only the horizon does.  Writes res_long.json.
"""
import numpy as np, json, time, sys, os

from core import viji
from problems import RobustLogistic, load_libsvm, stratified_iid, feature_shards

M, MEM, TOL = 25, 20, 1e-3
L1_A9A = max(0.3491, 0.05)          # as printed by run_i2.py / run_a9a_add.py
OUT = 'res_long.json'


def betas_from(path, key):
    """Reuse the beta_hat already recorded for the seed-0 runs, so the extended
    run is the *same* configuration as the one in the figure."""
    R = json.load(open(path))
    out = {}
    for r in R:
        if key(r):
            out[(r.get('h'), r['method'])] = r['beta']
    return out


def thin(hh, keep_every):
    """Keep every k-th record plus the first and the last; the long runs would
    otherwise carry 5341 dicts per curve into the figure script."""
    idx = sorted(set([0, len(hh) - 1] + list(range(0, len(hh), keep_every))))
    return [dict(k=hh[i]['k'], nres=hh[i]['nres'], scal=hh[i]['scal'],
                 sync=hh[i]['sync'], q=hh[i]['q'], nJVP=hh[i]['nJVP'])
            for i in idx]


def record(hh, ds, h, method, T, secs, keep_every):
    r = next((x for x in hh if x['nres'] <= TOL), None)
    ns = [x['nres'] for x in hh]
    return dict(tag='long', dataset=ds, h=h, seed=0, method=method,
                T_run=T, secs=secs,
                nres_45=ns[44] if len(ns) > 44 else None,
                nres_end=ns[-1], nres_min=float(np.min(ns)),
                argmin=int(np.argmin(ns)) + 1,
                scal_end=hh[-1]['scal'], sync_end=hh[-1]['sync'],
                T_tol=(r['k'] + 1 if r else None),
                scal_tol=(r['scal'] if r else None),
                sync_tol=(r['sync'] if r else None),
                trace=thin(hh, keep_every))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'a9a'
    res = json.load(open(OUT)) if os.path.exists(OUT) else []
    have = {(r['dataset'], r['h'], r['method']) for r in res}

    if which == 'a9a':
        A, y = load_libsvm('data/a9a.txt', 123)
        BT = betas_from('res_i2.json',
                        lambda r: r['tag'] == 'sweep' and r['seed'] == 0)
        T = int(sys.argv[2]) if len(sys.argv) > 2 else 5341
        for h in (0.0, 1.0):
            rr = np.random.default_rng(int(100 * h))
            parts = (stratified_iid(y, M, rr) if h == 0
                     else feature_shards(A, y, M, h, rr))
            prob = RobustLogistic(A, y, parts)
            for method in ('local', 'msec'):
                if ('a9a', h, method) in have:
                    continue
                bh = BT[(h, method)]
                t = time.time()
                hh = viji(prob, method, T, L1_A9A, beta=bh, Gamma=bh, mem=MEM)
                r = record(hh, 'a9a', h, method, T, time.time() - t, 20)
                res.append(r)
                json.dump(res, open(OUT, 'w'))
                print('[a9a h=%g] %-5s T=%d  nres@45=%.4f -> nres@T=%.4f '
                      '(min %.4f at %d)  scal=%.3g  %.0fs'
                      % (h, method, T, r['nres_45'], r['nres_end'],
                         r['nres_min'], r['argmin'], r['scal_end'], r['secs']),
                      flush=True)
    else:
        A, y = load_libsvm('data/w8a.txt', 300)
        RW = json.load(open('res_w8a.json'))
        BT = {(r.get('h'), r['method']): r['beta'] for r in RW if 'beta' in r}
        # same probe recipe as run_w8a.py / run_w8a2.py, so L1 is identical
        base = RobustLogistic(A, y, stratified_iid(y, M, np.random.default_rng(0)))
        rng = np.random.default_rng(0)
        probe = [base.z0] + [base.Z.proj(np.concatenate(
            [rng.normal(size=300) * .5, rng.normal(size=300) * .1])) for _ in range(4)]
        L1_W8A = max(max(np.linalg.norm(base.jac(a) - base.jac(b), 2)
                         / np.linalg.norm(a - b)
                         for i, a in enumerate(probe) for b in probe[i + 1:]), 0.05)
        print('w8a L1=%.4f' % L1_W8A, flush=True)
        T = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
        for h in (0.0,):
            rr = np.random.default_rng(int(100 * h))
            parts = (stratified_iid(y, M, rr) if h == 0
                     else feature_shards(A, y, M, h, rr))
            prob = RobustLogistic(A, y, parts)
            for method in ('local', 'msec'):
                if ('w8a', h, method) in have:
                    continue
                bh = BT[(h, method)]
                t = time.time()
                hh = viji(prob, method, T, L1_W8A, beta=bh, Gamma=bh, mem=MEM, tol=TOL)
                r = record(hh, 'w8a', h, method, T, time.time() - t, 20)
                res.append(r)
                json.dump(res, open(OUT, 'w'))
                print('[w8a h=%g] %-5s T=%d  nres@45=%.4f -> nres@T=%.4f '
                      '(min %.4f at %d)  scal=%.3g  %.0fs'
                      % (h, method, T, r['nres_45'], r['nres_end'],
                         r['nres_min'], r['argmin'], r['scal_end'], r['secs']),
                      flush=True)
    print('done', which)


if __name__ == '__main__':
    main()
