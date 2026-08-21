"""
Table 1 of Section 6 read in the gap rather than in the natural residual.

  run_gaptol.py [job] [out.json]      job in {a9a, w8a, eg, all}

Every count of Table 1 is currently taken at NRes <= 1e-3.  NRes is not the
quantity the rate theorems bound; the gap is.  This driver re-runs exactly the
configurations of Table 1 and stops each of them at

    Gap(z_tilde_T) <= GTOL * Gap(z_0),

with Gap(z_0) evaluated once per data set at the common starting point z_0 = 0
and therefore identical for every partition of that data set, so the threshold
is comparable across the table.  The trajectories are the ones the NRes table
already reports -- the surrogate, the outer step, the inner solver and the seeds
are unchanged -- and only the iteration at which each run is cut differs.
"""
import numpy as np, json, os, sys, time

from core import viji, extragradient, dual_gap
from problems import RobustLogistic, stratified_iid, feature_shards
from constants import dataset, beta_hat

GTOL = 1e-3

# The free surrogates need thousands of iterations, the certified and exact ones
# tens; the caps are the ones the NRes runs used, and none of them binds here.
CAP = {'exact': 90, 'exact-lazy5': 90, 'cold': 90, 'hybrid': 90,
       'cold-self': 90, 'hybrid-self': 90, 'local': 60000, 'msec': 60000}
KW = {'exact': dict(refresh=1), 'exact-lazy5': dict(refresh=5),
      'local': {}, 'msec': {},
      'cold': dict(model_delta='envelope'), 'hybrid': dict(model_delta='envelope'),
      'cold-self': dict(model_delta='self'), 'hybrid-self': dict(model_delta='self')}
METHODS = ['exact', 'exact-lazy5', 'local', 'msec',
           'cold', 'hybrid', 'cold-self', 'hybrid-self']

# a9a: five heterogeneity seeds at the two levels Table 1 shows; w8a: one partition.
SEEDS = [0, 1, 2, 3, 4]
EG_CAP = {'a9a': 30000, 'w8a': 33400}


def gap0_of(prob):
    """Gap(z_0): one number per data set, partition-invariant since z_0 and F are."""
    return dual_gap(prob, prob.z0)


def partition(A, y, M, h, seed):
    rr = np.random.default_rng(1000 * seed + int(100 * h))
    return stratified_iid(y, M, rr) if h == 0.0 else feature_shards(A, y, M, h, rr)


def one(prob, ds, h, seed, bh, L1, mem, g0, method):
    t = time.time()
    hh = viji(prob, method.split('-')[0], CAP[method], L1, beta=bh, Gamma=bh,
              mem=mem, gtol=GTOL * g0, **KW[method])
    r = next((x for x in hh if x['gap'] <= GTOL * g0), None)
    return dict(tag='gaptol', dataset=ds, h=h, seed=seed, method=method,
                beta=bh, gap0=g0, gtol=GTOL,
                T_gtol=(r['k'] + 1 if r else None),
                scal_gtol=(r['scal'] if r else None),
                sync_gtol=(r['sync'] if r else None),
                jvp_gtol=(r['nJVP'] if r else None),
                Q_gtol=(sum(x['q'] for x in hh[:r['k'] + 1]) if r else None),
                T_end=len(hh), gap_end=hh[-1]['gap'], nres_end=hh[-1]['nres'],
                scal_end=hh[-1]['scal'], reached=r is not None,
                secs=time.time() - t)


def run_cell(ds, h, seed, out, res):
    A, y, base, C, CHK = dataset(ds)
    prob = RobustLogistic(A, y, partition(A, y, C['M'], h, seed))
    bh, g0 = beta_hat(prob, CHK), gap0_of(prob)
    print('[%s h=%g seed=%d] beta_hat=%.4f gap0=%.6f' % (ds, h, seed, bh, g0), flush=True)
    for m in METHODS:
        if any(r['dataset'] == ds and r['h'] == h and r['seed'] == seed
               and r['method'] == m for r in res):
            continue
        rec = one(prob, ds, h, seed, bh, C['L1'], C['mem'], g0, m)
        res.append(rec)
        json.dump(res, open(out, 'w'))
        print('  %-13s T@gap=%-7s scal@gap=%-10s gap_end=%.2e %.0fs'
              % (m, rec['T_gtol'], rec['scal_gtol'], rec['gap_end'], rec['secs']),
              flush=True)


def run_eg(ds, out, res):
    """The first-order baseline at the step it has a guarantee for, gamma=1/L_F.

    It uses only global information, so one run serves every partition."""
    if any(r['dataset'] == ds and r['method'] == 'extragradient' for r in res):
        return
    A, y, base, C, CHK = dataset(ds)
    g0 = gap0_of(base)
    t = time.time()
    hh = extragradient(base, EG_CAP[ds], 1.0 / C['L_F'], gtol=GTOL * g0, every=1)
    r = next((x for x in hh if x['gap'] <= GTOL * g0), None)
    res.append(dict(tag='gaptol', dataset=ds, h=None, seed=None,
                    method='extragradient', beta=None, gap0=g0, gtol=GTOL,
                    T_gtol=(r['k'] + 1 if r else None),
                    scal_gtol=(r['scal'] if r else None),
                    sync_gtol=(r['sync'] if r else None), jvp_gtol=0, Q_gtol=0,
                    T_end=hh[-1]['k'] + 1, gap_end=hh[-1]['gap'],
                    nres_end=hh[-1]['nres'], scal_end=hh[-1]['scal'],
                    reached=r is not None, secs=time.time() - t))
    json.dump(res, open(out, 'w'))
    print('[%s] extragradient T@gap=%s scal@gap=%s %.0fs'
          % (ds, res[-1]['T_gtol'], res[-1]['scal_gtol'], res[-1]['secs']), flush=True)


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else 'all'
    out = sys.argv[2] if len(sys.argv) > 2 else 'res_gaptol_%s.json' % job.replace(':', '_')
    res = json.load(open(out)) if os.path.exists(out) else []
    if job.startswith('cell:'):            # one partition per process, for sharding
        _, ds, h, seed = job.split(':')
        run_cell(ds, float(h), int(seed), out, res)
        json.dump(res, open(out, 'w'))
        print('done ->', out)
        return
    if job in ('a9a', 'all'):
        for h in (0.0, 1.0):
            for seed in SEEDS:
                run_cell('a9a', h, seed, out, res)
    if job in ('w8a', 'all'):
        run_cell('w8a', 0.0, 0, out, res)
    if job in ('eg', 'all'):
        for ds in ('a9a', 'w8a'):
            run_eg(ds, out, res)
    json.dump(res, open(out, 'w'))
    print('done ->', out)


if __name__ == '__main__':
    main()
