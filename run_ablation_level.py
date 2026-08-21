"""
Is the outer-iteration gap between Exact-J and the certified methods a property
of the Jacobian surrogate or of the declared inexactness level?

In Table 1 and Table 2 the certified runs cross the tolerance in fewer accepted
outer iterations -- and, on a9a, in fewer synchronisations -- than Exact-J.  That
reads as an approximate Jacobian outperforming the exact one, which is not what
any theorem here claims.  The four methods do not, however, declare the same
level to the inner model (10): Exact-J declares delta = 0, the certified runs
declare bar-delta = 2 beta or delta_k^dir.  The level sets the regularisation
ETA*delta of the inner model, hence the trial step, hence the outer weight
lambda_k = [27((L_1/2)||s_k|| + rho_k)]^{-1}, which is inversely proportional to
the step; and the accuracy of the ergodic output is governed by sum_k lambda_k,
not by T (checks.py: "Gap * sum(lambda) flat for a declared level").

This script isolates the level.  Exact-J is re-run with its own Jacobian and its
own outer rule rho_k = (L_1/2)||s_k|| -- nothing about the method changes -- but
with the inner model given the level a certified run declares.  core.py is
patched in memory only; the file on disk is untouched.

A second job sweeps the declared level for Exact-J alone, because the first one
only shows that the level explains the gap, not which way the gap points.  It
points differently on different instances, so nothing here says that a declared
level is worth having: on a9a the count falls over the whole grid, on I3 the
minimiser moves to 0 as beta grows, and on I1 delta = 0 is the minimiser and any
positive level stops the method inside the horizon.

  python3 run_ablation_level.py [a9a|i3|sweep|all] [out.json]

Result (means over the same seeds/replicas the tables use, T to NRes <= 1e-3):

  a9a, h=0   Exact-J, delta=0            38.0
             Exact-J, delta=bar-delta    27.6      certified, bar-delta    27.6
             Exact-J, delta=delta_k^dir  34.0      certified, delta_k^dir  34.0
  a9a, h=1   Exact-J, delta=0            38.0
             Exact-J, delta=bar-delta    17.8      certified, bar-delta    17.8
             Exact-J, delta=delta_k^dir  31.0      certified, delta_k^dir  31.0

  I3, beta=0.2, delta_k^dir      d=18    40    80   160   320
             Exact-J, delta=0         53.0  58.2  65.2  74.0  82.0
             Exact-J, delta_k^dir     31.2  34.8  40.0  45.8  52.2
             certified (Table 2)      31.4  34.8  40.0  46.0  52.2

so the whole gap is the declared level and none of it is the Jacobian.

  T to the section's tolerance for Exact-J as delta sweeps 0 .. 16 beta

    delta/beta            0   0.03    0.1   0.25    0.5      1      2      4      8     16
    a9a, h=0             38     37     36     34     32     31     27     24     21     18
    a9a, h=1             38     34     31     27     24     21     18     15     13     13
    I3, beta=0.02        57     53     48     48     50     40     72    120    191      -
    I3, beta=0.2         57     48     40     89    135      -      -      -      -      -
    I3, beta=0.8         57     61    120      -      -      -      -      -      -      -
    I1  (tol 1e-4)       26      -      -      -      -      -      -      -      -      -

so the sign of the effect is instance-dependent and the T column of Table 1 and
of Table 2 orders declared levels on the instances shown, not methods.
"""
import json
import sys
import time
import types

import numpy as np

# ------------------------------------------------------------- patched core
# core.py hard-codes dbar = 0 for mode='exact'.  FORCE_DBAR overrides it and
# nothing else: the surrogate is still nabla F(v_k) and the outer parameter is
# still rho_k = (L_1/2)||s_k||.
_SRC = open('core.py').read()
_OLD = "    if mode == 'exact':\n        dbar = 0.0"
_NEW = "    if mode == 'exact':\n        dbar = 0.0 if FORCE_DBAR is None else float(FORCE_DBAR)"
assert _OLD in _SRC, 'core.py no longer has the exact-mode branch this patch targets'
core = types.ModuleType('core_level')
core.__dict__['__file__'] = 'core.py'
exec(compile(_SRC.replace(_OLD, _NEW).replace(
    'ETA = 10.0', 'ETA = 10.0\nFORCE_DBAR = None', 1), 'core.py<patched>', 'exec'),
    core.__dict__)

from constants import beta_hat, dataset                        # noqa: E402
from problems import (CubicBilinear, PlantedSimilarity,        # noqa: E402
                      RobustLogistic, feature_shards, stratified_iid)

TOL = 1e-3

# The section states its tolerance in the gap, the quantity the rate theorems
# bound, rather than in the natural residual.  GAP switches this script to the
# same reading: the trajectories are unchanged and only the iteration at which
# each run is cut differs.  Gap(z_0) is evaluated at the common starting point,
# so the threshold is the same for every partition of an instance.
GAP = '--gap' in sys.argv
GTOL = 1e-3


def T_at(hist, tol=TOL, gtol=None):
    if gtol is not None:
        r = next((x for x in hist if x['gap'] <= gtol), None)
    else:
        r = next((x for x in hist if x['nres'] <= tol), None)
    return (r['k'] + 1) if r else None


def run(P, L1, beta, mode, dbar, tol=TOL, **kw):
    core.FORCE_DBAR = dbar
    t = time.time()
    gtol = GTOL * core.dual_gap(P, P.z0) if GAP else None
    hist = core.viji(P, mode, kw.pop('T'), L1, beta=beta, Gamma=beta,
                     gtol=gtol, **kw)
    core.FORCE_DBAR = None
    return T_at(hist, tol, gtol), time.time() - t


def a9a_cells(res):
    A, y, base, C, CHK = dataset('a9a')
    M, MEM, L1 = C['M'], C['mem'], C['L1']
    for h in (0.0, 1.0):
        for seed in range(5):
            rr = np.random.default_rng(1000 * seed + int(100 * h))
            parts = (stratified_iid(y, M, rr) if h == 0.0
                     else feature_shards(A, y, M, h, rr))
            P = RobustLogistic(A, y, parts)
            bh = beta_hat(P, CHK)
            cfg = [('Exact-J, delta=0', 'exact', None, {}),
                   ('Exact-J, delta=bar-delta', 'exact', 2 * bh, {}),
                   ('Exact-J, delta=delta_k^dir', 'exact', 2 * bh,
                    dict(model_delta='self')),
                   ('certified, bar-delta', 'cold', None,
                    dict(model_delta='envelope')),
                   ('certified, delta_k^dir', 'cold', None,
                    dict(model_delta='self'))]
            for label, mode, dbar, kw in cfg:
                T, secs = run(P, L1, bh, mode, dbar, T=45, mem=MEM, **kw)
                res.append(dict(inst='a9a', h=h, seed=seed, run=label,
                                beta=bh, T=T, secs=secs))
                print('a9a h=%g seed=%d %-27s T=%s' % (h, seed, label, T),
                      flush=True)


def i3_cells(res):
    for p in (18, 40, 80, 160, 320):
        for real in range(5):
            P = PlantedSimilarity(p=p, M=8, beta=0.2, seed=300 + real)
            cfg = [('Exact-J, delta=0', 'exact', None, dict(refresh=1)),
                   ('Exact-J, delta=delta_k^dir', 'exact', 0.4,
                    dict(refresh=1, model_delta='self')),
                   ('certified, delta_k^dir', 'hybrid', None,
                    dict(model_delta='self'))]
            for label, mode, dbar, kw in cfg:
                T, secs = run(P, P.L1, 0.2, mode, dbar, T=200, mem=8, **kw)
                res.append(dict(inst='I3', p=p, real=real, run=label,
                                T=T, secs=secs))
                print('I3 d=%d real=%d %-27s T=%s' % (p, real, label, T),
                      flush=True)


def level_sweep(res):
    """T(delta) for Exact-J alone: which declared level is cheaper, and is the
    answer the same on every instance?"""
    grid = [0.0, 0.03, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]   # units of beta

    def one(tag, P, L1, beta, T, tol, mem, **kw):
        for c in grid:
            Tt, secs = run(P, L1, beta, 'exact', None if c == 0.0 else c * beta,
                           tol=tol, T=T, mem=mem, **kw)
            res.append(dict(inst=tag, job='sweep', mult=c, beta=beta,
                            tol=tol, T=Tt, secs=secs))
            print('%-14s delta=%5.2f*beta  T=%s' % (tag, c, Tt), flush=True)

    A, y, base, C, CHK = dataset('a9a')
    M, MEM, L1 = C['M'], C['mem'], C['L1']
    for h in (0.0, 1.0):
        rr = np.random.default_rng(int(100 * h))
        parts = (stratified_iid(y, M, rr) if h == 0.0
                 else feature_shards(A, y, M, h, rr))
        P = RobustLogistic(A, y, parts)
        one('a9a h=%g' % h, P, L1, beta_hat(P, CHK), 45, TOL, MEM, refresh=1)
    for b in (0.02, 0.2, 0.8):
        P = PlantedSimilarity(p=18, M=8, beta=b, seed=300)
        one('I3 b=%g' % b, P, P.L1, b, 200, TOL, 8, refresh=1)
    P = CubicBilinear(d=50, rho=1e-3, M=8, R=2.0, seed=0)
    one('I1', P, P.L1, P.beta, 600, 1e-4, 8, refresh=1)


def summary(res):
    print('\nmeans over seeds/replicas, T to %s'
          % ('Gap <= %g Gap(z_0)' % GTOL if GAP else 'NRes <= %g' % TOL))
    for h in (0.0, 1.0):
        rows = [r for r in res if r['inst'] == 'a9a' and r.get('h') == h
                and r.get('job') != 'sweep']
        if not rows:
            continue
        print('  a9a, h=%g' % h)
        for label in dict.fromkeys(r['run'] for r in rows):
            v = [r['T'] for r in rows if r['run'] == label]
            print('    %-27s %.1f' % (label, float(np.mean(v))))
    rows = [r for r in res if r['inst'] == 'I3' and r.get('job') != 'sweep']
    if rows:
        print('  I3, beta=0.2')
        for label in dict.fromkeys(r['run'] for r in rows):
            line = '    %-27s' % label
            for p in (18, 40, 80, 160, 320):
                v = [r['T'] for r in rows if r['run'] == label and r['p'] == p]
                line += ' %5.1f' % float(np.mean(v))
            print(line)
    rows = [r for r in res if r.get('job') == 'sweep']
    if rows:
        grid = sorted(dict.fromkeys(r['mult'] for r in rows))
        print('  T for Exact-J as the declared level sweeps 0 .. 16 beta')
        print('    %-16s' % 'delta/beta' + ''.join('%7g' % c for c in grid))
        for tag in dict.fromkeys(r['inst'] for r in rows):
            line = '    %-16s' % tag
            for c in grid:
                v = [r['T'] for r in rows if r['inst'] == tag and r['mult'] == c]
                line += '%7s' % (v[0] if v and v[0] is not None else '-')
            print(line)


def main():
    pos = [x for x in sys.argv[1:] if not x.startswith('--')]
    job = pos[0] if pos else 'all'
    out = pos[1] if len(pos) > 1 else ('res_ablation_level%s.json'
                                       % ('_gap' if GAP else ''))
    res = []
    if job in ('a9a', 'all'):
        a9a_cells(res)
        json.dump(res, open(out, 'w'))
    if job in ('i3', 'all'):
        i3_cells(res)
        json.dump(res, open(out, 'w'))
    if job in ('sweep', 'all'):
        level_sweep(res)
        json.dump(res, open(out, 'w'))
    summary(res)


if __name__ == '__main__':
    main()
