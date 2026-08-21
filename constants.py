"""
Every constant that more than one run script needs, defined once.

Section 6 fixes  L_1, the checkpoint set T of the measured similarity radius,
the residual scale eta and the first-order step per data set, and then freezes
them.  Previously each run script rebuilt them from its own copy of the recipe;
they are built here instead, cached in consts_<name>.json, and imported, so a
constant cannot differ between two runs that the text compares.
"""
import json, os
import numpy as np

from core import viji, extragradient, inner_solve
from problems import RobustLogistic, load_libsvm, stratified_iid

# --------------------------------------------------------------------- recipes
def probe_set(base, d, n_probe, seed=0):
    """Fixed probe points: z_0 and n_probe random feasible points."""
    rng = np.random.default_rng(seed)
    return [base.z0] + [base.Z.proj(np.concatenate(
        [rng.normal(size=d) * .5, rng.normal(size=d) * .1])) for _ in range(n_probe)]


def est_L1(prob, pts):
    """Largest observed ratio ||grad F(z)-grad F(z')||_op / ||z-z'|| on the probe
    set: a lower estimate of the Jacobian-Lipschitz modulus, not a bound."""
    return max(np.linalg.norm(prob.jac(a) - prob.jac(b), 2) / np.linalg.norm(a - b)
               for i, a in enumerate(pts) for b in pts[i + 1:])


def checkpoints(base, L1, idx, n_traj):
    """Replay one high-accuracy reference trajectory (global information only, so
    it is the same for every partition) and keep the outer points at idx."""
    p = base.p
    traj, _x0, _s, _x = [], base.z0.copy(), np.zeros(p), base.z0.copy()
    for _ in range(n_traj):
        v = base.Z.proj(_x0 + _s)
        traj.append(v.copy())
        xk, _, _, _ = inner_solve(base, v, base.F(v), base.jac(v), 0.0, L1, x_warm=_x)
        ns = np.linalg.norm(xk - v)
        _s = _s - ((1 / 27.) / (L1 * ns) if ns > 0 else 1e6) * base.F(xk)
        _x = xk
    return [traj[i] for i in idx]


def beta_hat(prob, CHK):
    """Measured similarity radius (39): max over the checkpoints of the exact
    operator-norm distance between the server and the global Jacobian."""
    return max(float(np.linalg.norm(prob.jac1(z) - prob.jac(z), 2)) for z in CHK)


# ------------------------------------------------------------ first-order step
#  The baseline is the only method whose scalar parameter is tuned, and it is
#  tuned on the very quantity the comparison reports.  gamma = c / L_F with
#  L_F = sup_Z ||grad F||_op the analytic Lipschitz modulus; c = 1 is the
#  textbook extragradient step and the grid extends well past the range in
#  which the iteration is guaranteed to converge.
EG_GRID = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]


def tune_eg(prob, cap, tol, grid=EG_GRID, every=1, screen=None, verbose=True):
    """Run extragradient at gamma = c/L_F for every c in the grid and keep the
    run that reaches tol in the fewest operator reductions; if none reaches it,
    keep the one with the smallest final residual.  Returns (c, hist, table).

    screen: when the full budget is expensive, select on a short prefix of it and
    then rerun only the winner to cap.  The selection criterion is unchanged."""
    LF = prob.L0_hint()
    best, best_key, table = None, None, []
    for c in grid:
        hh = extragradient(prob, screen or cap, c / LF, tol=tol, every=every)
        r = next((x for x in hh if x['nres'] <= tol), None)
        key = (0, r['scal']) if r else (1, hh[-1]['nres'])
        table.append(dict(c=c, gamma=c / LF, T_tol=(r['k'] + 1 if r else None),
                          scal_tol=(r['scal'] if r else None),
                          nres_end=float(hh[-1]['nres']), T_end=hh[-1]['k'] + 1))
        if verbose:
            print('    EG c=%-5.1f gamma=%.4g  T@tol=%-7s nres_end=%.3e'
                  % (c, c / LF, table[-1]['T_tol'], table[-1]['nres_end']), flush=True)
        if best_key is None or key < best_key:
            best_key, best = key, (c, hh)
    c = best[0]
    if screen and screen < cap and best[1][-1]['nres'] > tol:
        best = (c, extragradient(prob, cap, c / LF, tol=tol, every=every))
    return best[0], best[1], table


# ---------------------------------------------------------------- data sets
_SPEC = {
    'a9a': dict(path='data/a9a.txt', d=123, M=25, mem=20, n_probe=7,
                n_traj=30, chk_idx=(0, 3, 7, 12, 20, 29)),
    'w8a': dict(path='data/w8a.txt', d=300, M=25, mem=20, n_probe=4,
                n_traj=24, chk_idx=(0, 3, 8, 15, 23)),
}


def dataset(name):
    """(A, y, base problem, constants dict, checkpoint list).  The constants are
    cached; delete consts_<name>.json to force a recomputation."""
    sp = _SPEC[name]
    A, y = load_libsvm(sp['path'], sp['d'])
    base = RobustLogistic(A, y, stratified_iid(y, sp['M'], np.random.default_rng(0)))
    cache = 'consts_%s.json' % name
    if os.path.exists(cache):
        C = json.load(open(cache))
        CHK = [np.array(z) for z in C.pop('CHK')]
    else:
        probe = probe_set(base, sp['d'], sp['n_probe'])
        L1 = max(est_L1(base, probe), 0.05)
        CHK = checkpoints(base, L1, sp['chk_idx'], sp['n_traj'])
        C = dict(name=name, N=int(A.shape[0]), d=sp['d'], p=base.p, M=sp['M'],
                 mem=sp['mem'], L1=float(L1), L_F=float(base.L0_hint()),
                 eta=float(base.eta_nres), D=float(base.Z.D),
                 Rw=base.Rw, Rr=base.Rr, gam=base.gam, lam=base.lam,
                 n_probe=sp['n_probe'], n_chk=len(sp['chk_idx']),
                 chk_idx=list(sp['chk_idx']), n_traj=sp['n_traj'])
        json.dump(dict(C, CHK=[z.tolist() for z in CHK]), open(cache, 'w'))
    return A, y, base, C, CHK


# ------------------------------------------------------- rate-study fit windows
def rate_windows(RR, beta=None):
    """Largest ranges of T in which the inner certificate holds at every
    iteration of every replica, one per family of curves.  Past them the
    tolerance the certificate requires falls below the accuracy at which the
    inner gap can be evaluated in double precision."""
    b = beta if beta is not None else max(r['beta'] for r in RR)

    def tcert(m):
        rs = [r for r in RR if r['method'] == m and r['beta'] == b]
        return min(next((i + 1 for i, o in enumerate(r['inner_ok_series']) if not o),
                        len(r['T']) + 1) - 1 for r in rs)

    w1 = (20, min(tcert('exact'), tcert('hybrid-self')))
    hi = min(tcert('local'), tcert('hybrid'))
    return w1, (int(round(hi / 2)), hi), b
