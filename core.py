"""
Core solver for the controlled numerical study.

VIJI (Agafonov et al. 2024, Algorithm 1) with several distributed Jacobian models,
including the certified residual quasi-Newton refinement of the manuscript.

Accounting conventions (manuscript, Sec. 3):
  * server is worker 1 (index 0); F_1, grad F_1 and local JVPs are free
  * a global operator value or a global JVP = 1 synchronisation, M p scalars
  * a global Jacobian                      = 1 synchronisation, M p^2 scalars
  * NRes / gap evaluations are diagnostics: they are NOT communicated and are
    counted separately, in Counter.nF_diag, so that the exclusion is auditable
"""
import numpy as np

ETA = 10.0


# ----------------------------------------------------------------------------- geometry
class Box:
    """Z = [-R, R]^p."""
    def __init__(self, p, R):
        self.p, self.R = p, R
        self.D = 2.0 * R * np.sqrt(p)

    def proj(self, z):
        return np.clip(z, -self.R, self.R)

    def support(self, g):                      # max_{x in Z} <g, x>
        return self.R * np.abs(g).sum()


class BallProduct:
    """Z = {||w|| <= Rw} x {||r|| <= Rr},  w = z[:d], r = z[d:]."""
    def __init__(self, d, Rw, Rr):
        self.d, self.Rw, self.Rr = d, Rw, Rr
        self.p = 2 * d
        self.D = 2.0 * np.sqrt(Rw ** 2 + Rr ** 2)

    def proj(self, z):
        d, out = self.d, np.array(z, dtype=float, copy=True)
        nw = np.linalg.norm(out[:d])
        if nw > self.Rw:
            out[:d] *= self.Rw / nw
        nr = np.linalg.norm(out[d:])
        if nr > self.Rr:
            out[d:] *= self.Rr / nr
        return out

    def support(self, g):
        d = self.d
        return self.Rw * np.linalg.norm(g[:d]) + self.Rr * np.linalg.norm(g[d:])


# ----------------------------------------------------------------------------- gap
def dual_gap(prob, z, Fz=None):
    """
    Standard (dual) gap   sup_{u in Z} <F(z), z - u>  in closed form via the
    support function of Z.  For monotone F it upper bounds the Minty gap
    sup_u <F(u), z - u>, so a decay rate verified for it holds a fortiori for
    the quantity the rate theorems bound.
    """
    g = prob.F(z) if Fz is None else Fz
    return float(g @ z) + prob.Z.support(-g)


# ----------------------------------------------------------------------------- inner solver
def inner_solve(prob, v, Fv, J, delta, L1, x_warm=None, max_it=600):
    """
    Approximately solve   find x in Z : <Omega_v(x), y - x> >= 0 for all y in Z,
        Omega_v(x) = F(v) + J(x-v) + (ETA*delta + 5 L1 ||x-v||)(x-v),
    to the VIJI inner certificate (12)
        sup_{y in Z} <Omega_v(x), x - y> <= (L1/2)||x-v||^3 + delta ||x-v||^2.
    Extragradient on the model operator (correct for constrained Z).
    """
    Z = prob.Z
    x = v.copy() if x_warm is None else Z.proj(x_warm)
    LOm = prob.opnorm_hint(J) + ETA * delta + 10.0 * L1 * Z.D + 1e-12
    gam = 1.0 / LOm

    def Om(u):
        s = u - v
        return Fv + J @ s + (ETA * delta + 5.0 * L1 * np.linalg.norm(s)) * s

    def gapratio(u):
        g = Om(u)
        lhs = float(g @ u) + Z.support(-g)
        s = np.linalg.norm(u - v)
        rhs = 0.5 * L1 * s ** 3 + delta * s ** 2
        return lhs, rhs

    best, best_ratio, met, k = x, np.inf, False, 0
    for k in range(1, max_it + 1):
        xb = Z.proj(x - gam * Om(x))
        xn = Z.proj(x - gam * Om(xb))
        step = np.linalg.norm(xn - x)
        x = xn
        if k % 4 == 0 or step <= 1e-15:
            lhs, rhs = gapratio(x)
            ratio = lhs / rhs if rhs > 0 else np.inf
            if ratio < best_ratio:
                best_ratio, best = ratio, x.copy()
            if lhs <= rhs:
                met = True
                break
        if step <= 1e-15:
            break
    if not met:
        lhs, rhs = gapratio(x)
        if rhs > 0 and lhs / rhs < best_ratio:
            best_ratio, best = lhs / rhs, x.copy()
        met = bool(best_ratio <= 1.0)
    return best, met, best_ratio, k


# ----------------------------------------------------------------------------- surrogates
def proj_opnorm(B, Gamma):
    """Frobenius-metric projection onto {||B||_op <= Gamma} = singular-value clipping."""
    if Gamma is None or B is None:
        return B
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    if s.size == 0 or s[0] <= Gamma:
        return B
    return (U * np.minimum(s, Gamma)) @ Vt


def multisecant(S, Y, Gamma, rtol=1e-6):
    """B = Y S^+ with rank-revealing truncation, projected onto the op-norm ball."""
    if S.shape[1] == 0:
        return None
    sc = np.linalg.norm(S, axis=0)
    sc[sc == 0] = 1.0
    Sn, Yn = S / sc, Y / sc
    U, s, Vt = np.linalg.svd(Sn, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return None
    keep = s > rtol * s[0]
    if not keep.any():
        return None
    Sp = (Vt[keep].T * (1.0 / s[keep])) @ U[:, keep].T
    return proj_opnorm(Yn @ Sp, Gamma)


def damped_broyden(S, Y, m, Gamma):
    """Residual Damped L-Broyden, eq. (21) of the base paper, started from B = 0."""
    if S.shape[1] == 0:
        return None
    B = np.zeros((S.shape[0], S.shape[0]))
    for j in range(S.shape[1]):
        s, y = S[:, j], Y[:, j]
        ns2 = float(s @ s)
        if ns2 == 0:
            continue
        B = B + np.outer(y - B @ s, s) / ((m + 1) * ns2)
    return proj_opnorm(B, Gamma)


# ----------------------------------------------------------------------------- accounting
class Counter:
    def __init__(self):
        self.sync = self.scal = self.nF = self.nJVP = self.nJ = 0
        self.nF_diag = 0            # operator values spent only on NRes / gap

    def op(self, M, p):
        self.sync += 1; self.scal += M * p; self.nF += 1

    def jvp(self, M, p):
        self.sync += 1; self.scal += M * p; self.nJVP += 1

    def jac(self, M, p):
        self.sync += 1; self.scal += M * p * p; self.nJ += 1

    def diag(self, n=1):
        self.nF_diag += n

    def snap(self):
        return dict(sync=self.sync, scal=self.scal, nF=self.nF,
                    nJVP=self.nJVP, nJ=self.nJ, nF_diag=self.nF_diag)


# ----------------------------------------------------------------------------- VIJI
def viji(prob, mode, T, L1, beta=None, Gamma=None, mem=8, lam_cap=1e6,
         refresh=1, max_jvp=None, diag_every=0, beta_rule='directional',
         model_delta='envelope', inner_max=600, self_bisect=10, self_slack=1.0,
         inner_cap=0, tol=None, gtol=None, diag_stride=1, step_mult=1.0):
    """
    mode:
      'exact'  J = grad F(v)                        delta = 0        M p^2 per refresh
      'local'  J = grad F_1(v)                      delta = beta     no matrix traffic
      'msec'   J = grad F_1(v) + residual projected multisecant, delta = beta+Gamma, uncertified
      'damped' J = grad F_1(v) + residual damped L-Broyden, delta = beta+Gamma, uncertified
      'cold'   certified refinement, B_k = 0
      'hybrid' certified refinement, recycled residual-QN prior
      'zero'   J = 0                                delta = L0       (first-order control)

    beta_rule: 'directional' (default) or 'zero' -- the two readings of the
      outer regularization parameter of a step satisfying (11); see the comment
      at the step.  'envelope' makes the certified methods use the uniform
      envelope in the outer step as well.

    step_mult: multiplies the outer step (12), whose constant 27 comes from the
      analysis and is not fitted.  It is 1 in every run the paper reports; the
      grid is used only by `run_diag.py mult`, which measures what the second-
      order methods would gain from the one fitted scalar the first-order
      baseline is given, and therefore how much of the iteration comparison is
      an artefact of that asymmetry.

    diag_stride: evaluate NRes and the dual gap only every diag_stride-th
      iteration (always on the first and the last).  Each of the three costs one
      full pass over the whole data set, which is a third of the cost of an outer
      iteration of a free surrogate -- irrelevant at T = 45, dominant at
      T = 30 000.  On the skipped iterations the previous value is carried
      forward and the record is flagged diag=False, so a tolerance crossing is
      still detected at a genuine evaluation and is located to within
      diag_stride iterations.  Everything else (counters, q_k, step lengths) is
      recorded at every iteration.
    """
    Z, p, M = prob.Z, prob.p, prob.M
    cnt = Counter()
    if mode == 'exact':
        dbar = 0.0
    elif mode == 'local':
        dbar = beta
    elif mode == 'zero':
        dbar = prob.L0_hint()
    else:
        dbar = (beta or 0.0) + (Gamma or 0.0)

    x0 = prob.z0.copy()
    s = np.zeros(p)
    x = x0.copy()
    lam_sum, lam_x = 0.0, np.zeros(p)
    hist = []

    S_res = np.zeros((p, 0)); Y_res = np.zeros((p, 0))
    U_jvp = np.zeros((p, 0)); H_jvp = np.zeros((p, 0))
    Jcache, age = None, 10 ** 9
    _nres = _nres_last = 1.0                      # NRes(z_0) = 1 by construction
    _gap = float(dual_gap(prob, x0))

    for k in range(T):
        v = Z.proj(x0 + s)
        Fv = prob.F(v); cnt.op(M, p)
        F1v = prob.F1(v)

        if mode == 'exact':
            if age >= refresh:
                Jcache = prob.jac(v); cnt.jac(M, p); age = 1
            else:
                age += 1
            J0, J1 = Jcache, None
        elif mode == 'zero':
            J0, J1 = np.zeros((p, p)), None
        else:
            J1 = prob.jac1(v)
            if mode == 'local':
                J0 = J1
            elif mode == 'damped':
                B = damped_broyden(S_res[:, -mem:], Y_res[:, -mem:], mem, Gamma)
                J0 = J1 + (B if B is not None else 0.0)
            elif mode == 'msec':
                B = multisecant(S_res[:, -mem:], Y_res[:, -mem:], Gamma)
                J0 = J1 + (B if B is not None else 0.0)
            elif mode == 'cold':
                J0 = J1
            else:
                S = np.hstack([S_res[:, -mem:], U_jvp[:, -mem:]])
                Y = np.hstack([Y_res[:, -mem:], H_jvp[:, -mem:]])
                B = multisecant(S, Y, Gamma)
                J0 = J1 + (B if B is not None else 0.0)

        Uk = np.zeros((p, 0)); Ck = 0.0
        q_k = fails = 0
        tau_k = np.inf              # min ||s_{k,r}|| over the FAILED candidates
        ratio0 = np.nan
        cap = p if max_jvp is None else min(p, max_jvp)
        certified = (mode in ('cold', 'hybrid'))
        forced = False
        while True:
            J = J0 + Ck
            dmod = dbar
            if model_delta == 'self':
                # delta_k^dir: the smallest model level that its own inner
                # solution certifies, i.e. the fixed point of
                # d = (L1/2)||x_d - v||, capped by the a-priori envelope dbar
                # (bisection, warm-started).  The bisection returns the upper
                # bracket, so the level it reports satisfies the directional
                # scale with slack at most dbar/2^self_bisect.  Every solve here
                # is server-local -- inner_solve touches no counter -- so the
                # search costs iterations, not communication.
                lo, hi, xw = 0.0, dbar, x
                for _ in range(self_bisect):
                    mid = 0.5 * (lo + hi)
                    xt, _, _, _ = inner_solve(prob, v, Fv, J, mid, L1,
                                              x_warm=xw, max_it=max(120, inner_max // 4))
                    xw = xt
                    if 0.5 * L1 * np.linalg.norm(xt - v) > mid:
                        lo = mid
                    else:
                        hi = mid
                dmod = min(self_slack * hi, dbar) if dbar > 0 else self_slack * hi
            xk, inner_ok, inner_ratio, n_in = inner_solve(prob, v, Fv, J, dmod, L1,
                                                          x_warm=x, max_it=inner_max)
            if inner_cap > inner_max:
                budget = inner_max
                while not inner_ok and budget < inner_cap:
                    budget = min(2 * budget, inner_cap)
                    xk, inner_ok, inner_ratio, n_in = inner_solve(
                        prob, v, Fv, J, dmod, L1, x_warm=xk, max_it=budget)
            if not certified:
                break
            sk = xk - v
            nsk = np.linalg.norm(sk)
            if nsk == 0:
                break
            Jglob_s = prob.jvp(v, sk); cnt.jvp(M, p); q_k += 1
            e = Jglob_s - J @ sk
            thr = 0.5 * L1 * nsk ** 2
            if q_k == 1:
                ratio0 = np.linalg.norm(e) / thr if thr > 0 else np.inf
            if np.linalg.norm(e) <= thr:
                break
            fails += 1
            tau_k = min(tau_k, nsk)
            if q_k >= cap:
                forced = True
                break
            w = sk - (Uk @ (Uk.T @ sk) if Uk.shape[1] else 0.0)
            nw = np.linalg.norm(w)
            if nw <= 1e-13 * nsk:
                forced = True
                break
            u = w / nw
            Hu = e / nw                                     # exact action of H_k on u
            Ck = Ck + np.outer(Hu, u)
            Uk = np.hstack([Uk, u[:, None]])
            Ru = Hu + ((J0 - J1) @ u if J1 is not None else 0.0)   # R_k u, recycled
            U_jvp = np.hstack([U_jvp, u[:, None]])
            H_jvp = np.hstack([H_jvp, Ru[:, None]])

        sk = xk - v
        nsk = np.linalg.norm(sk)
        Fx = prob.F(xk); cnt.op(M, p)
        F1x = prob.F1(xk)
        if nsk > 0:
            S_res = np.hstack([S_res, sk[:, None]])
            Y_res = np.hstack([Y_res, ((Fx - F1x) - (Fv - F1v))[:, None]])
            S_res, Y_res = S_res[:, -3 * mem:], Y_res[:, -3 * mem:]
            U_jvp, H_jvp = U_jvp[:, -3 * mem:], H_jvp[:, -3 * mem:]

        # Outer step.  beta_k is the inexactness level the accepted step
        # certifies: for Exact-J and for a certified step the directional
        # condition (11) bounds it by (L_1/2)||s_k||, for the uncertified
        # surrogates it is the declared uniform envelope.  beta_rule='zero'
        # is the other admissible reading of (11), in which the directional
        # error is already carried by the (L_1/2)||s_k|| term of the
        # denominator; Section 6.1 reports both.
        directional = (mode == 'exact') or (mode in ('cold', 'hybrid')
                                            and beta_rule != 'envelope')
        if directional:
            beta_k = 0.0 if beta_rule == 'zero' else 0.5 * L1 * nsk
        else:
            beta_k = dbar
        den = 0.5 * L1 * nsk + beta_k
        lam = min((step_mult / 27.0) / den, lam_cap) if den > 0 else lam_cap
        s = s - lam * Fx
        lam_sum += lam; lam_x = lam_x + lam * xk
        x = xk

        erg = lam_x / lam_sum
        diag = (diag_stride <= 1 or k % diag_stride == 0 or k == T - 1)
        if diag:
            _nres, _nres_last = prob.nres(erg), prob.nres(xk)
            _gap = dual_gap(prob, erg)
            cnt.diag(3)             # three full operator passes, not communicated
        # delta_mod is the level the inner model was actually given at the
        # accepted candidate, and delta_capped records whether the a-priori
        # envelope is what produced it; at the directional level the two model
        # levels coincide exactly on the capped iterations, which is the only
        # way the reported separation between them could be an artefact.
        rec = dict(k=k, q=q_k, fails=fails, forced=forced, nsk=nsk,
                   delta_mod=float(dmod), delta_bar=float(dbar),
                   delta_capped=bool(dbar > 0 and dmod >= dbar * (1 - 1e-12)),
                   tau=(float(tau_k) if np.isfinite(tau_k) else None),
                   p=p, L1=L1,
                   inner_ok=bool(inner_ok), inner_ratio=float(inner_ratio),
                   n_inner=n_in, ratio0=float(ratio0), lam=lam,
                   lam_capped=bool(lam >= lam_cap * (1 - 1e-12)),
                   nres=_nres, nres_last=_nres_last, gap=_gap, diag=bool(diag),
                   **cnt.snap())
        if diag_every and (k % diag_every == 0):
            Gtrue = prob.jac(v)
            E = Gtrue - J
            rec['e_op'] = float(np.linalg.norm(E, 2))
            rec['e_dir'] = float(np.linalg.norm(E @ sk) / nsk) if nsk > 0 else np.nan
            if certified:
                Hk = Gtrue - J0
                rec['H_fro'] = float(np.linalg.norm(Hk, 'fro'))
                rec['H_op'] = float(np.linalg.norm(Hk, 2))
        hist.append(rec)
        # extended-horizon runs: stop at the tolerance, in whichever quantity
        # it is stated.  The trajectory does not depend on the choice; only the
        # iteration at which the run is cut does.
        if tol is not None and rec['nres'] <= tol:
            break
        if gtol is not None and rec['gap'] <= gtol:
            break
    if mode in ('cold', 'hybrid', 'local', 'msec', 'damped'):
        assert cnt.nJ == 0, 'mode %r communicated %d full Jacobians' % (mode, cnt.nJ)
    assert all(r['q'] <= p for r in hist), 'q_k exceeded p'
    return hist


# ----------------------------------------------------------------------------- extragradient
def extragradient(prob, T, gamma, tol=None, gtol=None, every=None):
    Z, p, M = prob.Z, prob.p, prob.M
    cnt = Counter()
    z = prob.z0.copy()
    lam_sum, lam_z = 0.0, np.zeros(p)
    hist = []
    every = every or max(1, T // 2000)
    for k in range(T):
        zb = Z.proj(z - gamma * prob.F(z)); cnt.op(M, p)
        z = Z.proj(z - gamma * prob.F(zb)); cnt.op(M, p)
        lam_sum += gamma; lam_z = lam_z + gamma * zb
        if k % every == 0 or k == T - 1:
            erg = lam_z / lam_sum
            r = prob.nres(erg)
            hist.append(dict(k=k, nres=r, nres_last=prob.nres(z),
                             gap=dual_gap(prob, erg), **cnt.snap()))
            if tol is not None and r <= tol:
                break
            if gtol is not None and hist[-1]['gap'] <= gtol:
                break
    return hist
