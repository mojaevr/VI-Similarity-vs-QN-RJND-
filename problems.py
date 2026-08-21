"""Three distributed instances used in the controlled numerical study."""
import numpy as np
from core import Box, BallProduct


# ============================================================ I1: cubic-regularised bilinear
class CubicBilinear:
    """
    min_x max_y  y^T (A x - b) + (rho/6)||x||^3   on a box.
    A is the upper bidiagonal lower-bound matrix of the VI literature.
    A is split over M workers by partitioning its nonzeros; b and the cubic
    term are replicated, so sum_i w_i F_i = F exactly.
    """
    name = 'I1'

    def __init__(self, d=50, rho=1e-3, M=8, R=2.0, seed=0):
        self.d, self.rho, self.M = d, rho, M
        self.p = 2 * d
        A = np.eye(d) - np.eye(d, k=1)
        self.A = A
        self.b = np.zeros(d); self.b[0] = 1.0
        rng = np.random.default_rng(seed)
        nz = np.argwhere(A != 0)
        order = rng.permutation(len(nz))
        self.As = []
        for i in range(M):
            Ai = np.zeros_like(A)
            take = nz[order[i::M]]
            Ai[take[:, 0], take[:, 1]] = A[take[:, 0], take[:, 1]] * M
            self.As.append(Ai)
        self.w = np.full(M, 1.0 / M)
        self.Z = Box(self.p, R)
        self.z0 = np.zeros(self.p)
        self.L1 = 1.5 * rho
        self._L0 = np.linalg.norm(A, 2) + 0.5 * rho * (R * np.sqrt(d)) * 2
        self.eta_nres = 1.0 / self._L0
        self._n0 = np.linalg.norm(self.z0 - self.Z.proj(
            self.z0 - self.eta_nres * self.F(self.z0)))
        self.beta = np.linalg.norm(self.As[0] - A, 2)

    # -- operator
    def _F(self, z, A, b):
        d = self.d
        x, y = z[:d], z[d:]
        nx = np.linalg.norm(x)
        return np.concatenate([A.T @ y + 0.5 * self.rho * nx * x, -(A @ x - b)])

    def F(self, z):
        return self._F(z, self.A, self.b)

    def F1(self, z):
        return self._F(z, self.As[0], self.b)

    def Fi(self, z, i):
        return self._F(z, self.As[i], self.b)

    def _jac(self, z, A):
        d = self.d
        x = z[:d]
        nx = np.linalg.norm(x)
        C = 0.5 * self.rho * (nx * np.eye(d) + np.outer(x, x) / nx) if nx > 0 \
            else np.zeros((d, d))
        J = np.zeros((self.p, self.p))
        J[:d, :d] = C
        J[:d, d:] = A.T
        J[d:, :d] = -A
        return J

    def jac(self, z):
        return self._jac(z, self.A)

    def jac1(self, z):
        return self._jac(z, self.As[0])

    def jvp(self, z, h):
        return self.jac(z) @ h

    def nres(self, z):
        return float(np.linalg.norm(
            z - self.Z.proj(z - self.eta_nres * self.F(z))) / self._n0)

    def opnorm_hint(self, J):
        return float(np.linalg.norm(J, 2))

    def L0_hint(self):
        return self._L0


# ============================================================ I2: robust logistic on a9a
def load_libsvm(path, d):
    ys, rows, cols = [], [], []
    with open(path) as fh:
        for n, line in enumerate(fh):
            parts = line.split()
            if not parts:
                continue
            ys.append(float(parts[0]))
            for tok in parts[1:]:
                j, val = tok.split(':')
                j = int(j) - 1
                if j < d:
                    rows.append(n); cols.append(j)
    N = len(ys)
    Amat = np.zeros((N, d), dtype=np.float64)
    Amat[np.array(rows), np.array(cols)] = 1.0
    y = np.array(ys)
    y = np.where(y > 0, 1.0, -1.0)
    # a9a and w8a are binary-feature sets, so the value after the colon is 1 for
    # every stored entry and is deliberately not read.  A data set with real
    # feature values would need Amat[rows, cols] = vals here.
    nrm = np.linalg.norm(Amat, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    Amat /= nrm                                   # ||a||_2 <= 1, once, before splitting
    return Amat, y


def stratified_iid(y, M, rng):
    parts = [[] for _ in range(M)]
    for c in (-1.0, 1.0):
        idx = np.where(y == c)[0]
        idx = rng.permutation(idx)
        for i, chunk in enumerate(np.array_split(idx, M)):
            parts[i].append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts]


def feature_shards(Amat, y, M, h, rng):
    """
    Class-balanced feature shards along the first principal direction, with the
    continuous heterogeneity interpolation of the experimental plan (h in [0,1]).
    """
    parts = [[] for _ in range(M)]
    for c in (-1.0, 1.0):
        idx = np.where(y == c)[0]
        X = Amat[idx]
        Xc = X - X.mean(0)
        # first principal direction by a few power iterations on X^T X
        v = rng.normal(size=X.shape[1])
        for _ in range(60):
            v = Xc.T @ (Xc @ v)
            v /= np.linalg.norm(v)
        order = np.argsort(Xc @ v)
        shards = np.array_split(idx[order], M)
        perm = rng.permutation(M)
        sizes = [len(shards[j]) for j in range(M)]
        core, pool = [], []
        for i in range(M):
            sh = shards[perm[i]]
            ncore = int(round(h * len(sh)))
            sel = rng.permutation(len(sh))
            core.append(sh[sel[:ncore]])
            pool.append(sh[sel[ncore:]])
        pool = rng.permutation(np.concatenate(pool)) if len(pool) else np.array([], int)
        cur = 0
        for i in range(M):
            need = sizes[perm[i]] - len(core[i])
            parts[i].append(np.concatenate([core[i], pool[cur:cur + need]]))
            cur += need
    return [np.sort(np.concatenate(p)) for p in parts]


class RobustLogistic:
    """
    min_{||w||<=Rw} max_{||r||<=Rr}  (1/N) sum_j log(1+exp(-b_j w^T(a_j+r)))
                                     + (lam/2)||w||^2 - (gam/2)||r||^2.
    Monotone for gam >= Rw^2/4; we take lam = 0, gam = Rw^2/4, so mu = 0.
    Global quantities are always evaluated on the full data set in a fixed order,
    so every global-information method is exactly partition-invariant.
    """
    name = 'I2'

    def __init__(self, Amat, y, parts, Rw=1.0, Rr=0.25, lam=0.0, gam=None):
        self.A, self.y = Amat, y
        self.N, self.d = Amat.shape
        self.p = 2 * self.d
        self.parts = parts
        self.M = len(parts)
        self.w_i = np.array([len(q) for q in parts], float)
        self.w_i /= self.w_i.sum()
        self.lam = lam
        self.gam = (Rw ** 2 / 4.0) if gam is None else gam
        self.Rw, self.Rr = Rw, Rr
        self.Z = BallProduct(self.d, Rw, Rr)
        self.z0 = np.zeros(self.p)
        self._L0 = 1.0 + self.gam * Rr + lam * Rw
        self.eta_nres = 1.0
        self._n0 = np.linalg.norm(self.z0 - self.Z.proj(
            self.z0 - self.eta_nres * self.F(self.z0)))
        self._sub = [Amat[q] for q in parts]
        self._suby = [y[q] for q in parts]

    # ---- helpers
    def _stats(self, z, Amat, y):
        d = self.d
        w, r = z[:d], z[d:]
        U = Amat + r
        t = y * (U @ w)
        g = _sigmoid(-t)                     # = -l'(t)
        c = g * (1.0 - g)                    # = l''(t)
        return w, r, U, y, g, c

    def _op(self, z, Amat, y):
        # identical to the definition, but without materialising U = Amat + r:
        # (a_j + r)^T w = a_j^T w + r^T w and  U^T v = Amat^T v + r * sum(v).
        d = self.d
        w, r = z[:d], z[d:]
        n = len(y)
        t = y * (Amat @ w + float(r @ w))
        gy = _sigmoid(-t) * y
        Fw = -(Amat.T @ gy + r * gy.sum()) / n + self.lam * w
        Fr = (gy.sum() / n) * w + self.gam * r
        return np.concatenate([Fw, Fr])

    def F(self, z):
        return self._op(z, self.A, self.y)

    def F1(self, z):
        return self._op(z, self._sub[0], self._suby[0])

    def Fi(self, z, i):
        return self._op(z, self._sub[i], self._suby[i])

    def _jacm(self, z, Amat, y):
        d = self.d
        w, r, U, yy, g, c = self._stats(z, Amat, y)
        n = len(yy)
        Ablk = (U.T * c) @ U / n
        if self.lam:
            Ablk = Ablk + self.lam * np.eye(d)
        uc = (U.T @ c) / n
        gb = float((g * yy).sum() / n)
        Bblk = np.outer(uc, w) - gb * np.eye(d)
        cbar = float(c.sum() / n)
        Dblk = self.gam * np.eye(d) - cbar * np.outer(w, w)
        J = np.empty((self.p, self.p))
        J[:d, :d] = Ablk; J[:d, d:] = Bblk
        J[d:, :d] = -Bblk.T; J[d:, d:] = Dblk
        return J

    def jac(self, z):
        return self._jacm(z, self.A, self.y)

    def jac1(self, z):
        return self._jacm(z, self._sub[0], self._suby[0])

    def jaci(self, z, i):
        return self._jacm(z, self._sub[i], self._suby[i])

    def _jvpm(self, z, h, Amat, y):
        d = self.d
        w, r, U, yy, g, c = self._stats(z, Amat, y)
        n = len(yy)
        hw, hr = h[:d], h[d:]
        Ahw = (U.T @ (c * (U @ hw))) / n + self.lam * hw
        uc = (U.T @ c) / n
        gb = float((g * yy).sum() / n)
        Bhr = uc * float(w @ hr) - gb * hr
        BThw = w * float(uc @ hw) - gb * hw
        cbar = float(c.sum() / n)
        Dhr = self.gam * hr - cbar * w * float(w @ hr)
        return np.concatenate([Ahw + Bhr, -BThw + Dhr])

    def jvp(self, z, h):
        return self._jvpm(z, h, self.A, self.y)

    def jvp1(self, z, h):
        return self._jvpm(z, h, self._sub[0], self._suby[0])

    def nres(self, z):
        return float(np.linalg.norm(
            z - self.Z.proj(z - self.eta_nres * self.F(z))) / self._n0)

    def opnorm_hint(self, J):
        return float(np.linalg.norm(J, 2))

    def L0_hint(self):
        return self._L0


def _sigmoid(t):
    out = np.empty_like(t)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    e = np.exp(t[~pos])
    out[~pos] = e / (1.0 + e)
    return out


# ============================================================ I3: planted similarity
class PlantedSimilarity:
    """
    The manuscript's controlled benchmark:  F(z) = A z + rho z^{o3} on [-1,1]^p,
    G(z) = a E tanh(z/a) with ||E||_op = beta,  F_1 = F - G,
    F_i = F + G/(M-1) for i >= 2, equal weights, so the average is exactly F
    and beta is a knob that changes only the server Jacobian.
    """
    name = 'I3'

    def __init__(self, p=18, M=8, rho=0.08, beta=0.2, rank=6, decay=0.62,
                 a=0.9, ev_lo=0.8, ev_hi=6.4, skew=0.56, seed=0):
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
        ev = np.linspace(ev_lo, ev_hi, p)
        S = (Q * ev) @ Q.T
        K = rng.normal(size=(p, p)); K = K - K.T
        K *= skew / np.linalg.norm(K, 2)
        self.A = S + K
        self.rho, self.p, self.M, self.a = rho, p, M, a
        U, _ = np.linalg.qr(rng.normal(size=(p, rank)))
        V, _ = np.linalg.qr(rng.normal(size=(p, rank)))
        sv = decay ** np.arange(rank)
        E = (U * sv) @ V.T
        self.E = E * (beta / np.linalg.norm(E, 2))
        self.beta = beta
        self.Z = Box(p, 1.0)
        self.z0 = np.full(p, 0.9)
        self.L1 = 6.0 * rho
        self._L0 = np.linalg.norm(self.A, 2) * np.sqrt(p) + rho * np.sqrt(p)
        # NB: this is 1/||A||_op, the scale of the linear part, NOT 1/L0 and not
        # 1 / sup ||grad F||_op (which is ||A||_op + 3 rho on [-1,1]^p).  Any
        # eta > 0 defines the same zero set and changes NRes by at most a bounded
        # factor; Section 6.1 states the value used on each instance.
        self.eta_nres = 1.0 / np.linalg.norm(self.A, 2)
        self._n0 = np.linalg.norm(self.z0 - self.Z.proj(
            self.z0 - self.eta_nres * self.F(self.z0)))
        # residual-Jacobian Lipschitz constant L_G  (used only for reporting)
        self.LG = beta * (4.0 / (3.0 * np.sqrt(3.0))) / a

    def F(self, z):
        return self.A @ z + self.rho * z ** 3

    def G(self, z):
        return self.a * (self.E @ np.tanh(z / self.a))

    def F1(self, z):
        return self.F(z) - self.G(z)

    def Fi(self, z, i):
        return self.F(z) + self.G(z) / (self.M - 1) if i else self.F1(z)

    def jac(self, z):
        return self.A + np.diag(3.0 * self.rho * z ** 2)

    def jacG(self, z):
        return self.E * (1.0 / np.cosh(z / self.a) ** 2)

    def jac1(self, z):
        return self.jac(z) - self.jacG(z)

    def jvp(self, z, h):
        return self.jac(z) @ h

    def nres(self, z):
        return float(np.linalg.norm(
            z - self.Z.proj(z - self.eta_nres * self.F(z))) / self._n0)

    def opnorm_hint(self, J):
        return float(np.linalg.norm(J, 2))

    def L0_hint(self):
        return self._L0
