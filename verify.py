import numpy as np, time, sys
from problems import (CubicBilinear, RobustLogistic, PlantedSimilarity,
                      load_libsvm, stratified_iid, feature_shards)

rng = np.random.default_rng(0)
out = {}

def fd_jac(F, z, eps=1e-6):
    p = len(z); J = np.zeros((p, p))
    for i in range(p):
        e = np.zeros(p); e[i] = eps
        J[:, i] = (F(z + e) - F(z - e)) / (2 * eps)
    return J

def report(tag, val):
    print(f"{tag:52s} {val:.3e}")
    out[tag] = val

# ---------------------------------------------------------------- I1
P1 = CubicBilinear()
z = P1.Z.proj(rng.normal(size=P1.p) * 0.5)
report('I1 jac vs finite differences', np.abs(P1.jac(z) - fd_jac(P1.F, z)).max())
h = rng.normal(size=P1.p)
report('I1 jvp vs J h', np.abs(P1.jvp(z, h) - P1.jac(z) @ h).max())
report('I1 F = sum w_i F_i',
       np.abs(P1.F(z) - sum(P1.w[i] * P1.Fi(z, i) for i in range(P1.M))).max())
S = 0.5 * (P1.jac(z) + P1.jac(z).T)
report('I1 -lambda_min(sym jac)', -np.linalg.eigvalsh(S).min())
report('I1 beta_sim (exact)', P1.beta)

# ---------------------------------------------------------------- I3
P3 = PlantedSimilarity(p=18, beta=0.2, seed=1)
z = P3.Z.proj(rng.normal(size=P3.p) * 0.4)
report('I3 jac vs finite differences', np.abs(P3.jac(z) - fd_jac(P3.F, z)).max())
report('I3 jac1 vs finite differences', np.abs(P3.jac1(z) - fd_jac(P3.F1, z)).max())
report('I3 F = sum w_i F_i',
       np.abs(P3.F(z) - (P3.F1(z) + sum(P3.Fi(z, i) for i in range(1, P3.M))) / P3.M).max())
report('I3 sup ||grad G|| - beta',
       abs(np.linalg.norm(P3.jacG(np.zeros(P3.p)), 2) - P3.beta))
S = 0.5 * (P3.jac(z) + P3.jac(z).T)
report('I3 -lambda_min(sym jac)', -np.linalg.eigvalsh(S).min())

# ---------------------------------------------------------------- I2
t0 = time.time()
A, y = load_libsvm('data/a9a.txt', 123)
print(f'a9a loaded {A.shape} in {time.time()-t0:.1f}s  classes={np.unique(y)}')
r0 = np.random.default_rng(0)
parts = stratified_iid(y, 25, r0)
P2 = RobustLogistic(A, y, parts)
z = P2.Z.proj(np.concatenate([r0.normal(size=123) * 0.2, r0.normal(size=123) * 0.05]))
t0 = time.time()
Jfd = fd_jac(P2.F, z, 1e-5)
report('I2 jac vs finite differences', np.abs(P2.jac(z) - Jfd).max())
h = r0.normal(size=P2.p)
report('I2 jvp vs J h', np.abs(P2.jvp(z, h) - P2.jac(z) @ h).max())
report('I2 F  = sum w_i F_i',
       np.abs(P2.F(z) - sum(P2.w_i[i] * P2.Fi(z, i) for i in range(P2.M))).max())
report('I2 jac = sum w_i jac_i',
       np.abs(P2.jac(z) - sum(P2.w_i[i] * P2.jaci(z, i) for i in range(P2.M))).max())
S = 0.5 * (P2.jac(z) + P2.jac(z).T)
report('I2 -lambda_min(sym jac)', -np.linalg.eigvalsh(S).min())
report('I2 ||jac F_1 - jac F||_op at z', np.linalg.norm(P2.jac1(z) - P2.jac(z), 2))
print(f'  (I2 jacobian time {time.time()-t0:.1f}s for the finite-difference check)')

t0 = time.time()
for _ in range(5):
    P2.jac(z)
print(f'  I2 global jacobian: {(time.time()-t0)/5*1000:.0f} ms')
t0 = time.time()
for _ in range(20):
    P2.jvp(z, h)
print(f'  I2 global jvp:      {(time.time()-t0)/20*1000:.1f} ms')
t0 = time.time()
for _ in range(20):
    P2.F(z)
print(f'  I2 global operator: {(time.time()-t0)/20*1000:.1f} ms')

# heterogeneity sweep: measured beta_sim at a fixed probe point
print('\n  h   beta_sim(server, probe z)   class balance spread')
for hh in [0.0, 0.25, 0.5, 0.75, 1.0]:
    rr = np.random.default_rng(7)
    pp = feature_shards(A, y, 25, hh, rr)
    Q = RobustLogistic(A, y, pp)
    bal = [float((y[q] > 0).mean()) for q in pp]
    print(f'  {hh:4.2f}   {np.linalg.norm(Q.jac1(z)-Q.jac(z),2):.4f}'
          f'                    {min(bal):.3f}-{max(bal):.3f}')
np.save('verify_out.npy', out, allow_pickle=True)
