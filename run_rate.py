"""
Asymptotic-rate study on I3.

The rate theorems bound the Minty gap.  We report the standard (dual) gap
    Gap(z) = sup_{u in Z} <F(z), z - u>,
computable in closed form from the support function of Z, which upper bounds the
Minty gap for monotone F; a decay verified for it therefore holds a fortiori for
the quantity the theorems bound.

Plotted compensated, Gap(z_T) * T^{3/2}: a T^{-3/2} law is a bounded curve, a
surviving delta*D^2/T term is a curve growing like T^{1/2}.
"""
import numpy as np, json, time
from core import viji
from problems import PlantedSimilarity

T_MAX = 400
BETAS = [0.1, 0.4]
REAL = [0, 1, 2]
INNER, BISECT, CAP = 2000, 14, 40000

out = []
for beta in BETAS:
    for real in REAL:
        # merely monotone variant: the rate theorems assume monotonicity only, and
        # on a strongly monotone instance the observed decay is linear, so an
        # exponent measured there says nothing about the T^{-3/2} law.
        P = PlantedSimilarity(p=18, beta=beta, seed=real, rho=0.5,
                              ev_lo=0.05, ev_hi=2.0, skew=1.6)
        for name, mode, md in [('exact', 'exact', 'envelope'),
                               ('local', 'local', 'envelope'),
                               ('hybrid', 'hybrid', 'envelope'),
                               ('hybrid-self', 'hybrid', 'self')]:
            t = time.time()
            h = viji(P, mode, T_MAX, P.L1, beta=beta, Gamma=beta, mem=8,
                     model_delta=md, inner_max=INNER, self_bisect=BISECT,
                     inner_cap=CAP)
            T = np.array([r['k'] + 1 for r in h], float)
            G = np.array([max(r['gap'], 1e-300) for r in h])
            def sl(lo, hi):
                mm = (T >= lo) & (T <= hi)
                return float(np.polyfit(np.log(T[mm]), np.log(G[mm]), 1)[0])
            slope = sl(20, 100)
            out.append(dict(beta=beta, real=real, method=name,
                            L1=P.L1, D=P.Z.D, p=P.p,
                            T=[int(x) for x in T], gap=[float(x) for x in G],
                            nres=[float(r['nres']) for r in h],
                            slope_mid=slope, slope_tail=sl(100, 300),
                            slope_late=sl(300, T_MAX),
                            inner_ratio_med=float(np.median(
                                [r['inner_ratio'] for r in h])),
                            inner_ok=float(np.mean([r['inner_ok'] for r in h])),
                            Q=int(sum(r['q'] for r in h)),
                            secs=time.time() - t))
            print('beta=%.2f real=%d %-12s exp[20,100]=%6.3f [100,300]=%6.3f  ok=%.3f '
                  'ratio=%.2f gap=%.3e G*T^1.5=%.3e %.0fs'
                  % (beta, real, name, slope, out[-1]['slope_tail'],
                     out[-1]['inner_ok'], out[-1]['inner_ratio_med'], G[-1],
                     G[-1] * T_MAX ** 1.5, out[-1]['secs']), flush=True)
            json.dump(out, open('res_rate.json', 'w'))
json.dump(out, open('res_rate.json', 'w'))
print('done')
