"""
Asymptotic-rate study on I3.

  run_rate.py <beta-list> <out.json>

The rate theorems bound the Minty gap.  We report the standard (dual) gap
    Gap(z) = sup_{u in Z} <F(z), z - u>,
computable in closed form from the support function of Z, which upper bounds the
Minty gap for monotone F; a decay verified for it therefore holds a fortiori for
the quantity the theorems bound.

Plotted compensated, Gap(z_T) * T^{3/2}: a T^{-3/2} law is a bounded curve, a
surviving delta*D^2/T term is a curve growing like T^{1/2}.

The instance is the merely monotone variant of I3: the theorems assume
monotonicity only, and on a strongly monotone instance the observed decay is
linear, so an exponent measured there says nothing about the T^{-3/2} law.
"""
import numpy as np, json, sys, time

from core import viji
from problems import PlantedSimilarity

T_MAX = 400
BETAS = [0.1, 0.4]
REAL = [0, 1, 2]
INNER, BISECT, CAP = 2000, 14, 40000
PARAMS = dict(p=18, rho=0.5, ev_lo=0.05, ev_hi=2.0, skew=1.6)
# Exponents are fitted only where the inner certificate (29) holds at every
# iteration of every replica: past that point the required tolerance
# (L_1/2)||x-v||^3 falls below the accuracy at which the inner gap can be
# evaluated in double precision.  checks.py asserts the two windows.
WIN = [(20, 85), (200, 350)]
CFG = [('exact', 'exact', 'envelope'), ('local', 'local', 'envelope'),
       ('hybrid', 'hybrid', 'envelope'), ('hybrid-self', 'hybrid', 'self')]


def main():
    betas = [float(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else BETAS
    out = sys.argv[2] if len(sys.argv) > 2 else 'res_rate.json'
    res = []
    for beta in betas:
        for real in REAL:
            P = PlantedSimilarity(beta=beta, seed=real, **PARAMS)
            for name, mode, md in CFG:
                t = time.time()
                h = viji(P, mode, T_MAX, P.L1, beta=beta, Gamma=beta, mem=8,
                         model_delta=md, inner_max=INNER, self_bisect=BISECT,
                         inner_cap=CAP)
                T = np.array([r['k'] + 1 for r in h], float)
                G = np.array([max(r['gap'], 1e-300) for r in h])

                def sl(lo, hi):
                    mm = (T >= lo) & (T <= hi)
                    return float(np.polyfit(np.log(T[mm]), np.log(G[mm]), 1)[0])

                res.append(dict(beta=beta, real=real, method=name, T_MAX=T_MAX,
                                L1=P.L1, D=P.Z.D, p=P.p, eta=P.eta_nres,
                                params=PARAMS, windows=WIN,
                                T=[int(x) for x in T], gap=[float(x) for x in G],
                                nres=[float(r['nres']) for r in h],
                                slopes=[sl(*w) for w in WIN],
                                slope_early=sl(*WIN[0]), slope_late=sl(*WIN[1]),
                                inner_ok_series=[int(r['inner_ok']) for r in h],
                                nres_min=float(min(r['nres'] for r in h)),
                                inner_ratio_med=float(np.median(
                                    [r['inner_ratio'] for r in h])),
                                inner_ok=float(np.mean([r['inner_ok'] for r in h])),
                                Q=int(sum(r['q'] for r in h)), secs=time.time() - t))
                print('beta=%.2f real=%d %-12s exp%s=%6.3f %s=%6.3f  ok=%.3f '
                      'gap=%.3e G*T^1.5=%.3e %.0fs'
                      % (beta, real, name, WIN[0], res[-1]['slope_early'], WIN[1],
                         res[-1]['slope_late'], res[-1]['inner_ok'], G[-1],
                         G[-1] * T_MAX ** 1.5, res[-1]['secs']), flush=True)
                json.dump(res, open(out, 'w'))
    json.dump(res, open(out, 'w'))
    print('done')


if __name__ == '__main__':
    main()
