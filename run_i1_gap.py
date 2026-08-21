"""I1 read in the gap: the two methods the rate paragraph of Section 6 quotes."""
import json, time, numpy as np
from core import viji, extragradient, dual_gap
from problems import CubicBilinear

GTOL = 1e-3
P = CubicBilinear(d=50, rho=1e-3, M=8, R=2.0, seed=0)
g0 = dual_gap(P, P.z0)
out = [dict(tag='params', gap0=g0, gtol=GTOL, p=P.p, beta=P.beta, L_F=P.L0_hint())]
print('I1 gap0=%.6g' % g0, flush=True)

t = time.time()
hh = viji(P, 'exact', 600, P.L1, beta=P.beta, Gamma=P.beta, mem=8,
          refresh=1, gtol=GTOL * g0)
r = next((x for x in hh if x['gap'] <= GTOL * g0), None)
out.append(dict(method='exact', T_gtol=(r['k'] + 1 if r else None),
                scal_gtol=(r['scal'] if r else None), T_end=len(hh),
                gap_end=hh[-1]['gap'], nres_end=hh[-1]['nres'], secs=time.time() - t))
print('exact  T@gap=%s  (%.0fs)' % (out[-1]['T_gtol'], out[-1]['secs']), flush=True)

t = time.time()
hh = extragradient(P, 400000, 1.0 / P.L0_hint(), gtol=GTOL * g0, every=1)
r = next((x for x in hh if x['gap'] <= GTOL * g0), None)
out.append(dict(method='extragradient', T_gtol=(r['k'] + 1 if r else None),
                scal_gtol=(r['scal'] if r else None), T_end=hh[-1]['k'] + 1,
                gap_end=hh[-1]['gap'], nres_end=hh[-1]['nres'], secs=time.time() - t))
print('eg     T@gap=%s  (%.0fs)' % (out[-1]['T_gtol'], out[-1]['secs']), flush=True)
json.dump(out, open('res_i1_gap.json', 'w'))
print('done')
