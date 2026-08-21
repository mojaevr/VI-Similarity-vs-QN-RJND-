"""
I3: planted-similarity controlled benchmark.

  run_i3.py sweep <beta-list> <out.json>    similarity sweep at p = 18
  run_i3.py dim   <p-list>    <out.json>    dimension sweep at beta = 0.2
  run_i3.py bound <rho-list>  <out.json>    JVP-budget bound over a range of L_1

Both jobs instrument the JVP-budget bound (23): with diag_every=1 the run records
||H_k||_F, ||H_k||_op and tau_k, the smallest norm among the *failed* candidate
steps, which is the quantity the theorem is stated in.  The dimension sweep is
instrumented as well, because the instance-dependent branch of the minimum in
(23) can only be the active one when p is large enough for it to be.
"""
import numpy as np, json, time, sys

from core import viji, extragradient, dual_gap
from problems import PlantedSimilarity

T, REAL, TOLS = 80, 15, [3e-2, 1e-4]
T_DIM, REAL_DIM, TOL_DIM = 200, 5, [3e-2, 1e-3]
BETAS_ALL, PS_ALL = [0.02, 0.08, 0.2, 0.4, 0.8], [18, 40, 80, 160, 320]
BETA_DIM = 0.2
GAP0 = None                     # Gap(z_0) of the instance currently being run
T_BND, REAL_BND = 80, 5
RHOS_ALL, BETAS_BND = [0.08, 0.25, 0.5, 1.0], [0.02, 0.2]
EG_CAP = 60000
CFG = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
       ('local', {}), ('damped', {}), ('msec', {}),
       ('cold', dict(model_delta='envelope')), ('hybrid', dict(model_delta='envelope')),
       ('cold-self', dict(model_delta='self')), ('hybrid-self', dict(model_delta='self'))]
CFG_DIM = [('exact', dict(refresh=1)),
           ('cold', dict(model_delta='envelope')),
           ('hybrid', dict(model_delta='envelope')),
           ('hybrid-self', dict(model_delta='self'))]


GAP = '--gap' in sys.argv
GTOL = 1e-3


def first_at(h, tol):
    return next((r for r in h if r['nres'] <= tol), None)


def first_at_gap(h, gtol):
    return next((r for r in h if r['gap'] <= gtol), None)


def rec_of(P, tag, beta, real, name, hh, secs, keep_trace=False, tols=None):
    d = dict(tag=tag, beta=beta, real=real, p=P.p, L1=P.L1, D=P.Z.D,
             eta=P.eta_nres, M=P.M, rho=P.rho, method=name,
             nres_end=hh[-1]['nres'], T_end=len(hh), scal_end=hh[-1]['scal'],
             sync_end=hh[-1]['sync'], Q_end=sum(x.get('q', 0) for x in hh),
             nJ_end=hh[-1]['nJ'],
             inner_ok=float(np.mean([x.get('inner_ok', True) for x in hh])),
             forced=int(sum(x.get('forced', 0) for x in hh)), secs=secs)
    for tol in (tols or TOLS):
        r, key = first_at(hh, tol), f'{tol:g}'
        d['T_' + key] = (r['k'] + 1) if r else None
        d['scal_' + key] = r['scal'] if r else None
        d['sync_' + key] = r['sync'] if r else None
        d['jvp_' + key] = r['nJVP'] if r else None
    if GAP0 is not None:
        # the same run read in the gap: the section states its tolerance there
        r = first_at_gap(hh, GTOL * GAP0)
        d['gap0'] = GAP0
        d['T_gtol'] = (r['k'] + 1) if r else None
        d['scal_gtol'] = r['scal'] if r else None
        d['sync_gtol'] = r['sync'] if r else None
        d['jvp_gtol'] = r['nJVP'] if r else None
        d['Q_gtol'] = sum(x.get('q', 0) for x in hh[:r['k'] + 1]) if r else None
    rr = [x['ratio0'] for x in hh if x.get('ratio0', np.nan) == x.get('ratio0', np.nan)]
    d['ratio0_med'] = float(np.median(rr)) if rr else None
    d['q_series'] = [x.get('q', 0) for x in hh]
    if keep_trace:
        d['trace'] = [dict(k=x['k'], nres=x['nres'], scal=x['scal'], sync=x['sync'],
                           q=x.get('q', 0), nJVP=x.get('nJVP', 0)) for x in hh]
    d['bound_checks'] = [dict(k=x['k'], q=x['q'], fails=x['fails'],
                              H_fro=x.get('H_fro'), H_op=x.get('H_op'),
                              e_op=x.get('e_op'), e_dir=x.get('e_dir'),
                              nsk=x['nsk'], tau=x.get('tau'),
                              p=x.get('p', P.p), L1=x.get('L1', P.L1))
                         for x in hh if 'H_fro' in x]
    return d


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else 'sweep'
    res = []
    if job == 'sweep':
        BETAS = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else BETAS_ALL
        out = sys.argv[3] if len(sys.argv) > 3 else 'res_i3.json'
        for beta in BETAS:
            for real in range(REAL):
                P = PlantedSimilarity(p=18, M=8, beta=beta, seed=100 + real)
                for name, kw in CFG:
                    mode = name.split('-')[0]
                    t0 = time.time()
                    hh = viji(P, mode, T, P.L1, beta=P.beta, Gamma=P.beta, mem=8,
                              diag_every=(1 if (mode in ('cold', 'hybrid') and real < 5)
                                          else 0), **kw)
                    res.append(rec_of(P, 'sweep', beta, real, name, hh,
                                      time.time() - t0, keep_trace=(real == 0)))
                if beta == BETAS_ALL[0]:      # F, hence the baseline, is beta-free
                    t0 = time.time()
                    eg = extragradient(P, EG_CAP, 1.0 / P.L0_hint(),
                                       tol=min(TOLS), every=1)
                    res.append(rec_of(P, 'sweep', None, real, 'extragradient', eg,
                                      time.time() - t0, keep_trace=(real == 0)))
                print(f'beta={beta} real={real} done', flush=True)
                json.dump(res, open(out, 'w'))
    elif job == 'dim':
        # every method is run to the same accuracy, so that the payload ratio the
        # bandwidth-factor corollary predicts per iteration can be compared with
        # the realized end-to-end one
        _p = [x for x in sys.argv[1:] if not x.startswith('--')]
        PS = [int(x) for x in _p[1].split(',')] if len(_p) > 1 else PS_ALL
        _pos = [x for x in sys.argv[1:] if not x.startswith('--')]
        out = (_pos[2] if len(_pos) > 2 else
               ('res_i3_dim_gap.json' if GAP else 'res_i3_dim.json'))
        for p in PS:
            for real in range(REAL_DIM):
                P = PlantedSimilarity(p=p, M=8, beta=BETA_DIM, seed=300 + real)
                globals()['GAP0'] = dual_gap(P, P.z0) if GAP else None
                for name, kw in CFG_DIM:
                    mode = name.split('-')[0]
                    t0 = time.time()
                    hh = viji(P, mode, T_DIM, P.L1, beta=P.beta, Gamma=P.beta, mem=8,
                              tol=(None if GAP else min(TOL_DIM)),
                              gtol=(GTOL * GAP0 if GAP else None),
                              diag_every=(1 if mode in ('cold', 'hybrid') else 0), **kw)
                    res.append(rec_of(P, 'dim', BETA_DIM, real, name, hh,
                                      time.time() - t0, tols=TOL_DIM))
                print(f'p={p} real={real} done', flush=True)
                json.dump(res, open(out, 'w'))
    elif job == 'bound':
        # The instance-dependent branch of the JVP-budget bound is the binding one
        # only when ||H_k||_F <= (L_1 tau_k/2) sqrt(p-1).  The candidate step scales
        # like L_1^{-1/2} and the residual curvature not at all, so sweeping rho --
        # equivalently L_1 = 6 rho -- moves the minimum from the dimension p onto
        # the instance-dependent term and makes the estimate testable.
        RHOS = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else RHOS_ALL
        out = sys.argv[3] if len(sys.argv) > 3 else 'res_i3_bound.json'
        for rho in RHOS:
            for beta in BETAS_BND:
                for real in range(REAL_BND):
                    P = PlantedSimilarity(p=18, M=8, beta=beta, rho=rho, seed=100 + real)
                    for name, kw in [('cold', dict(model_delta='envelope')),
                                     ('hybrid', dict(model_delta='envelope'))]:
                        t0 = time.time()
                        hh = viji(P, name, T_BND, P.L1, beta=P.beta, Gamma=P.beta,
                                  mem=8, diag_every=1, **kw)
                        r = rec_of(P, 'bound', beta, real, name, hh, time.time() - t0)
                        r['rho'] = rho
                        res.append(r)
                print(f'rho={rho} beta={beta} done', flush=True)
                json.dump(res, open(out, 'w'))
    else:
        raise SystemExit(__doc__)
    json.dump(res, open(out, 'w'))
    print('done', job)


if __name__ == '__main__':
    main()
