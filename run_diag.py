"""
Diagnostics quoted in Section 6 and Appendix D but not needed to rebuild the
main comparison.

  run_diag.py edir     -> res_edir.json      realized directional error, a9a
  run_diag.py edir3    -> res_edir_i3.json   realized directional error, I3
  run_diag.py forced [out] [h-list]  -> res_forced.json    implementation limits
  run_diag.py inner    -> res_inner.json     inner-certificate fraction, rate instance
  run_diag.py step [out] [h-list] [seed-list] -> res_step.json  alternative outer step
  run_diag.py lam [out] [h-list]     -> res_lam.json      outer-step saturation
  run_diag.py acc [out]              -> res_acc.json      payload against accuracy
  run_diag.py mult [out] [h-list] [grid] -> res_mult.json outer-step grid, 2nd order
  run_diag.py mass [out]             -> res_mass.json     accumulated outer step
  run_diag.py both [out]             -> res_both.json     Figure 1, both metrics
  run_diag.py i1last [out]           -> res_i1_last.json  both metrics on I1
  run_diag.py egplain [out]          -> res_egplain.json  baseline at 1/L_F

"Realized directional error" is ||(grad F(v_k)-J_k)s_k||/||s_k||, the quantity the
directional condition (11) constrains, recorded at every outer iteration together
with the threshold (L_1/2)||s_k|| it is tested against.
"""
import numpy as np, json, sys, time

from core import viji
from problems import (RobustLogistic, PlantedSimilarity, CubicBilinear,
                      stratified_iid, feature_shards)  # noqa: F401
from constants import dataset, beta_hat

T_MAX, TOL = 45, 1e-3
CFG = {'local': {}, 'damped': {}, 'msec': {},
       'cold': dict(model_delta='envelope'), 'hybrid': dict(model_delta='envelope'),
       'cold-self': dict(model_delta='self'), 'hybrid-self': dict(model_delta='self')}


def a9a_problem(h, A, y, M):
    rr = np.random.default_rng(int(100 * h))
    parts = stratified_iid(y, M, rr) if h == 0.0 else feature_shards(A, y, M, h, rr)
    return RobustLogistic(A, y, parts)


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else 'edir'
    out = sys.argv[2] if len(sys.argv) > 2 else None

    if job in ('edir', 'forced', 'step', 'lam', 'mult'):
        A, y, base, C, CHK = dataset('a9a')
        M, MEM, L1 = C['M'], C['mem'], C['L1']

    if job == 'edir':
        ed = []
        for h in (0.0, 1.0):
            prob = a9a_problem(h, A, y, M)
            bh = beta_hat(prob, CHK)
            for name in ('local', 'damped', 'msec', 'hybrid'):
                t = time.time()
                hh = viji(prob, name, T_MAX, L1, beta=bh, Gamma=bh, mem=MEM,
                          diag_every=1, **CFG[name])
                ed.append(dict(h=h, beta=bh, method=name, L1=L1,
                               e_dir=[x['e_dir'] for x in hh],
                               e_op=[x['e_op'] for x in hh],
                               nsk=[x['nsk'] for x in hh],
                               thr=[0.5 * L1 * x['nsk'] for x in hh],
                               nres=[x['nres'] for x in hh], secs=time.time() - t))
                print('[edir h=%g] %-8s e_dir med=%.3e  e_op med=%.3e  %.0fs'
                      % (h, name, np.median(ed[-1]['e_dir']),
                         np.median(ed[-1]['e_op']), ed[-1]['secs']), flush=True)
                json.dump(ed, open(out or 'res_edir.json', 'w'))

    elif job == 'edir3':
        ed = []
        for beta in (0.2, 0.4):
            P = PlantedSimilarity(p=18, M=8, beta=beta, seed=100)
            for name in ('local', 'damped', 'msec', 'hybrid'):
                hh = viji(P, name, 40, P.L1, beta=P.beta, Gamma=P.beta, mem=8,
                          diag_every=1, **CFG[name])
                ed.append(dict(beta=beta, method=name, L1=P.L1,
                               e_dir=[x['e_dir'] for x in hh],
                               e_op=[x['e_op'] for x in hh],
                               nsk=[x['nsk'] for x in hh],
                               nres=[x['nres'] for x in hh],
                               nres_end=hh[-1]['nres']))
                print('[edir3 beta=%g] %-8s e_dir med=%.3e nres_end=%.4e'
                      % (beta, name, np.median(ed[-1]['e_dir']),
                         ed[-1]['nres_end']), flush=True)
                json.dump(ed, open(out or 'res_edir_i3.json', 'w'))

    elif job == 'forced':
        # Two implementation limits, recorded against the iteration at which the
        # tolerance is crossed.  A step is "forced" when it is accepted without
        # the directional test having passed: either the budget q_k = p is
        # exhausted, or the rejected step has no component outside the learned
        # subspace to within double precision.  The outer weight lambda_k of the
        # ergodic average is capped, because it grows like 1/||s_k|| as the
        # method converges; the cap must not bind before the tolerance.
        fo = {}
        HS = ([float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3
              else [0.0, 0.25, 0.5, 0.75, 1.0])
        for h in HS:
            for seed in range(5):
                rr = np.random.default_rng(1000 * seed + int(100 * h))
                parts = (stratified_iid(y, M, rr) if h == 0.0
                         else feature_shards(A, y, M, h, rr))
                prob = RobustLogistic(A, y, parts)
                bh = beta_hat(prob, CHK)
                for name in ('cold', 'hybrid', 'cold-self', 'hybrid-self'):
                    hh = viji(prob, name.split('-')[0], T_MAX, L1, beta=bh,
                              Gamma=bh, mem=MEM, **CFG[name])
                    f = next((x for x in hh if x['forced']), None)
                    c = next((x for x in hh if x['lam_capped']), None)
                    r = next((x for x in hh if x['nres'] <= TOL), None)
                    # The two model levels of Section 6.1 are distinct only on
                    # the iterations where the a-priori envelope does not cap
                    # the bisection; on a capped iteration delta_k^dir equals
                    # bar-delta and the two runs are the same method.  Measured
                    # up to the tolerance, which is where every count is taken.
                    upto = hh[:(r['k'] + 1 if r else len(hh))]
                    fo['%s_%g_%d' % (name, h, seed)] = dict(
                        h=h, seed=seed, method=name,
                        forced=int(sum(x['forced'] for x in hh)),
                        first_forced_k=(f['k'] if f else None),
                        first_forced_nres=(f['nres'] if f else None),
                        first_capped_k=(c['k'] if c else None),
                        T_tol=(r['k'] + 1 if r else None),
                        delta_capped=float(np.mean([x['delta_capped']
                                                    for x in upto])),
                        delta_ratio=float(np.median([x['delta_mod'] / x['delta_bar']
                                                     for x in upto])),
                        nres_end=hh[-1]['nres'])
                    d = fo['%s_%g_%d' % (name, h, seed)]
                    print('[forced h=%g s=%d] %-12s forced@%s capped@%s tol@%s '
                          'delta_cap=%.2f delta/dbar=%.3f'
                          % (h, seed, name, d['first_forced_k'],
                             d['first_capped_k'], d['T_tol'],
                             d['delta_capped'], d['delta_ratio']), flush=True)
                json.dump(fo, open(out or 'res_forced.json', 'w'))

    elif job == 'step':
        # The outer regularization parameter of a step satisfying the
        # directional condition admits two readings, beta_k = (L_1/2)||s_k||
        # and beta_k = 0 (Section 6.1).  Both apply to Exact-J and to the
        # certified methods alike, so the payload ratio between them should be
        # insensitive to the choice; this run measures by how much.
        HS = ([float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3
              else [0.0, 1.0])
        SEEDS = ([int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4
                 else list(range(5)))
        MTH = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
               ('cold', dict(model_delta='envelope')),
               ('hybrid', dict(model_delta='envelope')),
               ('cold-self', dict(model_delta='self')),
               ('hybrid-self', dict(model_delta='self'))]
        res = []
        for h in HS:
            for seed in SEEDS:
                rr = np.random.default_rng(1000 * seed + int(100 * h))
                parts = (stratified_iid(y, M, rr) if h == 0.0
                         else feature_shards(A, y, M, h, rr))
                prob = RobustLogistic(A, y, parts)
                bh = beta_hat(prob, CHK)
                for name, kw in MTH:
                    hh = viji(prob, name.split('-')[0], T_MAX, L1, beta=bh,
                              Gamma=bh, mem=MEM, beta_rule='zero', **kw)
                    r = next((x for x in hh if x['nres'] <= TOL), None)
                    res.append(dict(h=h, seed=seed, method=name, rule='zero',
                                    T_tol=(r['k'] + 1 if r else None),
                                    scal_tol=(r['scal'] if r else None),
                                    nres_end=hh[-1]['nres']))
                    print('[step h=%g s=%d] %-12s T@tol=%s scal@tol=%s'
                          % (h, seed, name, res[-1]['T_tol'],
                             res[-1]['scal_tol']), flush=True)
                json.dump(res, open(out or 'res_step.json', 'w'))

    elif job == 'lam':
        # Outer-step saturation.  In (12) the parameter beta_k of a method that
        # declares a uniform envelope is the constant delta-bar, so
        # lambda_k <= 1/(27 delta-bar) however far the step has shrunk, whereas
        # a certified step carries beta_k = (L_1/2)||s_k|| -> 0 and its
        # lambda_k is unbounded.  This run records where the two separate: the
        # saturation level, the first iteration at which the free surrogate is
        # within one per cent of it, and the weight the certified method has
        # reached at the tolerance.  It also records the accuracy of the local
        # Jacobian relative to L_F, which is the quantity the separation is
        # *not* governed by.
        HS = ([float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3
              else [0.0, 1.0])
        T_LONG = 3000
        res = []
        for h in HS:
            prob = a9a_problem(h, A, y, M)
            bh = beta_hat(prob, CHK)
            for name, kw, T in [('local', {}, T_LONG),
                                ('msec', {}, T_LONG),
                                ('hybrid', dict(model_delta='envelope'), T_MAX),
                                ('exact', dict(refresh=1), T_MAX)]:
                hh = viji(prob, name, T, L1, beta=bh, Gamma=bh, mem=MEM,
                          diag_stride=(25 if T > T_MAX else 1), **kw)
                dbar = hh[0]['delta_bar']
                sat = (1.0 / 27.0) / dbar if dbar > 0 else None
                k99 = (next((x['k'] + 1 for x in hh
                             if x['lam'] >= 0.99 * sat), None) if sat else None)
                r = next((x for x in hh if x['nres'] <= TOL), None)
                res.append(dict(h=h, method=name, beta=bh, L1=L1,
                                L_F=float(prob.L0_hint()), delta_bar=float(dbar),
                                lam_sat=sat, k_sat99=k99,
                                lam_tol=(r['lam'] if r else None),
                                T_tol=(r['k'] + 1 if r else None),
                                lam_end=hh[-1]['lam'], nsk_end=hh[-1]['nsk'],
                                lam=[x['lam'] for x in hh],
                                nsk=[x['nsk'] for x in hh],
                                k=[x['k'] for x in hh],
                                nres=[x['nres'] for x in hh]))
                print('[lam h=%g] %-8s beta=%.3e beta/L_F=%.3g lam_sat=%s '
                      'k99=%s lam@tol=%s'
                      % (h, name, bh, bh / prob.L0_hint(),
                         ('%.4g' % sat) if sat else '-', k99,
                         ('%.4g' % res[-1]['lam_tol']) if res[-1]['lam_tol'] else '-'),
                      flush=True)
                json.dump(res, open(out or 'res_lam.json', 'w'))

    elif job == 'acc':
        # Payload against the accuracy demanded.  Table 1 is read at one
        # tolerance, and the standing of the first-order baseline there is a
        # statement about that tolerance: its payload grows like 1/eps while a
        # second-order payload is nearly flat in it.  Every method of Table 1
        # that reaches 10^-5 within its horizon is run once and read at each
        # tolerance; the baseline keeps the protocol of Section 6.1 and is
        # retuned over the whole grid at every tolerance separately, so it is
        # never charged for a step fitted at a different one.
        from constants import dataset as _ds, EG_GRID
        from core import extragradient
        A, y, base, C, CHK = _ds('a9a')
        M, MEM, L1, LF = C['M'], C['mem'], C['L1'], C['L_F']
        bh = beta_hat(base, CHK)
        TOLS = [1e-2, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]
        EG_CAP, EG_EVERY = 60000, 25
        res = {'tols': TOLS, 'methods': {}, 'eg_grid': {}, 'beta': bh,
               'p': C['p'], 'M': M, 'L_F': LF}

        def _read(hh, key):
            """First record at or below each tolerance."""
            return [next((h[key] for h in hh if h['nres'] <= t), None)
                    for t in TOLS]

        for c in EG_GRID:
            t = time.time()
            hh = extragradient(base, EG_CAP, c / LF, tol=min(TOLS), every=EG_EVERY)
            res['eg_grid'][str(c)] = dict(scal=_read(hh, 'scal'), T=_read(hh, 'k'),
                                          nres_end=hh[-1]['nres'])
            print('[acc] EG c=%-4g scal@tol=%s  %.0fs'
                  % (c, res['eg_grid'][str(c)]['scal'], time.time() - t), flush=True)
            json.dump(res, open(out or 'res_acc.json', 'w'))
        # tuned per tolerance: the cheapest run of the grid that reaches it
        res['methods']['extragradient'] = dict(
            scal=[min([g['scal'][i] for g in res['eg_grid'].values()
                       if g['scal'][i] is not None], default=None)
                  for i in range(len(TOLS))],
            T=[min([g['T'][i] for g in res['eg_grid'].values()
                    if g['T'][i] is not None], default=None)
               for i in range(len(TOLS))])

        for name, kw in [('exact', dict(refresh=1)),
                         ('exact-lazy5', dict(refresh=5)),
                         ('cold', dict(model_delta='envelope')),
                         ('hybrid', dict(model_delta='envelope')),
                         ('cold-self', dict(model_delta='self')),
                         ('hybrid-self', dict(model_delta='self'))]:
            t = time.time()
            hh = viji(base, name.split('-')[0], 90, L1, beta=bh, Gamma=bh,
                      mem=MEM, **kw)
            res['methods'][name] = dict(scal=_read(hh, 'scal'),
                                        T=[(k + 1 if k is not None else None)
                                           for k in _read(hh, 'k')])
            print('[acc] %-12s scal@tol=%s  %.0fs'
                  % (name, res['methods'][name]['scal'], time.time() - t), flush=True)
            json.dump(res, open(out or 'res_acc.json', 'w'))

    elif job == 'mult':
        # The one asymmetry of the protocol: the first-order baseline is given a
        # fitted scalar and the second-order methods are not, their outer step
        # (12) carrying the constant 27 of the analysis.  This run gives them
        # the same freedom -- a multiplier on that step, over a grid, best of
        # the grid reported -- so that the size of the asymmetry is measured
        # rather than argued about.  A multiplier that does not reach the
        # tolerance within the cap is reported as a failure, not dropped.
        HS = ([float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3
              else [0.0])
        GRID = ([float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4
                else [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
        CAPS = {'local': 6000, 'msec': 12000, 'exact': 120,
                'hybrid': 120, 'hybrid-self': 120}
        MTH = [('local', {}), ('msec', {}),
               ('exact', dict(refresh=1)),
               ('hybrid', dict(model_delta='envelope')),
               ('hybrid-self', dict(model_delta='self'))]
        res = []
        for h in HS:
            prob = a9a_problem(h, A, y, M)
            bh = beta_hat(prob, CHK)
            for name, kw in MTH:
                for m in GRID:
                    t = time.time()
                    hh = viji(prob, name.split('-')[0], CAPS[name], L1, beta=bh,
                              Gamma=bh, mem=MEM, step_mult=m, tol=TOL,
                              diag_stride=(20 if CAPS[name] > 200 else 1), **kw)
                    r = next((x for x in hh if x['nres'] <= TOL), None)
                    res.append(dict(h=h, method=name, mult=m, beta=bh,
                                    T_tol=(r['k'] + 1 if r else None),
                                    scal_tol=(r['scal'] if r else None),
                                    gap_tol=(r['gap'] if r else None),
                                    nres_tol=(r['nres'] if r else None),
                                    T_end=len(hh), nres_end=hh[-1]['nres'],
                                    nres_min=min(x['nres'] for x in hh),
                                    cap=CAPS[name], secs=time.time() - t))
                    print('[mult h=%g] %-12s m=%-6g T@tol=%-7s gap=%-10s '
                          'nres_end=%.2e %.0fs'
                          % (h, name, m, res[-1]['T_tol'],
                             ('%.3e' % r['gap']) if r else '-',
                             res[-1]['nres_end'], res[-1]['secs']), flush=True)
                    json.dump(res, open(out or 'res_mult.json', 'w'))

    elif job == 'mass':
        # What the accuracy of a run is actually a function of.  Every method
        # here is dual averaging with weights lambda_k, so the quantity the
        # analysis controls is the accumulated outer step sum_k lambda_k and not
        # the iteration count.  This run records Gap * sum lambda along the
        # whole trajectory of every surrogate on four instances, together with
        # ||z_0 - z*||^2 / 2, the constant the bound would predict.  It is the
        # measurement behind the statement that a declared level enters the
        # iteration count only through the cap lambda_k <= 1/(27 delta).
        from constants import dataset as _ds
        from core import extragradient as _eg

        def _zstar(prob, T, gamma):
            Z, z = prob.Z, prob.z0.copy()
            for _ in range(T):
                zb = Z.proj(z - gamma * prob.F(z))
                z = Z.proj(z - gamma * prob.F(zb))
            return z, float(prob.nres(z))

        def _ser(hh):
            lam = np.cumsum([x['lam'] for x in hh])
            return [(x['k'] + 1, float(lam[i]), x['gap'])
                    for i, x in enumerate(hh) if x.get('diag', True)]

        CFG_M = [('local', {}), ('msec', {}), ('exact', dict(refresh=1)),
                 ('hybrid', dict(model_delta='envelope')),
                 ('hybrid-self', dict(model_delta='self'))]
        A9, y9, b9, C9, K9 = _ds('a9a')
        Aw, yw, bw, Cw, Kw = _ds('w8a')
        p1 = RobustLogistic(A9, y9, feature_shards(A9, y9, C9['M'], 1.0,
                                                   np.random.default_rng(100)))
        P3 = PlantedSimilarity(p=18, M=8, beta=0.2, seed=100)
        CASES = [
            ('a9a_h0', b9, C9['L1'], beta_hat(b9, K9), C9['mem'], 6.0, 1e-3,
             dict(local=3000, msec=6000, exact=60, hybrid=60), 20000),
            ('a9a_h1', p1, C9['L1'], beta_hat(p1, K9), C9['mem'], 6.0, 1e-2,
             dict(local=3000, msec=6000, exact=60, hybrid=60), 20000),
            ('w8a_h0', bw, Cw['L1'], beta_hat(bw, Kw), Cw['mem'], 8.0, 1e-2,
             dict(local=3000, msec=6000, exact=60, hybrid=60), 20000),
            ('i3_b02', P3, P3.L1, P3.beta, 8, 1.0, 1e-3,
             dict(local=4000, msec=6000, exact=200, hybrid=200), 60000),
        ]
        res = {}
        for tag, prob, L1c, bh, mem, eg_c, tol, TS, zsT in CASES:
            LF = prob.L0_hint()
            z, nr = _zstar(prob, zsT, eg_c / LF)
            case = dict(R2=float(np.dot(z - prob.z0, z - prob.z0)) / 2,
                        nres_zstar=nr, beta=float(bh), tol=tol, methods={})
            g = eg_c / LF
            hh = _eg(prob, 60000, g, tol=tol, every=150)
            case['methods']['extragradient'] = dict(
                ser=[(x['k'] + 1, g * (x['k'] + 1), x['gap']) for x in hh])
            for name, kw in CFG_M:
                T = TS[name.split('-')[0]]
                hh = viji(prob, name.split('-')[0], T, L1c, beta=bh, Gamma=bh,
                          mem=mem, tol=tol,
                          diag_stride=(max(1, T // 200) if T > 200 else 1), **kw)
                case['methods'][name] = dict(ser=_ser(hh))
            res[tag] = case
            print('[mass %s] R^2/2=%.4g NRes(z*)=%.1e  %s' %
                  (tag, case['R2'], nr,
                   ' '.join('%s:%d' % (m, d['ser'][-1][0])
                            for m, d in case['methods'].items())), flush=True)
            json.dump(res, open(out or 'res_mass.json', 'w'))

    elif job == 'both':
        # Figure 1 reports two accuracies of the same runs.  NRes of the ergodic
        # output is what the theorems bound; NRes of the last iterate is what
        # the method has in hand, and on a monotone instance with mu = 0 it
        # carries no guarantee at all -- which is the point of showing both.
        # The stored sweep traces predate the second one, so the three cells the
        # figure draws are rerun here, with the free surrogates given the
        # extended horizon they need for the ergodic curve.
        from constants import dataset as _ds, EG_GRID
        from core import extragradient as _eg
        A9, y9, b9, C9, K9 = _ds('a9a')
        Aw, yw, bw, Cw, Kw = _ds('w8a')
        p1 = RobustLogistic(A9, y9, feature_shards(A9, y9, C9['M'], 1.0,
                                                   np.random.default_rng(100)))
        CELLS = [('a9a', 0.0, b9, C9, K9, 6.0), ('a9a', 1.0, p1, C9, K9, 6.0),
                 ('w8a', 0.0, bw, Cw, Kw, 8.0)]
        SHORT = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
                 ('cold', dict(model_delta='envelope')),
                 ('hybrid', dict(model_delta='envelope')),
                 ('cold-self', dict(model_delta='self')),
                 ('hybrid-self', dict(model_delta='self'))]
        LONGM = [('local', {}), ('msec', {})]   # the two curves Figure 1 draws
        res = []
        for ds, h, prob, Cc, Kk, eg_c in CELLS:
            bh = beta_hat(prob, Kk)
            g = eg_c / prob.L0_hint()
            hh = _eg(prob, 60000, g, tol=TOL, every=20)
            res.append(dict(dataset=ds, h=h, method='extragradient', beta=bh,
                            p=Cc['p'], trace=[dict(k=x['k'], nres=x['nres'],
                                                   nres_last=x['nres_last'],
                                                   scal=x['scal'], sync=x['sync'])
                                              for x in hh]))
            print('[both %s h=%g] extragradient T=%d' % (ds, h, hh[-1]['k'] + 1),
                  flush=True)
            for name, kw, T in ([(n, k, 45) for n, k in SHORT]
                                + [(n, k, 60000) for n, k in LONGM]):
                t = time.time()
                hh = viji(prob, name.split('-')[0], T, Cc['L1'], beta=bh,
                          Gamma=bh, mem=Cc['mem'], tol=TOL,
                          diag_stride=(20 if T > 45 else 1), **kw)
                res.append(dict(dataset=ds, h=h, method=name, beta=bh, p=Cc['p'],
                                trace=[dict(k=x['k'], nres=x['nres'],
                                            nres_last=x['nres_last'],
                                            scal=x['scal'], sync=x['sync'],
                                            q=x['q'], nJVP=x['nJVP']) for x in hh]))
                print('[both %s h=%g] %-12s T=%d erg=%.2e last=%.2e %.0fs'
                      % (ds, h, name, hh[-1]['k'] + 1, hh[-1]['nres'],
                         hh[-1]['nres_last'], time.time() - t), flush=True)
                json.dump(res, open(out or 'res_both.json', 'w'))

    elif job == 'i1last':
        # The last iterate is not uniformly the kinder measure.  On I1, where
        # the premise of the method fails, it is the worse of the two: the free
        # surrogates and the certified method at the fixed envelope reach
        # neither tolerance in either measure, and their last iterate is further
        # from the solution than their average.  This is what keeps the reading
        # of I1 in Section 6 unchanged once both measures are reported.
        P1 = CubicBilinear(d=50, rho=1e-3, M=8, R=2.0, seed=0)
        TOL1 = 1e-4
        res = {}
        from constants import EG_GRID as _EGG
        from core import extragradient as _egx
        _best = None
        for c in _EGG:
            hh = _egx(P1, 40000, c / P1.L0_hint(), every=20)
            ne = np.array([x['nres'] for x in hh]); nl = np.array([x['nres_last'] for x in hh])
            kk = np.array([x['k'] for x in hh]); sc = np.array([x['scal'] for x in hh])
            ie = int(np.argmax(ne <= TOL1)) if (ne <= TOL1).any() else None
            il = int(np.argmax(nl <= TOL1)) if (nl <= TOL1).any() else None
            d = dict(c=c, T_erg=(int(kk[ie]) + 1) if ie is not None else None,
                     T_last=(int(kk[il]) + 1) if il is not None else None,
                     scal_erg=(float(sc[ie])) if ie is not None else None,
                     scal_last=(float(sc[il])) if il is not None else None,
                     nres_erg_end=float(ne[-1]), nres_last_end=float(nl[-1]))
            if d['T_last'] and (_best is None or d['T_last'] < _best['T_last']):
                _best = d
            print('[i1last] EG c=%-5g T_erg=%s T_last=%s last_end=%.2e'
                  % (c, d['T_erg'], d['T_last'], d['nres_last_end']), flush=True)
        res['extragradient'] = _best or dict(c=None, T_erg=None, T_last=None)
        for name, kw in [('local', {}), ('msec', {}), ('damped', {}),
                         ('exact', dict(refresh=1)),
                         ('hybrid', dict(model_delta='envelope')),
                         ('hybrid-self', dict(model_delta='self'))]:
            hh = viji(P1, name.split('-')[0], 600, P1.L1, beta=P1.beta,
                      Gamma=P1.beta, mem=8, diag_stride=1, **kw)
            nl = np.array([x['nres_last'] for x in hh])
            ne = np.array([x['nres'] for x in hh])
            ie = int(np.argmax(ne <= TOL1)) if (ne <= TOL1).any() else None
            il = int(np.argmax(nl <= TOL1)) if (nl <= TOL1).any() else None
            res[name] = dict(tol=TOL1, T=len(hh),
                             T_erg=(ie + 1) if ie is not None else None,
                             T_last=(il + 1) if il is not None else None,
                             nres_erg_end=float(ne[-1]),
                             nres_last_end=float(nl[-1]),
                             nres_last_min=float(nl.min()))
            print('[i1last] %-12s T_erg=%s T_last=%s erg_end=%.3e last_end=%.3e'
                  % (name, res[name]['T_erg'], res[name]['T_last'],
                     ne[-1], nl[-1]), flush=True)
            json.dump(res, open(out or 'res_i1_last.json', 'w'))

    elif job == 'egplain':
        # The first-order baseline at the step it has a guarantee for,
        # gamma = 1/L_F, which is the step the second-order methods are also
        # held to.  It is run over the payload the other curves of Figure 1
        # already span and no further: it is a reference, not a competitor, and
        # what it does past the right edge of the panel is reported by the
        # step-grid control of this appendix rather than drawn.
        from constants import dataset as _ds
        from core import extragradient as _egx
        A9, y9, b9, C9, K9 = _ds('a9a')
        Aw, yw, bw, Cw, Kw = _ds('w8a')
        # caps: the payload the panels already span, and, on a9a, enough beyond
        # it to locate the tolerance the table reports
        CELLS = [('a9a', b9, C9, 30000), ('w8a', bw, Cw, 33400)]
        res = []
        for ds, prob, Cc, cap in CELLS:
            g = 1.0 / Cc['L_F']
            t = time.time()
            hh = _egx(prob, cap, g, every=20)
            r = next((x for x in hh if x['nres'] <= TOL), None)
            rl = next((x for x in hh if x['nres_last'] <= TOL), None)
            res.append(dict(dataset=ds, method='extragradient', c=1.0, gamma=g,
                            p=Cc['p'], cap=cap,
                            T_tol=(r['k'] + 1) if r else None,
                            scal_tol=(r['scal']) if r else None,
                            sync_tol=(r['sync']) if r else None,
                            T_tol_last=(rl['k'] + 1) if rl else None,
                            scal_tol_last=(rl['scal']) if rl else None,
                            T_end=hh[-1]['k'] + 1, scal_end=hh[-1]['scal'],
                            nres_end=hh[-1]['nres'],
                            nres_last_end=hh[-1]['nres_last'],
                            trace=[dict(k=x['k'], nres=x['nres'],
                                        nres_last=x['nres_last'],
                                        scal=x['scal'], sync=x['sync'])
                                   for x in hh]))
            print('[egplain %s] gamma=%.4g  T@tol=%s scal@tol=%s  last T=%s  '
                  'end erg=%.2e last=%.2e  %.0fs'
                  % (ds, g, res[-1]['T_tol'],
                     ('%.3g' % res[-1]['scal_tol']) if res[-1]['scal_tol'] else '-',
                     res[-1]['T_tol_last'], res[-1]['nres_end'],
                     res[-1]['nres_last_end'], time.time() - t), flush=True)
            json.dump(res, open(out or 'res_egplain.json', 'w'))

    elif job == 'inner':
        # inner-certificate success fraction on the rate instance, as a function
        # of the horizon: the exponents of Section 6.4 are read on these runs
        import run_rate
        PARAMS, T_MAX_R = run_rate.PARAMS, run_rate.T_MAX
        res = {}
        for name, mode, md in [('exact', 'exact', 'envelope'),
                               ('local', 'local', 'envelope'),
                               ('hybrid', 'hybrid', 'envelope'),
                               ('hybrid-self', 'hybrid', 'self')]:
            row = []
            for beta in run_rate.BETAS:
                P = PlantedSimilarity(beta=beta, seed=0, **PARAMS)
                hh = viji(P, mode, T_MAX_R, P.L1, beta=beta, Gamma=beta, mem=8,
                          model_delta=md, inner_max=run_rate.INNER,
                          self_bisect=run_rate.BISECT, inner_cap=run_rate.CAP)
                row.append(dict(beta=beta, ok=[int(x['inner_ok']) for x in hh],
                                nres=[x['nres'] for x in hh]))
                print('[inner beta=%g] %-12s ok=%.3f' %
                      (beta, name, np.mean(row[-1]['ok'])), flush=True)
            res[name] = row
            json.dump(res, open(out or 'res_inner.json', 'w'))
    else:
        raise SystemExit(__doc__)
    print('done', job)


if __name__ == '__main__':
    main()
