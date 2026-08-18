"""Resume 3: complete the a9a study (trimmed schedule)."""
import numpy as np, json, time, sys
src = open('/home/claude/work/run_i2.py').read().split(
    '# --------------------------------------------------------------- heterogeneity sweep')[0]
sys.argv = ['x', '45']
exec(src)

RES = '/home/claude/work/res_i2.json'
old = json.load(open(RES))
results.extend(old)


def have(tag, h, s, m):
    return any(r['tag'] == tag and r['h'] == h and r['seed'] == s and r['method'] == m
               for r in results)


CHEAP = [('exact', dict(refresh=1)), ('exact-lazy5', dict(refresh=5)),
         ('local', {}), ('damped', {})]
CERT = [('cold', dict(model_delta='envelope')), ('hybrid', dict(model_delta='envelope'))]
SELF = [('cold-self', dict(model_delta='self')), ('hybrid-self', dict(model_delta='self'))]


def one(prob, tag, h_lvl, seed, bh, cfgs):
    out = []
    for name, kw in cfgs:
        t = time.time()
        hh = viji(prob, name.split('-')[0], T_MAX, L1_USE, beta=bh, Gamma=bh, mem=MEM, **kw)
        r = first_at(hh, TOL)
        rec = dict(tag=tag, h=h_lvl, seed=seed, beta=bh, method=name,
                   nres_end=hh[-1]['nres'], T_end=len(hh), scal_end=hh[-1]['scal'],
                   sync_end=hh[-1]['sync'], Q_end=sum(x['q'] for x in hh),
                   T_tol=(r['k'] + 1 if r else None), scal_tol=(r['scal'] if r else None),
                   sync_tol=(r['sync'] if r else None), jvp_tol=(r['nJVP'] if r else None),
                   nJ_end=hh[-1]['nJ'],
                   inner_ok=float(np.mean([x['inner_ok'] for x in hh])),
                   forced=int(sum(x['forced'] for x in hh)),
                   ratio0_med=_nanmed([x['ratio0'] for x in hh]), secs=time.time() - t)
        if seed == 0:
            rec['trace'] = [dict(k=x['k'], nres=x['nres'], scal=x['scal'], sync=x['sync'],
                                 q=x['q'], nJVP=x['nJVP']) for x in hh]
        out.append(rec)
        print('  %-12s nres=%.2e T@tol=%s scal@tol=%s Q=%d %.0fs'
              % (name, rec['nres_end'], rec['T_tol'], rec['scal_tol'],
                 rec['Q_end'], rec['secs']), flush=True)
        results.extend([rec])
        json.dump(results, open(RES, 'w'))
    return out


PLAN = []
for h_lvl in HS:
    for seed in SEEDS:
        want = [c for c in CHEAP if not have('sweep', h_lvl, seed, c[0])]
        if want:
            PLAN.append((h_lvl, seed, want))
for h_lvl in [0.75, 1.0]:
    for seed in ([2] if h_lvl == 0.75 else [0, 1]):
        want = [c for c in CERT if not have('sweep', h_lvl, seed, c[0])]
        if h_lvl == 1.0 and seed == 0:
            want += [c for c in SELF if not have('sweep', h_lvl, seed, c[0])]
        if want:
            PLAN.append((h_lvl, seed, want))

for h_lvl, seed, want in PLAN:
    rr = np.random.default_rng(1000 * seed + int(100 * h_lvl))
    parts = stratified_iid(y, M, rr) if h_lvl == 0.0 else feature_shards(A, y, M, h_lvl, rr)
    prob = RobustLogistic(A, y, parts)
    bh = beta_hat(prob)
    print(f'[h={h_lvl} seed={seed}] beta_hat={bh:.4f} -> {[w[0] for w in want]}', flush=True)
    one(prob, 'sweep', h_lvl, seed, bh, want)

if not any(r['method'] == 'extragradient' for r in results):
    eg = extragradient(base, 12000, 1.0 / L0, tol=TOL, every=20)
    r = first_at(eg, TOL)
    results.append(dict(tag='eg', h=None, seed=None, beta=None, method='extragradient',
                        nres_end=eg[-1]['nres'], T_end=eg[-1]['k'] + 1,
                        scal_end=eg[-1]['scal'], sync_end=eg[-1]['sync'], Q_end=0,
                        T_tol=(r['k'] + 1 if r else None),
                        scal_tol=(r['scal'] if r else None),
                        sync_tol=(r['sync'] if r else None), jvp_tol=0, nJ_end=0,
                        inner_ok=1.0, forced=0, ratio0_med=None, secs=0,
                        trace=[dict(k=x['k'], nres=x['nres'], scal=x['scal'],
                                    sync=x['sync'], q=0, nJVP=0) for x in eg]))
    print('EG: T@tol=%s scal@tol=%s nres=%.2e' % (results[-1]['T_tol'],
          results[-1]['scal_tol'], results[-1]['nres_end']), flush=True)
    json.dump(results, open(RES, 'w'))

rr = np.random.default_rng(4242)
iid_parts = stratified_iid(y, M, rr)
server, rest = iid_parts[0], np.sort(np.concatenate(iid_parts[1:]))
for h_lvl in [0.0, 0.5, 1.0]:
    want = [c for c in CHEAP if not have('fixedserver', h_lvl, 0, c[0])]
    if h_lvl == 1.0:
        want += [c for c in CERT if not have('fixedserver', h_lvl, 0, c[0])]
    if not want:
        continue
    r2 = np.random.default_rng(99)
    sub = feature_shards(A[rest], y[rest], M - 1, h_lvl, r2)
    parts = [server] + [rest[q] for q in sub]
    prob = RobustLogistic(A, y, parts)
    bh = beta_hat(prob)
    print(f'[fixed-IID-server h={h_lvl}] beta_hat={bh:.4f}', flush=True)
    one(prob, 'fixedserver', h_lvl, 0, bh, want)

json.dump(results, open(RES, 'w'))
print('ALLDONE')
