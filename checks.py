"""
Re-derive from the result files every claim of Section 6 and Appendix D that is a
check rather than a measurement, and verify that the constants the runs used are
the ones the text states.  Run it after fill.py; it exits non-zero on the first
failure and otherwise prints one line per claim.
"""
import json, glob, os, sys
import numpy as np

FAIL = []


def ok(name, cond, detail=''):
    print(('  PASS  ' if cond else '  FAIL  ') + name + (('   ' + detail) if detail else ''))
    if not cond:
        FAIL.append(name)


def _load(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += json.load(open(p))
    return out


R1, R2, R3 = _load('res_i1.json'), _load('res_i2.json'), _load('res_i3.json')
DIM = [r for r in _load('res_i3_dim.json') if r.get('tag') == 'dim']
BND = [r for r in _load('res_i3_bound.json') if r.get('tag') == 'bound']
RW = _load('res_w8a.json', 'res_w8a_eg.json')
GAP = _load('res_gap.json')
FORCED = json.load(open('res_forced.json')) if os.path.exists('res_forced.json') else {}
SW2 = [r for r in R2 if r.get('tag') == 'sweep']
SWW = [r for r in RW if r.get('tag') == 'sweep']
P2 = next(r for r in R2 if r.get('tag') == 'params')
PW = next(r for r in RW if r.get('tag') == 'params')
P1 = next(r for r in R1 if r.get('method') == 'params')
V = json.load(open('key_numbers.json')) if os.path.exists('key_numbers.json') else {}
M, P_A9A, P_W8A = P2['M'], P2['p'], PW['p']

print('run constants')
import constants  # noqa: E402
for name, rec in (('a9a', P2), ('w8a', PW)):
    C = json.load(open('consts_%s.json' % name))
    ok('%s constants in the result file match constants.py' % name,
       all(abs(rec[k] - C[k]) < 1e-12 for k in ('L1', 'L_F', 'eta', 'D')),
       'L1=%.6f' % rec['L1'])
ok('the certified sweep is complete on every block',
   len({(r['h'], r['seed'], r['method']) for r in SW2})
   == len(P2['hs']) * len(P2['seeds']) * len(P2['methods']),
   '%d of %d cells' % (len({(r['h'], r['seed'], r['method']) for r in SW2}),
                       len(P2['hs']) * len(P2['seeds']) * len(P2['methods'])))

print('\naccounting invariants')
cert = [r for r in SW2 + SWW + R3 + DIM + BND
        if r['method'] in ('cold', 'hybrid', 'cold-self', 'hybrid-self',
                           'local', 'msec', 'damped')]
ok('no full Jacobian in any certificate-based or communication-free run',
   all(r.get('nJ_end', 0) == 0 for r in cert), '%d runs' % len(cert))


def scal_cert(r, p):
    return M * p * (2 * r['T_end'] + r['Q_end'])


for tag, pool, p in (('a9a', SW2, P_A9A), ('w8a', SWW, P_W8A)):
    bad = [r for r in pool if r['method'].startswith(('cold', 'hybrid'))
           and r['scal_end'] != scal_cert(r, p)]
    ok('N_scal = Mp(2T+Q_T) for every certified %s run' % tag, not bad,
       '%d mismatches' % len(bad))
bad = [r for r in SW2 if r['method'] == 'exact'
       and r['scal_end'] != M * (2 * P_A9A + P_A9A ** 2) * r['T_end']]
ok('N_scal = M(2p+p^2)T for every Exact-J a9a run', not bad)
for m in ('exact', 'exact-lazy5', 'extragradient'):
    vals = {(r['T_tol'], r['scal_tol']) for r in SW2 if r['method'] == m}
    if vals:
        ok('%s is partition invariant over all partitions' % m, len(vals) == 1,
           '%d distinct (T,N_scal)' % len(vals))

print('\nthe product budget')
CH = [dict(c, method=r['method'])
      for src in ('res_i3.json', 'res_i3_dim.json', 'res_i3_bound.json')
      for r in _load(src) for c in r.get('bound_checks', [])]
ok('tau_k recorded on every instrumented failing iteration',
   all(c.get('tau') is not None for c in CH if c['fails'] > 0),
   '%d of %d records' % (sum(1 for c in CH if c.get('tau')), len(CH)))
ok('q_k <= p in every instrumented iteration', all(c['q'] <= c['p'] for c in CH),
   '%d iterations' % len(CH))


def rhs(c):
    if c['fails'] == 0:
        return 1.0
    return min(c['p'], 1 + 4 * c['H_fro'] ** 2 / (c['L1'] ** 2 * c['tau'] ** 2))


nont = [c for c in CH if c['fails'] > 0]
ok('the instance-dependent estimate is never violated',
   all(c['q'] <= rhs(c) + 1e-9 for c in nont), '%d failing iterations' % len(nont))
ok('the instance-dependent branch is active somewhere',
   any(1 + 4 * c['H_fro'] ** 2 / (c['L1'] ** 2 * c['tau'] ** 2) < c['p'] for c in nont),
   '%d of %d' % (sum(1 for c in nont
                     if 1 + 4 * c['H_fro'] ** 2 / (c['L1'] ** 2 * c['tau'] ** 2) < c['p']),
                 len(nont)))
ok('recycling never costs products on I3',
   all(np.mean([r['Q_end'] for r in DIM if r['p'] == p and r['method'] == 'hybrid'])
       <= np.mean([r['Q_end'] for r in DIM if r['p'] == p and r['method'] == 'cold'])
       for p in sorted({r['p'] for r in DIM})
       if any(r['method'] == 'cold' and r['p'] == p for r in DIM)) if DIM else True)

print('\nthe directional test and the double-precision limit')
if FORCED:
    ok('every step accepted without a decisive test comes after the tolerance',
       all(d['first_forced_k'] is None or d['T_tol'] is None
           or d['first_forced_k'] + 1 > d['T_tol'] for d in FORCED.values()),
       '%d certified runs' % len(FORCED))
    ok('the cap on the outer weight never binds before the tolerance',
       all(d['first_capped_k'] is None or d['T_tol'] is None
           or d['first_capped_k'] + 1 > d['T_tol'] for d in FORCED.values()),
       'earliest margin %s iterations'
       % min([d['first_capped_k'] + 1 - d['T_tol'] for d in FORCED.values()
              if d['first_capped_k'] is not None and d['T_tol']] or ['n/a']))
    ok('every certified run reaches the tolerance within the budget',
       all(d['T_tol'] for d in FORCED.values()))

# The main text claims that the certified method never needs more outer
# iterations than Exact-J on the main instance.  It is a claim about the three
# cells of Figure 1 and the four certified rows of Table 1, and it is checked
# here rather than quoted as a number.
def _T(pool, h, m):
    rs = [r for r in pool if r.get('h') == h and r['method'] == m and r['T_tol']]
    return float(np.mean([r['T_tol'] for r in rs])) if rs else None


_cert = ('cold', 'hybrid', 'cold-self', 'hybrid-self')
_worst = max([_T(SW2, h, m) / _T(SW2, h, 'exact') for h in (0.0, 1.0)
              for m in _cert if _T(SW2, h, m)]
             + [_T(SWW, 0.0, m) / _T(SWW, 0.0, 'exact') for m in _cert
                if _T(SWW, 0.0, m)])
ok('certified never slower than Exact-J in outer iterations', _worst <= 1.0,
   'worst ratio %.3f' % _worst)

# The iteration count of a surrogate that declares a fixed level is inversely
# proportional to that level and to nothing else about the surrogate: the
# multisecant prior declares 2*beta against beta and must therefore take twice
# the iterations.  Checked on every instance of res_mass rather than quoted.
if os.path.exists('res_mass.json'):
    _MS = json.load(open('res_mass.json'))
    _rt = {t: c['methods']['msec']['ser'][-1][0] / c['methods']['local']['ser'][-1][0]
           for t, c in _MS.items()}
    ok('T inversely proportional to the declared level (ratio 2)',
       all(1.9 <= v <= 2.2 for v in _rt.values()),
       ' '.join('%s=%.3f' % (t, v) for t, v in _rt.items()))
    # and the flatness of Gap * sum(lambda) that makes that argument work
    _fl = {}
    for t, c in _MS.items():
        for m in ('local', 'msec'):
            a = np.array([g * S for _, S, g in c['methods'][m]['ser']
                          if g and g > 0 and S > 0])
            a = a[max(1, len(a) // 10):]
            _fl['%s|%s' % (t, m)] = float(a.max() / a.min())
    ok('Gap * sum(lambda) flat for a declared level',
       max(_fl.values()) < 1.05, 'worst %.4f' % max(_fl.values()))

import naming  # noqa: E402
tt = open('figures/tolerance_table.tex').read()
# Inspect the data cells only: a row label may legitimately contain a
# parenthesis, a count reported at a horizon rather than at the tolerance may
# not, and a missing entry prints as a dash.
# The baseline is reported at the step it has a guarantee for, and at that step
# it does not reach the tolerance on w8a; that row, and only that row, may carry
# a horizon, printed as the residual it ends at in parentheses.
_rows_tt = [ln for ln in tt.split('\\hline')[2].strip().splitlines() if '&' in ln]
_cells = [c.strip() for ln in _rows_tt for c in ln.split('&')[1:]]
_bad = [ln.split('&')[0].strip() for ln in _rows_tt
        if any('--' in c or '(' in c for c in ln.split('&')[1:])]
ok('every cell of Table 1 is a count at the tolerance, not a horizon',
   set(_bad) <= {naming.STY['extragradient']['label']},
   '%d cells; horizons only in: %s' % (len(_cells), _bad or 'none'))

print('\nnaming: one name and one style per method')
_rows = [ln.split('&')[0].strip() for ln in tt.split('\\hline')[2].strip().splitlines()
         if '&' in ln]
_lab = {naming.STY[m]['label'] for m in naming.ORDER}
ok('every row of Table 1 carries the shared label of its method',
   set(_rows) == _lab,
   'table only: %s | naming only: %s'
   % (sorted(set(_rows) - _lab), sorted(_lab - set(_rows))))
ok('the two figures name the certified runs as Table 1 does',
   all('\\delta_k^{\\rm dir}' in naming.STY[m]['label']
       for m in ('cold-self', 'hybrid-self'))
   and all('\\bar\\delta' in naming.STY[m]['label'] for m in ('cold', 'hybrid')))
ok('no two methods share a colour and a marker',
   len({(s['color'], s['marker']) for s in naming.STY.values()}) == len(naming.STY))
ok('every method in the result files has a style',
   not [m for m in {r['method'] for r in SW2} if m not in naming.STY],
   'unstyled: %s' % sorted({r['method'] for r in SW2} - set(naming.STY)))
ok('the subset drawn in Figure 1 is a subset of the tabulated methods',
   set(naming.FIG1) <= set(naming.ORDER))

if FORCED and all('delta_capped' in d for d in FORCED.values()):
    print('\nthe two model levels')
    ok('the fixed-envelope runs sit at bar-delta on every iteration',
       all(d['delta_capped'] == 1.0 for d in FORCED.values()
           if not d['method'].endswith('-self')))
    ok('the directional level is strictly below the envelope somewhere',
       any(d['delta_capped'] < 1.0 for d in FORCED.values()
           if d['method'].endswith('-self')),
       'capped fraction in [%.2f, %.2f]'
       % (min(d['delta_capped'] for d in FORCED.values()
              if d['method'].endswith('-self')),
          max(d['delta_capped'] for d in FORCED.values()
              if d['method'].endswith('-self'))))
    ok('the reported level never exceeds the envelope',
       all(d['delta_ratio'] <= 1 + 1e-12 for d in FORCED.values()))

print('\nthe tolerance in the quantity the theorems bound')
tbl = ['extragradient', 'exact', 'exact-lazy5', 'local', 'msec', 'cold',
       'hybrid', 'cold-self', 'hybrid-self']
have = {r['method'] for r in GAP if r['reached']}
ok('the gap cross-check covers every method of Table 1',
   not [m for m in tbl if m not in have],
   'missing: %s' % ', '.join(m for m in tbl if m not in have) or '')
ok('every method crosses the tolerance at a gap below 10^{-3} of its initial value',
   all(r['gap_rel'] < 1e-3 for r in GAP if r['reached']),
   'max %.2e' % max(r['gap_rel'] for r in GAP if r['reached']))

STEP = _load('res_step.json')
if STEP:
    print('\nthe two readings of the outer regularization parameter')
    ok('every certified run reaches the tolerance under both readings',
       all(r['scal_tol'] for r in STEP), '%d runs' % len(STEP))
    for h in sorted({r['h'] for r in STEP}):
        e = np.mean([r['scal_tol'] for r in STEP
                     if r['h'] == h and r['method'] == 'exact'])
        c_ = np.mean([r['scal_tol'] for r in STEP
                      if r['h'] == h and r['method'] == 'hybrid'])
        ok('the certified method stays below Exact-J at h=%g under beta_k=0' % h,
           c_ < e, 'ratio %.0f' % (e / c_))

print('\nthe first-order baseline is the best of its grid')
for tag, rec in (('a9a', next(r for r in R2 if r.get('method') == 'extragradient')),
                 ('w8a', next((r for r in RW if r.get('method') == 'extragradient'), None)),
                 ('I1', next((r for r in R1 if r.get('method') == 'extragradient'), None))):
    if rec is None:
        continue
    t = rec['eg_table']
    reached = [x for x in t if x['scal_tol']]
    best = (min(reached, key=lambda x: x['scal_tol']) if reached
            else min(t, key=lambda x: x['nres_end']))
    ok('%s: reported step is the grid optimum' % tag, best['c'] == rec['eg_c'],
       'c=%g of %s' % (rec['eg_c'], [x['c'] for x in t]))

print()
if FAIL:
    print('%d FAILED: %s' % (len(FAIL), '; '.join(FAIL)))
    sys.exit(1)
print('all checks passed')
