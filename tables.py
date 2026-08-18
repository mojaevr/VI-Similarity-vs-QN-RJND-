"""Generate the LaTeX tables of Section 6 and the key numbers, from the result files."""
import json, numpy as np
from scipy import stats

R1 = json.load(open('res_i1.json'))
R2 = json.load(open('res_i2.json'))
R3 = json.load(open('res_i3.json'))
RW = json.load(open('res_w8a.json')) + json.load(open('res_w8a_eg.json'))
RR = json.load(open('res_rate.json'))
ED = json.load(open('res_edir.json'))
SW2 = [r for r in R2 if r['tag'] == 'sweep']
SW3 = [r for r in R3 if r['tag'] == 'sweep']
TOL2, TOL1 = 1e-3, 1e-4


# ---------------------------------------------------------------- extended-horizon runs
# The two communication-free surrogates converge at the O(1/T) rate of
# Corollary 5, so a common outer budget of 45 iterations measures nothing about
# them.  run_long.py / run_sweep_long.py rerun them to the tolerance; those
# results supersede the T = 45 numbers everywhere a count at a fixed accuracy is
# reported.  The 45-iteration residual is kept, under 'nres_45', because the
# figure and the text still quote it.
import os, glob
LONG_CAP = 30000
FREE = ('local', 'msec')


def _load(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += json.load(open(p))
    return out


LG = _load('res_long.json')                                   # a9a/w8a seed 0, full traces
_SLraw = _load(*sorted(glob.glob('res_sw_*.json')), 'res_sweeplong.json')
SL = list({(r['h'], r['seed'], r['method']): r for r in _SLraw}.values())
LONG_A9A = {(r['h'], r['seed'], r['method']): r for r in SL}
LONG_TRACE = {(r['dataset'], r['h'], r['method']): r for r in LG}

NAME = {'extragradient': 'Extragradient', 'exact': 'Exact-J',
        'exact-lazy5': 'Exact-J, lazy $q=5$', 'local': 'Local-J',
        'msec': 'Residual multisecant',
        'damped': 'Residual damped L-Broyden', 'cold': 'Certified, cold',
        'hybrid': 'Certified $+$ residual QN',
        'cold-self': 'Certified, cold, certified $\\delta$',
        'hybrid-self': 'Certified $+$ residual QN, certified $\\delta$'}
METHODS = ['extragradient', 'exact', 'exact-lazy5', 'local', 'msec', 'cold', 'hybrid']


def fmt(x, sig=3, math=False):
    if x is None:
        return '--'
    if x == 0:
        return '0'
    if abs(x) >= 1e5 or abs(x) < 1e-2:
        t = f'{x:.{sig-1}e}'.split('e')
        body = f'{float(t[0]):.{sig-1}f}\\cdot10^{{{int(t[1])}}}'
        return body if math else f'${body}$'
    if abs(x) >= 100:
        return f'{x:,.0f}'.replace(',', '\\,')
    return f'{x:.{max(0,sig-1-int(np.floor(np.log10(abs(x)))))}f}'


def sci(x, sig=2):
    if x is None:
        return '--'
    t = f'{x:.{sig-1}e}'.split('e')
    return f'${float(t[0]):.{sig-1}f}\\!\\cdot\\!10^{{{int(t[1])}}}$'


def agg(rs, key):
    v = [r[key] for r in rs if r.get(key) is not None]
    return float(np.mean(v)) if v else None


# ------------------------------------------------------- Table 1: communication to tolerance
def block_a9a(h):
    out = {}
    for m in METHODS:
        if m == 'extragradient':
            e = [r for r in R2 if r['method'] == 'extragradient']
            out[m] = (dict(T=e[0]['T_tol'], sync=e[0]['sync_tol'], scal=e[0]['scal_tol'],
                           nres=e[0]['nres_end'], n=1, nok=1 if e[0]['T_tol'] else 0)
                      if e else None)
            continue
        rs = [r for r in SW2 if r['h'] == h and r['method'] == m]
        if m in FREE:
            lg = [LONG_A9A[k] for k in LONG_A9A if k[0] == h and k[2] == m]
            if lg:
                rs = lg
        if not rs:
            out[m] = None; continue
        ok = [r for r in rs if r['T_tol'] is not None]
        out[m] = dict(T=agg(ok, 'T_tol'), sync=agg(ok, 'sync_tol'),
                      scal=agg(ok, 'scal_tol'),
                      nres=float(np.exp(np.mean(np.log([r['nres_end'] for r in rs])))),
                      n=len(rs), nok=len(ok))
    return out


def block_w8a(h):
    out = {}
    for m in METHODS:
        rs = [r for r in RW if r['method'] == m and (r.get('h') == h or m == 'extragradient')]
        if m in FREE and ('w8a', h, m) in LONG_TRACE:
            rs = [LONG_TRACE[('w8a', h, m)]]
        if not rs:
            out[m] = None; continue
        r = rs[0]
        out[m] = dict(T=r['T_tol'], sync=r.get('sync_tol'), scal=r['scal_tol'],
                      nres=r['nres_end'], n=1, nok=1 if r['T_tol'] else 0)
    return out


BLOCKS = [(r'\texttt{a9a}, $h=0$', block_a9a(0.0)),
          (r'\texttt{a9a}, $h=1$', block_a9a(1.0)),
          (r'\texttt{w8a}, $h=0$', block_w8a(0.0))]
lines = []
for m in METHODS:
    cells = [NAME[m]]
    for _, blk in BLOCKS:
        d = blk.get(m)
        if d is None:
            cells += ['--', '--', '--']
        elif d['nok'] == 0:
            cells += ['--', '--', '(%s)' % fmt(d['nres'], 2)]
        else:
            mark = '' if d['nok'] == d['n'] else '$^{\\dagger}$'
            cells += [fmt(d['T'], 3) + mark, fmt(d['sync'], 3), sci(d['scal'])]
    lines.append(' & '.join(cells) + '\\\\')
hdr = (r'\begin{tabular}{l rrr rrr rrr}' + '\n\\hline\n'
       + ' & ' + ' & '.join(r'\multicolumn{3}{c}{%s}' % b[0] for b in BLOCKS) + '\\\\\n'
       + 'Method' + ' & $T$ & $N_{\\rm sync}$ & $N_{\\rm scal}$' * 3 + '\\\\\n\\hline\n')
open('figures/tolerance_table.tex', 'w').write(
    hdr + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')

# ------------------------------------------------------- Table 2: I1 premise / worst case
lines = []
for m in ['extragradient', 'exact', 'local', 'msec', 'hybrid-self']:
    rs = [r for r in R1 if r['method'] == m]
    if not rs:
        continue
    r = rs[0]
    f = [t for t in r['trace'] if t['nres'] <= TOL1]
    lines.append(' & '.join([
        NAME.get(m, m),
        (fmt(f[0]['k'] + 1) if f else '--'),
        (sci(f[0]['scal']) if f else '--'),
        fmt(r['nres_end'], 2),
        fmt(r['Q_end'] / max(1, r['T_end']), 3) if r['Q_end'] else '0']) + '\\\\')
open('figures/premise_table.tex', 'w').write(
    '\\begin{tabular}{l rr rr}\n\\hline\n'
    'Method & $T$ & $N_{\\rm scal}$ & final NRes & '
    '$\\bar q_k$\\\\\n\\hline\n' + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')

# ------------------------------------------------------- key numbers for the prose
K = {}
for h in (0.0, 1.0):
    for m in METHODS[1:]:
        rs = [r for r in SW2 if r['h'] == h and r['method'] == m]
        ok = [r for r in rs if r['T_tol'] is not None]
        K[f'a9a_h{h}_{m}'] = dict(
            n=len(rs), nok=len(ok), beta=float(np.mean([r['beta'] for r in rs])),
            T=agg(ok, 'T_tol'), sync=agg(ok, 'sync_tol'), scal=agg(ok, 'scal_tol'),
            jvp=agg(ok, 'jvp_tol'),
            nres=float(np.exp(np.mean(np.log([r['nres_end'] for r in rs])))))
e = [r for r in R2 if r['method'] == 'extragradient'][0]
K['a9a_eg'] = dict(T=e['T_tol'], sync=e['sync_tol'], scal=e['scal_tol'])
for h in (0.0, 1.0):
    for m in METHODS:
        rs = [r for r in RW if r['method'] == m and (r.get('h') == h or m == 'extragradient')]
        if rs:
            K[f'w8a_h{h}_{m}'] = dict(T=rs[0]['T_tol'], sync=rs[0]['sync_tol'],
                                      scal=rs[0]['scal_tol'], nres=rs[0]['nres_end'],
                                      beta=rs[0]['beta'])
fs = [r for r in R2 if r['tag'] == 'fixedserver']
for h in sorted(set(r['h'] for r in fs)):
    for m in ['local', 'msec', 'exact']:
        rs = [r for r in fs if r['h'] == h and r['method'] == m]
        if rs:
            K[f'fix_h{h}_{m}'] = dict(beta=rs[0]['beta'], nres=rs[0]['nres_end'])
b = np.array([r['beta'] for r in SW2 if r['method'] == 'local'])
n = np.array([r['nres_end'] for r in SW2 if r['method'] == 'local'])
sl, ic = np.polyfit(np.log10(b), np.log10(n), 1)
K['local_slope'] = float(sl)
K['local_r2'] = float(np.corrcoef(np.log10(b), np.log10(n))[0, 1] ** 2)
K['beta_range'] = [float(b.min()), float(b.max())]
K['npart'] = int(len(b))

# ---- extended horizon: payload to the tolerance against the measured radius
K['long_cap'] = LONG_CAP
for h in (0.0, 1.0):
    for m in FREE:
        lg = [LONG_A9A[k] for k in LONG_A9A if k[0] == h and k[2] == m]
        if not lg:
            continue
        ok = [r for r in lg if r['T_tol'] is not None]
        K[f'long_a9a_h{h}_{m}'] = dict(
            n=len(lg), nok=len(ok),
            T=agg(ok, 'T_tol'), sync=agg(ok, 'sync_tol'), scal=agg(ok, 'scal_tol'),
            nres45=float(np.exp(np.mean(np.log(
                [r['nres_45'] for r in lg if r.get('nres_45')])))) if any(
                r.get('nres_45') for r in lg) else None,
            beta=float(np.mean([r['beta'] for r in lg])))
lg = [LONG_A9A[k] for k in LONG_A9A if k[2] == 'local' and k[1] is not None]
ok = [r for r in lg if r['scal_tol'] is not None]
if len(ok) >= 4:
    lb = np.log10([r['beta'] for r in ok]); ls = np.log10([r['scal_tol'] for r in ok])
    sl2, _ = np.polyfit(lb, ls, 1)
    K['long_cost_slope'] = float(sl2)
    K['long_cost_r2'] = float(np.corrcoef(lb, ls)[0, 1] ** 2)
    K['long_cost_n'] = len(ok)
    K['long_cost_censored'] = len(lg) - len(ok)
# iterations to an intermediate accuracy at the two extreme shards, from the
# full traces, where the asymptotic beta D^2 / T term dominates
def _first(tr, tol):
    hit = [x for x in tr if x['nres'] <= tol]
    return (hit[0]['k'] + 1) if hit else None


def _beta(h, m):
    v = [r['beta'] for r in SW2 if r['h'] == h and r['method'] == m and r['seed'] == 0]
    return v[0] if v else None


for m in FREE:
    a = LONG_TRACE.get(('a9a', 0.0, m)); c = LONG_TRACE.get(('a9a', 1.0, m))
    if a and c:
        t0, t1 = _first(a['trace'], 1e-2), _first(c['trace'], 1e-2)
        b0, b1 = _beta(0.0, m), _beta(1.0, m)
        if t0 and t1:
            K[f'long_Tratio_{m}'] = dict(
                lo=t0, hi=t1, ratio=t1 / t0, beta_lo=b0, beta_hi=b1,
                beta_ratio=(b1 / b0) if (b0 and b1) else None)
try:
    GAPX = json.load(open('res_gap.json'))
    K['gap_at_tol'] = {r['method']: r['gap'] for r in GAPX if r['reached']}
except Exception:
    pass
K['partition_invariance'] = {m: len(set((r['T_tol'], r['scal_tol'])
                                        for r in SW2 if r['method'] == m))
                             for m in ['exact', 'exact-lazy5']}
# directional error
for h in (0.0, 1.0):
    for m in ['local', 'msec', 'damped', 'hybrid']:
        rs = [r for r in ED if r['h'] == h and r['method'] == m]
        if rs:
            K[f'edir_h{h}_{m}'] = float(np.median(rs[0]['e_dir']))
# rate study
for b_ in sorted(set(r['beta'] for r in RR)):
    for m in ['exact', 'local', 'hybrid', 'hybrid-self']:
        rs = [r for r in RR if r['beta'] == b_ and r['method'] == m]
        if rs:
            K[f'rate_b{b_}_{m}'] = dict(
                mid=float(np.mean([r['slope_mid'] for r in rs])),
                tail=float(np.mean([r['slope_tail'] for r in rs])),
                comp_end=float(np.mean([r['gap'][-1] for r in rs])) * rs[0]['T'][-1] ** 1.5,
                ratio=float(np.mean([r['inner_ratio_med'] for r in rs])),
                ok=float(np.mean([r['inner_ok'] for r in rs])))
K['rate_T'] = int(RR[0]['T'][-1])
K['rate_ceiling'] = float(32 * RR[0]['L1'] * RR[0]['D'] ** 3)
# I3 dimension sweep, bandwidth factor
DIM = [r for r in R3 if r['tag'] == 'dim']
for p in sorted(set(r['p'] for r in DIM)):
    ce = [r for r in DIM if r['p'] == p and r['method'] == 'hybrid' and r['scal_0.0001']]
    ex = [r for r in DIM if r['p'] == p and r['method'] == 'exact' and r['scal_0.0001']]
    if ce and ex:
        K[f'dim_{p}'] = dict(
            ratio=float(np.mean([r['scal_0.0001'] for r in ce]))
            / float(np.mean([r['scal_0.0001'] for r in ex])),
            qt=float(np.mean([r['Q_end'] / r['T_end'] for r in ce])))
# JVP recycling
for b_ in sorted(set(r['beta'] for r in SW3 if r.get('beta') is not None)):
    c = [r['jvp_0.0001'] for r in SW3 if r['method'] == 'cold-self'
         and r['beta'] == b_ and r['jvp_0.0001']]
    hy = [r['jvp_0.0001'] for r in SW3 if r['method'] == 'hybrid-self'
          and r['beta'] == b_ and r['jvp_0.0001']]
    if c and hy:
        K[f'recyc_{b_}'] = 100 * (1 - np.mean(hy) / np.mean(c))
K['i1_qavg'] = float(np.mean([r['Q_end'] / r['T_end'] for r in R1
                              if r['method'] == 'hybrid-self']))
K['i1_beta'] = 9.95
json.dump(K, open('key_numbers.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in K.items() if not isinstance(v, dict)}, indent=1))
print(open('figures/tolerance_table.tex').read())
print(open('figures/premise_table.tex').read())
