"""LaTeX tables of Section 6, built from the result files."""
import json, glob, os
import numpy as np

TOL2 = 1e-3
# Row names and row order come from naming.py, the same file the figure legends
# are built from: a row of Table 1 and the curve reporting the same run carry
# the same name by construction.
from naming import STY, ORDER as METHODS, FREE  # noqa: E402
NAME = {m: s['label'] for m, s in STY.items()}


def _load(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += json.load(open(p))
    return out


EGP = {r['dataset']: r for r in _load('res_egplain.json')}
R1 = _load('res_i1.json')
R2 = _load('res_i2.json')
R3 = _load('res_i3.json')
DIM = [r for r in _load('res_i3_dim.json') if r.get('tag') == 'dim']
RW = _load('res_w8a.json', 'res_w8a_eg.json')
SW2 = [r for r in R2 if r.get('tag') == 'sweep']
SWW = [r for r in RW if r.get('tag') in ('sweep', 'eg')]
SL = list({(r['h'], r['seed'], r['method']): r
           for r in _load('res_sweeplong.json')}.values())
LONG = {(r['dataset'], r['h'], r['method']): r for r in _load('res_long.json')}
PAR2 = next(r for r in R2 if r.get('tag') == 'params')
PARW = next((r for r in RW if r.get('tag') == 'params'), None)
LONG_CAP = max([r['cap'] for r in SL] + [60000])


# ------------------------------------------------------------------ formatting
def sci(x, sig=3):
    if x is None:
        return '--'
    e = int(np.floor(np.log10(abs(x))))
    return f'${x/10**e:.{sig-1}f}\\!\\cdot\\!10^{{{e}}}$'


def fmt(x, sig=3):
    if x is None:
        return '--'
    if abs(x) >= 1e5 or abs(x) < 1e-2:
        return sci(x, sig)
    if abs(x) >= 1000:
        return f'{x:,.0f}'.replace(',', '\\,')
    if abs(x) >= 100:
        return f'{x:.0f}'
    return f'{x:.{max(0, sig-1-int(np.floor(np.log10(abs(x)))))}f}'


def spread(v):
    """Half-range over seeds as a percentage of the mean, or '' below 1%."""
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return ''
    m, half = float(np.mean(v)), 0.5 * (max(v) - min(v))
    return '' if half / m < 0.01 else '\\,{\\tiny$\\pm%.0f\\%%$}' % (100 * half / m)


# ------------------------------------------- Table 1: communication to tolerance
def cell(rs):
    """(T, N_sync, N_scal) means over the runs that reached the tolerance."""
    if not rs:
        return None
    ok = [r for r in rs if r.get('T_tol') is not None]
    g = lambda k: float(np.mean([r[k] for r in ok])) if ok else None
    return dict(T=g('T_tol'), sync=g('sync_tol'), scal=g('scal_tol'),
                scal_all=[r['scal_tol'] for r in ok],
                nres=float(np.exp(np.mean(np.log([r['nres_end'] for r in rs])))),
                n=len(rs), nok=len(ok))


def block_a9a(h):
    out = {}
    for m in METHODS:
        if m == 'extragradient':
            rs = [EGP['a9a']] if 'a9a' in EGP else []
        elif m in FREE:
            rs = [r for r in SL if r['h'] == h and r['method'] == m]
        else:
            rs = [r for r in SW2 if r['h'] == h and r['method'] == m]
        out[m] = cell(rs)
    return out


def block_w8a(h):
    out = {}
    for m in METHODS:
        if m == 'extragradient':
            rs = [EGP['w8a']] if 'w8a' in EGP else []
        elif m in FREE and ('w8a', h, m) in LONG:
            rs = [LONG[('w8a', h, m)]]
        else:
            rs = [r for r in SWW if r.get('h') == h and r['method'] == m]
        out[m] = cell(rs)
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
            cells += ['--', '--']
        elif d['nok'] == 0:
            cells += ['--', '(%s)' % fmt(d['nres'], 2)]
        else:
            cells += [fmt(d['T'], 3), sci(d['scal'])]
    lines.append(' & '.join(cells) + '\\\\')
hdr = (r'\begin{tabular}{l rr rr rr}' + '\n\\hline\n'
       + ' & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % b[0] for b in BLOCKS) + '\\\\\n'
       + 'Method' + ' & $T$ & $N_{\\rm scal}$' * 3 + '\\\\\n\\hline\n')
open('figures/tolerance_table.tex', 'w').write(
    hdr + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')

# ------------------------------------------------- Table 2: dimension / bandwidth
DIM_TOL = min(t for r in DIM for t in (3e-2, 1e-3) if r.get('T_%g' % t)) if DIM else 1e-3
DIM_KEY = '%g' % DIM_TOL
lines, dimrows = [], []
for p in sorted(set(r['p'] for r in DIM)):
    ce = [r for r in DIM if r['p'] == p and r['method'] == 'hybrid-self']
    ex = [r for r in DIM if r['p'] == p and r['method'] == 'exact']
    cok = [r for r in ce if r.get('scal_' + DIM_KEY)]
    eok = [r for r in ex if r.get('scal_' + DIM_KEY)]
    qt = float(np.mean([r['Q_end'] / r['T_end'] for r in ce]))
    ratio = (float(np.mean([r['scal_' + DIM_KEY] for r in cok]))
             / float(np.mean([r['scal_' + DIM_KEY] for r in eok]))) if cok and eok else None
    dimrows.append(dict(p=p, qt=qt, ratio=ratio, periter=(2 + qt) / (p + 2),
                        T_cert=float(np.mean([r['T_' + DIM_KEY] for r in cok])) if cok else None,
                        T_exact=float(np.mean([r['T_' + DIM_KEY] for r in eok])) if eok else None))
    lines.append(' & '.join([
        str(p), fmt(dimrows[-1]['T_cert'], 3), fmt(dimrows[-1]['T_exact'], 3),
        '%.3f' % qt, ('--' if ratio is None else sci(ratio, 2)),
        sci(dimrows[-1]['periter'], 2)]) + '\\\\')
open('figures/dimension_table.tex', 'w').write(
    '\\begin{tabular}{r rr r rr}\n\\hline\n'
    '$d$ & \\multicolumn{2}{c}{$T$ to tolerance} & $Q_T/T$ & '
    '\\multicolumn{2}{c}{payload ratio}\\\\\n'
    ' & certified & Exact-J & & realized & $(2{+}Q_T/T)/(d{+}2)$\\\\\n\\hline\n'
    + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')
# --------------------------------------------------- payload against accuracy
# Table 1 is read at one tolerance.  This one reads the same methods at six, so
# that the standing of the first-order baseline can be seen for what it is: a
# payload that grows like 1/eps against second-order payloads that are nearly
# flat in it.  The baseline is retuned over the whole step grid at every
# tolerance separately, exactly as the protocol of Section 6 prescribes.
ACC = json.load(open('res_acc.json')) if os.path.exists('res_acc.json') else None
if ACC:
    ROWS = ['extragradient', 'exact', 'exact-lazy5',
            'cold', 'hybrid', 'cold-self', 'hybrid-self']
    tols = ACC['tols']
    hdr = ' & '.join('$10^{%d}$' % round(np.log10(t)) if abs(np.log10(t) -
                     round(np.log10(t))) < 1e-9 else
                     '$%g{\\cdot}10^{%d}$' % (t / 10 ** np.floor(np.log10(t)),
                                              np.floor(np.log10(t)))
                     for t in tols)
    lines = []
    for m in ROWS:
        d = (dict(scal=ACC['eg_grid']['1.0']['scal']) if m == 'extragradient'
             else ACC['methods'].get(m))
        if not d:
            continue
        lines.append(' & '.join([NAME[m]] + [sci(v, 2) if v else '--'
                                             for v in d['scal']]) + '\\\\')
    open('figures/accuracy_table.tex', 'w').write(
        '\\begin{tabular}{l ' + 'r' * len(tols) + '}\n\\hline\n'
        'Method & ' + hdr + '\\\\\n\\hline\n'
        + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')
    print(open('figures/accuracy_table.tex').read())

# ------------------------------------------------- the one fitted scalar
# The protocol gives the first-order baseline a fitted step and the second-order
# methods the constant 27 of the analysis.  This table gives them the same
# freedom -- a multiplier on that step, best of a grid -- so that the size of
# the asymmetry is a measurement.  The saturated column is not a tuned method:
# past the multiplier recorded there the trajectory stops depending on the step
# at all, the outer iterate being pinned by the projection onto Z.
MULT = _load('res_mult.json')
if MULT:
    MROWS = ['exact', 'local', 'msec', 'hybrid', 'hybrid-self']
    lines = []
    for m in MROWS:
        rs = [r for r in MULT if r['method'] == m and r['h'] == 0.0
              and r['T_tol']]
        if not rs:
            continue
        one = next(r for r in rs if r['mult'] == 1.0)
        best = min(rs, key=lambda r: r['scal_tol'])
        # the smallest multiplier attaining the best payload: past it the
        # trajectory is unchanged, which is what makes the column a limit and
        # not a fit
        sat = min(r['mult'] for r in rs if r['scal_tol'] <= best['scal_tol'])
        lines.append(' & '.join([
            NAME[m], fmt(one['T_tol'], 3), sci(one['scal_tol'], 2),
            '%g' % sat, fmt(best['T_tol'], 3), sci(best['scal_tol'], 2),
            '%.1f' % (one['scal_tol'] / best['scal_tol'])]) + '\\\\')
    eg = EGP.get('a9a')
    if eg:
        lines.append('\\hline\n' + ' & '.join([
            NAME['extragradient'], fmt(eg['T_tol'], 3), sci(eg['scal_tol'], 2),
            '--', '--', '--', '--']) + '\\\\')
    open('figures/mult_table.tex', 'w').write(
        '\\begin{tabular}{l rr rrr r}\n\\hline\n'
        ' & \\multicolumn{2}{c}{as reported} & '
        '\\multicolumn{3}{c}{best of the grid} & \\\\\n'
        'Method & $T$ & $N_{\\rm scal}$ & $m$ & $T$ & $N_{\\rm scal}$ & gain\\\\\n'
        '\\hline\n' + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')
    print(open('figures/mult_table.tex').read())

if os.path.exists('figures/premise_table.tex'):
    os.remove('figures/premise_table.tex')
spreads = {}
for tag, blk in BLOCKS:
    for m, d in blk.items():
        if d and len(d['scal_all']) > 1:
            v = d['scal_all']
            spreads['%s|%s' % (tag, m)] = (max(v) - min(v)) / float(np.mean(v))
json.dump(dict(dim=dimrows, spread=spreads), open('table_extras.json', 'w'))
print(open('figures/tolerance_table.tex').read())
print(open('figures/dimension_table.tex').read())
