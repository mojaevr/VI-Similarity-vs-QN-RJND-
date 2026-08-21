"""Table 1 of Section 6, read in the gap: figures/tolerance_table_gap.tex.

Same layout, same row order and the same runs as tables.py; only the quantity in
which the tolerance is stated differs.  Also prints the row-by-row comparison
with the NRes table and the factors Section 6 quotes, so that the effect of the
change on the text can be read off directly.
"""
import json, glob
import numpy as np

from naming import STY, ORDER as METHODS
from tables import cell as _nres_cell, block_a9a, block_w8a, sci, fmt

NAME = {m: s['label'] for m, s in STY.items()}

def _load_gapdim():
    import os
    return (json.load(open('res_i3_dim_gap.json'))
            if os.path.exists('res_i3_dim_gap.json') else [])


G = []
for p in sorted(glob.glob('shards_gap/*.json')):
    if 'i3dim' in p:                      # the dimension sweep is a separate table
        continue
    G += json.load(open(p))


def gcell(ds, h):
    """(T, N_scal, N_sync) means over the seeds, in the gap."""
    out = {}
    for m in METHODS:
        if m == 'extragradient':          # partition-invariant: one run per data set
            rs = [r for r in G if r['dataset'] == ds and r['method'] == m]
        else:
            rs = [r for r in G if r['dataset'] == ds and r['h'] == h
                  and r['method'] == m]
        ok = [r for r in rs if r.get('T_gtol') is not None]
        out[m] = None if not rs else dict(
            n=len(rs), nok=len(ok),
            T=float(np.mean([r['T_gtol'] for r in ok])) if ok else None,
            scal=float(np.mean([r['scal_gtol'] for r in ok])) if ok else None,
            sync=float(np.mean([r['sync_gtol'] for r in ok])) if ok else None,
            scal_all=[r['scal_gtol'] for r in ok],
            gap_end=float(np.exp(np.mean(np.log([r['gap_end'] for r in rs])))),
            gap0=rs[0]['gap0'])
    return out


BLOCKS = [(r'\texttt{a9a}, $h=0$', gcell('a9a', 0.0), block_a9a(0.0)),
          (r'\texttt{a9a}, $h=1$', gcell('a9a', 1.0), block_a9a(1.0)),
          (r'\texttt{w8a}, $h=0$', gcell('w8a', 0.0), block_w8a(0.0))]

lines = []
for m in METHODS:
    cells = [NAME[m]]
    for _, blk, _n in BLOCKS:
        d = blk.get(m)
        if d is None:
            cells += ['--', '--']
        elif d['nok'] == 0:
            cells += ['--', '(%s)' % fmt(d['gap_end'] / d['gap0'], 2)]
        else:
            cells += [fmt(d['T'], 3), sci(d['scal'])]
    lines.append(' & '.join(cells) + '\\\\')

hdr = (r'\begin{tabular}{l rr rr rr}' + '\n\\hline\n'
       + ' & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % b[0] for b in BLOCKS) + '\\\\\n'
       + 'Method' + ' & $T$ & $N_{\\rm scal}$' * 3 + '\\\\\n\\hline\n')
open('figures/tolerance_table_gap.tex', 'w').write(
    hdr + '\n'.join(lines) + '\n\\hline\n\\end{tabular}\n')
print('wrote figures/tolerance_table_gap.tex\n')

# The spread over seeds quoted in the caption, and the cell values fill.py needs,
# written once here so that the table and the text cannot disagree.
_sp, _cells = {}, {}
for title, blk, _n in BLOCKS:
    ds = 'w8a' if 'w8a' in title else 'a9a'
    h = 1.0 if '$h=1$' in title else 0.0
    for m in METHODS:
        d = blk.get(m)
        if not d:
            continue
        _cells['%s|%g|%s' % (ds, h, m)] = dict(
            T=d['T'], scal=d['scal'], sync=d['sync'], nok=d['nok'], n=d['n'],
            gap_end=d['gap_end'], gap0=d['gap0'])
        v = [x for x in d['scal_all'] if x is not None]
        if len(v) > 1:
            _sp['%s|%g|%s' % (ds, h, m)] = 0.5 * (max(v) - min(v)) / float(np.mean(v))
json.dump(dict(spread=_sp, cells=_cells, gtol=1e-3),
          open('table_extras_gap.json', 'w'))
print('wrote table_extras_gap.json')

# ------------------------------------- Table 2: dimension / bandwidth, in the gap
DIMG = [r for r in _load_gapdim() if r.get('tag') == 'dim']
if DIMG:
    lines, dimrows = [], []
    for d in sorted(set(r['p'] for r in DIMG)):
        ce = [r for r in DIMG if r['p'] == d and r['method'] == 'hybrid-self']
        ex = [r for r in DIMG if r['p'] == d and r['method'] == 'exact']
        cok = [r for r in ce if r.get('scal_gtol')]
        eok = [r for r in ex if r.get('scal_gtol')]
        qt = float(np.mean([r['Q_gtol'] / r['T_gtol'] for r in ce if r.get('T_gtol')]))
        ratio = (float(np.mean([r['scal_gtol'] for r in cok]))
                 / float(np.mean([r['scal_gtol'] for r in eok]))) if cok and eok else None
        dimrows.append(dict(p=d, qt=qt, ratio=ratio, periter=(2 + qt) / (d + 2),
                            T_cert=float(np.mean([r['T_gtol'] for r in cok])),
                            T_exact=float(np.mean([r['T_gtol'] for r in eok]))))
        lines.append(' & '.join([
            str(d), fmt(dimrows[-1]['T_cert'], 3), fmt(dimrows[-1]['T_exact'], 3),
            '%.3f' % qt, ('--' if ratio is None else sci(ratio, 2)),
            sci(dimrows[-1]['periter'], 2)]) + '\\\\')
    # Six short numeric columns are only ~54% of the text block at the default
    # column separation, which reads as a stub under a full-width caption.  The
    # slack is distributed between the columns so that the table fills the block,
    # as Table 1 already does.
    open('figures/dimension_table_gap.tex', 'w').write(
        '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}r rr r rr}\n\\hline\n'
        '$d$ & \\multicolumn{2}{c}{$T$ to tolerance} & $Q_T/T$ & '
        '\\multicolumn{2}{c}{payload ratio}\\\\\n'
        ' & certified & Exact-J & & realized & $(2{+}Q_T/T)/(d{+}2)$\\\\\n\\hline\n'
        + '\n'.join(lines) + '\n\\hline\n\\end{tabular*}\n')
    json.dump(dimrows, open('table_extras_gapdim.json', 'w'))
    print('wrote figures/dimension_table_gap.tex')

# ------------------------------------------------------------------ comparison
print('%-26s %-28s %-28s' % ('', 'GAP <= 1e-3 Gap(z0)', 'NRes <= 1e-3'))
for title, blk, nb in BLOCKS:
    print('\n== %s ==' % title.replace('\\texttt', '').replace('\\', ''))
    for m in METHODS:
        g, n = blk.get(m), nb.get(m)
        gs = ('T=%-8s scal=%-10s' % (fmt(g['T'], 3), sci(g['scal']).replace('$', ''))
              if g and g['nok'] else 'not reached')
        ns = ('T=%-8s scal=%-10s' % (fmt(n['T'], 3), sci(n['scal']).replace('$', ''))
              if n and n['nok'] else 'not reached')
        print('  %-26s %-30s %-30s' % (NAME[m].replace('\\', ''), gs, ns))

# ------------------------------------------------------- factors quoted in text
print('\nFactors quoted in Section 6 (a9a h=0, reference = Certified+QN dbar):')
for title, blk, nb in BLOCKS:
    ref_g, ref_n = blk.get('hybrid'), nb.get('hybrid')
    if not (ref_g and ref_g['nok']):
        continue
    print('  -- %s' % title.replace('\\texttt', '').replace('\\', ''))
    for m in ['exact', 'local', 'msec', 'extragradient', 'exact-lazy5']:
        g, n = blk.get(m), nb.get(m)
        fg = g['scal'] / ref_g['scal'] if g and g['nok'] else None
        fn = (n['scal'] / ref_n['scal'] if n and n['nok'] and ref_n and ref_n['nok']
              else None)
        print('     %-24s gap: %-8s   nres: %-8s'
              % (NAME[m].replace('\\', ''),
                 ('%.1f' % fg) if fg else '--', ('%.1f' % fn) if fn else '--'))

# ---------------------------------------------------------- caption: seed spread
print('\nSpread over seeds (half-range / mean), for the caption:')
for title, blk, _n in BLOCKS[:2]:
    for m in METHODS:
        d = blk.get(m)
        v = [x for x in (d['scal_all'] if d else []) if x is not None]
        if len(v) < 2:
            continue
        print('  %-22s %-24s %5.1f%%' % (title.replace('\\texttt', '').replace('\\', ''),
                                         NAME[m].replace('\\', ''),
                                         100 * 0.5 * (max(v) - min(v)) / np.mean(v)))
