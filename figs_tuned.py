"""Second version of Figure 1: every method at its best fitted scalar.

Companion to figs.py, which draws the runs the paper reports -- each method at
the step its own analysis prescribes.  This one gives every method the single
fitted parameter the first-order baseline is given: a multiplier m on the outer
step for the second-order and free surrogates, gamma = c/L_F for extragradient,
best of the grid by payload at the same gap tolerance.  Writes
figures/convergence_tuned.{eps,pdf}; figures/convergence.* is not touched.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Type 42 (TrueType) rather than matplotlib's default Type 3: the text inside
# the figures is then extractable and searchable in the final PDF.
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.1,
                     'axes.grid': True, 'grid.color': '#cccccc', 'grid.linewidth': .4,
                     'axes.axisbelow': True, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
from naming import STY, FIG1

def _load(p):
    return json.load(open(p)) if os.path.exists(p) else []

BASE = _load('res_fig1gap.json')        # m = 1 / c = 1, with the gap in the trace
GRID = _load('res_fig1tuned.json')      # the rest of the grid
GAP0 = {r['dataset']: r['gap0'] for r in BASE if r['kind'] == 'gap0'}
GTOL = 1e-3
M, P = 25, {'a9a': 246, 'w8a': 600}

def cross(tr):
    """(payload, rounds) at the first point with Gap <= GTOL Gap(z_0)."""
    for t in tr:
        g = t.get('gapn')
        if g is None:
            g = t['gap'] / GAP0[DSCUR]
        if g <= GTOL:
            return t['scal'], t['sync']
    return None, None

def candidates(ds, h, m):
    """Every (knob, record) available for this cell and method, m=1 included."""
    out = []
    for r in BASE:
        if r['kind'] == 'gap0' or r['method'] != m:
            continue
        if r['kind'] == 'eg' and r['dataset'] == ds:
            out.append((1.0, r))
        elif r['kind'] in ('sweep', 'long') and r['dataset'] == ds and r['h'] == h:
            out.append((1.0, r))
    for r in GRID:
        if r['method'] != m or r['dataset'] != ds:
            continue
        if r['kind'] == 'eg' or r['h'] == h:
            out.append((r['knob'], r))
    return out

fig, axs = plt.subplots(2, 3, figsize=(7.4, 3.2), layout='constrained', sharey=True)
panels = [(0.0, 'a9a'), (1.0, 'a9a'), (0.0, 'w8a')]
handles, chosen = {}, []
for j, (h, ds) in enumerate(panels):
    DSCUR = ds
    x0 = M * P[ds]
    for m in FIG1:
        cand = []
        for knob, r in candidates(ds, h, m):
            sc, sy = cross(r['trace'])
            if sc is not None:
                cand.append((sc, knob, r, sy))
        if not cand:
            continue
        sc, knob, r, sy = min(cand, key=lambda z: z[0])
        chosen.append((ds, h, m, knob, sc, sy))
        s = STY[m]
        for row, xkey, xz in ((0, 'scal', x0), (1, 'sync', 1.0)):
            ax = axs[row][j]
            tr = [t for t in r['trace'] if t['gap'] > 0]
            x = np.array([xz] + [t[xkey] for t in tr], float)
            y = np.array([GAP0[ds]] + [t['gap'] for t in tr], float)
            ax.plot(x, y, color=s['color'], ls=s['ls'], lw=1.1,
                    label=s['label'], marker=s['marker'],
                    markevery=max(1, len(x) // 7), ms=3.0,
                    markerfacecolor='none', markeredgewidth=.8)
    for row in (0, 1):
        ax = axs[row][j]
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(3e-9, 1.0)
        if row == 0:
            ax.set_title(r'(%s) $\mathtt{%s}$, $d=%d$, best fitted scalar'
                         % ('abc'[j], ds, P[ds]), fontsize=7.5)
            ax.set_xlabel('communicated coordinates $N_{\\rm scal}$')
        else:
            ax.set_xlabel('communication rounds')
        for hh_, ll in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(ll, hh_)
_YL = r'$\mathrm{Gap}(\tilde z_T)$'
axs[0][0].set_ylabel(_YL); axs[1][0].set_ylabel(_YL)
lab = [STY[m]['label'] for m in FIG1 if STY[m]['label'] in handles]
fig.legend([handles[l] for l in lab], lab, loc='outside lower center', ncol=4,
           frameon=False, handlelength=2.6, columnspacing=1.4, fontsize=7)
fig.savefig('figures/convergence_tuned.pdf')
fig.savefig('figures/convergence_tuned.eps')
print('wrote convergence_tuned')
print('%-5s %-4s %-14s %-6s %-11s %s' % ('data', 'h', 'method', 'knob', 'payload', 'rounds'))
for ds, h, m, knob, sc, sy in chosen:
    print('%-5s %-4g %-14s %-6g %-11.3g %d' % (ds, h, m, knob, sc, sy))
