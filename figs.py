"""Figures of Section 6 and of the reproducibility appendix."""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

os.makedirs('figures', exist_ok=True)
# Type 42 (TrueType) rather than matplotlib's default Type 3: the text inside
# the figures is then extractable and searchable in the final PDF.
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.1,
                     'axes.grid': True, 'grid.color': '#cccccc', 'grid.linewidth': .4,
                     'axes.axisbelow': True, 'figure.dpi': 150, 'savefig.bbox': 'tight'})

# Styles and labels live in naming.py, which figs.py and tables.py share, so a
# curve and the Table 1 row reporting the same run cannot disagree.
from naming import STY, ORDER, FIG1, FREE  # noqa: E402


def _load(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += json.load(open(p))
    return out


def save(fig, name):
    fig.savefig(f'figures/{name}.pdf'); fig.savefig(f'figures/{name}.eps')
    plt.close(fig); print('wrote', name)


R2 = _load('res_i2.json')
RW = _load('res_w8a.json', 'res_w8a_eg.json')
SW2 = [r for r in R2 if r.get('tag') == 'sweep']
SWW = [r for r in RW if r.get('tag') in ('sweep', 'eg')]
LONG = {(r['dataset'], r['h'], r['method']): r for r in _load('res_long.json')}
SL = list({(r['h'], r['seed'], r['method']): r
           for r in _load('res_sweeplong.json')}.values())
PAR2 = next(r for r in R2 if r.get('tag') == 'params')
PARW = next((r for r in RW if r.get('tag') == 'params'), None)
M, P_A9A = PAR2['M'], PAR2['p']
P_W8A = PARW['p'] if PARW else 600


def curve(ax, tr, m, x0, nmark=7, xkey='scal', ykey='nres', y0=1.0):
    """Trace against a cost axis, with the common starting point (x0, 1).

    xkey='scal' is the transmitted payload: every method pays one global operator
    reduction, M p scalars, before it can report anything, and NRes(z_0) = 1.
    xkey='sync' is the number of communication rounds, on which the same
    convention puts the common start at one round -- that same reduction.  The
    two rows differ in nothing else, which is what makes the reordering between
    them a property of the accounting.  xkey='k' is the accepted outer
    iteration; the log axis cannot carry T = 0, so the curve starts at T = 1 and
    x0 is ignored."""
    s = STY[m]
    tr = [t for t in tr if t.get(ykey) is not None and t.get(ykey) > 0]
    if xkey == 'k':
        x = np.array([t['k'] + 1 for t in tr], float)
        y = np.array([t[ykey] for t in tr], float)
    else:
        x = np.array([x0] + [t[xkey] for t in tr], float)
        y = np.array([y0] + [t[ykey] for t in tr], float)
    ax.plot(x, y, color=s['color'], ls=s['ls'], lw=1.1, label=s['label'],
            marker=s['marker'], markevery=max(1, len(x) // nmark), ms=3.0,
            markerfacecolor='none', markeredgewidth=.8)


# =========================================================== Fig 1: convergence
# Two rows over the same three cells and the same traces: the payload the run
# transmits and the communication rounds it takes -- the two costs a distributed
# system actually pays.  Nothing but the abscissa changes between them, so the
# reordering of the curves from one row to the other is exactly the accounting
# of Section 6 and not a different experiment.  The outer iteration count, which
# is what the rate theorems bound, is the T column of Table 1.
# The baseline is drawn at the step it has a guarantee for, gamma = 1/L_F, the
# same footing the second-order methods are held to; it is partition-invariant,
# using only global information, so one run serves both a9a panels.
EGP = {r['dataset']: r for r in _load('res_egplain.json')}
# res_fig1gap.json re-runs exactly these curves with the gap serialised.  The
# gap is what the three rate theorems bound and, on this instance, it is within
# a factor 1.35 of the true saddle gap at z_0 and indistinguishable from it
# below NRes ~ 5e-2, so the ordinate says what the theory says.  When the file
# is absent the figure falls back to the natural residual.
GAPF = _load('res_fig1gap.json')
YKEY = 'gap' if GAPF else 'nres'
GAPSRC = {}
for r in GAPF:
    key = ('eg' if r['kind'] == 'eg' else r['dataset'], r.get('h'), r['method'])
    GAPSRC[(r['dataset'], r.get('h'), r['method'])] = r
    if r['kind'] == 'eg':
        for _h in (0.0, 1.0):
            GAPSRC[(r['dataset'], _h, r['method'])] = r
GAP0 = {r['dataset']: r['gap0'] for r in GAPF if r['kind'] == 'gap0'}
fig, axs = plt.subplots(2, 3, figsize=(7.4, 3.2), layout='constrained',
                        sharey=True)
panels = [(0.0, 'a9a', P_A9A), (1.0, 'a9a', P_A9A), (0.0, 'w8a', P_W8A)]
handles = {}
for j, (h, ds, p) in enumerate(panels):
    x0 = M * p
    pool = SW2 if ds == 'a9a' else SWW
    src_ = {r['method']: r for r in pool
            if r.get('h') == h and r.get('seed', 0) == 0 and 'trace' in r}
    if ds in EGP:
        src_['extragradient'] = EGP[ds]
    for m in FREE:                      # the extended-horizon run of the same cell
        if (ds, h, m) in LONG:
            src_[m] = LONG[(ds, h, m)]
    # the radius of the shard whose trace is plotted, not the mean over seeds
    bh = float(next(r['beta'] for r in pool if r.get('h') == h
                    and r.get('seed', 0) == 0 and r['method'] == 'exact'))
    for row, xkey, xz in ((0, 'scal', x0), (1, 'sync', 1.0)):
        ax = axs[row][j]
        for m in FIG1:
            src_m = GAPSRC.get((ds, h, m)) if YKEY == 'gap' else src_.get(m)
            if src_m is None:
                src_m = src_.get(m)
                if src_m is None or YKEY == 'gap':
                    continue
            curve(ax, src_m['trace'], m, xz, xkey=xkey, ykey=YKEY,
                  y0=GAP0.get(ds, 1.0))
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_ylim((3e-9, 1.0) if YKEY == 'gap' else (3e-7, 3.0))
        if row == 0:
            ax.set_title(r'(%s) $\mathtt{%s}$, $d=%d$, '
                         r'$\widehat\beta_{\rm sim}=%.3g$'
                         % ('abc'[j], ds, p, bh), fontsize=7.5)
            ax.set_xlabel('communicated coordinates $N_{\\rm scal}$')
        else:
            ax.set_xlabel('communication rounds')
        for hh_, ll in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(ll, hh_)
_YL = r'$\mathrm{Gap}(\tilde z_T)$' if YKEY == 'gap' else r'$\mathrm{NRes}(\tilde z_T)$'
axs[0][0].set_ylabel(_YL)
axs[1][0].set_ylabel(_YL)
lab = [STY[m]['label'] for m in FIG1 if STY[m]['label'] in handles]
fig.legend([handles[l] for l in lab], lab, loc='outside lower center', ncol=4,
           frameon=False, handlelength=2.6, columnspacing=1.4, fontsize=7)
save(fig, 'convergence')

# =========================================================== Fig 2: mechanism and rate
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.25), layout='constrained')
LEG = dict(ncol=1, fontsize=5.6, frameon=True, framealpha=1.0, fancybox=False,
           edgecolor='#bbbbbb', handlelength=1.8, columnspacing=1.2,
           handletextpad=.4, labelspacing=.3, borderpad=.3)

# ---- (a) the global-product budget per accepted outer iteration.
# ---- The two curves are the pair that isolates recycling: the same certified
# ---- method at the same model level, with and without the residual prior, so
# ---- the panel and the saving quoted in Section 6.2 are the same measurement.
# ---- The dash pattern is spent on the heterogeneity level here, so the methods
# ---- are separated by colour and marker only; naming.py guarantees that no two
# ---- keys share that pair.
ax = axs[0]
PAIRA = ['cold', 'hybrid']
# res_panela_trace.json carries the same two runs with the gap recorded, so the
# marker is placed at the same tolerance panel (b) is read at.
PA = _load('res_panela_trace.json')
_ptol = PA[0]['gtol'] if PA else None
_pkey = 'gapn' if PA else 'nres'
for h, dash in [(0.0, (0, (5, 2))), (1.0, '-')]:
    for m in PAIRA:
        r = (next((x for x in PA if x['h'] == h and x['method'] == m), None) if PA
             else next((x for x in SW2 if x['h'] == h and x['seed'] == 0
                        and x['method'] == m and 'trace' in x), None))
        if r is None:
            continue
        q = np.cumsum([t['q'] for t in r['trace']])
        k = np.arange(1, len(q) + 1)
        s_ = STY[m]
        ax.plot(k, q, color=s_['color'], ls=dash, lw=1.1, marker=s_['marker'],
                markevery=7, ms=3.0, markerfacecolor='none', markeredgewidth=.8)
        i = next((i for i, t in enumerate(r['trace'])
                  if t[_pkey] <= (_ptol or 1e-3)), None)
        if i is not None:
            ax.plot([k[i]], [q[i]], marker='o', ms=4.2, color=s_['color'],
                    markerfacecolor=s_['color'], zorder=5)
k = np.arange(1, 46)
# The reference q_j = 1 for every j is the line sum = k; on log-log axes it is a
# straight line, on linear-x it would read as a claim about the data.
ax.plot(k, k, color='k', ls=':', lw=.9)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.8, 8e3)
ax.set_xlim(0.9, 50)
ax.set_xticks([1, 2, 5, 10, 20, 45])
ax.set_xticklabels(['1', '2', '5', '10', '20', '45'])
ax.minorticks_off()
ax.set_xlabel('accepted outer iteration $k$')
ax.set_ylabel(r'$\sum_{j\leq k}q_j$')
ax.set_title(r'(a) $\mathtt{a9a}$: global products spent', fontsize=7.5)
# The legend handles are built from the same STY entries the curves use, so a
# marker or a colour cannot drift between the curve and its key.
ax.legend(handles=[Line2D([], [], color=STY[m]['color'], ls='-', lw=1.1,
                          marker=STY[m]['marker'], ms=3.0,
                          markerfacecolor='none', markeredgewidth=.8,
                          label=STY[m]['label']) for m in PAIRA] + [
    Line2D([], [], color='#555555', ls=(0, (5, 2)), lw=1.1, label='$h=0$'),
    Line2D([], [], color='#555555', ls='-', lw=1.1, label='$h=1$'),
    Line2D([], [], color='k', ls='none', marker='o', ms=4.2, markerfacecolor='k',
           label=(r'$\mathrm{Gap}\leq10^{-3}\mathrm{Gap}(z_0)$ reached' if PA
                  else r'$\mathrm{NRes}\leq10^{-3}$ reached')),
    Line2D([], [], color='k', ls=':', lw=.9, label='one product per iteration'),
], loc='upper left', **LEG)

# ---- (b) payload to the tolerance against the measured similarity radius.
# ---- The corollary bounds the accuracy at a given T; what a user pays is the
# ---- traffic needed for a given accuracy, which is what is plotted.
ax = axs[1]
# res_panelb_gap.json reads the same 25 partitions and the same three methods at
# a gap tolerance -- three orders of magnitude below Gap(z_0), the same three the
# NRes tolerance of Table 1 asks for, but on the quantity the theorems bound.
# Gap(z_0) is partition-invariant here, so normalising cannot tilt the fit.
PB = _load('res_panelb_gap.json')
PBTOL = PB[0]['gtol'] if PB else None
for m in ['local', 'hybrid', 'hybrid-self']:
    if PB:
        rs = [r for r in PB if r['method'] == m]
    else:
        rs = [r for r in SL if r['method'] == m] if m in FREE else \
             [r for r in SW2 if r['method'] == m]
    ok = [r for r in rs if r.get('scal_tol')]
    cens = [r for r in rs if not r.get('scal_tol')]
    s = STY[m]
    if ok:
        ax.plot([r['beta'] for r in ok], [r['scal_tol'] for r in ok], s['marker'],
                color=s['color'], ms=3.4, ls='none', markerfacecolor='none',
                markeredgewidth=.8, label=s['label'])
    if cens:                             # tolerance not reached within the cap:
        ax.plot([r['beta'] for r in cens], [r['scal_end'] for r in cens], '^',
                color=s['color'], ms=3.0, ls='none', markerfacecolor=s['color'],
                markeredgewidth=0)
    if m == 'local' and len(ok) >= 4:
        xs = np.array([r['beta'] for r in ok]); ys = np.array([r['scal_tol'] for r in ok])
        sl, ic = np.polyfit(np.log10(xs), np.log10(ys), 1)
        xx = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 20)
        ax.plot(xx, 10 ** (ic + sl * np.log10(xx)), 'k-', lw=.8,
                label=r'fit, slope $%.2f$' % sl)
ax.set_xscale('log'); ax.set_yscale('log')
# The measured radius spans barely more than one decade, so the automatic log
# locator labels a single major tick; label the sub-ticks the data covers.
_bt = [0.005, 0.01, 0.02, 0.05, 0.1]
ax.xaxis.set_major_locator(FixedLocator(_bt))
ax.xaxis.set_major_formatter(FixedFormatter([('%g' % t) for t in _bt]))
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(0.0035, 0.115)
ax.tick_params(axis='x', labelsize=6.2)
ax.set_xlabel(r'measured $\widehat\beta_{\rm sim}$ of the server shard')
ax.set_ylabel(r'$N_{\rm scal}$ to $\mathrm{Gap}\leq10^{-3}\,\mathrm{Gap}(z_0)$'
              if PB else r'$N_{\rm scal}$ to $\mathrm{NRes}\leq10^{-3}$')
ax.set_title(r'(b) $\mathtt{a9a}$: %d partitions'
             % len(set((r['h'], r['seed']) for r in (PB or SW2))), fontsize=7.5)
ax.legend(loc='upper left', **LEG)

# ---- (c) compensated gap: a T^{-3/2} law is a bounded curve.  The two certified
# ---- curves are the same method and differ only in the level delta_k given to
# ---- the inner model; the legend names them exactly as Table 1 does.
ax = axs[2]
RR = _load('res_rate.json')
from constants import rate_windows  # noqa: E402
W1, W2, BETA_SHOW = rate_windows(RR)
for _w in (W1, W2):                     # the ranges the exponents are fitted on
    ax.axvspan(_w[0], _w[1], facecolor='#ececec', lw=0, zorder=0)
for m in ['exact', 'hybrid-self', 'hybrid', 'local']:
    rs = [r for r in RR if r['method'] == m and r['beta'] == BETA_SHOW]
    if not rs:
        continue
    T = np.array(rs[0]['T'], float)
    G = 10 ** np.log10(np.array([[max(g, 1e-300) for g in r['gap']] for r in rs],
                                float)).mean(0)
    NR = np.array([r['nres'] for r in rs], float).mean(0)
    keep = (T >= 8) & (NR > 3e-7)          # cut at the double-precision floor
    s_ = STY[m]
    ax.plot(T[keep], (G * T ** 1.5)[keep], color=s_['color'], ls=s_['ls'], lw=1.1,
            marker=s_['marker'], markevery=max(1, int(keep.sum()) // 6), ms=3.0,
            markerfacecolor='none', markeredgewidth=.8, label=s_['label'])
ax.set_xscale('log'); ax.set_yscale('log')
ceil = 32 * RR[0]['L1'] * RR[0]['D'] ** 3
ax.axhline(ceil, color='k', ls=':', lw=.9)
ax.text(0.97, 0.90, r'$32L_1D^3$', transform=ax.transAxes, ha='right', va='top',
        fontsize=6.4)
ax.set_xlabel('accepted outer iteration $T$')
ax.set_ylabel(r'$\mathrm{Gap}(\tilde z_T)\,T^{3/2}$')
ax.set_ylim(5e-1, 4e5)
ax.set_title(r'(c) I3, $\beta=%.1f$: compensated gap' % BETA_SHOW, fontsize=7.5)
ax.legend(loc='lower left', **LEG)
save(fig, 'mechanism_rate')

# ================================================ Appendix: the JVP-budget bound
# Not a figure: the estimate is loose by several orders of magnitude on these
# instances, so a scatter of it carries no information a number does not.  The
# summary is printed here and quoted, from the same records, by fill.py.
CH = [dict(c, method=r['method'])
      for src in ('res_i3.json', 'res_i3_dim.json', 'res_i3_bound.json')
      for r in _load(src) for c in r.get('bound_checks', [])]
nont = [c for c in CH if c['fails'] > 0 and c.get('tau')]
x = np.array([2 * c['H_fro'] / (c['L1'] * c['tau']) for c in nont])
q = np.array([c['q'] for c in nont], float)
pv = np.array([c['p'] for c in nont], float)
bound = np.minimum(pv, 1 + x ** 2)
act = 1 + x ** 2 < pv
print('bound checks: %d instrumented, %d with a failed test, %d with the '
      'instance-dependent branch active; max q_k/bound %.3f, median %.3f'
      % (len(CH), len(nont), int(act.sum()), (q / bound).max(),
         float(np.median(q / bound))))
