"""Figures and tables for Section 6 (two figures, two tables)."""
import json, os, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs('figures', exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.1,
                     'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .4,
                     'axes.axisbelow': True, 'figure.dpi': 150, 'savefig.bbox': 'tight'})

# Reference baselines are deliberately achromatic and recessive; the surrogates
# under study carry a CVD-validated categorical palette.  Every series also has a
# distinct dash pattern and marker, so identity is never colour alone.
STY = {
    'extragradient': dict(color='#666666', ls=(0, (1, 1.4)), marker='v',
                          label='Extragradient'),
    'exact':         dict(color='#000000', ls='-',  marker='o', label='Exact-J'),
    'exact-lazy5':   dict(color='#8c8c8c', ls=(0, (5, 2)), marker='s',
                          label='Exact-J, lazy $q=5$'),
    'local':         dict(color='#0072B2', ls=(0, (4, 1.4, 1, 1.4)), marker='^',
                          label='Local-J'),
    'msec':          dict(color='#AA3377', ls=(0, (3, 1, 1, 1)), marker='X',
                          label='Residual multisecant'),
    'damped':        dict(color='#AA3377', ls=(0, (1, 1)), marker='x',
                          label='Residual damped L-Broyden'),
    'cold':          dict(color='#D55E00', ls=(0, (6, 1.6)), marker='D',
                          label='Certified, cold'),
    'hybrid':        dict(color='#00785C', ls='-',  marker='P',
                          label='Certified + residual QN'),
    'cold-self':     dict(color='#D55E00', ls=(0, (6, 1.6)), marker='D',
                          label='Certified, cold'),
    'hybrid-self':   dict(color='#00785C', ls='-',  marker='P',
                          label='Certified + residual QN'),
}
ORDER = ['extragradient', 'exact', 'exact-lazy5', 'local', 'msec', 'cold', 'hybrid']


def curve(ax, tr, m, x0, xk='scal', nmark=7):
    """Trace with the common starting point (x0, 1): every method pays one global
    operator reduction before it can report anything, and NRes(z_0) = 1."""
    s = STY[m]
    x = np.array([x0] + [t[xk] for t in tr], float)
    y = np.array([1.0] + [t['nres'] for t in tr], float)
    ax.plot(x, y, color=s['color'], ls=s['ls'], lw=1.1, label=s['label'],
            marker=s['marker'], markevery=max(1, len(x) // nmark), ms=3.0,
            markerfacecolor='none', markeredgewidth=.8)


def gmean_ci(v, conf=.95):
    v = np.log10(np.asarray(v, float)); n = len(v)
    if n < 2:
        return 10 ** v.mean(), 10 ** v.mean(), 10 ** v.mean()
    h = stats.t.ppf(.5 + conf / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return 10 ** v.mean(), 10 ** (v.mean() - h), 10 ** (v.mean() + h)


def save(fig, name):
    fig.savefig(f'figures/{name}.pdf'); fig.savefig(f'figures/{name}.eps')
    plt.close(fig); print('wrote', name)


def _load(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += json.load(open(p))
    return out


# Extended-horizon reruns of the two communication-free surrogates: at the common
# outer budget of 45 iterations they have transmitted only ~1% of the payload
# axis, so a curve stopping there says nothing about whether the method has
# stalled.  These runs go to the tolerance or to a payload budget.
LONG = {(r['dataset'], r['h'], r['method']): r for r in _load('res_long.json')}
_SWraw = _load(*sorted(glob.glob('res_sw_*.json')), 'res_sweeplong.json')
SWLONG = list({(r['h'], r['seed'], r['method']): r for r in _SWraw}.values())
FREE = ('local', 'msec')

R2 = json.load(open('res_i2.json'))
RW = json.load(open('res_w8a.json'))
try:
    RW = RW + json.load(open('res_w8a_eg.json'))
except Exception:
    pass
SW2 = [r for r in R2 if r['tag'] == 'sweep']
M, P_A9A, P_W8A = 25, 246, 600

# =========================================================== Fig 1: convergence
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.15), layout='constrained')
panels = [(0.0, 'a9a', P_A9A), (1.0, 'a9a', P_A9A), (0.0, 'w8a', P_W8A)]
handles = {}
for j, (h, ds, p) in enumerate(panels):
    ax = axs[j]
    x0 = M * p
    if ds == 'a9a':
        src = {r['method']: r for r in SW2
               if r['h'] == h and r['seed'] == 0 and 'trace' in r}
        eg = next((r for r in R2 if r['method'] == 'extragradient' and 'trace' in r), None)
        bh = float(np.mean([r['beta'] for r in SW2
                            if r['h'] == h and r['method'] == 'exact']))
    else:
        src = {r['method']: r for r in RW if r.get('h') == h and 'trace' in r}
        eg = next((r for r in RW if r['method'] == 'extragradient'), None)
        bh = float(np.mean([r['beta'] for r in RW
                            if r.get('h') == h and r['method'] == 'exact']))
    if eg is not None:
        src['extragradient'] = eg
    for m in FREE:                      # prefer the extended-horizon run
        if (ds, h, m) in LONG:
            src[m] = LONG[(ds, h, m)]
    for m in ORDER:
        if m in src:
            curve(ax, src[m]['trace'], m, x0)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('transmitted scalar coordinates')
    ax.set_title(r'(%s) $\mathtt{%s}$, $p=%d$, $\widehat\beta_{\rm sim}=%.3f$'
                 % ('abc'[j], ds, p, bh), fontsize=7.5)
    ax.set_ylim(3e-7, 3.0)
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(ll, hh)
axs[0].set_ylabel(r'$\mathrm{NRes}(\tilde z_T)$')
lab = [STY[m]['label'] for m in ORDER if STY[m]['label'] in handles]
fig.legend([handles[l] for l in lab], lab, loc='outside lower center', ncol=4,
           frameon=False, handlelength=2.6, columnspacing=1.4, fontsize=7)
save(fig, 'convergence_ci')

# =========================================================== Fig 2: mechanism and rate
# Legends are placed underneath their own panel: the data of (a) and (c) fill the
# plot area, and an in-axes legend would sit on top of the curves.
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.75), layout='constrained')
LEG = dict(loc='upper center', ncol=2, fontsize=6.0, frameon=False,
           handlelength=2.0, columnspacing=1.9, handletextpad=.5,
           labelspacing=.45, borderaxespad=0.0)
from matplotlib.lines import Line2D

# ---- (a) the global-product budget per accepted outer iteration
ax = axs[0]
for h, dash in [(0.0, (0, (5, 2))), (1.0, '-')]:
    for m in ['cold', 'hybrid']:
        r = next((x for x in SW2 if x['h'] == h and x['seed'] == 0
                  and x['method'] == m and 'trace' in x), None)
        if r is None:
            continue
        q = np.cumsum([t['q'] for t in r['trace']])
        k = np.arange(1, len(q) + 1)
        s_ = STY[m]
        ax.plot(k, q, color=s_['color'], ls=dash, lw=1.1, marker=s_['marker'],
                markevery=7, ms=3.0, markerfacecolor='none', markeredgewidth=.8)
        j = next((i for i, t in enumerate(r['trace']) if t['nres'] <= 1e-3), None)
        if j is not None:
            ax.plot([k[j]], [q[j]], marker='o', ms=4.2, color=s_['color'],
                    markerfacecolor=s_['color'], zorder=5)
k = np.arange(1, 46)
# The reference is q_j = 1 for every j, i.e. the line sum = k.  It is drawn on
# log-log axes: on a linear-x, log-y pair the same line is a logarithmic curve
# and reads as a claim about the data rather than as a reference.
ax.plot(k, k, color='k', ls=':', lw=.9)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.8, 8e3)
ax.set_xlim(0.9, 50)
ax.set_xticks([1, 2, 5, 10, 20, 45])
ax.set_xticklabels(['1', '2', '5', '10', '20', '45'])
ax.minorticks_off()
ax.set_xlabel('accepted outer iteration $k$')
ax.set_ylabel(r'$\sum_{j\leq k}q_j$')
ax.set_title(r'(a) $\mathtt{a9a}$: global products spent', fontsize=7.5)
PROXY_A = [
    Line2D([], [], color=STY['cold']['color'], ls='-', lw=1.1, marker='D', ms=3.0,
           markerfacecolor='none', markeredgewidth=.8, label='Certified, cold'),
    Line2D([], [], color=STY['hybrid']['color'], ls='-', lw=1.1, marker='P', ms=3.0,
           markerfacecolor='none', markeredgewidth=.8,
           label=r'Certified $+$ residual QN'),
    Line2D([], [], color='k', ls='none', marker='o', ms=4.2, markerfacecolor='k',
           label=r'$\mathrm{NRes}\leq10^{-3}$ reached'),
    Line2D([], [], color='k', ls=':', lw=.9, label='one product per iteration'),
]
ax.legend(handles=PROXY_A, bbox_to_anchor=(0.5, -0.30), **LEG)

# ---- (b) payload to the tolerance against the measured similarity radius.
# ---- The corollary bounds the accuracy at a given T; the quantity a user pays
# ---- is the traffic needed for a given accuracy, which is what is plotted.
ax = axs[1]
LONGB = {}
for r in SWLONG:
    LONGB.setdefault(r['method'], []).append(r)
for m in ['local', 'msec', 'cold', 'hybrid']:
    rs = LONGB.get(m) if m in FREE else [r for r in SW2 if r['method'] == m]
    if not rs:
        continue
    ok = [r for r in rs if r.get('scal_tol')]
    cens = [r for r in rs if not r.get('scal_tol')]
    s = STY[m]
    if ok:
        xs = np.array([r['beta'] for r in ok])
        ys = np.array([r['scal_tol'] for r in ok])
        ax.plot(xs, ys, s['marker'], color=s['color'], ms=3.4, ls='none',
                markerfacecolor='none', markeredgewidth=.8, label=s['label'])
    if cens:                              # tolerance not reached within the cap:
        xc = np.array([r['beta'] for r in cens])       # a lower bound on the cost
        yc = np.array([r['scal_end'] for r in cens])
        ax.plot(xc, yc, '^', color=s['color'], ms=3.0, ls='none',
                markerfacecolor=s['color'], markeredgewidth=0)
    if m == 'local' and len(ok) >= 4:
        xs = np.array([r['beta'] for r in ok]); ys = np.array([r['scal_tol'] for r in ok])
        sl, ic = np.polyfit(np.log10(xs), np.log10(ys), 1)
        xx = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 20)
        ax.plot(xx, 10 ** (ic + sl * np.log10(xx)), 'k-', lw=.8,
                label=r'fit, slope $%.2f$' % sl)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'measured $\widehat\beta_{\rm sim}$ of the server shard')
ax.set_ylabel(r'$N_{\rm scal}$ to $\mathrm{NRes}\leq10^{-3}$')
ax.set_title(r'(b) $\mathtt{a9a}$: 25 partitions', fontsize=7.5)
ax.legend(bbox_to_anchor=(0.5, -0.30), **LEG)

# ---- (c) compensated gap: a T^{-3/2} law is a bounded curve.  Both certified
# ---- curves are the same method; they differ only in the level delta_k given
# ---- to the inner model, so the legend names delta_k and not the method.
ax = axs[2]
RR = json.load(open('res_rate.json'))
BETA_SHOW = 0.4
CST = {'exact': dict(color='#000000', ls='-', marker='o', label='Exact-J'),
       'hybrid-self': dict(color='#00785C', ls='-', marker='P',
                           label=r'Certified, $\delta_k=\frac{L_1}{2}\|s\|$'),
       'hybrid': dict(color='#D55E00', ls=(0, (6, 1.6)), marker='D',
                      label=r'Certified, $\delta_k=\bar\delta$'),
       'local': dict(color='#0072B2', ls=(0, (4, 1.4, 1, 1.4)), marker='^',
                     label='Local-J')}
for m in ['exact', 'hybrid-self', 'hybrid', 'local']:
    rs = [r for r in RR if r['method'] == m and r['beta'] == BETA_SHOW]
    if not rs:
        continue
    T = np.array(rs[0]['T'], float)
    G = 10 ** np.log10(np.array([[max(g, 1e-300) for g in r['gap']] for r in rs],
                                float)).mean(0)
    NR = np.array([r['nres'] for r in rs], float).mean(0)
    keep = (T >= 8) & (NR > 3e-7)          # cut at the double-precision floor
    s_ = CST[m]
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
ax.legend(bbox_to_anchor=(0.5, -0.30), **LEG)
save(fig, 'mechanism_rate')
print('done')

# =========================================================== Appendix: q_k bound check
R3 = json.load(open('res_i3.json'))
CH = [c for r in R3 for c in r.get('bound_checks', [])]
L1_I3 = 6.0 * 0.08
fig, ax = plt.subplots(figsize=(3.5, 2.5), layout='constrained')
triv = [c for c in CH if c['fails'] == 0]
nont = [c for c in CH if c['fails'] > 0]


def bound(c):
    if c['fails'] == 0:
        return 1.0
    tau = c['nsk']
    return min(18, 1 + 4 * c['H_fro'] ** 2 / (L1_I3 ** 2 * tau ** 2))


bt = np.array([bound(c) for c in triv]); qt = np.array([c['q'] for c in triv])
bn = np.array([bound(c) for c in nont]); qn = np.array([c['q'] for c in nont])
ax.plot(bt, qt, '.', color='#8c8c8c', ms=2.4, label='no failed test ($q_k\\leq1$)')
ax.plot(bn, qn, 'o', color='#D55E00', ms=2.8, markerfacecolor='none',
        markeredgewidth=.7, label='at least one failed test')
lim = [0.7, max(bn.max(), 20) * 1.3]
ax.plot(lim, lim, 'k-', lw=.8, label='$q_k=$ bound')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*lim)
ax.set_xlabel('right-hand side of the instance-dependent bound')
ax.set_ylabel('observed $q_k$')
ax.legend(loc='upper left', fontsize=6.2, framealpha=.95, borderpad=.3)
save(fig, 'certificate_bound_validation')
print('bound checks: %d total, %d non-trivial, max ratio %.3f, median %.3f'
      % (len(CH), len(nont), (qn / bn).max(), np.median(qn / bn)))
