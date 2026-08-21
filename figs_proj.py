"""What the projection Pi^F_{B_Gamma} does, and what a Broyden prior does instead.

Three certified runs, all at the fixed envelope and all with the same outer
algorithm, inner solver, step and declared level bar-delta = beta + Gamma; they
differ only in the prior B_k and in whether it is clipped at Gamma:

  * the projected multisecant Y S^dagger of (history-prior), as the paper runs it;
  * the same prior with the clipping removed;
  * a Broyden prior over an orthonormalised memory, unclipped.

Broyden as core.damped_broyden builds it satisfies only the LAST secant
condition -- successive rank-one updates destroy the earlier ones unless the
directions are orthogonal (measured: max_j ||B s_j - y_j||/||y_j|| = 1.13 over a
real memory).  Orthonormalising the memory first makes all of them hold to 1e-13,
and only then is Broyden a multisecant prior at all.  It is then far outside the
radius, ||B||_op = 3.3 against Gamma = 5.5e-3, which is why it is drawn unclipped:
the certified method has to absorb that through the directional test.

Only the clipping is switched; Gamma, bar-delta, the step cap and the inner
regularisation are identical across series.  The cold run (B = 0) is the control
that the isolation is clean.  Writes figures/projection_ablation.{eps,pdf}.
"""
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
warnings.filterwarnings('ignore'); np.seterr(all='ignore')
# Type 42 (TrueType) rather than matplotlib's default Type 3: the text inside
# the figures is then extractable and searchable in the final PDF.
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.1,
                     'axes.grid': True, 'grid.color': '#cccccc', 'grid.linewidth': .4,
                     'axes.axisbelow': True, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
import core
from core import viji, dual_gap
from problems import RobustLogistic, stratified_iid, feature_shards
from constants import dataset, beta_hat
from naming import STY

GTOL, CACHE = 1e-6, 'res_proj_trace.json'
# A common stopping rule, not a common horizon: every run goes until the gap is
# a decade below the tolerance the figures are read at, so the curves end at the
# same accuracy and what the panels compare is the cost of getting there.  At a
# common iteration count the slower prior would simply stop at a worse gap and
# the comparison would be unreadable.
FLOOR = 1e-7
CELLS = [(0.0, 'a9a', 90), (1.0, 'a9a', 90), (0.0, 'w8a', 90)]
_msec, _proj = core.multisecant, core.proj_opnorm


def broyden_orth(S, Y, Gamma, rtol=1e-6):
    """Broyden over an orthonormalised memory: S = QR, update along the columns
    of Q with Y R^{-1}.  Every secant condition then holds simultaneously."""
    if S.shape[1] == 0:
        return None
    Q, R = np.linalg.qr(S)
    d = np.abs(np.diag(R))
    k = int(np.sum(d > rtol * max(d.max(), 1e-300)))
    if k == 0:
        return None
    Q, R = Q[:, :k], R[:k, :k]
    Yt = np.linalg.solve(R.T, Y[:, :k].T).T
    B = np.zeros((S.shape[0], S.shape[0]))
    for j in range(k):
        q = Q[:, j]
        B = B + np.outer(Yt[:, j] - B @ q, q)
    return core.proj_opnorm(B, Gamma)


# (key, prior builder, clip?)  -- all three are the certified method at bar-delta
SERIES = [('msec-clip', _msec, True), ('msec-raw', _msec, False),
          ('broyden', broyden_orth, False)]
STYLE = {'msec-clip': (STY['hybrid']['color'], STY['hybrid']['ls'], STY['hybrid']['marker'],
                       'with projection'),
         'msec-raw': (STY['hybrid']['color'], (0, (1, 1.3)), STY['hybrid']['marker'],
                      'without projection'),
         'broyden': (STY['damped']['color'], (0, (4, 1.4, 1, 1.4)), STY['damped']['marker'],
                     'Broyden')}

if os.path.exists(CACHE):
    rows = json.load(open(CACHE))
else:
    rows = []
    for h, ds, cap in CELLS:
        A, y, base, C, CHK = dataset(ds)
        rr = np.random.default_rng(int(100 * h))
        parts = stratified_iid(y, C['M'], rr) if h == 0.0 else feature_shards(A, y, C['M'], h, rr)
        prob = RobustLogistic(A, y, parts)
        g0 = float(dual_gap(prob, prob.z0))
        prob.nres = lambda z, _p=prob, _g=g0: float(dual_gap(_p, z)) / _g
        bh = beta_hat(prob, CHK)
        for key, prior, clip in SERIES + [('cold-clip', _msec, True), ('cold-raw', _msec, False)]:
            core.multisecant = prior
            core.proj_opnorm = _proj if clip else (lambda B, G: B)
            hh = viji(prob, 'cold' if key.startswith('cold') else 'hybrid', cap,
                      C['L1'], beta=bh, Gamma=bh, mem=C['mem'],
                      model_delta='envelope', tol=FLOOR)
            core.multisecant, core.proj_opnorm = _msec, _proj
            rows.append(dict(ds=ds, h=h, key=key, gap0=g0, trace=[
                dict(k=x['k'], scal=x['scal'], sync=x['sync'], gap=x['gap'],
                     gapn=x['nres'], q=x['q']) for x in hh]))
            print('%s h=%g %-10s T=%d Q=%d' % (ds, h, key, len(hh),
                  sum(x['q'] for x in hh)), flush=True)
    json.dump(rows, open(CACHE, 'w'))

for h, ds, _ in CELLS:
    a, b = [next(r for r in rows if r['ds'] == ds and r['h'] == h and r['key'] == k)
            for k in ('cold-clip', 'cold-raw')]
    print('control (B = 0) identical across arms, %s h=%g: %s'
          % (ds, h, all(x['gap'] == y['gap'] for x, y in zip(a['trace'], b['trace']))))

M, P = 25, {'a9a': 246, 'w8a': 600}
fig, axs = plt.subplots(2, 3, figsize=(7.4, 3.2), layout='constrained', sharey=True)
for j, (h, ds, _) in enumerate(CELLS):
    g0 = next(r['gap0'] for r in rows if r['ds'] == ds and r['h'] == h)
    for row, xkey, xz in ((0, 'scal', M * P[ds]), (1, 'sync', 1.0)):
        ax = axs[row][j]
        for key, _, _c in SERIES:
            col, ls, mk, _ = STYLE[key]
            r = next(rr for rr in rows if rr['ds'] == ds and rr['h'] == h and rr['key'] == key)
            tr = [t for t in r['trace'] if t['gap'] > 0]
            x = np.array([xz] + [t[xkey] for t in tr], float)
            yv = np.array([g0] + [t['gap'] for t in tr], float)
            ax.plot(x, yv, color=col, ls=ls, lw=1.2, marker=mk,
                    markevery=max(1, len(x) // 7), ms=3.2,
                    markerfacecolor='none', markeredgewidth=.8)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(3e-9, 1.0)
        if row == 0:
            ax.set_title(r'(%s) $\mathtt{%s}$, $h=%g$' % ('abc'[j], ds, h), fontsize=7.5)
            ax.set_xlabel('communicated coordinates $N_{\\rm scal}$')
        else:
            ax.set_xlabel('communication rounds')
axs[0][0].set_ylabel(r'$\mathrm{Gap}(\tilde z_T)$')
axs[1][0].set_ylabel(r'$\mathrm{Gap}(\tilde z_T)$')
fig.legend(handles=[Line2D([], [], color=STYLE[k][0], ls=STYLE[k][1], lw=1.2,
                           marker=STYLE[k][2], ms=3.2, markerfacecolor='none',
                           markeredgewidth=.8, label=STYLE[k][3])
                    for k, _, _c in SERIES],
           loc='outside lower center', ncol=3, frameon=False, handlelength=2.8,
           columnspacing=1.6, fontsize=7)
fig.savefig('figures/projection_ablation.pdf'); fig.savefig('figures/projection_ablation.eps')
print('wrote projection_ablation')
for h, ds, _ in CELLS:
    for key, _, _c in SERIES:
        r = next(rr for rr in rows if rr['ds'] == ds and rr['h'] == h and rr['key'] == key)
        t = next((t for t in r['trace'] if t['gapn'] <= GTOL), None)
        if t is None:
            print('%-4s h=%-4g %-34s tolerance not reached' % (ds, h, STYLE[key][3])); continue
        q = sum(x['q'] for x in r['trace'][:t['k'] + 1]) / (t['k'] + 1)
        print('%-4s h=%-4g %-34s coords %-10.3g rounds %-5d T=%-4d Q_T/T=%.2f'
              % (ds, h, STYLE[key][3], t['scal'], t['sync'], t['k'] + 1, q))
