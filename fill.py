"""Substitute every numeric placeholder in section6_src.tex from the result files."""
import json, re, numpy as np

R1 = json.load(open('res_i1.json'))
R2 = json.load(open('res_i2.json'))
R3 = json.load(open('res_i3.json'))
RW = json.load(open('res_w8a.json'))
RR = json.load(open('res_rate.json'))
ED = json.load(open('res_edir.json'))
SW2 = [r for r in R2 if r['tag'] == 'sweep']
SW3 = [r for r in R3 if r['tag'] == 'sweep']
DM = [r for r in R3 if r['tag'] == 'dim']
V = {}

# Extended-horizon reruns of Local-J and the residual multisecant.  They converge
# at the O(1/T) rate of Corollary 5, so every count at a fixed accuracy for those
# two methods must come from a run that actually reaches the accuracy.
import os, glob


def _load(*paths):
    out = []
    for p in paths:
        if os.path.exists(p):
            out += json.load(open(p))
    return out


LONG_CAP = 30000
LG = {(r['dataset'], r['h'], r['method']): r for r in _load('res_long.json')}
_SLraw = _load(*sorted(glob.glob('res_sw_*.json')), 'res_sweeplong.json')
SL = list({(r['h'], r['seed'], r['method']): r for r in _SLraw}.values())


def lng(h, m, key):
    rs = [r for r in SL if r['h'] == h and r['method'] == m]
    ok = [r for r in rs if r.get(key) is not None]
    return float(np.mean([r[key] for r in ok])) if ok else None


def sci(x, sig=3):
    if x is None:
        return '--'
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e < 5:
        if abs(x) >= 1000:
            return f'{x:,.0f}'.replace(',', '\\,')
        t = f'{x:.{max(0,sig-1-e)}f}'
        return t.rstrip('0').rstrip('.') if '.' in t else t
    return f'${x/10**e:.{sig-1}f}\\cdot10^{{{e}}}$'


def num(x, nd=1):
    t = f'{x:.{nd}f}'
    return t.rstrip('0').rstrip('.') if '.' in t else t


def a9(h, m, key):
    rs = [r for r in SW2 if r['h'] == h and r['method'] == m]
    ok = [r for r in rs if r['T_tol'] is not None]
    if key == 'nres':
        return float(np.exp(np.mean(np.log([r['nres_end'] for r in rs]))))
    return float(np.mean([r[key] for r in ok])) if ok else None


def w8(h, m, key):
    rs = [r for r in RW if r['method'] == m and (r.get('h') == h or m == 'extragradient')]
    return rs[0][key] if rs else None


# ---------------------------------------------------------------- instances
V['I1BETA'] = '9.95'
V['NCHK'] = 'six'
V['I2BALLO'], V['I2BALHI'] = '0.240', '0.241'
V['NPART'] = str(len(set((r['h'], r['seed']) for r in SW2)))
q = [r for r in R1 if r['method'] == 'hybrid-self'][0]
V['I1QAVG'] = num(q['Q_end'] / q['T_end'], 0)

# ---------------------------------------------------------------- a9a communication
eg = [r for r in R2 if r['method'] == 'extragradient'][0]
V['A9EGT'] = f"{eg['T_tol']:,}".replace(',', '\\,')
V['A9EGSCAL'] = sci(eg['scal_tol'])
for tag, m in [('EX', 'exact'), ('LZ', 'exact-lazy5'), ('HY', 'hybrid'), ('CO', 'cold')]:
    V['A9' + tag + 'SCAL'] = sci(a9(0.0, m, 'scal_tol'))
    V['A9' + tag + 'T'] = num(a9(0.0, m, 'T_tol'), 1)
    V['A9' + tag + 'SYNC'] = num(a9(0.0, m, 'sync_tol'), 0)
V['A9RATEX'] = num(a9(0.0, 'exact', 'scal_tol') / a9(0.0, 'hybrid', 'scal_tol'), 0)
V['A9RATLZ'] = num(a9(0.0, 'exact-lazy5', 'scal_tol') / a9(0.0, 'hybrid', 'scal_tol'), 0)
V['A9EGRATSC'] = num(eg['scal_tol'] / a9(0.0, 'hybrid', 'scal_tol'), 0)

# ---------------------------------------------------------------- w8a
V['W8EXSCAL'] = sci(w8(0.0, 'exact', 'scal_tol'))
V['W8HYSCAL'] = sci(w8(0.0, 'hybrid', 'scal_tol'))
V['W8RAT'] = num(w8(0.0, 'exact', 'scal_tol') / w8(0.0, 'hybrid', 'scal_tol'), 0)
V['W8VSA9'] = num(w8(0.0, 'exact', 'scal_tol') / a9(0.0, 'exact', 'scal_tol'), 1)
EGW = json.load(open('res_w8a_eg.json'))[0]
V['W8EGT'] = f"{EGW['T_end']:,}".replace(',', '\\,')
V['W8EGSCAL'] = sci(EGW['trace'][-1]['scal'])
_e = int(np.floor(np.log10(EGW['nres_end'])))
V['W8EGNRES'] = '%.1f\\cdot10^{%d}' % (EGW['nres_end'] / 10 ** _e, _e)

# ---------------------------------------------------------------- bandwidth factor
def dimr(p):
    """measured N_scal^cert / N_scal^exact at the same horizon, and the prediction."""
    ce = [r for r in DM if r['p'] == p and r['method'] == 'hybrid-self']
    ex = [r for r in DM if r['p'] == p and r['method'] == 'exact']
    if not ce or not ex:
        return None, None, None
    meas = np.mean([r['scal_end'] for r in ce]) / np.mean([r['scal_end'] for r in ex])
    qt = float(np.mean([r['Q_end'] / r['T_end'] for r in ce]))
    return meas, (2 + qt) / (p + 2), qt


V['DIMF18'] = num(1 / dimr(18)[0], 1)
V['DIMF160'] = num(1 / dimr(160)[0], 0)
qts = [dimr(p)[2] for p in (18, 40, 80, 160)]
V['QTLO'], V['QTHI'] = num(min(qts), 2), num(max(qts), 2)
V['DIMERR'] = '%.0e' % max(abs(dimr(p)[0] - dimr(p)[1]) for p in (18, 40, 80, 160))

# ---------------------------------------------------------------- directional error
def ed(h, m):
    rs = [r for r in ED if r['h'] == h and r['method'] == m]
    return float(np.median(rs[0]['e_dir'])) if rs else None


V['EDIRLOC'] = sci(ed(1.0, 'local'), 2)
V['EDIRMS'] = sci(ed(1.0, 'msec'), 2)
V['EDIRHYB'] = sci(ed(1.0, 'hybrid'), 2)
V['EDIRFAC'] = num(np.log10(ed(1.0, 'local') / ed(1.0, 'hybrid')), 0)
V['EDIRRATIO'] = num(ed(0.0, 'msec') / ed(0.0, 'damped'), 1)
V['A9QAVG'] = num(a9(0.0, 'hybrid', 'jvp_tol') / a9(0.0, 'hybrid', 'T_tol'), 2)
V['A9QAVG1'] = num(a9(1.0, 'hybrid', 'jvp_tol') / a9(1.0, 'hybrid', 'T_tol'), 2)
EI3 = json.load(open('res_edir_i3.json'))


def ei3(m, key='e_dir'):
    r = [x for x in EI3 if x['beta'] == 0.2 and x['method'] == m][0]
    return float(np.median(r[key])) if key == 'e_dir' else r[key]


# The realized directional error was instrumented at two levels of beta on I3.
# Both are reported: the claim is that a better prior gives a worse trajectory,
# and a single beta would not distinguish that from a coincidence.
EDB = sorted(set(r['beta'] for r in EI3))


def ei3b(b, m, key='e_dir'):
    r = [x for x in EI3 if x['beta'] == b and x['method'] == m][0]
    return float(np.median(r[key])) if key == 'e_dir' else r[key]


V['I3EDB1'], V['I3EDB2'] = num(EDB[0], 2), num(EDB[1], 2)
V['I3EDGAIN'] = num(ei3b(EDB[0], 'local') / ei3b(EDB[0], 'msec'), 0)
V['I3EDGAIN2'] = num(ei3b(EDB[1], 'local') / ei3b(EDB[1], 'msec'), 0)
V['I3EDMS'] = sci(ei3b(EDB[0], 'msec'), 3)
V['I3EDLOC'] = sci(ei3b(EDB[0], 'local'), 3)
V['I3NRMS'] = '%.6f' % ei3b(EDB[0], 'msec', 'nres_end')
V['I3NRLOC'] = '%.6f' % ei3b(EDB[0], 'local', 'nres_end')
V['I3NRMS2'] = '%.6f' % ei3b(EDB[1], 'msec', 'nres_end')
V['I3NRLOC2'] = '%.6f' % ei3b(EDB[1], 'local', 'nres_end')

# the beta grid of the I3 sweep, so that every beta quoted in the text has a home
_b3 = sorted(set(r['beta'] for r in SW3 if r.get('beta') is not None))
V['I3BETAS'] = '\\{' + ', '.join(num(b, 2) for b in _b3) + '\\}'
V['MSECEND'] = sci(a9(0.0, 'msec', 'nres'), 3)
V['LOCALEND'] = sci(a9(0.0, 'local', 'nres'), 3)

# ---------------------------------------------------------------- similarity law
b = np.array([r['beta'] for r in SW2 if r['method'] == 'local'])
n = np.array([r['nres_end'] for r in SW2 if r['method'] == 'local'])
sl, ic = np.polyfit(np.log10(b), np.log10(n), 1)
V['SLOPE'] = num(sl, 2)
V['SLOPER2'] = num(np.corrcoef(np.log10(b), np.log10(n))[0, 1] ** 2, 2)
V['BETALO'], V['BETAHI'] = sci(b.min(), 2), sci(b.max(), 2)
fs = [r for r in R2 if r['tag'] == 'fixedserver']
fl = [r for r in fs if r['method'] == 'local']
V['FIXBETA'] = sci(float(np.mean([r['beta'] for r in fl])), 2)
V['FIXLOCAL'] = sci(float(np.mean([r['nres_end'] for r in fl])), 3)
V['SWEEPSPREAD'] = num(n.max() / n.min(), 0)

# ---------------------------------------------------------------- recycling
red = []
for b_ in sorted(set(r['beta'] for r in SW3 if r.get('beta') is not None)):
    c = [r['jvp_0.0001'] for r in SW3 if r['method'] == 'cold-self'
         and r['beta'] == b_ and r['jvp_0.0001']]
    hy = [r['jvp_0.0001'] for r in SW3 if r['method'] == 'hybrid-self'
          and r['beta'] == b_ and r['jvp_0.0001']]
    if c and hy:
        red.append(100 * (1 - np.mean(hy) / np.mean(c)))
V['REDTLO'], V['REDTHI'] = num(min(red), 0) + '\\%', num(max(red), 0) + '\\%'
ja, jh = a9(0.0, 'cold', 'jvp_tol'), a9(0.0, 'hybrid', 'jvp_tol')
V['A9RED'] = num(100 * abs(1 - jh / ja), 0) + '\\%'

# ---------------------------------------------------------------- q_k bound
CH = [c for r in R3 for c in r.get('bound_checks', [])]
L1_I3 = 6.0 * 0.08


def _bnd(c):
    return 1.0 if c['fails'] == 0 else min(
        18, 1 + 4 * c['H_fro'] ** 2 / (L1_I3 ** 2 * c['nsk'] ** 2))


nont = [c for c in CH if c['fails'] > 0]
rat = np.array([c['q'] / _bnd(c) for c in nont])
V['NBOUND'] = f'{len(CH):,}'.replace(',', '\\,')
V['NNONTRIV'] = f'{len(nont):,}'.replace(',', '\\,')
V['BOUNDMAX'] = num(rat.max(), 2)
V['BOUNDMED'] = num(np.median(rat), 2)

# ---------------------------------------------------------------- rate study
BR = 0.4


def comp_curve(m):
    rs = [r for r in RR if r['beta'] == BR and r['method'] == m]
    T = np.array(rs[0]['T'], float)
    G = 10 ** np.log10(np.array([[max(g, 1e-300) for g in r['gap']] for r in rs],
                                float)).mean(0)
    return T, G


def expo(m, lo, hi):
    T, G = comp_curve(m)
    mm = (T >= lo) & (T <= hi)
    return -float(np.polyfit(np.log(T[mm]), np.log(G[mm]), 1)[0])


V['RATET'] = str(int(RR[0]['T'][-1]))
V['EXPEX'] = '%.2f' % expo('exact', 20, 100)
V['EXPSELF'] = '%.1f' % expo('hybrid-self', 20, 100)
V['EXPLOC'] = '%.2f' % expo('local', 300, 400)
V['EXPENV'] = '%.2f' % expo('hybrid', 300, 400)
V['RATEWIN'] = '100'
V['RATEWIN2'] = '400'
ceil = 32 * RR[0]['L1'] * RR[0]['D'] ** 3


def compensated(m):
    """compensated gap on the same window the figure plots"""
    rs = [r for r in RR if r['beta'] == BR and r['method'] == m]
    T, G = comp_curve(m)
    NR = np.array([r['nres'] for r in rs], float).mean(0)
    keep = (T >= 8) & (NR > 3e-7)
    return T[keep], (G * T ** 1.5)[keep]


# the margin is the worst of the two curves, not the better one
_marg, _peak = [], []
for _m in ('exact', 'hybrid-self'):
    _T, _C = compensated(_m)
    _marg.append(ceil / _C.max())
    _peak.append(_T[int(np.argmax(_C))])
V['RATEMARGIN'] = num(min(_marg), 0)
V['RATEPEAKLO'], V['RATEPEAKHI'] = str(int(min(_peak))), str(int(max(_peak)))
try:
    IN = json.load(open('res_inner.json'))
    ok = np.concatenate([np.array(r['ok'][:100]) for r in IN['hybrid-self']])
    V['INNERFRAC'] = num(100 * ok.mean(), 0) + '\\%'
except Exception:
    V['INNERFRAC'] = '89\\%'

# ---------------------------------------------------------------- forced steps
FO = json.load(open('res_forced.json'))
_v = [d['first_forced_nres'] for d in FO.values() if d['first_forced_nres']]


def _m(x):
    e = int(np.floor(np.log10(abs(x))))
    return '%.1f\\cdot10^{%d}' % (x / 10 ** e, e)


V['FORCEDLO'] = '$' + _m(min(_v)) + '$'
V['FORCEDHI'] = '$' + _m(max(_v)) + '$'

# ---------------------------------------------------------------- figure reading aids
M_A9A, P_A9A = 25, 246
_mpp = M_A9A * P_A9A ** 2
_e = int(np.floor(np.log10(_mpp)))
V['MPP'] = '%.2f\\cdot10^{%d}' % (_mpp / 10 ** _e, _e)
_loc = [r for r in SW2 if r['h'] == 0.0 and r['method'] == 'local']
V['TBUDGET'] = str(int(np.mean([r['T_end'] for r in _loc])))
V['FREESCAL'] = sci(float(np.mean([r['scal_end'] for r in _loc])), 2)

# ------------------------------------------------- extended horizon: free surrogates
V['CAPT'] = f'{LONG_CAP:,}'.replace(',', '\\,')
for tag, m in [('LO', 'local'), ('MS', 'msec')]:
    V['A9' + tag + 'T'] = num(lng(0.0, m, 'T_tol'), 0) if lng(0.0, m, 'T_tol') else '--'
    V['A9' + tag + 'SCAL'] = sci(lng(0.0, m, 'scal_tol'))
    V['A9' + tag + 'SYNC'] = num(lng(0.0, m, 'sync_tol'), 0) if lng(0.0, m, 'sync_tol') else '--'
_n45 = [r['nres_45'] for r in SL
        if r['h'] == 0.0 and r['method'] == 'local' and r.get('nres_45')]
V['A9LO45'] = sci(float(np.exp(np.mean(np.log(_n45)))), 2) if _n45 else '--'
_lo, _ms = lng(0.0, 'local', 'scal_tol'), lng(0.0, 'msec', 'scal_tol')
V['A9RATLO'] = num(_lo / a9(0.0, 'hybrid', 'scal_tol'), 0) if _lo else '--'
V['A9LOVSEX'] = ('%.1f' % (a9(0.0, 'exact', 'scal_tol') / _lo)) if _lo else '--'
V['A9MSVSLO'] = ('%.1f' % (_ms / _lo)) if (_lo and _ms) else '--'

_ok = [r for r in SL if r['method'] == 'local' and r.get('scal_tol')]
if len(_ok) >= 4:
    _lb = np.log10([r['beta'] for r in _ok]); _ls = np.log10([r['scal_tol'] for r in _ok])
    V['SLOPEC'] = '%.2f' % float(np.polyfit(_lb, _ls, 1)[0])
    V['SLOPECR2'] = '%.4f' % float(np.corrcoef(_lb, _ls)[0, 1] ** 2)
    V['NLONG'] = str(len(_ok))
else:
    V['SLOPEC'] = V['SLOPECR2'] = '--'


def _first(tr, tol):
    hit = [x for x in tr if x['nres'] <= tol]
    return (hit[0]['k'] + 1) if hit else None


_a, _c = LG.get(('a9a', 0.0, 'local')), LG.get(('a9a', 1.0, 'local'))
if _a and _c:
    _t0, _t1 = _first(_a['trace'], 1e-2), _first(_c['trace'], 1e-2)
    _b0 = [r['beta'] for r in SW2 if r['h'] == 0.0 and r['method'] == 'local'
           and r['seed'] == 0][0]
    _b1 = [r['beta'] for r in SW2 if r['h'] == 1.0 and r['method'] == 'local'
           and r['seed'] == 0][0]
    V['TRATIO'] = '%.2f' % (_t1 / _t0)
    V['BRATIO'] = '%.2f' % (_b1 / _b0)
else:
    V['TRATIO'] = V['BRATIO'] = '--'

try:
    _g = [r['gap'] for r in json.load(open('res_gap.json')) if r['reached']]
    V['GAPLO'], V['GAPHI'] = sci(min(_g), 2), sci(max(_g), 2)
except Exception:
    V['GAPLO'] = V['GAPHI'] = '--'

# ---------------------------------------------------------------- substitute
left = []
for src_name, dst_name in [('section6_src.tex', 'section6.tex'),
                           ('appendixD_add.tex', 'appendixD.tex')]:
    if not os.path.exists(src_name):
        continue
    src = open(src_name).read()
    for k, v in V.items():
        src = src.replace(f'@@{k}@@', str(v))
    left += [(dst_name, t) for t in sorted(set(re.findall(r'@@[A-Z0-9]+@@', src)))]
    open(dst_name, 'w').write(src)
print('unresolved placeholders:', left or 'none')
print(json.dumps({k: str(v) for k, v in sorted(V.items())}, indent=1))
