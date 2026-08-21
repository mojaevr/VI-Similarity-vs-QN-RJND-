"""
One name and one style per method, shared by figs.py and tables.py.

A method is identified in the result files by the key below.  Everything the
reader sees --- the legend of either figure, the row of Table 1 --- is generated
from this file, so a curve and the table row that reports the same run cannot
disagree.  The two model levels of Section 6.1 are always written
$\\bar\\delta$ and $\\delta_k^{\\rm dir}$, never spelled out as a formula, so
that the notation of the table and the notation of the legends coincide.

Reference baselines are deliberately achromatic and recessive; the surrogates
under study carry a CVD-validated categorical palette (Okabe--Ito).  Every
series also has a distinct dash pattern and a distinct marker, so identity is
never colour alone -- and, in particular, no two keys share a (colour, marker)
pair, which is what a panel encoding something else in the dash pattern needs.
"""

STY = {
    'extragradient': dict(color='#666666', ls=(0, (1, 1.4)), marker='v',
                          label=r'Extragradient, $\alpha=1/L_F$'),
    'exact':         dict(color='#000000', ls='-', marker='o',
                          label='Exact-J'),
    'exact-lazy5':   dict(color='#8c8c8c', ls=(0, (5, 2)), marker='s',
                          label=r'Exact-J, lazy $q=5$'),
    'local':         dict(color='#0072B2', ls=(0, (4, 1.4, 1, 1.4)), marker='^',
                          label='Local-J'),
    'msec':          dict(color='#AA3377', ls=(0, (3, 1, 1, 1)), marker='X',
                          label='Residual multisecant'),
    'damped':        dict(color='#CC79A7', ls=(0, (2, 1, 2, 1, 1, 1)), marker='*',
                          label='Residual damped L-Broyden'),
    # cold shares a panel only with hybrid, in Figure 2(a), where the dash
    # pattern is spent on h: the two must separate on hue alone, so cold is not
    # given a second orange.
    'cold':          dict(color='#7E5AA2', ls=(0, (2, 1.2)), marker='p',
                          label=r'Certified, $\bar\delta$'),
    'hybrid':        dict(color='#D55E00', ls=(0, (6, 1.6)), marker='D',
                          label=r'Certified $+$ QN, $\bar\delta$'),
    'cold-self':     dict(color='#E69F00', ls=(0, (1, 1, 3, 1)), marker='<',
                          label=r'Certified, $\delta_k^{\rm dir}$'),
    'hybrid-self':   dict(color='#00785C', ls='-', marker='P',
                          label=r'Certified $+$ QN, $\delta_k^{\rm dir}$'),
}

# Display order, used for the legend of Figure 1 and for the rows of Table 1.
ORDER = ['extragradient', 'exact', 'exact-lazy5', 'local', 'msec',
         'cold', 'hybrid', 'cold-self', 'hybrid-self']

# The subset drawn in Figure 1.  The two certified curves there are the same
# method -- the recycled prior -- at the two model levels, which is what the
# caption states; the cold pair is reported in Table 1 and in Figure 2(a).
FIG1 = ['extragradient', 'exact', 'exact-lazy5', 'local', 'msec',
        'hybrid', 'hybrid-self']

# Communication-free surrogates, whose extended-horizon runs live in res_long /
# res_sweeplong rather than in the T = 45 sweep.
FREE = ('local', 'msec')


def label(m):
    return STY[m]['label']


def _distinct():
    """No two keys share a (colour, marker) pair: Figure 2(a) encodes the
    heterogeneity level in the dash pattern, so the dash pattern is not
    available there to separate methods."""
    seen = {}
    for k, s in STY.items():
        key = (s['color'], s['marker'])
        assert key not in seen, 'style collision: %s and %s' % (seen[key], k)
        seen[key] = k


_distinct()
