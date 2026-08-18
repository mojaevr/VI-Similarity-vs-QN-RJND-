"""Replace Section 6 of the manuscript with the new numerical study, and check it."""
import re, shutil, os

import os as _os
SRC = _os.environ.get('RJND_SRC',
                      '/root/work/manuscript/VI__Similarity_vs_QN__RJND_draft')
DST = _os.environ.get('RJND_DST',
                      '/root/work/out/VI__Similarity_vs_QN__RJND_draft')

if os.path.exists(DST):
    shutil.rmtree(DST)
os.makedirs(os.path.dirname(DST), exist_ok=True)
shutil.copytree(SRC, DST)
for f in ['template.pdf', 'template.aux', 'template.out', 'template.toc']:
    p = f'{DST}/{f}'
    if os.path.exists(p):
        os.remove(p)

tex = open(f'{DST}/template.tex').read()
new = open('section6.tex').read()
a = tex.index('\\section{Numerical study}')
b = tex.index('\\section{Discussion and limitations}')
old = tex[a:b]
tex = tex[:a] + new.rstrip() + '\n\n' + tex[b:]
open(f'{DST}/template.tex', 'w').write(tex)

for f in ['convergence_ci', 'mechanism_rate', 'dimension_scaling',
          'certificate_bound_validation']:
    for ext in ('pdf', 'eps'):
        s = f'figures/{f}.{ext}'
        if os.path.exists(s):
            shutil.copy(s, f'{DST}/figures/{f}.{ext}')
for f in ['tolerance_table.tex', 'premise_table.tex']:
    shutil.copy(f'figures/{f}', f'{DST}/figures/{f}')

# Diagnostics moved out of Section 6 into the reproducibility appendix, where the
# same material was already collected: the two controls on the source of the
# similarity effect, the bandwidth factor across dimensions, and the double
# precision limit of the directional test.
if os.path.exists('appendixD.tex'):
    tex = open(f'{DST}/template.tex').read()
    anchor = ('Figure~\\ref{fig:bound-validation} plots every observed certified '
              'iteration')
    i = tex.index(anchor)
    tex = tex[:i] + open('appendixD.tex').read().rstrip() + '\n\n' + tex[i:]
    open(f'{DST}/template.tex', 'w').write(tex)
for f in ['similarity_sweep_ci', 'jvp_budget_ci']:      # superseded
    for ext in ('pdf', 'eps'):
        p = f'{DST}/figures/{f}.{ext}'
        if os.path.exists(p):
            os.remove(p)

# ---- three consistency patches outside Section 6, each made necessary by the
# ---- new experimental content; they are listed so they can be reverted.
PATCHES = [
 # the independent analytic checks were moved out of 6.1 into Appendix D, where
 # the same checks were already listed
 ("The numerical study includes independent verification of the finite-sum "
  "identities, the residual-similarity bound,",
  "The numerical study includes independent verification of the finite-sum "
  "identities \\eqref{eq:finite-sum} (Jacobians against central differences, "
  "$\\le3.6\\cdot10^{-11}$; Jacobian--vector products and the finite-sum "
  "identities against the assembled matrices, $\\le3.3\\cdot10^{-16}$), the "
  "residual-similarity bound,"),
 ("\\item The current experiment is controlled and synthetic.  It isolates the "
  "mechanism, but a9a/w8a robust-regression and group-DRO studies are still "
  "needed for an empirical paper with broad practical claims.",
  "\\item The experiments cover two LIBSVM instances and two controlled synthetic "
  "ones.  They isolate the mechanism and establish the payload comparison, but a "
  "broader empirical claim would need further task families, group-DRO among "
  "them, and a distributed implementation in which the accounting of "
  "Section~\\ref{sec:setup} is replaced by measured wall-clock time."),
 ("The controlled experiment confirms the certificate mechanism and shows a "
  "substantial reduction in JVP communication from residual-QN recycling.",
  "The experiments confirm the certificate mechanism and the predicted payload "
  "reduction; the additional saving from residual-QN recycling is substantial on "
  "the planted instances and small on the LIBSVM ones."),
 ("Controlled numerical experiments confirm the predicted similarity--communication "
  "trade-off and the benefit of curvature recycling.",
  "Numerical experiments on LIBSVM and controlled synthetic instances confirm the "
  "predicted similarity--communication trade-off."),
]
tex = open(f'{DST}/template.tex').read()
for old_s, new_s in PATCHES:
    if old_s not in tex:
        print('PATCH NOT APPLIED:', old_s[:60])
    tex = tex.replace(old_s, new_s)
open(f'{DST}/template.tex', 'w').write(tex)

body = open(f'{DST}/template.tex').read()
labels = set(re.findall(r'\\label\{([^}]*)\}', body))
refs = set(re.findall(r'\\(?:eq)?ref\{([^}]*)\}', body))
print('undefined refs :', sorted(refs - labels) or 'none')
print('unused labels  :', sorted(l for l in labels - refs
                                 if not l.startswith('article')) or 'none')
dups = sorted({l for l in labels if body.count('\\label{%s}' % l) > 1})
print('duplicate labels:', dups or 'none')
inc = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', body)
inp = re.findall(r'\\input\{([^}]*)\}', body)
miss = [f for f in inc + inp
        if not os.path.exists(f'{DST}/{f}') and not os.path.exists(f'{DST}/{f}.tex')]
print('missing files  :', miss or 'none')
print('placeholders   :', re.findall(r'@@[A-Z0-9]+@@', body) or 'none')
print('old section 6: %d chars -> new %d chars (%.0f%%)'
      % (len(old), len(new), 100 * len(new) / len(old)))
