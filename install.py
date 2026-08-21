"""
Install the rebuilt Section 6 and Appendix D into the manuscript, then run the
static checks that a LaTeX build would otherwise have to catch.

  install.py [manuscript-directory]
"""
import os, re, shutil, sys

DST = sys.argv[1] if len(sys.argv) > 1 else '../manuscript'
FIGS = ['convergence', 'mechanism_rate']
TABS = ['tolerance_table.tex', 'dimension_table.tex', 'accuracy_table.tex',
        'mult_table.tex']
STALE = ['convergence_iter', 'both_table',
         'convergence_ci', 'dimension_scaling', 'similarity_sweep_ci',
         'jvp_budget_ci', 'certificate_bound_validation',
         'directional_warm_start_ci']

os.makedirs(f'{DST}/figures', exist_ok=True)
for f in FIGS:
    for ext in ('pdf', 'eps'):
        if os.path.exists(f'figures/{f}.{ext}'):
            shutil.copy(f'figures/{f}.{ext}', f'{DST}/figures/{f}.{ext}')
for t in TABS:
    shutil.copy(f'figures/{t}', f'{DST}/figures/{t}')
for f in STALE + ['premise_table']:
    for ext in ('pdf', 'eps', 'tex'):
        p = f'{DST}/figures/{f}.{ext}'
        if os.path.exists(p):
            os.remove(p)

shutil.copy('section6.tex', f'{DST}/new_numerical.tex')

# Appendix D: everything from the scope paragraph to the validation figure is
# generated, the analytic-verification paragraph above it and the bibliography
# below it are not.
tex = open(f'{DST}/template.tex').read()
a = tex.index('\\label{app:reproducibility}') + len('\\label{app:reproducibility}\n\n')
b = tex.index('\\begin{thebibliography}')
tex = tex[:a] + open('appendixD.tex').read().rstrip() + '\n\n' + tex[b:]
open(f'{DST}/template.tex', 'w').write(tex)

# ---------------------------------------------------------------- static checks
body = open(f'{DST}/template.tex').read() + open(f'{DST}/new_numerical.tex').read()
labels = set(re.findall(r'\\label\{([^}]*)\}', body))
refs = set(re.findall(r'\\(?:eq)?ref\{([^}]*)\}', body))
fail = []
print('undefined refs  :', sorted(refs - labels) or 'none')
print('unused labels   :', sorted(l for l in labels - refs
                                  if not l.startswith('article')) or 'none')
dups = sorted({l for l in labels if body.count('\\label{%s}' % l) > 1})
print('duplicate labels:', dups or 'none')
inc = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', body)
inp = re.findall(r'\\input\{([^}]*)\}', body)
miss = [f for f in inc + inp
        if not os.path.exists(f'{DST}/{f}') and not os.path.exists(f'{DST}/{f}.tex')]
print('missing files   :', miss or 'none')
ph = re.findall(r'@@[A-Z0-9]+@@', body)
print('placeholders    :', sorted(set(ph)) or 'none')
for name, bad in [('undefined refs', refs - labels), ('duplicate labels', dups),
                  ('missing files', miss), ('placeholders', ph)]:
    if bad:
        fail.append(name)
cites = set(re.findall(r'\\cite\{([^}]*)\}', body))
cites = {c.strip() for g in cites for c in g.split(',')}
bib = set(re.findall(r'\\bibitem\{([^}]*)\}', body))
print('undefined cites :', sorted(cites - bib) or 'none')
if cites - bib:
    fail.append('undefined cites')
print('section 6       : %d chars' % os.path.getsize('section6.tex'))
if fail:
    raise SystemExit('FAILED: ' + ', '.join(fail))
print('installed into', DST)
