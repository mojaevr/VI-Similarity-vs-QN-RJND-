"""
Build a review preview of the manuscript with a standard class.

The journal class rcd-nd-eng fails on current TeX Live with `Extra \endgroup`,
which is why the journal template asks for TeX Live 2020.  This script
reassembles the body of template.tex under `article` with the journal's B5 text
block, so that the LaTeX of the manuscript, its cross-references and its length
can be checked without the legacy class.  It is a check, not a production build.

  preview.py [manuscript-directory] [output-directory]
"""
import os, re, shutil, subprocess, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else '../manuscript'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/tmp/rjnd_preview'

PREAMBLE = r'''\documentclass[10pt,twoside]{article}
\usepackage[paperwidth=176mm,paperheight=250mm,top=22mm,bottom=24mm,
            inner=21mm,outer=21mm]{geometry}
\usepackage{amsmath,amssymb,amsthm,graphicx,longtable,url,framed}
\usepackage{algorithm,algpseudocode}
\newcommand{\tht}{\theta}
\newcommand{\R}{\mathbb{R}}
\newcommand{\Z}{\mathcal{Z}}
\newcommand{\norm}[1]{\left\lVert #1\right\rVert}
\newcommand{\ip}[2]{\left\langle #1,#2\right\rangle}
\newcommand{\op}{\mathrm{op}}
\newcommand{\Gap}{\operatorname{Gap}}
\algnewcommand{\Inputs}[1]{\State \textbf{Inputs:}
  \Statex \hspace*{\algorithmicindent}\parbox[t]{.8\linewidth}{\raggedright #1}}
\algnewcommand{\Initialize}[1]{\State \textbf{Initialize:}
  \Statex \hspace*{\algorithmicindent}\parbox[t]{.8\linewidth}{\raggedright #1}}
\algdef{SE}[DOWHILE]{Do}{doWhile}{\algorithmicdo}[1]{\algorithmicwhile\ #1}
\theoremstyle{plain}
\newtheorem{teo}{Theorem}
\newtheorem{lem}[teo]{Lemma}
\newtheorem{cor}[teo]{Corollary}
\newtheorem{pro}[teo]{Proposition}
\theoremstyle{definition}
\newtheorem{fed}[teo]{Definition}
\newtheorem{rem}[teo]{Remark}
\renewcommand{\figurename}{Fig.}
\setlength{\parindent}{1em}
\begin{document}
'''


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(SRC):
        if f.endswith(('.tex', '.pdf', '.eps', '.png')) or f == 'figures':
            s = os.path.join(SRC, f)
            d = os.path.join(OUT, f)
            if os.path.isdir(s):
                shutil.rmtree(d, ignore_errors=True)
                shutil.copytree(s, d)
            else:
                shutil.copy(s, d)
    tex = open(f'{SRC}/template.tex').read()
    body = tex[tex.index('\\section{Introduction}'):tex.index('\\end{document}')]
    body = body.replace('\\input{new_numerical}',
                        open(f'{SRC}/new_numerical.tex').read())
    body = re.sub(r'\\begin\{thebibliography\}\{\d+\}\\itemsep=\d+pt',
                  r'\\begin{thebibliography}{99}', body)
    # the preview has no Cyrillic font: the two Russian strings of the funding
    # note and of the bibliography are not what this build checks
    body = re.sub(r'\\foreignlanguage\{russian\}\{[^}]*\}', '', body)
    body = re.sub(r'\\begin\{otherlanguage\}\{russian\}', '', body)
    body = body.replace(r'\end{otherlanguage}', '')
    body = body[:body.index(r'\end{thebibliography}')] + '\\end{thebibliography}\n'
    body = ''.join(c if ord(c) < 128 else '~' for c in body)
    open(f'{OUT}/preview.tex', 'w').write(PREAMBLE + body + '\n\\end{document}\n')
    env = dict(os.environ, PATH='/usr/local/texlive/2026basic/bin/universal-darwin:'
               + os.environ.get('PATH', ''))
    for _ in range(3):
        subprocess.run(['pdflatex', '-interaction=nonstopmode', 'preview.tex'],
                       cwd=OUT, env=env, capture_output=True)
    log = open(f'{OUT}/preview.log', errors='ignore').read()
    err = re.findall(r'^! .*', log, re.M)
    print('errors        :', err[:8] or 'none')
    print('undefined refs:', sorted(set(re.findall(
        r'Reference `([^\']*)\' on page', log))) or 'none')
    print('undefined cite:', sorted(set(re.findall(
        r'Citation `([^\']*)\' on page', log))) or 'none')
    ov = re.findall(r'^(Overfull \\hbox \([\d.]+pt too wide\).*)$', log, re.M)
    print('overfull hbox : %d' % len(ov))
    for o in ov[:6]:
        print('   ', o[:110])
    pages = re.search(r'Output written on preview\.pdf \((\d+) pages', log)
    print('pages         :', pages.group(1) if pages else 'no output')
    if pages:
        import fitz
        doc = fitz.open(f'{OUT}/preview.pdf')
        marks = {}
        for i, page in enumerate(doc):
            t = page.get_text()
            for key, pat in (('sec6', 'Numerical study'),
                             ('disc', 'Discussion and limitations'),
                             ('appD', 'Additional numerical certificate')):
                if pat in t and key not in marks:
                    marks[key] = i + 1
        print('section 6 pages %s-%s (%s pages of %s)'
              % (marks.get('sec6'), marks.get('disc'),
                 (marks.get('disc', 0) - marks.get('sec6', 0) + 1), pages.group(1)))
    return 0 if not err else 1


if __name__ == '__main__':
    sys.exit(main())
