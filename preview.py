"""Build a modern-class review preview of the manuscript: the official rcd-nd-eng
class does not compile on current TeX Live (the journal template itself asks for
TeX Live 2020), so page counts and cross-references are checked in a wrapper that
reproduces the journal text block and theorem numbering."""
import re, sys, os, subprocess, shutil

SRC = os.environ.get('RJND_DST', '/root/work/out/VI__Similarity_vs_QN__RJND_draft')
OUT = os.environ.get('RJND_PREVIEW', '/root/work/preview')
os.makedirs(OUT, exist_ok=True)
tex = open(f'{SRC}/template.tex').read()

body = tex.split(r'\maketitle\label{article_begin}', 1)[1]
body = body.rsplit(r'\end{document}', 1)[0]
# strip journal-only markup
body = re.sub(r'\{\s*\n\\extrarowheight=-2pt\n', '', body)
body = body.replace('.eps}', '}')      # pdflatex picks the pdf counterpart
body = body.replace(r'\dominitoc', '').replace(r'\minitoc', '')
body = re.sub(r'\\(toctitleeng|tocauthoreng|authorrunning|titlerunning|grants|info|'
              r'received|accepted|amsmsc|doi|keywords)\b.*?\n', '', body)

PRE = r"""\documentclass[11pt,onecolumn,twoside]{article}
\usepackage[a4paper,left=25mm,right=25mm,top=25mm,bottom=25mm]{geometry}
\usepackage{amsmath,amssymb,amsthm,graphicx,url,framed,longtable,subfigure}
\usepackage{algorithm,algpseudocode}
\usepackage[T1]{fontenc}
\newcommand{\R}{\mathbb{R}}
\newcommand{\Z}{\mathcal{Z}}
\newcommand{\norm}[1]{\left\lVert #1\right\rVert}
\newcommand{\ip}[2]{\left\langle #1,#2\right\rangle}
\newcommand{\op}{\mathrm{op}}
\newcommand{\Gap}{\operatorname{Gap}}
\newcommand{\tht}{\theta}
\algnewcommand{\Inputs}[1]{\State \textbf{Inputs:}
  \Statex \hspace*{\algorithmicindent}\parbox[t]{.8\linewidth}{\raggedright #1}}
\algnewcommand{\Initialize}[1]{\State \textbf{Initialize:}
  \Statex \hspace*{\algorithmicindent}\parbox[t]{.8\linewidth}{\raggedright #1}}
\algdef{SE}[DOWHILE]{Do}{doWhile}{\algorithmicdo}[1]{\algorithmicwhile\ #1}
\theoremstyle{plain}
\newtheorem{teo}{Theorem}
\newtheorem{lem}[teo]{Lemma}
\newtheorem{pro}[teo]{Proposition}
\newtheorem{cor}[teo]{Corollary}
\newtheorem{fed}[teo]{Definition}
\theoremstyle{remark}
\newtheorem{rem}[teo]{Remark}
\newtheorem{com}[teo]{Comment}
\newtheorem{exl}[teo]{Example}
\begin{document}
\title{Adaptive Curvature Communication for Distributed Variational Inequalities}
\author{(review preview)}\date{}\maketitle
"""
open(f'{OUT}/preview.tex', 'w').write(PRE + body + '\n\\end{document}\n')
for f in os.listdir(SRC):
    if f.endswith(('.bib', '.sty')):
        shutil.copy(f'{SRC}/{f}', OUT)
if os.path.isdir(f'{SRC}/figures'):
    shutil.copytree(f'{SRC}/figures', f'{OUT}/figures', dirs_exist_ok=True)

for _ in range(3):
    subprocess.run(['pdflatex', '-interaction=nonstopmode', 'preview.tex'],
                   cwd=OUT, capture_output=True)
log = open(f'{OUT}/preview.log', errors='ignore').read()
und = re.findall(r'LaTeX Warning: (Reference|Citation) `([^\']+)\' on page (\d+)', log)
import pymupdf
d = pymupdf.open(f'{OUT}/preview.pdf')
pages = {}
for i, p in enumerate(d):
    t = p.get_text()
    for m in re.finditer(r'\n(\d+)\.?\s+([A-Z][^\n]{4,60})\n', t):
        pass
    pages[i + 1] = t
start = end = None
for i in sorted(pages):
    if re.search(r'\bNumerical study\b', pages[i]) and start is None:
        start = i
    if start and re.search(r'Discussion and limitations', pages[i]):
        end = i; break
print('total pages:', d.page_count)
print('section 6 spans pages %s..%s  -> about %s pages'
      % (start, end, (end - start + 1) if (start and end) else '?'))
print('undefined refs/citations:', len(und), und[:10])
print('overfull hboxes:', len(re.findall(r'Overfull \\hbox', log)))
print('?? in text:', sum(t.count('??') for t in pages.values()))
