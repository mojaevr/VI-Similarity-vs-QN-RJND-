"""Cut Section 6 out of the full review preview, so that every theorem number,
equation number and cross-reference in it is the one the full compile produces."""
import os, re, sys
import pymupdf

SRC = os.environ.get('RJND_PREVIEW', '/root/work/preview') + '/preview.pdf'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'section6_preview.pdf'

d = pymupdf.open(SRC)


def find(pat):
    for i, p in enumerate(d):
        for b in p.get_text('blocks'):
            if re.search(pat, b[4]):
                return i, b[1]
    return None, None


a, ya = find(r'Numerical study')
b, _ = find(r'Discussion and limitations')
out = pymupdf.open()
out.insert_pdf(d, from_page=a, to_page=b)
out.save(OUT)
print('section 6: preview pages %d..%d -> %s (%d pages)'
      % (a + 1, b + 1, OUT, out.page_count))
