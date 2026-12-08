"""Render a markdown report to PDF (PyMuPDF Story + python-markdown)."""

import io
import os
from functools import lru_cache

import fitz
import markdown

# (regular, bold) pairs, first existing regular wins. Traditional Chinese first:
# MuPDF's built-in fallback draws CJK with Simplified glyph shapes and no bold.
_CJK_FONTS = [
    (r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjhbd.ttc"),
    (r"C:\Windows\Fonts\mingliu.ttc", None),
    ("/System/Library/Fonts/PingFang.ttc", None),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
     "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", None),
]

_CSS = """
body { font-family: %(family)s; font-size: 10.5pt; line-height: 1.5; color: #111; }
h1 { font-size: 20pt; margin: 0 0 10pt 0; }
h2 { font-size: 14pt; margin: 16pt 0 6pt 0; border-bottom: 1px solid #ccc; }
h3 { font-size: 12pt; margin: 12pt 0 4pt 0; }
blockquote { margin: 8pt 0; padding-left: 10pt; border-left: 3px solid #999; color: #444; }
code { font-size: 9.5pt; background-color: #f2f2f2; }
pre { font-size: 9pt; background-color: #f2f2f2; padding: 6pt; white-space: pre-wrap; }
table { border-collapse: collapse; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; }
hr { border: 0; border-top: 1px solid #ccc; }
"""


@lru_cache(maxsize=1)
def _font_setup():
    """Return (archive, css) with the first available CJK font registered."""
    candidates = list(_CJK_FONTS)
    override = os.environ.get("REPORT_PDF_FONT")
    if override:
        candidates.insert(0, (override, None))

    archive = fitz.Archive()
    for regular, bold in candidates:
        if not os.path.isfile(regular):
            continue
        faces = [("report-cjk-regular", regular, "normal")]
        if bold and os.path.isfile(bold):
            faces.append(("report-cjk-bold", bold, "bold"))
        font_css = ""
        for name, path, weight in faces:
            with open(path, "rb") as f:
                archive.add(f.read(), name)
            font_css += (
                "@font-face { font-family: report-cjk; src: url(%s); font-weight: %s; }\n"
                % (name, weight)
            )
        return archive, font_css + _CSS % {"family": "report-cjk, sans-serif"}
    return archive, _CSS % {"family": "sans-serif"}


def markdown_to_pdf_bytes(md_text: str) -> bytes:
    html = markdown.markdown(md_text, extensions=["extra", "sane_lists"])
    archive, css = _font_setup()
    story = fitz.Story(html=html, user_css=css, archive=archive)

    buffer = io.BytesIO()
    writer = fitz.DocumentWriter(buffer)
    page_rect = fitz.paper_rect("a4")
    content_rect = page_rect + (54, 54, -54, -54)

    more = True
    while more:
        device = writer.begin_page(page_rect)
        more, _ = story.place(content_rect)
        story.draw(device)
        writer.end_page()
    writer.close()

    # The writer embeds whole fonts (tens of MB for a CJK collection).
    doc = fitz.open("pdf", buffer.getvalue())
    doc.subset_fonts()
    return doc.tobytes(garbage=3, deflate=True)
