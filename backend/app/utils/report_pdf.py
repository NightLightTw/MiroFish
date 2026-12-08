"""Render a markdown report to PDF (PyMuPDF Story + python-markdown)."""

import io
import os
import re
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

# A report runs to tens of pages. The cap bounds a layout that never ends.
MAX_PAGES = 1000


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


class ReportPdfError(Exception):
    """The report cannot be laid out as a PDF."""


def _layout(html: str):
    """Lay the HTML out on A4 pages. Return the PDF bytes, or None when the
    layout stops advancing because a block is taller than a page."""
    archive, css = _font_setup()
    story = fitz.Story(html=html, user_css=css, archive=archive)

    buffer = io.BytesIO()
    writer = fitz.DocumentWriter(buffer)
    page_rect = fitz.paper_rect("a4")
    content_rect = page_rect + (54, 54, -54, -54)

    more, pages, previous = True, 0, None
    while more:
        if pages == MAX_PAGES:
            raise ReportPdfError("report is longer than %d PDF pages" % MAX_PAGES)
        device = writer.begin_page(page_rect)
        more, filled = story.place(content_rect)
        story.draw(device)
        writer.end_page()
        pages += 1
        # A block that fits no page leaves each page mostly empty and identical.
        # A page of ordinary text that repeats is full, so it never matches.
        stalled = (
            more
            and filled == previous
            and filled[3] - filled[1] < content_rect.height / 2
        )
        if stalled:
            return None
        previous = filled
    writer.close()
    return buffer.getvalue()


def _table_as_paragraphs(match) -> str:
    """Rewrite a table that fits no page as one wrapped paragraph per row."""
    table = match.group(0)
    if _layout(table) is not None:
        return table
    rows = re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)
    return "".join(
        "<p>%s</p>" % " | ".join(
            cell.strip() for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, flags=re.S)
        )
        for row in rows
    )


def markdown_to_pdf_bytes(md_text: str) -> bytes:
    html = markdown.markdown(md_text, extensions=["extra", "sane_lists"])
    pdf = _layout(html)
    if pdf is None:
        # MuPDF cannot split a table row across pages.
        pdf = _layout(re.sub(r"<table>.*?</table>", _table_as_paragraphs, html, flags=re.S))
    if pdf is None:
        raise ReportPdfError("report has a block that does not fit on a page")

    # The writer embeds whole fonts (tens of MB for a CJK collection).
    doc = fitz.open("pdf", pdf)
    doc.subset_fonts()
    return doc.tobytes(garbage=3, deflate=True)
