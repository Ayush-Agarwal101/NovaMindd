"""Deterministic OOXML rendering from validated artifact IR."""

from __future__ import annotations

from io import BytesIO

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, RGBColor
from docx.shared import Pt as DocxPt
from openpyxl import Workbook, load_workbook
from pptx import Presentation
from pptx.util import Pt

from core.artifacts.ir import DocxArtifactIR, PptxArtifactIR, XlsxArtifactIR

CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024


def render_report_document(title: str, content: str) -> bytes:
    """Render bounded Markdown report text into a styled, paginated DOCX."""
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.82)
    section.right_margin = Inches(0.82)

    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = DocxPt(10)
    normal.font.color.rgb = RGBColor(39, 52, 63)
    normal.paragraph_format.space_after = DocxPt(6)
    for style_name, size in (("Title", 25), ("Heading 1", 16), ("Heading 2", 12)):
        style = document.styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = DocxPt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(25, 63, 83)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.text = "SOVEREIGNAI  /  ANALYSIS REPORT"
    header.style = "Caption"
    header.runs[0].font.color.rgb = RGBColor(79, 105, 119)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Page ")
    page_field = OxmlElement("w:fldSimple")
    page_field.set(qn("w:instr"), "PAGE")
    footer._p.append(page_field)

    document.add_heading(title, 0)
    for kind, value in _report_blocks(content):
        if kind == "heading":
            level, heading = value
            document.add_heading(heading, level=min(level, 2))
        elif kind == "bullet":
            document.add_paragraph(value, style="List Bullet")
        elif kind == "table":
            rows = value
            width = max(map(len, rows))
            table = document.add_table(rows=1, cols=width)
            table.style = "Light Shading Accent 1"
            table.autofit = True
            for row_index, row in enumerate(rows):
                cells = table.rows[0].cells if row_index == 0 else table.add_row().cells
                for column_index, cell in enumerate(cells):
                    cell.text = row[column_index] if column_index < len(row) else ""
                    for paragraph in cell.paragraphs:
                        paragraph.paragraph_format.space_after = DocxPt(2)
                        for run in paragraph.runs:
                            run.font.size = Pt(9)
                if row_index == 0:
                    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        else:
            paragraph = document.add_paragraph(value)
            paragraph.paragraph_format.keep_together = True
    return _bounded(document.save)


def render_report_pdf(title: str, content: str) -> bytes:
    """Render a styled, paginated report PDF without adding a runtime dependency."""
    import textwrap
    page_width, page_height = 612, 792
    left, right, top, bottom = 48, 564, 742, 48
    pages: list[list[str]] = [[]]
    y = top

    def ensure_room(height: float) -> None:
        nonlocal pages, y
        if y - height < bottom:
            pages.append([])
            y = top
            add_header()

    def add_header() -> None:
        pages[-1].extend(
            [
                "0.16 0.34 0.45 rg",
                "BT /F2 8 Tf 1 0 0 1 48 766 Tm (SOVEREIGNAI  /  ANALYSIS REPORT) Tj ET",
                "0.78 0.84 0.87 RG 0.6 w 48 756 m 564 756 l S",
            ]
        )

    def add_text(
        text: str,
        *,
        size: int = 10,
        bold: bool = False,
        color: str = "0.15 0.20 0.25",
        indent: int = 0,
    ) -> None:
        nonlocal y
        font = "F2" if bold else "F1"
        width = max(24, int((right - left - indent) / (size * 0.50)))
        wrapped = textwrap.wrap(text, width=width, break_long_words=True) or [""]
        height = len(wrapped) * (size + 3) + 5
        ensure_room(height)
        for line in wrapped:
            pages[-1].append(
                f"{color} rg BT /{font} {size} Tf 1 0 0 1 {left + indent} {y:.1f} Tm "
                f"({_pdf_escape(line)}) Tj ET"
            )
            y -= size + 3
        y -= 5

    add_header()
    add_text(title, size=23, bold=True, color="0.10 0.25 0.34")
    y -= 3
    for kind, value in _report_blocks(content):
        if kind == "heading":
            level, heading = value
            y -= 5
            add_text(heading, size=16 if level == 1 else 12, bold=True, color="0.10 0.25 0.34")
        elif kind == "bullet":
            add_text("•  " + value, indent=12)
        elif kind == "table":
            rows = value
            columns = max(map(len, rows))
            column_width = (right - left) / columns
            for row_index, row in enumerate(rows):
                cell_lines = [
                    textwrap.wrap(
                        row[column] if column < len(row) else "",
                        width=max(10, int(column_width / 5.0)),
                    )
                    or [""]
                    for column in range(columns)
                ]
                row_height = max(20, max(map(len, cell_lines)) * 11 + 8)
                ensure_room(row_height)
                y_top = y + 5
                if row_index == 0:
                    pages[-1].append(
                        f"0.91 0.95 0.97 rg {left} {y_top-row_height:.1f} "
                        f"{right-left} {row_height} re f"
                    )
                pages[-1].append(
                    f"0.76 0.82 0.85 RG 0.5 w {left} {y_top:.1f} m "
                    f"{right} {y_top:.1f} l S"
                )
                pages[-1].append(
                    f"0.76 0.82 0.85 RG 0.5 w {left} {y_top-row_height:.1f} m "
                    f"{right} {y_top-row_height:.1f} l S"
                )
                for column in range(columns + 1):
                    x = left + column * column_width
                    pages[-1].append(
                        f"0.76 0.82 0.85 RG 0.5 w {x:.1f} {y_top:.1f} m "
                        f"{x:.1f} {y_top-row_height:.1f} l S"
                    )
                for column, lines in enumerate(cell_lines):
                    for line_index, line in enumerate(lines):
                        font = "F2" if row_index == 0 else "F1"
                        pages[-1].append(
                            f"0.15 0.20 0.25 rg BT /{font} 8 Tf 1 0 0 1 "
                            f"{left + column * column_width + 5:.1f} "
                            f"{y_top - 13 - line_index * 11:.1f} Tm "
                            f"({_pdf_escape(line)}) Tj ET"
                        )
                y -= row_height
            y -= 10
        else:
            add_text(value)

    total_pages = len(pages)
    for index, page in enumerate(pages, start=1):
        page.extend(
            [
                "0.78 0.84 0.87 RG 0.6 w 48 36 m 564 36 l S",
                f"0.35 0.43 0.48 rg BT /F1 8 Tf 1 0 0 1 478 22 Tm "
                f"(Page {index} of {total_pages}) Tj ET",
            ]
        )
    page_ids = [5 + index * 2 for index in range(len(pages))]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (f"<< /Type /Pages /Kids [{' '.join(f'{item} 0 R' for item in page_ids)}] "
         f"/Count {len(page_ids)} >>").encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    for page_id, page in zip(page_ids, pages):
        content_id = page_id + 1
        objects.append(
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} {page_height}] "
             f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
             f"/Contents {content_id} 0 R >>").encode("ascii")
        )
        stream = "\n".join(page).encode("cp1252", errors="replace")
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode()
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )

    output = bytearray(b"%PDF-1.4\n%SovereignAI\n")
    offsets = [0]
    for index, item in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode())
        output.extend(item + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n".encode()
    )
    return _check_size(bytes(output))


def _report_blocks(content: str) -> list[tuple[str, object]]:
    blocks: list[tuple[str, object]] = []
    lines = content.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("|"):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if cells and not all(set(cell) <= {"-", ":", " "} for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                blocks.append(("table", rows))
            continue
        if line.startswith("### "):
            blocks.append(("heading", (2, line[4:])))
        elif line.startswith("## "):
            blocks.append(("heading", (1, line[3:])))
        elif line.startswith("# "):
            blocks.append(("heading", (1, line[2:])))
        elif line.startswith(("- ", "* ")):
            blocks.append(("bullet", line[2:]))
        else:
            blocks.append(("paragraph", line))
        index += 1
    return blocks


def _pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_document(ir: DocxArtifactIR, evidence_pages: dict[str, int]) -> bytes:
    document = Document()
    document.add_heading(ir.title, 0)
    for section in ir.sections:
        document.add_heading(section.heading, level=1)
        document.add_paragraph(section.text)
        pages = _source_pages(section.evidence_ids, evidence_pages)
        document.add_paragraph(f"Sources: pages {pages}", style="Caption")
    return _bounded(document.save)


def render_workbook(ir: XlsxArtifactIR, evidence_pages: dict[str, int]) -> bytes:
    workbook = Workbook()
    workbook.remove(workbook.active)
    for sheet in ir.sheets:
        worksheet = workbook.create_sheet(_safe_sheet_name(sheet.name))
        worksheet.append([_safe_cell(value) for value in sheet.columns] + ["Source pages"])
        for row in sheet.rows:
            pages = _source_pages(row.evidence_ids, evidence_pages)
            worksheet.append([_safe_cell(value) for value in row.cells] + [pages])
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for column_cells in worksheet.columns:
            width = min(60, max(12, max(len(str(cell.value or "")) for cell in column_cells) + 2))
            worksheet.column_dimensions[column_cells[0].column_letter].width = width
    output = BytesIO()
    workbook.save(output)
    return _check_size(output.getvalue())


def render_presentation(ir: PptxArtifactIR, evidence_pages: dict[str, int]) -> bytes:
    presentation = Presentation()
    title_layout = presentation.slide_layouts[0]
    title_slide = presentation.slides.add_slide(title_layout)
    title_slide.shapes.title.text = ir.title
    if len(title_slide.placeholders) > 1:
        title_slide.placeholders[1].text = "Source-grounded document briefing"
    layout = presentation.slide_layouts[1]
    for item in ir.slides:
        slide = presentation.slides.add_slide(layout)
        slide.shapes.title.text = item.title
        body = slide.placeholders[1].text_frame
        body.clear()
        for index, bullet in enumerate(item.bullets):
            paragraph = body.paragraphs[0] if index == 0 else body.add_paragraph()
            paragraph.text = (
                f"{bullet.text}  [pages {_source_pages(bullet.evidence_ids, evidence_pages)}]"
            )
            paragraph.font.size = Pt(22)
    output = BytesIO()
    presentation.save(output)
    return _check_size(output.getvalue())


def _bounded(save) -> bytes:
    output = BytesIO()
    save(output)
    return _check_size(output.getvalue())


def validate_rendered(data: bytes, extension: str) -> None:
    """Reopen the generated OOXML package and validate its basic structure."""
    try:
        source = BytesIO(data)
        if extension == "docx":
            parsed = Document(source)
            if not parsed.paragraphs:
                raise ValueError("empty document")
        elif extension == "xlsx":
            workbook = load_workbook(source, read_only=True, data_only=False)
            try:
                if not workbook.sheetnames:
                    raise ValueError("empty workbook")
            finally:
                workbook.close()
        elif extension == "pptx":
            presentation = Presentation(source)
            if not presentation.slides:
                raise ValueError("empty presentation")
        elif extension == "pdf":
            if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
                raise ValueError("invalid PDF structure")
        else:
            raise ValueError("unsupported format")
    except Exception as exc:
        raise ValueError("rendered artifact failed structural validation") from exc


def _source_pages(evidence_ids: list[str], pages: dict[str, int]) -> str:
    return ", ".join(str(pages[evidence_id]) for evidence_id in dict.fromkeys(evidence_ids))


def _safe_sheet_name(name: str) -> str:
    safe = "".join("_" if character in "[]:*?/\\" else character for character in name)[:31]
    return safe or "Sheet"


def _safe_cell(value: str) -> str:
    """Keep generated text literal; never create executable spreadsheet formulas."""
    if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _check_size(data: bytes) -> bytes:
    if not data or len(data) > MAX_ARTIFACT_BYTES:
        raise ValueError("artifact exceeds the configured output limit")
    return data
