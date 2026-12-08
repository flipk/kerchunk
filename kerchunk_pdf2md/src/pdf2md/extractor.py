"""Phase 1: CPU-only PDF extraction, layout triage, table conversion, and figure rendering."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import pymupdf
import pdfplumber

logger = logging.getLogger(__name__)

TriageKind = Literal["text_only", "hybrid_figures", "full_page_vlm"]
WorkItemKind = Literal["figure", "full_page"]

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:(?:page\s*)?(?:[a-z]-)?\d+(?:-\d+)?(?:\s*(?:/|of)\s*\d+)?|[ivxlcdm]{1,6})\s*$",
    re.IGNORECASE,
)
_DIGITS_RE = re.compile(r"\d+")
_SECTION_PAGE_RE = re.compile(r"\b(?:[a-z]|\d+)-\d+\b", re.IGNORECASE)
_EDGE_ROMAN_RE = re.compile(r"^(?:[ivxlcdm]{1,6})\s+|\s+(?:[ivxlcdm]{1,6})$", re.IGNORECASE)
_CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.?)\s+[\w.\-]+[:.\s]", re.IGNORECASE)
_TOC_LEADER_RE = re.compile(r"\.{3,}")
_CHAPTER_HEADING_RE = re.compile(r"^(?:CHAPTER\s+\d+|APPENDIX\s+[A-Z])(?:\b.*)?$", re.IGNORECASE)
_SUBSEC_2_RE = re.compile(r"^(?:\d+|[A-Z])\.\d+\s+\S")
_SUBSEC_3_RE = re.compile(r"^(?:\d+|[A-Z])\.\d+\.\d+\s+\S")
_SUBSEC_4_RE = re.compile(r"^(?:\d+|[A-Z])\.\d+\.\d+\.\d+\s+\S")
_NUMBERED_LIST_RE = re.compile(r"^\d+\.\s+\S")
_BULLET_LIST_RE = re.compile(r"^[•●▪▫◦]\s+\S")
_MD_CONTROL_LEADING_RE = re.compile(r"^([#>]|[-*+](?=\s))")
_METADATA_LINE_RE = re.compile(r"^(?:Address\s+offset|Reset\s+value|Offset)\s*:", re.IGNORECASE)
_NON_HEADING_LABELS = frozenset(
    {"NOTE", "NOTES", "WARNING", "CAUTION", "IMPORTANT", "TABLE", "PAGE", "FIGURE", "EXAMPLE", "EXAMPLES"}
)


@dataclass(frozen=True, slots=True)
class VLMWorkItem:
    """A cropped figure or full page queued for Phase 2 VLM transcription."""

    item_id: str
    kind: WorkItemKind
    page_num: int
    bbox: tuple[float, float, float, float]
    image_path: Path
    caption: str | None = None
    section_heading: str | None = None
    surrounding_text: str = ""
    reason: str = "figure"
    fallback_markdown: str | None = None


@dataclass(slots=True)
class PageExtraction:
    """Phase 1 extraction result for a single PDF page."""

    page_num: int
    triage: TriageKind
    markdown: str
    vlm_items: list[VLMWorkItem] = field(default_factory=list)
    table_count: int = 0
    escalation_reason: str | None = None


@dataclass(slots=True)
class DocumentExtraction:
    """Phase 1 extraction result for an entire PDF (or selected page range)."""

    pdf_path: Path
    total_pages: int
    processed_pages: list[int]
    pages: list[PageExtraction]
    vlm_items: list[VLMWorkItem]

    def combined_markdown(self) -> str:
        """Join extracted page markdown in order."""
        parts = [p.markdown.strip() for p in self.pages if p.markdown.strip()]
        return "\n\n".join(parts) + ("\n" if parts else "")


def parse_page_range(
    total_pages: int,
    *,
    max_pages: int | None = None,
    page_range: str | None = None,
) -> list[int]:
    """Return sorted 1-based page numbers to process."""
    if total_pages <= 0:
        return []

    start, end = 1, total_pages
    if page_range:
        match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", page_range)
        if not match:
            raise ValueError(f"Invalid --page-range {page_range!r}; expected START-END (e.g. 1-15)")
        start, end = int(match.group(1)), int(match.group(2))
        if start < 1 or end < start:
            raise ValueError(f"Invalid --page-range {page_range!r}: START must be >= 1 and <= END")
        end = min(end, total_pages)

    pages = list(range(start, end + 1))
    if max_pages is not None:
        if max_pages < 1:
            raise ValueError("--max-pages must be >= 1")
        pages = pages[:max_pages]
    return pages


def _normalize_header_footer(text: str) -> str:
    collapsed = " ".join(text.split())
    normalized = _SECTION_PAGE_RE.sub("#", collapsed)
    normalized = _DIGITS_RE.sub("#", normalized)
    normalized = _EDGE_ROMAN_RE.sub(" # ", normalized)
    return " ".join(normalized.split()).strip().lower()


def _build_toc_map(doc: pymupdf.Document) -> dict[int, list[tuple[int, str]]]:
    toc_map: dict[int, list[tuple[int, str]]] = {}
    for entry in doc.get_toc(simple=True):
        if len(entry) >= 3:
            level, title, page_num = int(entry[0]), str(entry[1]).strip(), int(entry[2])
            if title and page_num >= 1:
                toc_map.setdefault(page_num, []).append((max(1, min(level, 6)), title))
    return toc_map


def _compute_body_font_size(doc: pymupdf.Document, page_nums: list[int]) -> float:
    size_counts: Counter[float] = Counter()
    sample_pages = page_nums[: min(len(page_nums), 30)]
    for page_num in sample_pages:
        page = doc[page_num - 1]
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        size = round(float(span.get("size", 10.0)), 1)
                        size_counts[size] += len(text)
    if not size_counts:
        return 10.0
    return size_counts.most_common(1)[0][0]


def _detect_repeating_headers_footers(
    doc: pymupdf.Document, page_nums: list[int]
) -> tuple[set[str], set[str]]:
    if len(page_nums) < 3:
        return set(), set()

    header_counts: Counter[str] = Counter()
    footer_counts: Counter[str] = Counter()

    for page_num in page_nums:
        page = doc[page_num - 1]
        height = page.rect.height
        if height <= 0:
            continue
        top_cut = height * 0.10
        bot_cut = height * 0.90

        seen_top: set[str] = set()
        seen_bot: set[str] = set()
        for block in page.get_text("blocks"):
            if len(block) < 5 or block[6] != 0:
                continue
            y0, y1, text = float(block[1]), float(block[3]), str(block[4]).strip()
            if not text:
                continue
            norm = _normalize_header_footer(text)
            if not norm:
                continue
            if y1 <= top_cut:
                seen_top.add(norm)
            elif y0 >= bot_cut:
                seen_bot.add(norm)

        header_counts.update(seen_top)
        footer_counts.update(seen_bot)

    threshold = max(3, int(len(page_nums) * 0.4))
    headers = {k for k, v in header_counts.items() if v >= threshold}
    footers = {k for k, v in footer_counts.items() if v >= threshold}
    return headers, footers


def _detect_decorative_image_hashes(doc: pymupdf.Document, page_nums: list[int]) -> set[str]:
    if len(page_nums) <= 3:
        return set()

    hash_pages: dict[str, set[int]] = {}
    for page_num in page_nums:
        page = doc[page_num - 1]
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                base = doc.extract_image(xref)
                img_bytes = base.get("image")
            except Exception:
                continue
            if not img_bytes:
                continue
            digest = hashlib.sha256(img_bytes).hexdigest()
            hash_pages.setdefault(digest, set()).add(page_num)

    return {digest for digest, pages in hash_pages.items() if len(pages) > 3}


def _rect_intersects(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float], margin: float = 0.0
) -> bool:
    return not (
        a[2] + margin < b[0]
        or b[2] + margin < a[0]
        or a[3] + margin < b[1]
        or b[3] + margin < a[1]
    )


def _rect_union(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _rect_area(r: tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    text = " ".join(str(cell).splitlines()).strip()
    return text.replace("|", "\\|")


def _table_to_gfm(rows: list[list[str | None]]) -> str:
    cleaned = [[_clean_cell(c) for c in row] for row in rows if row and any(c for c in row)]
    if not cleaned:
        return ""
    col_count = max(len(r) for r in cleaned)
    normalized = [r + [""] * (col_count - len(r)) for r in cleaned]
    header = normalized[0]
    sep = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _is_complex_table(rows: list[list[str | None]]) -> bool:
    non_empty_rows = [r for r in rows if r and any(c and str(c).strip() for c in r)]
    if not non_empty_rows:
        return False
    col_count = max(len(r) for r in non_empty_rows)
    # 16+ columns is typically a register bitfield slice diagram (e.g. bits 31..0 or 15..0)
    if col_count >= 16:
        return True
    total_cells = col_count * len(non_empty_rows)
    empty_cells = sum(
        1 for r in non_empty_rows for c in (r + [None] * (col_count - len(r))) if not (c and str(c).strip())
    )
    if total_cells >= 20 and (empty_cells / total_cells) > 0.45:
        return True
    return False


def _extract_tables_pdfplumber(
    plumber_page: pdfplumber.page.Page,
) -> list[tuple[tuple[float, float, float, float], str, bool]]:
    tables = plumber_page.find_tables()
    extracted: list[tuple[tuple[float, float, float, float], str, bool]] = []
    for tbl in tables:
        rows = tbl.extract()
        if not rows:
            continue
        is_complex = _is_complex_table(rows)
        gfm = _table_to_gfm(rows)
        if gfm or is_complex:
            bbox = tuple(float(v) for v in tbl.bbox)
            extracted.append((bbox, gfm, is_complex))  # type: ignore[arg-type]
    return extracted


def _cluster_vector_drawings(
    page: pymupdf.Page,
    table_bboxes: list[tuple[float, float, float, float]],
    *,
    merge_margin: float = 12.0,
) -> list[tuple[float, float, float, float]]:
    page_rect = page.rect
    page_area = max(1.0, page_rect.width * page_rect.height)
    rects: list[tuple[float, float, float, float]] = []

    for drawing in page.get_drawings():
        r = drawing.get("rect")
        if r is None:
            continue
        bbox = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        # Skip hairline horizontal/vertical rules or full-page borders
        if (w < 2.0 and h < 2.0) or (w > page_rect.width * 0.95 and h > page_rect.height * 0.95):
            continue
        if any(_rect_intersects(bbox, tb, margin=4.0) for tb in table_bboxes):
            continue
        rects.append(bbox)

    if not rects:
        return []

    # Greedy iterative clustering of overlapping/nearby drawing bboxes
    clusters: list[tuple[float, float, float, float]] = []
    for rect in rects:
        merged = False
        for i, existing in enumerate(clusters):
            if _rect_intersects(existing, rect, margin=merge_margin):
                clusters[i] = _rect_union(existing, rect)
                merged = True
                break
        if not merged:
            clusters.append(rect)

    # Second pass to merge clusters that became adjacent after expansion
    changed = True
    while changed:
        changed = False
        next_clusters: list[tuple[float, float, float, float]] = []
        for c in clusters:
            merged = False
            for i, existing in enumerate(next_clusters):
                if _rect_intersects(existing, c, margin=merge_margin):
                    next_clusters[i] = _rect_union(existing, c)
                    merged = True
                    changed = True
                    break
            if not merged:
                next_clusters.append(c)
        clusters = next_clusters

    # Filter out small decorative clusters (< 40pt x 40pt ~ 120px @ 216dpi, or < 2% page area)
    retained: list[tuple[float, float, float, float]] = []
    for c in clusters:
        w, h = c[2] - c[0], c[3] - c[1]
        if w >= 40.0 and h >= 40.0 and (_rect_area(c) / page_area) >= 0.02:
            retained.append(c)
    return retained


def _render_region_png(
    page: pymupdf.Page,
    bbox: tuple[float, float, float, float],
    render_dir: Path,
    *,
    max_image_dim: int = 2048,
    zoom: float = 3.5,
    padding: tuple[float, float, float, float] = (6.0, 6.0, 6.0, 6.0),
) -> tuple[str, Path]:
    render_dir.mkdir(parents=True, exist_ok=True)
    pad_l, pad_t, pad_r, pad_b = padding
    clip = pymupdf.Rect(bbox) + (-pad_l, -pad_t, pad_r, pad_b)
    clip = clip & page.rect

    width_px = clip.width * zoom
    height_px = clip.height * zoom
    max_side = max(width_px, height_px, 1.0)
    effective_zoom = zoom if max_side <= max_image_dim else zoom * (max_image_dim / max_side)

    pix = page.get_pixmap(matrix=pymupdf.Matrix(effective_zoom, effective_zoom), clip=clip, alpha=False)
    png_bytes = pix.tobytes("png")
    digest = hashlib.sha256(png_bytes).hexdigest()[:16]
    out_path = render_dir / f"{digest}.png"
    if not out_path.exists():
        out_path.write_bytes(png_bytes)
    return digest, out_path


def _has_garbled_encoding(text: str) -> bool:
    if len(text) < 50:
        return False
    bad = sum(1 for ch in text if ch == "\ufffd" or 0xE000 <= ord(ch) <= 0xF8FF)
    return (bad / len(text)) > 0.10


_BIT_HEADER_RE = re.compile(r"^(?:\d{1,2}\s+){3,}\d{1,2}$")


def _expand_complex_table_bbox(
    bbox: tuple[float, float, float, float],
    text_blocks: list[tuple[tuple[float, float, float, float], str]],
) -> tuple[float, float, float, float]:
    """Include an immediately-adjacent bit-number header row above a register table."""
    expanded = bbox
    for tb_bbox, text in text_blocks:
        cleaned = " ".join(text.split())
        if not _BIT_HEADER_RE.match(cleaned):
            continue
        gap = bbox[1] - tb_bbox[3]
        if -4.0 <= gap <= 24.0 and tb_bbox[2] > bbox[0] and tb_bbox[0] < bbox[2]:
            expanded = _rect_union(expanded, tb_bbox)
    return expanded


_BIT_HEADER_LINE_RE = re.compile(r"^\s*\d+(?:\s+\d+){3,}\s*$")


def _find_local_context(
    bbox: tuple[float, float, float, float],
    text_blocks: list[tuple[tuple[float, float, float, float], str]],
    default_heading: str | None,
    *,
    max_chars: int = 300,
) -> tuple[str | None, str]:
    """Return (nearest_heading, local_context) immediately above bbox, stopping at the nearest heading."""
    above = [
        (tb_bbox, text)
        for tb_bbox, text in text_blocks
        if tb_bbox[3] <= bbox[1] + 6.0
    ]
    above.sort(key=lambda item: (item[0][1], item[0][0]))

    heading = default_heading
    selected: list[str] = []
    for _, text in reversed(above):
        lines = [
            line for line in text.splitlines()
            if not _BIT_HEADER_LINE_RE.match(line)
        ]
        stripped = "\n".join(lines).strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            selected.append(stripped)
            break
        selected.append(stripped)
        if sum(len(s) for s in selected) >= max_chars:
            break

    selected.reverse()
    context = " ".join(" ".join(s.split()) for s in selected)[-max_chars:]
    return heading, context


def _find_nearby_caption(
    bbox: tuple[float, float, float, float],
    text_blocks: list[tuple[tuple[float, float, float, float], str]],
) -> str | None:
    best_caption: str | None = None
    best_dist = 80.0
    for tb, text in text_blocks:
        first_line = text.splitlines()[0].strip() if text else ""
        if not _CAPTION_RE.match(first_line):
            continue
        # Caption usually directly below or above the figure
        if tb[1] >= bbox[3] - 10.0:
            dist = tb[1] - bbox[3]
        elif bbox[1] >= tb[3] - 10.0:
            dist = bbox[1] - tb[3]
        else:
            continue
        if 0.0 <= dist < best_dist:
            best_dist = dist
            best_caption = first_line
    return best_caption


@dataclass(slots=True)
class _VisualRow:
    """A single visual line assembled from one or more horizontally aligned PyMuPDF lines."""

    x0: float
    y0: float
    x1: float
    y1: float
    cells: list[tuple[float, float, str]]
    max_size: float
    is_bold: bool

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def text(self) -> str:
        return " ".join(c[2] for c in self.cells)

    def has_column_gap(self, body_font_size: float) -> bool:
        if len(self.cells) < 2:
            return False
        min_gap = max(12.0, body_font_size * 1.2)
        return any((self.cells[i + 1][0] - self.cells[i][1]) >= min_gap for i in range(len(self.cells) - 1))


def _escape_markdown_line(text: str) -> str:
    """Escape leading Markdown control characters in non-heading body text."""
    return _MD_CONTROL_LEADING_RE.sub(r"\\\1", text)


def _detect_heading_level(
    text: str,
    *,
    max_size: float,
    is_bold: bool,
    body_font_size: float,
    toc_lookup: dict[str, int],
    line_count: int = 1,
) -> int | None:
    """Determine Markdown heading level (1..4) from TOC, font size, or bold structural patterns."""
    if _TOC_LEADER_RE.search(text) or _METADATA_LINE_RE.match(text.strip()):
        return None

    toc_level = toc_lookup.get(text.lower())
    if toc_level is not None:
        return toc_level

    if len(text) > 140 or line_count > 2:
        return None

    if max_size >= body_font_size * 1.45:
        return 1
    if max_size >= body_font_size * 1.25:
        return 2
    if max_size >= body_font_size * 1.12 and is_bold:
        return 3

    if is_bold:
        if _CHAPTER_HEADING_RE.match(text):
            return 1
        if _SUBSEC_4_RE.match(text):
            return 4
        if _SUBSEC_3_RE.match(text):
            return 3
        if _SUBSEC_2_RE.match(text):
            return 2
        alpha_count = sum(1 for ch in text if ch.isalpha())
        if (
            len(text) <= 80
            and alpha_count >= 3
            and text == text.upper()
            and not text.endswith(".")
            and text.strip() not in _NON_HEADING_LABELS
        ):
            return 2

    return None


def _group_block_visual_rows(block: dict, body_font_size: float) -> list[_VisualRow]:
    """Group PyMuPDF lines sharing the same baseline into visual rows."""
    raw_lines: list[tuple[tuple[float, float, float, float], str, float, bool]] = []
    for line in block.get("lines", []):
        span_texts: list[str] = []
        max_size = 0.0
        bold_chars = 0
        total_chars = 0
        for span in line.get("spans", []):
            t = span.get("text", "")
            stripped = t.strip()
            if stripped:
                size = float(span.get("size", body_font_size))
                if size > max_size:
                    max_size = size
                flags = int(span.get("flags", 0))
                font_name = str(span.get("font", "")).lower()
                total_chars += len(stripped)
                if (flags & 16) or "bold" in font_name:
                    bold_chars += len(stripped)
            span_texts.append(t)
        joined = "".join(span_texts).strip()
        if not joined:
            continue
        lb = tuple(float(v) for v in line["bbox"])
        line_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.8
        raw_lines.append((lb, joined, max_size or body_font_size, line_bold))  # type: ignore[arg-type]

    if not raw_lines:
        return []

    raw_lines.sort(key=lambda item: (round(item[0][1], 1), round(item[0][0], 1)))
    y_tol = max(3.0, body_font_size * 0.35)

    rows: list[_VisualRow] = []
    for lb, text, max_size, is_bold in raw_lines:
        if rows and abs(lb[1] - rows[-1].y0) <= y_tol:
            row = rows[-1]
            row.x0 = min(row.x0, lb[0])
            row.y0 = min(row.y0, lb[1])
            row.x1 = max(row.x1, lb[2])
            row.y1 = max(row.y1, lb[3])
            row.cells.append((lb[0], lb[2], text))
            row.cells.sort(key=lambda c: c[0])
            row.max_size = max(row.max_size, max_size)
            row.is_bold = row.is_bold and is_bold
        else:
            rows.append(
                _VisualRow(
                    x0=lb[0],
                    y0=lb[1],
                    x1=lb[2],
                    y1=lb[3],
                    cells=[(lb[0], lb[2], text)],
                    max_size=max_size,
                    is_bold=is_bold,
                )
            )
    return rows


def _format_body_row(text: str) -> str:
    if _BULLET_LIST_RE.match(text):
        return "- " + text[1:].lstrip()
    if _NUMBERED_LIST_RE.match(text):
        return text
    return _escape_markdown_line(text)


def _extract_page_text_blocks(
    page: pymupdf.Page,
    *,
    headers: set[str],
    footers: set[str],
    table_bboxes: list[tuple[float, float, float, float]],
    body_font_size: float,
    toc_titles: list[tuple[int, str]],
) -> tuple[list[tuple[tuple[float, float, float, float], str]], str | None]:
    height = page.rect.height
    width = page.rect.width
    top_cut = height * 0.10
    bot_cut = height * 0.90
    toc_lookup = {title.lower(): level for level, title in toc_titles}

    results: list[tuple[tuple[float, float, float, float], str]] = []
    last_heading: str | None = None

    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = tuple(float(v) for v in block["bbox"])
        if any(_rect_intersects(bbox, tb, margin=2.0) for tb in table_bboxes):  # type: ignore[arg-type]
            continue

        rows = _group_block_visual_rows(block, body_font_size)
        if not rows:
            continue

        raw_block_text = "\n".join(r.text for r in rows).strip()
        if not raw_block_text:
            continue

        norm = _normalize_header_footer(raw_block_text)
        if bbox[3] <= top_cut and (norm in headers or _PAGE_NUM_RE.match(raw_block_text)):
            continue
        if bbox[1] >= bot_cut and (norm in footers or _PAGE_NUM_RE.match(raw_block_text)):
            continue

        # Estimate right margin for hard line-break detection
        right_margin = max(max(r.x1 for r in rows), width * 0.80)
        para_gap = body_font_size * 1.6

        # Split rows into paragraph/heading segments separated by blank lines or heading transitions
        segments: list[list[_VisualRow]] = [[rows[0]]]
        for prev, curr in zip(rows, rows[1:]):
            prev_heading = _detect_heading_level(
                prev.text,
                max_size=prev.max_size,
                is_bold=prev.is_bold,
                body_font_size=body_font_size,
                toc_lookup=toc_lookup,
            )
            curr_heading = _detect_heading_level(
                curr.text,
                max_size=curr.max_size,
                is_bold=curr.is_bold,
                body_font_size=body_font_size,
                toc_lookup=toc_lookup,
            )
            pitch = curr.y0 - prev.y0
            if (
                pitch > para_gap
                or prev.is_bold != curr.is_bold
                or prev_heading is not None
                or curr_heading is not None
            ):
                segments.append([curr])
            else:
                segments[-1].append(curr)

        for seg in segments:
            seg_bbox = (
                min(r.x0 for r in seg),
                min(r.y0 for r in seg),
                max(r.x1 for r in seg),
                max(r.y1 for r in seg),
            )
            seg_text = " ".join(r.text for r in seg)
            seg_max_size = max(r.max_size for r in seg)
            seg_is_bold = all(r.is_bold for r in seg)

            heading_level = _detect_heading_level(
                seg_text,
                max_size=seg_max_size,
                is_bold=seg_is_bold,
                body_font_size=body_font_size,
                toc_lookup=toc_lookup,
                line_count=len(seg),
            )
            if heading_level is not None:
                formatted = f"{'#' * heading_level} {seg_text}"
                last_heading = seg_text
                results.append((seg_bbox, formatted))
                continue

            # Within a non-heading segment, preserve line breaks for list items, TOC lines,
            # multi-column key/value rows, and short hard-broken lines.
            out_lines: list[str] = [_format_body_row(seg[0].text)]
            for prev, curr in zip(seg, seg[1:]):
                curr_text = curr.text
                preserve_break = (
                    bool(_NUMBERED_LIST_RE.match(curr_text))
                    or bool(_BULLET_LIST_RE.match(curr_text))
                    or bool(_TOC_LEADER_RE.search(prev.text))
                    or bool(_TOC_LEADER_RE.search(curr_text))
                    or prev.has_column_gap(body_font_size)
                    or curr.has_column_gap(body_font_size)
                    or prev.x1 < (right_margin - body_font_size * 8.0)
                )
                if preserve_break:
                    out_lines.append(_format_body_row(curr_text))
                else:
                    out_lines[-1] = f"{out_lines[-1]} {curr_text}"

            results.append((seg_bbox, "\n".join(out_lines)))

    return results, last_heading


def extract_pdf(
    pdf_path: str | Path,
    *,
    mode: Literal["hybrid", "vlm-all", "text-only"] = "hybrid",
    max_pages: int | None = None,
    page_range: str | None = None,
    batch_size: int = 50,
    max_image_dim: int = 2048,
    render_dir: str | Path | None = None,
    on_page: Callable[[int, int], None] | None = None,
) -> DocumentExtraction:
    """Run Phase 1 CPU extraction and triage on a PDF document."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    resolved_render_dir = Path(render_dir) if render_dir else Path(".pdf2md_cache") / "renders" / path.stem

    doc = pymupdf.open(path)
    try:
        total_pages = len(doc)
        page_nums = parse_page_range(total_pages, max_pages=max_pages, page_range=page_range)
        toc_map = _build_toc_map(doc)
        body_font_size = _compute_body_font_size(doc, page_nums)
        headers, footers = _detect_repeating_headers_footers(doc, page_nums)
        decorative_hashes = _detect_decorative_image_hashes(doc, page_nums)

        all_pages: list[PageExtraction] = []
        all_vlm_items: list[VLMWorkItem] = []
        current_heading: str | None = None

        with pdfplumber.open(path) as plumber_doc:
            processed_so_far = 0
            total_to_process = len(page_nums)
            for batch_start in range(0, len(page_nums), max(1, batch_size)):
                batch = page_nums[batch_start : batch_start + max(1, batch_size)]
                for page_num in batch:
                    page = doc[page_num - 1]
                    plumber_page = plumber_doc.pages[page_num - 1]
                    page_area = max(1.0, page.rect.width * page.rect.height)

                    if mode == "vlm-all":
                        item_id, img_path = _render_region_png(
                            page,
                            (page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1),
                            resolved_render_dir,
                            max_image_dim=max_image_dim,
                        )
                        item = VLMWorkItem(
                            item_id=item_id,
                            kind="full_page",
                            page_num=page_num,
                            bbox=(page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1),
                            image_path=img_path,
                            section_heading=current_heading,
                            reason="vlm_all",
                        )
                        all_vlm_items.append(item)
                        all_pages.append(
                            PageExtraction(
                                page_num=page_num,
                                triage="full_page_vlm",
                                markdown=f"{{{{VLM_ITEM:{item_id}}}}}",
                                vlm_items=[item],
                                escalation_reason="vlm_all",
                            )
                        )
                        processed_so_far += 1
                        if on_page is not None:
                            on_page(processed_so_far, total_to_process)
                        continue

                    tables = _extract_tables_pdfplumber(plumber_page)
                    table_bboxes = [tb for tb, _, _ in tables]

                    text_blocks, page_heading = _extract_page_text_blocks(
                        page,
                        headers=headers,
                        footers=footers,
                        table_bboxes=table_bboxes,
                        body_font_size=body_font_size,
                        toc_titles=toc_map.get(page_num, []),
                    )
                    if page_heading:
                        current_heading = page_heading

                    plain_text = " ".join(t for _, t in text_blocks)

                    # Detect raster figures & vector diagrams
                    figure_regions: list[tuple[tuple[float, float, float, float], str]] = []
                    for img_info in page.get_images(full=True):
                        xref = img_info[0]
                        try:
                            base = doc.extract_image(xref)
                            img_bytes = base.get("image")
                            w_px, h_px = int(base.get("width", 0)), int(base.get("height", 0))
                        except Exception:
                            continue
                        if not img_bytes:
                            continue
                        digest = hashlib.sha256(img_bytes).hexdigest()
                        if digest in decorative_hashes:
                            continue
                        for rect in page.get_image_rects(xref):
                            bbox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
                            area_ratio = _rect_area(bbox) / page_area
                            caption = _find_nearby_caption(bbox, text_blocks)
                            if (w_px < 120 or h_px < 120 or area_ratio < 0.02) and not caption:
                                continue
                            figure_regions.append((bbox, "raster_figure"))

                    for vec_bbox in _cluster_vector_drawings(page, table_bboxes):
                        if not any(_rect_intersects(vec_bbox, fr, margin=6.0) for fr, _ in figure_regions):
                            figure_regions.append((vec_bbox, "vector_diagram"))

                    # Full-page escalation check (hybrid mode only)
                    if mode == "hybrid":
                        visual_coverage = sum(_rect_area(b) for b, _ in figure_regions) / page_area
                        escalation_reason: str | None = None
                        if len(plain_text) < 80 and visual_coverage >= 0.25:
                            escalation_reason = "scanned_or_diagram_page"
                        elif _has_garbled_encoding(plain_text):
                            escalation_reason = "garbled_encoding"

                        if escalation_reason is not None:
                            item_id, img_path = _render_region_png(
                                page,
                                (page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1),
                                resolved_render_dir,
                                max_image_dim=max_image_dim,
                            )
                            item = VLMWorkItem(
                                item_id=item_id,
                                kind="full_page",
                                page_num=page_num,
                                bbox=(page.rect.x0, page.rect.y0, page.rect.x1, page.rect.y1),
                                image_path=img_path,
                                section_heading=current_heading,
                                surrounding_text=plain_text[:400],
                                reason=escalation_reason,
                            )
                            all_vlm_items.append(item)
                            all_pages.append(
                                PageExtraction(
                                    page_num=page_num,
                                    triage="full_page_vlm",
                                    markdown=f"{{{{VLM_ITEM:{item_id}}}}}",
                                    vlm_items=[item],
                                    table_count=len(tables),
                                    escalation_reason=escalation_reason,
                                )
                            )
                            processed_so_far += 1
                            if on_page is not None:
                                on_page(processed_so_far, total_to_process)
                            continue

                    # Assemble reading-order blocks: text + tables + figure placeholders
                    elements: list[tuple[float, float, str]] = []
                    for bbox, text in text_blocks:
                        elements.append((bbox[1], bbox[0], text))
                    complex_table_regions: list[tuple[tuple[float, float, float, float], str, str | None]] = []
                    for bbox, gfm, is_complex in tables:
                        if mode == "hybrid" and is_complex:
                            crop_bbox = _expand_complex_table_bbox(bbox, text_blocks)
                            complex_table_regions.append((crop_bbox, "complex_table", gfm or None))
                        elif gfm:
                            elements.append((bbox[1], bbox[0], gfm))

                    page_vlm_items: list[VLMWorkItem] = []
                    if mode == "hybrid":
                        all_region_specs: list[tuple[tuple[float, float, float, float], str, str | None]] = [
                            (bbox, reason, None) for bbox, reason in figure_regions
                        ] + complex_table_regions
                        for bbox, reason, fallback_md in all_region_specs:
                            pad = (4.0, 2.0, 4.0, 1.5) if reason == "complex_table" else (6.0, 6.0, 6.0, 6.0)
                            item_id, img_path = _render_region_png(
                                page,
                                bbox,
                                resolved_render_dir,
                                max_image_dim=max_image_dim,
                                padding=pad,
                            )
                            caption = _find_nearby_caption(bbox, text_blocks)
                            local_heading, local_context = _find_local_context(
                                bbox, text_blocks, current_heading
                            )
                            item = VLMWorkItem(
                                item_id=item_id,
                                kind="figure",
                                page_num=page_num,
                                bbox=bbox,
                                image_path=img_path,
                                caption=caption,
                                section_heading=local_heading,
                                surrounding_text=local_context,
                                reason=reason,
                                fallback_markdown=fallback_md,
                            )
                            page_vlm_items.append(item)
                            all_vlm_items.append(item)
                            elements.append((bbox[1], bbox[0], f"{{{{VLM_ITEM:{item_id}}}}}"))

                    elements.sort(key=lambda e: (round(e[0], 1), round(e[1], 1)))
                    page_md = "\n\n".join(e[2] for e in elements)
                    triage: TriageKind = "hybrid_figures" if page_vlm_items else "text_only"

                    all_pages.append(
                        PageExtraction(
                            page_num=page_num,
                            triage=triage,
                            markdown=page_md,
                            vlm_items=page_vlm_items,
                            table_count=len(tables),
                        )
                    )
                    processed_so_far += 1
                    if on_page is not None:
                        on_page(processed_so_far, total_to_process)
    finally:
        doc.close()

    return DocumentExtraction(
        pdf_path=path,
        total_pages=total_pages,
        processed_pages=page_nums,
        pages=all_pages,
        vlm_items=all_vlm_items,
    )
