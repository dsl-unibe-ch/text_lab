"""Typed intermediate representation (IR) for the automatic OCR pipeline.

A light version of the structured-document IR: ``Document -> Page -> Region``.
Everything here is plain dataclasses that are JSON-serialisable, with no heavy
runtime dependencies (only ``pandas`` for table parsing). The PaddleOCR-VL
worker and the born-digital fast lane both produce ``Page`` objects through the
adapters below; the OCR service (for the web UI) and the batch exporter
consume the resulting ``Document``.

The IR is deliberately decoupled from any single engine: a region records
where it came from (``source``), how confident the layout/recognition step was
(``confidence``), and any later analysis as separate, provenance-preserving
annotations. OCR content is never rewritten by an enrichment model.
"""

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# ==========================================
#        REGION TYPE TAXONOMY
# ==========================================

TEXT = "text"
TITLE = "title"
TABLE = "table"
FIGURE = "figure"
FORMULA = "formula"
FOOTNOTE = "footnote"
HEADER = "header"
FOOTER = "footer"
SEAL = "seal"
CHECKBOX = "checkbox"
LIST = "list"
REFERENCE = "reference"
OTHER = "other"

#: Region types that carry an image crop rather than (or in addition to) text.
ASSET_TYPES = {FIGURE, SEAL, CHECKBOX}

#: Maps a raw PaddleOCR-VL / PP-DocLayoutV3 ``block_label`` to an IR region
#: type. Unknown labels fall back to :data:`OTHER` while keeping their text
#: content.
_LABEL_TO_TYPE = {
    # plain text-ish blocks
    "text": TEXT,
    "content": TEXT,
    "plain_text": TEXT,
    "number": TEXT,
    "aside_text": TEXT,
    "algorithm": TEXT,
    "formula_number": TEXT,
    # titles / captions
    "title": TITLE,
    "doc_title": TITLE,
    "paragraph_title": TITLE,
    "abstract": TITLE,
    "figure_title": TITLE,
    "chart_title": TITLE,
    "table_title": TITLE,
    "figure_caption": TITLE,
    "table_caption": TITLE,
    # tables
    "table": TABLE,
    # figures / images / charts / stamps
    "figure": FIGURE,
    "image": FIGURE,
    "chart": FIGURE,
    "header_image": FIGURE,
    "footer_image": FIGURE,
    "seal": SEAL,
    # formulas
    "formula": FORMULA,
    "interline_equation": FORMULA,
    "equation": FORMULA,
    # structure
    "header": HEADER,
    "footer": FOOTER,
    "footnote": FOOTNOTE,
    "vision_footnote": FOOTNOTE,
    "reference": REFERENCE,
    "reference_content": REFERENCE,
    "list": LIST,
    # markup
    "checkbox": CHECKBOX,
    "check_box": CHECKBOX,
}


def label_to_type(block_label: str | None) -> str:
    """Map a raw engine layout label to an IR region type."""
    if not block_label:
        return OTHER
    return _LABEL_TO_TYPE.get(str(block_label).strip().lower(), OTHER)


# ==========================================
#        TEXT HYGIENE
# ==========================================

#: Everything outside XML 1.0's ``Char`` production. Tab, newline and carriage
#: return are the only control characters a well-formed XML document may hold,
#: which makes this the exact set ``lxml`` — and so ``python-docx`` — rejects.
_XML_ILLEGAL = re.compile(
    "[^\u0009\u000a\u000d\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]"
)


def xml_safe(text: str) -> str:
    r"""Drop characters that cannot appear in an XML document.

    A PDF whose subsetted fonts carry a broken ``ToUnicode`` CMap leaks raw
    glyph indices into its text layer, so the born-digital lane really does
    hand us bytes like ``\x03``. They are not recoverable text — nothing maps
    them back to characters — and one of them anywhere in a document used to
    abort the whole ``.docx`` export with an lxml ``ValueError``. Scrubbing
    them where text enters the IR keeps every downstream format honest;
    already-clean text (the overwhelmingly common case) is returned unchanged.
    """
    if not text or not _XML_ILLEGAL.search(text):
        return text
    return _XML_ILLEGAL.sub("", text)


# ==========================================
#        DATACLASSES
# ==========================================


@dataclass
class Observation:
    """One engine's observation about a visual element."""

    source: str
    value: str
    method: str = ""
    score: float | None = None
    raw: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Return the observation as a JSON-serializable dictionary."""
        return {
            "source": self.source,
            "value": self.value,
            "method": self.method,
            "score": _num(self.score) if self.score is not None else None,
            "raw": self.raw,
        }


@dataclass
class VisualDescription:
    """Generated description of a figure/image, separate from printed text."""

    description: str
    visible_text: str = ""
    source: str = ""
    model: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the description as a JSON-serializable dictionary."""
        return {
            "description": self.description,
            "visible_text": self.visible_text,
            "source": self.source,
            "model": self.model,
            "warnings": list(self.warnings),
        }


@dataclass
class FormOption:
    """One labelled response option within a question or matrix row."""

    id: str
    label: str
    state: str = "unselected"  # selected|unselected|cancelled|ambiguous
    visual_mark: str = "none"  # none|x|tick|filled|scribbled|other|uncertain
    bbox: list[float] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    associated_text: str = ""  # respondent text linked to this marked choice
    evidence_crop_b64: str | None = (
        None  # runtime/bundle asset; omitted from JSON
    )

    def to_dict(self) -> dict[str, Any]:
        """Return the option as a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "label": self.label,
            "state": self.state,
            "visual_mark": self.visual_mark,
            "bbox": [_num(v) for v in self.bbox] if self.bbox else [],
            "observations": [o.to_dict() for o in self.observations],
            "warnings": list(self.warnings),
            "associated_text": self.associated_text,
        }


@dataclass
class FormRow:
    """A simple question row or one row of a response matrix."""

    id: str
    label: str = ""
    options: list[FormOption] = field(default_factory=list)
    status: str = "accepted"  # accepted|recovered|needs_review|failed
    review_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "label": self.label,
            "options": [o.to_dict() for o in self.options],
            "status": self.status,
            "review_reasons": list(self.review_reasons),
            "warnings": list(self.warnings),
        }


@dataclass
class FormGroup:
    """A question's answer, possibly spanning several regions."""

    id: str
    bbox: list[float] = field(default_factory=list)
    question_text: str = ""
    question_type: str = "unknown"  # single|multiple|rating|matrix|unknown
    selection_rule: str = "zero_or_more"
    rows: list[FormRow] = field(default_factory=list)
    status: str = "accepted"
    review_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    parent_question_id: str = ""
    condition_text: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    #: Regions this group stands in for when the document is rendered: the
    #: printed grid a matrix was read off says nothing the answers below do
    #: not, and its OCR cells are empty. Producers that would lose printed text
    #: by replacing a region leave it out, and the region is kept as well.
    covered_region_ids: list[str] = field(default_factory=list)
    source_crop_b64: str | None = (
        None  # runtime/bundle asset; omitted from JSON
    )

    def to_dict(self) -> dict[str, Any]:
        """Return the group as a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "bbox": [_num(v) for v in self.bbox] if self.bbox else [],
            "question_text": self.question_text,
            "question_type": self.question_type,
            "selection_rule": self.selection_rule,
            "rows": [r.to_dict() for r in self.rows],
            "status": self.status,
            "review_reasons": list(self.review_reasons),
            "warnings": list(self.warnings),
            "parent_question_id": self.parent_question_id,
            "condition_text": self.condition_text,
            "provenance": dict(self.provenance),
            "covered_region_ids": list(self.covered_region_ids),
        }


@dataclass
class Region:
    """A single laid-out block on a page."""

    id: str
    type: str
    bbox: list[
        float
    ]  # [x1, y1, x2, y2] in the coordinate space of Page.image_b64
    reading_order: int
    content: dict[str, str] = field(
        default_factory=dict
    )  # {"text"|"html"|"latex"|"markdown": ...}
    confidence: dict[str, float | None] = field(
        default_factory=dict
    )  # {"layout":.., "ocr":..}
    asset: dict[str, str] | None = (
        None  # {"b64":.., "ext":"png", "filename":..}
    )
    source: str = "paddleocr-vl-1.6"
    warnings: list[str] = field(default_factory=list)
    markup: dict[str, Any] | None = (
        None  # {"state":.., "method":.., "score":..} for CHECKBOX
    )
    visual_description: VisualDescription | None = None

    def __post_init__(self) -> None:
        """Make the content XML-safe, for the Word export."""
        # Every adapter funnels its recognised text through ``content``, so
        # this is the one place that has to hold the XML-safety guarantee the
        # .docx exporter depends on.
        for key, value in self.content.items():
            if isinstance(value, str):
                self.content[key] = xml_safe(value)

    # -- convenience accessors
    # -------------------------------------------------
    @property
    def text(self) -> str:
        """The region's text: plain text, else Markdown, else empty."""
        return (
            self.content.get("text")
            or self.content.get("markdown")
            or self.content.get("html")
            or self.content.get("latex")
            or ""
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the region as a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "type": self.type,
            "bbox": [_num(v) for v in self.bbox] if self.bbox else [],
            "reading_order": self.reading_order,
            "content": self.content,
            "confidence": self.confidence,
            "asset": self.asset,
            "source": self.source,
            "warnings": self.warnings,
            "markup": self.markup,
            "visual_description": (
                self.visual_description.to_dict()
                if self.visual_description
                else None
            ),
        }


@dataclass
class Page:
    """One page of a document: its regions, preview and form responses.

    Region boxes are in the coordinates of the page preview (``image_b64``).
    """

    page_number: int
    regions: list[Region] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    image_b64: str | None = (
        None  # rendered page raster (PNG) for the layout preview
    )
    #: Pixel ``(width, height)`` of that preview. Region boxes are scaled to
    #: it, so a consumer that drops the raster to save memory can record the
    #: size here and still place a box on the page.
    preview_size: tuple[int, int] | None = None
    source: str = "paddleocr-vl-1.6"
    markdown: str | None = None  # engine-native markdown, if any
    form_groups: list[FormGroup] = field(default_factory=list)
    #: Invisible-PDF-layer entries in raster pixels, from
    #: :mod:`searchable_pdf`. Transient: valid only while that raster exists.
    text_layer: list[dict[str, Any]] | None = None
    #: Pixel ``(width, height)`` of that raster, so the PDF writer derives the
    #: pixel->point scale from geometry rather than an assumed DPI. Transient.
    raster_size: tuple[int, int] | None = None
    #: Engine that supplied the geometry, kept for the citable summary.
    text_layer_engine: str = ""

    def __post_init__(self) -> None:
        """Make the engine's Markdown XML-safe, like the regions' content."""
        # The engine-native markdown is a second, independent copy of the page
        # text, so it needs the same guarantee the regions get.
        if self.markdown:
            self.markdown = xml_safe(self.markdown)

    def ordered_regions(self) -> list[Region]:
        """Return the regions in reading order."""
        return sorted(self.regions, key=lambda r: (r.reading_order, r.id))

    def to_dict(self) -> dict[str, Any]:
        """Return the page as a JSON-serializable dictionary."""
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "source": self.source,
            "regions": [r.to_dict() for r in self.regions],
            "form_groups": [g.to_dict() for g in self.form_groups],
            # image_b64 / markdown / text_layer excluded to keep the JSON
            # compact; assets and the searchable PDF are exported separately.
        }


@dataclass
class Document:
    """A recognized document: its pages, the searchable PDF and provenance."""

    pages: list[Page] = field(default_factory=list)
    source_name: str = ""
    #: Original pages plus an invisible text layer, when requested. Bytes, so
    #: not part of :meth:`to_dict`.
    searchable_pdf: bytes | None = None
    #: Tools not inferable from the regions, e.g. ``{"text_layer":
    #: "Tesseract"}``; merged in by :func:`model_provenance`.
    extra_tools: dict[str, str] = field(default_factory=dict)

    def all_regions(self):
        """Yield ``(page, region)`` for every region, in reading order."""
        for page in self.pages:
            for region in page.ordered_regions():
                yield page, region

    def to_dict(self) -> dict[str, Any]:
        """Return the document as a JSON-serializable dictionary."""
        return {
            "source_name": self.source_name,
            "n_pages": len(self.pages),
            "models": model_provenance(self),
            "pages": [p.to_dict() for p in self.pages],
        }


def _num(value):
    try:
        f = float(value)
        return int(f) if f.is_integer() else round(f, 2)
    except (TypeError, ValueError):
        return value


# ==========================================
#        PADDLEOCR-VL ADAPTER
# ==========================================


def _as_bbox(raw) -> list[float]:
    """Normalise a bbox/coordinate into [x1, y1, x2, y2]."""
    if raw is None:
        return []
    try:
        flat = []
        for v in raw:
            if isinstance(v, list | tuple):
                flat.extend(v)
            else:
                flat.append(v)
        nums = [float(x) for x in flat]
    except (TypeError, ValueError):
        return []
    if len(nums) == 4:
        x1, y1, x2, y2 = nums
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    if len(nums) >= 8:
        xs = nums[0::2]
        ys = nums[1::2]
        return [min(xs), min(ys), max(xs), max(ys)]
    return nums


def _iou(a: list[float], b: list[float]) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _match_layout_score(
    bbox: list[float], layout_boxes: list[dict]
) -> float | None:
    """Best-overlap layout confidence for a parsing block."""
    best_score = None
    best_iou = 0.0
    for box in layout_boxes or []:
        coord = _as_bbox(box.get("coordinate") or box.get("bbox"))
        iou = _iou(bbox, coord)
        if iou > best_iou:
            best_iou = iou
            score = box.get("score")
            best_score = float(score) if score is not None else None
    return best_score if best_iou >= 0.3 else None


def from_paddle_vl(page_json: dict[str, Any]) -> Page:
    """Build a :class:`Page` from one page of PaddleOCR-VL worker output.

    Expected (best-effort) ``page_json`` keys::

        page_number, width, height, image_b64, markdown,
        parsing_res_list: [{block_label, block_content, block_bbox,
                            block_order}],
        layout_det_res:   [{label, score, coordinate}],
        assets:           {"<index>": {"b64":.., "ext":"png"}}
    """
    page = Page(
        page_number=int(
            page_json.get("page_number") or page_json.get("page") or 1
        ),
        width=page_json.get("width"),
        height=page_json.get("height"),
        image_b64=page_json.get("image_b64"),
        source="paddleocr-vl-1.6",
        markdown=page_json.get("markdown"),
    )

    layout_boxes = page_json.get("layout_det_res") or []
    assets = page_json.get("assets") or {}
    blocks = page_json.get("parsing_res_list") or []

    for idx, block in enumerate(blocks):
        label = block.get("block_label") or block.get("label")
        rtype = label_to_type(label)
        bbox = _as_bbox(block.get("block_bbox") or block.get("bbox"))
        raw_content = block.get("block_content")
        if raw_content is None:
            raw_content = block.get("content", "")
        content_str = "" if raw_content is None else str(raw_content)

        content: dict[str, str] = {}
        if rtype == TABLE:
            content["html"] = content_str
        elif rtype == FORMULA:
            content["latex"] = content_str
        else:
            content["text"] = content_str
        if content_str and rtype not in (TABLE, FORMULA):
            content["markdown"] = content_str

        order = block.get("block_order")
        reading_order = int(order) if isinstance(order, int | float) else idx

        asset = None
        for key in (str(idx), idx):
            if key in assets:
                asset = assets[key]
                break
        if asset is None and block.get("block_image_b64"):
            asset = {"b64": block["block_image_b64"], "ext": "png"}

        region = Region(
            id=f"p{page.page_number}_r{idx}",
            type=rtype,
            bbox=bbox,
            reading_order=reading_order,
            content=content,
            confidence={
                "layout": _match_layout_score(bbox, layout_boxes),
                "ocr": _num(block["block_score"])
                if block.get("block_score") is not None
                else None,
            },
            asset=asset,
            source="paddleocr-vl-1.6",
        )
        if rtype == OTHER and label:
            region.warnings.append(f"unmapped layout label: {label}")
        page.regions.append(region)

    return page


# ==========================================
#        TABLE PARSING
# ==========================================


def extract_html_table(html_content: str) -> pd.DataFrame | None:
    """Parse the first HTML ``<table>`` in *html_content* into a DataFrame.

    Used per table region, and on the whole text of a manual engine
    (``engines.base.html_table``). Returns ``None`` if there is no parseable
    table.
    """
    if not html_content:
        return None
    if "<table" not in html_content:
        return None
    try:
        dfs = pd.read_html(io.StringIO(html_content))
    except Exception:
        return None
    return dfs[0] if dfs else None


def tables_to_dataframes(document: Document) -> list[dict[str, Any]]:
    """Return one entry per parseable table region in the document."""
    tables = []
    for page, region in document.all_regions():
        if region.type != TABLE:
            continue
        html = region.content.get("html", "")
        df = extract_html_table(html)
        if df is None:
            continue
        tables.append(
            {
                "page": page.page_number,
                "region_id": region.id,
                "dataframe": df,
                "html": html,
            }
        )
    return tables


# ==========================================
#        MARKDOWN / ASSET EXPORT
# ==========================================


def _safe_filename(region: Region) -> str:
    ext = (region.asset or {}).get("ext", "png")
    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", region.id)
    return f"{slug}.{ext}"


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value or "item"))


def _region_to_markdown(
    region: Region, asset_dir: str, embed_assets: bool
) -> str:
    rtype = region.type
    if rtype == TITLE:
        text = region.text.strip()
        return f"## {text}" if text else ""
    if rtype == TABLE:
        html = region.content.get("html", "").strip()
        return html
    if rtype == FORMULA:
        latex = region.content.get("latex", "").strip()
        return f"$$\n{latex}\n$$" if latex else ""
    if rtype == CHECKBOX:
        state = (region.markup or {}).get("state", "uncertain")
        marker = {
            "checked": "[x]",
            "unchecked": "[ ]",
            "uncertain": "[?]",
        }.get(state, "[?]")
        label = region.text.strip()
        return f"- {marker} {label}".rstrip()
    if rtype in ASSET_TYPES and region.asset and embed_assets:
        fname = _safe_filename(region)
        caption = region.text.strip()
        img = f"![{caption or region.id}]({asset_dir}/{fname})"
        return f"{img}\n\n{caption}" if caption else img
    # text-ish fallback
    return region.text.strip()


def _covered_fraction(inner: list[float], outer: list[float]) -> float:
    """How much of *inner* lies inside *outer*, 0..1."""
    if len(inner) < 4 or len(outer) < 4:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return ((ix2 - ix1) * (iy2 - iy1) / area) if area > 0 else 0.0


def _form_answer_text(option: FormOption) -> str:
    """One option as it reads in an answer: label and written-in text."""
    label = option.label.strip() or option.id
    if not option.associated_text:
        return label
    return f"{label.rstrip().rstrip(':')}: {option.associated_text}"


def _form_row_answer(row: FormRow) -> str:
    """What a question row answers: the chosen options, or why none."""
    selected = [
        _form_answer_text(o) for o in row.options if o.state == "selected"
    ]
    unread = any(o.state == "ambiguous" for o in row.options)
    if selected:
        return " | ".join(selected) + (
            " (+ unreadable mark)" if unread else ""
        )
    return "unreadable" if unread else "no answer"


def _form_group_lines(group: FormGroup, *, markup: bool) -> list[str]:
    """A group as lines: the question, then one line per answered row."""
    strong = "**" if markup else ""
    bullet = "- " if markup else "  "
    header = group.question_text.strip() or group.id
    if group.status == "needs_review":
        header = f"{header} (needs review)"
    lines = [f"{strong}{header}{strong}"]
    if group.condition_text.strip():
        lines.append(
            f"_{group.condition_text.strip()}_"
            if markup
            else group.condition_text.strip()
        )
    for row in group.rows:
        label = row.label.strip()
        answer = f"{strong}{_form_row_answer(row)}{strong}"
        flag = " (needs review)" if row.status == "needs_review" else ""
        lines.append(f"{bullet}{label + ': ' if label else ''}{answer}{flag}")
    return lines


def _page_stream(page: Page):
    """Regions and form groups of one page in reading order.

    Yields ``("region", region)`` and ``("form_group", group)``. A group is
    emitted where its question is printed -- after the last region it overlaps
    -- and the regions it accounts for are dropped: the grid it was read off
    (declared by the producer) and the individual checkboxes inside it, which
    would otherwise repeat every option a second time with no answer attached.
    """
    regions = page.ordered_regions()
    groups = list(page.form_groups or [])
    if not groups:
        return [("region", region) for region in regions]

    covered = {rid for group in groups for rid in group.covered_region_ids}
    anchors: dict[int, list[FormGroup]] = {}
    trailing: list[FormGroup] = []
    for group in groups:
        overlapping = [
            index
            for index, region in enumerate(regions)
            if _covered_fraction(region.bbox, group.bbox) > 0
        ]
        if not overlapping:
            # Nothing to sit next to: fall back to vertical position, so a
            # group whose controls the layout model never boxed still lands in
            # place.
            top = group.bbox[1] if len(group.bbox) >= 4 else None
            overlapping = [
                index
                for index, region in enumerate(regions)
                if top is not None
                and len(region.bbox) >= 4
                and region.bbox[3] <= top
            ]
        if overlapping:
            anchors.setdefault(max(overlapping), []).append(group)
        else:
            trailing.append(group)
        for region in regions:
            if (
                region.type == CHECKBOX
                and _covered_fraction(region.bbox, group.bbox) >= 0.5
            ):
                covered.add(region.id)

    stream = []
    for index, region in enumerate(regions):
        if region.id not in covered:
            stream.append(("region", region))
        for group in anchors.get(index, ()):
            stream.append(("form_group", group))
    stream.extend(("form_group", group) for group in trailing)
    return stream


def to_markdown(
    document: Document, asset_dir: str = "assets", embed_assets: bool = True
) -> str:
    """Render the whole document as Markdown, in reading order."""
    chunks: list[str] = []
    for page in document.pages:
        if len(document.pages) > 1:
            chunks.append(f"<!-- page {page.page_number} -->")
        for kind, item in _page_stream(page):
            md = (
                _region_to_markdown(item, asset_dir, embed_assets)
                if kind == "region"
                else "\n".join(_form_group_lines(item, markup=True))
            )
            if md.strip():
                chunks.append(md)
    return "\n\n".join(chunks).strip() + "\n"


def _region_to_text(region: Region) -> str:
    """Plain-text rendering: no markup, but structure kept legible."""
    rtype = region.type
    if rtype == TABLE:
        df = extract_html_table(region.content.get("html", ""))
        if df is None:
            return region.text.strip()
        return df.to_string(index=False)
    if rtype == FORMULA:
        return region.content.get("latex", "").strip()
    if rtype == CHECKBOX:
        state = (region.markup or {}).get("state", "uncertain")
        marker = {
            "checked": "[x]",
            "unchecked": "[ ]",
            "uncertain": "[?]",
        }.get(state, "[?]")
        return f"{marker} {region.text.strip()}".rstrip()
    if rtype in ASSET_TYPES and region.asset:
        caption = region.text.strip()
        return f"[{rtype}: {caption}]" if caption else f"[{rtype}]"
    return region.text.strip()


def to_text(document: Document, page_separator: bool = True) -> str:
    """Plain-text rendering of the whole document in reading order."""
    chunks: list[str] = []
    for page in document.pages:
        if page_separator and len(document.pages) > 1:
            chunks.append(f"--- page {page.page_number} ---")
        for kind, item in _page_stream(page):
            text = (
                _region_to_text(item)
                if kind == "region"
                else "\n".join(_form_group_lines(item, markup=False))
            )
            if text.strip():
                chunks.append(text)
    return "\n\n".join(chunks).strip() + "\n"


def build_docx(document: Document, doc_stem: str = "document") -> bytes | None:
    """An editable .docx with headings, paragraphs, real tables and figures.

    Returns ``None`` when ``python-docx`` is unavailable, so the caller can
    hide the download instead of failing the whole export.
    """
    try:
        import docx
        from docx.shared import Inches, Pt
    except ImportError:
        return None

    doc = docx.Document()
    for page_index, page in enumerate(document.pages):
        if page_index:
            doc.add_page_break()
        for kind, item in _page_stream(page):
            if kind == "form_group":
                lines = _form_group_lines(item, markup=False)
                doc.add_paragraph().add_run(lines[0]).bold = True
                for line in lines[1:]:
                    doc.add_paragraph(line.strip())
                continue
            region = item
            rtype = region.type
            if rtype == TITLE:
                text = region.text.strip()
                if text:
                    doc.add_heading(text, level=2)
            elif rtype == TABLE:
                df = extract_html_table(region.content.get("html", ""))
                if df is None:
                    if region.text.strip():
                        doc.add_paragraph(region.text.strip())
                    continue
                table = doc.add_table(rows=1, cols=max(len(df.columns), 1))
                table.style = "Table Grid"
                for cell, column in zip(
                    table.rows[0].cells, df.columns, strict=False
                ):
                    run = cell.paragraphs[0].add_run(str(column))
                    run.bold = True
                for record in df.itertuples(index=False):
                    for cell, value in zip(
                        table.add_row().cells, record, strict=False
                    ):
                        cell.text = "" if pd.isna(value) else str(value)
            elif rtype == FORMULA:
                latex = region.content.get("latex", "").strip()
                if latex:
                    run = doc.add_paragraph().add_run(latex)
                    run.font.name = "Consolas"
                    run.font.size = Pt(10)
            elif rtype == CHECKBOX:
                state = (region.markup or {}).get("state", "uncertain")
                marker = {
                    "checked": "☒",
                    "unchecked": "☐",
                    "uncertain": "☐?",
                }.get(state, "☐?")
                doc.add_paragraph(f"{marker} {region.text.strip()}".rstrip())
            elif (
                rtype in ASSET_TYPES
                and region.asset
                and region.asset.get("b64")
            ):
                try:
                    doc.add_picture(
                        io.BytesIO(base64.b64decode(region.asset["b64"])),
                        width=Inches(5.5),
                    )
                except Exception:
                    doc.add_paragraph(f"[{rtype} could not be embedded]")
                caption = region.text.strip()
                if caption:
                    # Italics live on the run; ``Paragraph.italic`` silently
                    # does nothing.
                    doc.add_paragraph().add_run(caption).italic = True
            elif region.text.strip():
                doc.add_paragraph(region.text.strip())

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def collect_assets(document: Document) -> dict[str, bytes]:
    """Return ``{filename: png_bytes}`` for every region with a crop."""
    out: dict[str, bytes] = {}
    for _, region in document.all_regions():
        if region.type not in ASSET_TYPES or not region.asset:
            continue
        b64 = region.asset.get("b64")
        if not b64:
            continue
        try:
            out[_safe_filename(region)] = base64.b64decode(b64)
        except Exception:
            continue
    for page in document.pages:
        for group in page.form_groups:
            if group.source_crop_b64:
                try:
                    out[f"form_{_safe_slug(group.id)}.png"] = base64.b64decode(
                        group.source_crop_b64
                    )
                except Exception:
                    pass
            for row in group.rows:
                for option in row.options:
                    if not option.evidence_crop_b64:
                        continue
                    try:
                        name = (
                            f"form_{_safe_slug(group.id)}_"
                            f"{_safe_slug(row.id)}_{_safe_slug(option.id)}.png"
                        )
                        out[name] = base64.b64decode(option.evidence_crop_b64)
                    except Exception:
                        pass
    return out


def form_responses_to_dataframe(document: Document) -> pd.DataFrame | None:
    """Flatten semantic form responses into one row per question/matrix row."""

    def _answer(option: FormOption) -> str:
        if not option.associated_text:
            return option.label
        return f"{option.label.rstrip().rstrip(':')}: {option.associated_text}"

    records: list[dict[str, Any]] = []
    for page in document.pages:
        for group in page.form_groups:
            for row in group.rows:
                selected = [
                    _answer(o) for o in row.options if o.state == "selected"
                ]
                cancelled = [
                    _answer(o) for o in row.options if o.state == "cancelled"
                ]
                ambiguous = [
                    _answer(o) for o in row.options if o.state == "ambiguous"
                ]
                records.append(
                    {
                        "page": page.page_number,
                        "group_id": group.id,
                        "parent_group_id": group.parent_question_id,
                        "condition": group.condition_text,
                        "question": group.question_text,
                        "row_id": row.id,
                        "row": row.label,
                        "selected": " | ".join(selected),
                        "cancelled": " | ".join(cancelled),
                        "ambiguous": " | ".join(ambiguous),
                        "status": (
                            "needs_review"
                            if "needs_review" in (group.status, row.status)
                            else row.status
                        ),
                        "review_reasons": " | ".join(
                            dict.fromkeys(
                                group.review_reasons + row.review_reasons
                            )
                        ),
                        "evidence_sources": " | ".join(
                            dict.fromkeys(
                                observation.source
                                for option in row.options
                                for observation in option.observations
                                if option.state == "selected"
                            )
                        ),
                    }
                )
    return pd.DataFrame(records) if records else None


def build_form_responses_csv(document: Document) -> bytes | None:
    """Semantic form-response CSV, or ``None`` if no groups were extracted."""
    df = form_responses_to_dataframe(document)
    if df is None:
        return None
    return df.to_csv(index=False).encode("utf-8")


#: Human-readable, citable names for the ``Page.source`` tags the lanes record.
_SOURCE_CITATIONS = {
    "paddleocr-vl-1.6": "PaddleOCR-VL 1.6 (PaddleOCR 3.7 / PaddleX 3.7)",
    "native": "PyMuPDF text extraction (no recognition model)",
}


def model_provenance(document: Document) -> dict[str, Any]:
    """Which models produced this result, for citation in a publication.

    Read off the per-page lane tag and the model named on each generated
    description, so it cannot drift from what ran; transcription and generated
    descriptions stay distinguishable.
    """
    recognition: list[str] = []
    for page in document.pages:
        name = _SOURCE_CITATIONS.get(page.source, page.source)
        if name and name not in recognition:
            recognition.append(name)

    descriptions: list[str] = []
    for _, region in document.all_regions():
        described = region.visual_description
        if described is None or not described.model:
            continue
        name = (
            f"{described.model} ({described.source})"
            if described.source
            else described.model
        )
        if name not in descriptions:
            descriptions.append(name)

    models: dict[str, Any] = {"text_recognition": recognition}
    if descriptions:
        models["figure_descriptions"] = descriptions
    for key, value in (document.extra_tools or {}).items():
        if value:
            models[key] = value
    return models


def merge_provenance(summaries) -> dict[str, Any]:
    """Union of several documents' summaries, in first-seen order.

    A batch is not uniform -- a scan and a born-digital PDF take different
    lanes, and only files with figures involve the description model.
    """
    merged: dict[str, Any] = {}
    for summary in summaries:
        for key, value in (summary or {}).items():
            values = value if isinstance(value, list) else [value]
            bucket = merged.setdefault(key, [])
            for item in values:
                if item and item not in bucket:
                    bucket.append(item)
    return merged


def provenance_to_text(provenance: dict[str, Any]) -> str:
    """A provenance summary as lines suitable for a README or a caption."""
    labels = {
        "text_recognition": "Text recognition",
        "figure_descriptions": "Figure descriptions",
        "text_layer": "Searchable-PDF word geometry",
    }
    lines = []
    for key, value in (provenance or {}).items():
        if not value:
            continue
        joined = ", ".join(value) if isinstance(value, list) else str(value)
        lines.append(
            f"{labels.get(key, key.replace('_', ' ').capitalize())}: {joined}"
        )
    return "\n".join(lines)


def model_provenance_text(document: Document) -> str:
    """The provenance summary for one document, as readable lines."""
    return provenance_to_text(model_provenance(document))


def to_json(document: Document, indent: int = 2) -> str:
    """Return the document as JSON text, the canonical export."""
    return json.dumps(document.to_dict(), ensure_ascii=False, indent=indent)


# ==========================================
#        ZIP BUNDLING
# ==========================================


def build_markdown_zip(
    document: Document, doc_stem: str = "document"
) -> bytes:
    """A ZIP with ``document.md`` plus an ``assets/`` folder of crops."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{doc_stem}.md", to_markdown(document))
        for fname, data in collect_assets(document).items():
            zf.writestr(f"assets/{fname}", data)
    return buf.getvalue()


def build_tables_csv_zip(document: Document) -> bytes | None:
    """Return a ZIP of one CSV per table, or ``None`` without tables."""
    tables = tables_to_dataframes(document)
    if not tables:
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for entry in tables:
            csv_bytes = entry["dataframe"].to_csv(index=False).encode("utf-8")
            zf.writestr(f"tables/table_{entry['region_id']}.csv", csv_bytes)
    return buf.getvalue()


def build_full_bundle(document: Document, doc_stem: str = "document") -> bytes:
    """Return a ZIP of every format: Markdown, text, Word, JSON, CSVs."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{doc_stem}.md", to_markdown(document))
        zf.writestr(f"{doc_stem}.txt", to_text(document))
        zf.writestr(f"{doc_stem}.json", to_json(document))
        docx_bytes = build_docx(document, doc_stem)
        if docx_bytes:
            zf.writestr(f"{doc_stem}.docx", docx_bytes)
        if document.searchable_pdf:
            zf.writestr(f"{doc_stem}_searchable.pdf", document.searchable_pdf)
        for fname, data in collect_assets(document).items():
            zf.writestr(f"assets/{fname}", data)
        for entry in tables_to_dataframes(document):
            csv_bytes = entry["dataframe"].to_csv(index=False).encode("utf-8")
            zf.writestr(f"tables/table_{entry['region_id']}.csv", csv_bytes)
        form_csv = build_form_responses_csv(document)
        if form_csv:
            zf.writestr("responses/form_responses.csv", form_csv)
        provenance = model_provenance_text(document)
        if provenance:
            zf.writestr("models_used.txt", provenance + "\n")
    return buf.getvalue()


def write_document_outputs(
    document: Document,
    out_dir,
    stem: str = "document",
    *,
    provenance: bool = True,
    skip_tables: set[str] | None = None,
    form_responses: bool = True,
) -> list[str]:
    """Write every export format for one document into *out_dir*.

    Shared with the batch runner, so a format cannot reach one path and not the
    other. ``provenance=False`` omits ``models_used.txt``, for a batch writing
    one merged copy at its root; ``form_responses=False`` omits the generic
    response CSV, for a caller that writes its own. Returns the names written.
    """
    import os

    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []

    def _write(name: str, data, binary: bool = False):
        path = os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(
            path,
            "wb" if binary else "w",
            **({} if binary else {"encoding": "utf-8"}),
        ) as fh:
            fh.write(data)
        written.append(name)

    _write(f"{stem}.md", to_markdown(document))
    _write(f"{stem}.txt", to_text(document))
    _write(f"{stem}.json", to_json(document))
    docx_bytes = build_docx(document, stem)
    if docx_bytes:
        _write(f"{stem}.docx", docx_bytes, binary=True)
    if document.searchable_pdf:
        _write(f"{stem}_searchable.pdf", document.searchable_pdf, binary=True)
    for fname, data in collect_assets(document).items():
        _write(os.path.join("assets", fname), data, binary=True)
    for entry in tables_to_dataframes(document):
        if entry["region_id"] in (skip_tables or ()):
            continue
        _write(
            os.path.join("tables", f"table_{entry['region_id']}.csv"),
            entry["dataframe"].to_csv(index=False),
        )
    form_csv = build_form_responses_csv(document) if form_responses else None
    if form_csv:
        _write("form_responses.csv", form_csv, binary=True)
    if provenance:
        summary = model_provenance_text(document)
        if summary:
            _write("models_used.txt", summary + "\n")
    return written
