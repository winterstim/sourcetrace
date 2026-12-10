import hashlib
import io
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

import numpy as np
import pymupdf
import structlog
from faker import Faker
from PIL import Image
from reportlab.lib import colors  # type: ignore[import-untyped]
from reportlab.lib.pagesizes import letter  # type: ignore[import-untyped]
from reportlab.lib.utils import ImageReader  # type: ignore[import-untyped]
from reportlab.pdfbase import pdfmetrics  # type: ignore[import-untyped]
from reportlab.pdfgen import canvas  # type: ignore[import-untyped]

from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import (
    BBoxNorm,
    DegradationProfile,
    DocumentTruth,
    ExpectedFieldTruth,
    RotationDeg,
    SourceBatch,
    SourceItem,
    SourceRequest,
    ValueType,
)

TemplateId = Literal["classic_services", "modern_grid", "eu_vat_compact"]

_TEMPLATES: tuple[TemplateId, ...] = ("classic_services", "modern_grid", "eu_vat_compact")
_TEMPLATE_STYLES: dict[TemplateId, tuple[str, colors.Color]] = {
    "classic_services": ("INVOICE", colors.Color(0.90, 0.93, 0.97)),
    "modern_grid": ("COMMERCIAL INVOICE", colors.Color(0.92, 0.95, 0.92)),
    "eu_vat_compact": ("TAX INVOICE / VAT STATEMENT", colors.Color(0.94, 0.92, 0.96)),
}
_ROTATIONS: tuple[RotationDeg, ...] = (90, 180, 270, 0)
_NOISE_SIGMAS: tuple[float, ...] = (2.5, 4.0, 5.5, 3.0)
_SCAN_DPI = 150
_JPEG_QUALITY = 84

_LOCALE_PROFILES: tuple[tuple[str, str, str], ...] = (
    ("en_US", "USD", "MM/DD/YYYY"),
    ("en_GB", "GBP", "DD/MM/YYYY"),
    ("de_DE", "EUR", "DD/MM/YYYY"),
    ("en_GB", "EUR", "YYYY-MM-DD"),
    ("en_US", "USD", "YYYY-MM-DD"),
    ("de_DE", "EUR", "YYYY-MM-DD"),
)

_CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
}

_SERVICE_DESCRIPTIONS: tuple[str, ...] = (
    "Cloud Platform Architecture Review",
    "Automated Ledger Reconciliation Setup",
    "Quarterly Security Audit Support",
    "Data Pipeline Optimization Retainer",
    "Regulatory Reporting Advisory Hours",
    "API Integration Engineering Sprint",
    "Infrastructure Reliability Assessment",
    "Document Workflow Calibration",
)

_PIL_CW_TRANSPOSE: dict[RotationDeg, Image.Transpose] = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


@dataclass(slots=True)
class _LineItem:
    description: str
    qty: int
    unit_price: Decimal
    amount: Decimal


@dataclass(slots=True)
class _InvoiceSpec:
    idx: int
    seed: int
    template_id: TemplateId
    locale_hint: str
    currency: str
    date_format: str
    rotation_deg: RotationDeg
    noise_sigma: float
    page_count: int
    vendor_name: str
    vendor_address: str
    vendor_email: str
    vendor_tax_id: str
    client_name: str
    invoice_number: str
    po_number: str
    issue_date: date
    due_date: date
    tax_rate_pct: int
    line_items: list[_LineItem]
    subtotal: Decimal
    tax_amount: Decimal
    total_amount: Decimal


@dataclass(slots=True)
class _TotalsRowSpec:
    field_key: str
    label: str
    display_text: str
    value: str | float
    value_type: ValueType
    currency: str | None
    font_name: str
    font_size: float
    y_offset: float


def _slugify(text: str) -> str:
    ascii_only = text.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    return slug or "synthetic-vendor"


def _clean_latin1(text: str) -> str:
    single_line = " ".join(text.split())
    return single_line.encode("latin-1", "ignore").decode("latin-1").strip()


def _format_date(d: date, date_format: str) -> str:
    if date_format == "MM/DD/YYYY":
        return d.strftime("%m/%d/%Y")
    if date_format == "DD/MM/YYYY":
        return d.strftime("%d/%m/%Y")
    return d.isoformat()


def _format_money(
    amount: Decimal,
    currency: str,
    locale_hint: str,
    *,
    include_symbol: bool = True,
) -> str:
    quantized = f"{amount:.2f}"
    whole, frac = quantized.split(".")
    rev_groups = [whole[max(0, i - 3) : i] for i in range(len(whole), 0, -3)]
    if locale_hint == "de_DE":
        grouped = ".".join(reversed(rev_groups)) + "," + frac
    else:
        grouped = ",".join(reversed(rev_groups)) + "." + frac
    if not include_symbol:
        return grouped
    symbol = _CURRENCY_SYMBOLS.get(currency, "")
    return f"{symbol}{grouped}"


def _build_invoice_spec(seed: int, idx: int) -> _InvoiceSpec:
    item_seed = seed + idx
    py_rng = random.Random(item_seed)
    locale_hint, currency, date_format = _LOCALE_PROFILES[idx % len(_LOCALE_PROFILES)]
    fake = Faker(locale_hint)
    fake.seed_instance(item_seed)

    template_id = _TEMPLATES[idx % len(_TEMPLATES)]
    rotation_deg = _ROTATIONS[idx % len(_ROTATIONS)]
    noise_sigma = _NOISE_SIGMAS[idx % len(_NOISE_SIGMAS)]
    page_count = 2 if (idx % 3 == 1) else 1

    vendor_name = _clean_latin1(fake.company()) or f"Northwind Advisory {idx + 1} Ltd"
    vendor_slug = _slugify(vendor_name)
    vendor_address = _clean_latin1(fake.street_address()) or f"{100 + idx} Commerce Way"
    vendor_city = _clean_latin1(fake.city()) or "Metro City"
    vendor_email = f"billing@{vendor_slug}.example.test"
    vendor_tax_id = f"TAX-{py_rng.randint(100000, 999999)}"

    client_name = _clean_latin1(fake.company()) or f"Meridian Systems {idx + 1} Corp"
    if client_name == vendor_name:
        client_name = f"{client_name} Holdings"

    issue_date = date(2026, 1, 10) + timedelta(days=py_rng.randint(0, 300))
    due_date = issue_date + timedelta(days=py_rng.choice((15, 30, 45)))
    invoice_number = f"INV-{issue_date.year}-{1000 + idx * 17 + py_rng.randint(1, 9)}"
    po_number = f"PO-{py_rng.randint(20000, 99999)}"

    num_items = 6 if page_count == 2 else py_rng.randint(3, 4)
    descriptions = py_rng.sample(_SERVICE_DESCRIPTIONS, k=num_items)
    line_items: list[_LineItem] = []
    subtotal = Decimal("0.00")
    for desc in descriptions:
        qty = py_rng.randint(2, 12)
        cents = py_rng.choice((0, 25, 50, 75))
        unit_price = Decimal(f"{py_rng.randint(85, 420)}.{cents:02d}")
        amount = (unit_price * qty).quantize(Decimal("0.01"))
        subtotal += amount
        line_items.append(
            _LineItem(description=desc, qty=qty, unit_price=unit_price, amount=amount)
        )

    tax_rate_pct = 19 if locale_hint == "de_DE" else (20 if locale_hint == "en_GB" else 8)
    tax_amount = (subtotal * Decimal(tax_rate_pct) / Decimal(100)).quantize(Decimal("0.01"))
    total_amount = (subtotal + tax_amount).quantize(Decimal("0.01"))

    return _InvoiceSpec(
        idx=idx,
        seed=seed,
        template_id=template_id,
        locale_hint=locale_hint,
        currency=currency,
        date_format=date_format,
        rotation_deg=rotation_deg,
        noise_sigma=noise_sigma,
        page_count=page_count,
        vendor_name=vendor_name,
        vendor_address=f"{vendor_address}, {vendor_city}",
        vendor_email=vendor_email,
        vendor_tax_id=vendor_tax_id,
        client_name=client_name,
        invoice_number=invoice_number,
        po_number=po_number,
        issue_date=issue_date,
        due_date=due_date,
        tax_rate_pct=tax_rate_pct,
        line_items=line_items,
        subtotal=subtotal,
        tax_amount=tax_amount,
        total_amount=total_amount,
    )


def _draw_tracked(
    c: canvas.Canvas,
    *,
    text: str,
    x_rl: float,
    y_rl: float,
    font_name: str,
    font_size: float,
    page_w: float,
    page_h: float,
    align: Literal["left", "right"] = "left",
) -> BBoxNorm:
    c.setFont(font_name, font_size)
    text_w = float(pdfmetrics.stringWidth(text, font_name, font_size))
    if align == "right":
        c.drawRightString(x_rl, y_rl, text)
        x0_pt = x_rl - text_w
        x1_pt = x_rl
    else:
        c.drawString(x_rl, y_rl, text)
        x0_pt = x_rl
        x1_pt = x_rl + text_w

    face = pdfmetrics.getFont(font_name).face
    ascent_pt = float(face.ascent) * font_size / 1000.0
    descent_pt = float(face.descent) * font_size / 1000.0
    y0_pt = page_h - (y_rl + ascent_pt)
    y1_pt = page_h - (y_rl + descent_pt)

    x0 = round(max(0.0, min(0.999999, x0_pt / page_w)), 6)
    y0 = round(max(0.0, min(0.999999, y0_pt / page_h)), 6)
    x1 = round(max(x0 + 1e-5, min(1.0, x1_pt / page_w)), 6)
    y1 = round(max(y0 + 1e-5, min(1.0, y1_pt / page_h)), 6)
    return (x0, y0, x1, y1)


def _draw_line_item_rows(
    c: canvas.Canvas,
    items: list[_LineItem],
    *,
    start_y: float,
    row_step: float,
    currency: str,
    locale_hint: str,
    header_fill: colors.Color,
) -> float:
    c.setFillColor(header_fill)
    c.rect(54, start_y - 6, 504, 22, stroke=0, fill=1)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(62, start_y, "Description")
    c.drawRightString(350, start_y, "Qty")
    c.drawRightString(445, start_y, "Unit Price")
    c.drawRightString(550, start_y, "Line Total")

    y = start_y - row_step
    c.setFont("Helvetica", 10.5)
    for row_idx, item in enumerate(items):
        if row_idx % 2 == 1:
            c.setFillColor(colors.Color(0.97, 0.97, 0.98))
            c.rect(54, y - 6, 504, 20, stroke=0, fill=1)
        c.setFillColor(colors.black)
        c.drawString(62, y, item.description[:44])
        c.drawRightString(350, y, str(item.qty))
        c.drawRightString(445, y, _format_money(item.unit_price, currency, locale_hint))
        c.drawRightString(550, y, _format_money(item.amount, currency, locale_hint))
        y -= row_step
    return y


def _draw_totals_block(
    c: canvas.Canvas,
    spec: _InvoiceSpec,
    expected: dict[str, ExpectedFieldTruth],
    *,
    page_num: int,
    start_y: float,
    page_w: float,
    page_h: float,
) -> None:
    c.setStrokeColor(colors.grey)
    c.line(320, start_y + 18, 558, start_y + 18)

    rows = (
        _TotalsRowSpec(
            field_key="subtotal_amount",
            label="Subtotal:",
            display_text=_format_money(spec.subtotal, spec.currency, spec.locale_hint),
            value=float(spec.subtotal),
            value_type="currency",
            currency=spec.currency,
            font_name="Helvetica",
            font_size=11,
            y_offset=0,
        ),
        _TotalsRowSpec(
            field_key="tax_amount",
            label=f"Tax ({spec.tax_rate_pct}%):",
            display_text=_format_money(spec.tax_amount, spec.currency, spec.locale_hint),
            value=float(spec.tax_amount),
            value_type="currency",
            currency=spec.currency,
            font_name="Helvetica",
            font_size=11,
            y_offset=24,
        ),
        _TotalsRowSpec(
            field_key="total_amount",
            label="Total Amount:",
            display_text=_format_money(spec.total_amount, spec.currency, spec.locale_hint),
            value=float(spec.total_amount),
            value_type="currency",
            currency=spec.currency,
            font_name="Helvetica-Bold",
            font_size=12,
            y_offset=52,
        ),
        _TotalsRowSpec(
            field_key="currency",
            label="Currency:",
            display_text=spec.currency,
            value=spec.currency,
            value_type="string",
            currency=None,
            font_name="Helvetica-Bold",
            font_size=11,
            y_offset=78,
        ),
    )

    c.setFillColor(colors.black)
    for row in rows:
        y = start_y - row.y_offset
        c.setFont(
            "Helvetica-Bold" if row.field_key == "total_amount" else "Helvetica",
            row.font_size,
        )
        c.drawString(330, y, row.label)
        bbox = _draw_tracked(
            c,
            text=row.display_text,
            x_rl=550,
            y_rl=y,
            font_name=row.font_name,
            font_size=row.font_size,
            page_w=page_w,
            page_h=page_h,
            align="right",
        )
        expected[row.field_key] = ExpectedFieldTruth(
            value=row.value,
            value_type=row.value_type,
            currency=row.currency,
            page_num=page_num,
            bbox_norm=bbox,
        )


def _draw_footer_notes(c: canvas.Canvas, spec: _InvoiceSpec, *, page_num: int) -> None:
    c.setStrokeColor(colors.lightgrey)
    c.line(54, 150, 558, 150)
    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    notes = (
        f"Remittance Advice: Quote reference {spec.invoice_number} on all wire transfers.",
        f"Billing Inquiries: {spec.vendor_email} | Tax Reference: {spec.vendor_tax_id}",
        f"Customer Account: {spec.client_name} | Purchase Order: {spec.po_number}",
        f"Standard Settlement Terms: Net {(spec.due_date - spec.issue_date).days} calendar days.",
        f"Document Control: Synthetic Invoice Page {page_num} of {spec.page_count}",
    )
    for i, note in enumerate(notes):
        c.drawString(54, 130 - i * 18, note)


def _draw_page1_header(
    c: canvas.Canvas,
    spec: _InvoiceSpec,
    expected: dict[str, ExpectedFieldTruth],
    *,
    title: str,
    page_w: float,
    page_h: float,
) -> None:
    c.setFillColor(colors.black)
    vendor_bbox = _draw_tracked(
        c,
        text=spec.vendor_name,
        x_rl=54,
        y_rl=736,
        font_name="Helvetica-Bold",
        font_size=15,
        page_w=page_w,
        page_h=page_h,
    )
    expected["vendor_name"] = ExpectedFieldTruth(
        value=spec.vendor_name,
        value_type="string",
        currency=None,
        page_num=1,
        bbox_norm=vendor_bbox,
    )

    c.setFont("Helvetica-Bold", 16)
    c.drawRightString(558, 736, title)
    c.setFont("Helvetica", 10)
    c.drawString(54, 716, spec.vendor_address)
    c.drawString(54, 700, f"Email: {spec.vendor_email}")
    c.drawString(54, 684, f"Tax ID: {spec.vendor_tax_id}")

    if spec.template_id == "modern_grid":
        c.setStrokeColor(colors.grey)
        c.rect(54, 578, 504, 88, stroke=1, fill=0)

    c.setFont("Helvetica", 11)
    c.drawString(62, 646, f"Bill To: {spec.client_name}")
    c.drawString(62, 626, f"Purchase Order: {spec.po_number}")
    c.drawString(62, 606, f"Locale Region: {spec.locale_hint}")

    metadata_rows = (
        (
            "invoice_number",
            "Invoice No:",
            spec.invoice_number,
            spec.invoice_number,
            "string",
            "Helvetica-Bold",
            646,
        ),
        (
            "issue_date",
            "Issue Date:",
            _format_date(spec.issue_date, spec.date_format),
            spec.issue_date.isoformat(),
            "date",
            "Helvetica",
            626,
        ),
        (
            "due_date",
            "Due Date:",
            _format_date(spec.due_date, spec.date_format),
            spec.due_date.isoformat(),
            "date",
            "Helvetica",
            606,
        ),
    )
    for field_key, label, display_text, expected_val, vtype, font_name, y_rl in metadata_rows:
        c.setFont("Helvetica", 11)
        c.drawString(340, y_rl, label)
        bbox = _draw_tracked(
            c,
            text=display_text,
            x_rl=550,
            y_rl=y_rl,
            font_name=font_name,
            font_size=11,
            page_w=page_w,
            page_h=page_h,
            align="right",
        )
        val_type: ValueType = "date" if vtype == "date" else "string"
        expected[field_key] = ExpectedFieldTruth(
            value=expected_val,
            value_type=val_type,
            currency=None,
            page_num=1,
            bbox_norm=bbox,
        )


def _render_upright_reportlab_pdf(
    spec: _InvoiceSpec,
) -> tuple[bytes, dict[str, ExpectedFieldTruth]]:
    page_w, page_h = letter
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter, invariant=1)
    expected: dict[str, ExpectedFieldTruth] = {}
    title, header_fill = _TEMPLATE_STYLES[spec.template_id]

    _draw_page1_header(c, spec, expected, title=title, page_w=page_w, page_h=page_h)

    if spec.page_count == 1:
        end_y = _draw_line_item_rows(
            c,
            spec.line_items,
            start_y=540,
            row_step=26,
            currency=spec.currency,
            locale_hint=spec.locale_hint,
            header_fill=header_fill,
        )
        _draw_totals_block(
            c,
            spec,
            expected,
            page_num=1,
            start_y=min(end_y - 18, 340),
            page_w=page_w,
            page_h=page_h,
        )
        _draw_footer_notes(c, spec, page_num=1)
        c.showPage()
        c.save()
        return buf.getvalue(), expected

    split_idx = len(spec.line_items) // 2
    end_y = _draw_line_item_rows(
        c,
        spec.line_items[:split_idx],
        start_y=540,
        row_step=30,
        currency=spec.currency,
        locale_hint=spec.locale_hint,
        header_fill=header_fill,
    )
    c.setFont("Helvetica-Bold", 11)
    c.drawString(54, min(end_y - 24, 340), f"Continued on Page 2 — Invoice {spec.invoice_number}")
    _draw_footer_notes(c, spec, page_num=1)
    c.showPage()

    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(54, 736, f"{spec.vendor_name} — {title} (Continued)")
    c.setFont("Helvetica", 11)
    c.drawString(54, 712, f"Invoice Reference: {spec.invoice_number} | Client: {spec.client_name}")
    c.drawString(54, 692, f"Issue Date: {_format_date(spec.issue_date, spec.date_format)}")

    end_y_p2 = _draw_line_item_rows(
        c,
        spec.line_items[split_idx:],
        start_y=640,
        row_step=30,
        currency=spec.currency,
        locale_hint=spec.locale_hint,
        header_fill=header_fill,
    )
    _draw_totals_block(
        c,
        spec,
        expected,
        page_num=2,
        start_y=min(end_y_p2 - 22, 420),
        page_w=page_w,
        page_h=page_h,
    )
    _draw_footer_notes(c, spec, page_num=2)
    c.showPage()
    c.save()
    return buf.getvalue(), expected


def _apply_scan_degradation(
    upright_pdf_bytes: bytes,
    spec: _InvoiceSpec,
) -> bytes:
    np_rng = np.random.default_rng(spec.seed + spec.idx)
    src_doc = pymupdf.open(stream=upright_pdf_bytes, filetype="pdf")
    out_buf = io.BytesIO()
    out_canvas: canvas.Canvas | None = None

    try:
        for page_idx in range(src_doc.page_count):
            pix = src_doc[page_idx].get_pixmap(dpi=_SCAN_DPI, alpha=False)
            gray_img = pix.pil_image().convert("L")
            arr = np.asarray(gray_img, dtype=np.float32)

            contrast = 0.96 + (spec.idx % 3) * 0.02
            shifted = (arr - 128.0) * contrast + 128.0
            if spec.noise_sigma > 0.0:
                shifted = shifted + np_rng.normal(0.0, spec.noise_sigma, size=arr.shape)
            clipped = np.clip(shifted, 0.0, 255.0).astype(np.uint8)
            noisy_img = Image.fromarray(clipped, mode="L")

            transpose = _PIL_CW_TRANSPOSE.get(spec.rotation_deg)
            rotated_img = noisy_img.transpose(transpose) if transpose is not None else noisy_img

            jpeg_buf = io.BytesIO()
            rotated_img.save(jpeg_buf, format="JPEG", quality=_JPEG_QUALITY)
            jpeg_buf.seek(0)

            w_pt = rotated_img.width * 72.0 / float(_SCAN_DPI)
            h_pt = rotated_img.height * 72.0 / float(_SCAN_DPI)
            if out_canvas is None:
                out_canvas = canvas.Canvas(out_buf, pagesize=(w_pt, h_pt), invariant=1)
            else:
                out_canvas.setPageSize((w_pt, h_pt))
            out_canvas.drawImage(ImageReader(jpeg_buf), 0, 0, width=w_pt, height=h_pt)
            out_canvas.showPage()
    finally:
        src_doc.close()

    assert out_canvas is not None
    out_canvas.save()
    return out_buf.getvalue()


def generate_synthetic_invoice(seed: int, idx: int) -> SourceItem:
    """Deterministically generate one degraded synthetic invoice PDF and its .truth.json payload."""
    spec = _build_invoice_spec(seed, idx)
    upright_pdf_bytes, expected_fields = _render_upright_reportlab_pdf(spec)
    scanned_pdf_bytes = _apply_scan_degradation(upright_pdf_bytes, spec)
    doc_id = hashlib.sha256(scanned_pdf_bytes).hexdigest()

    degradation = DegradationProfile(
        dpi=_SCAN_DPI,
        rotation_deg=spec.rotation_deg,
        noise_sigma=spec.noise_sigma,
    )
    truth = DocumentTruth(
        doc_id=doc_id,
        seed=seed,
        template_id=spec.template_id,
        locale_hint=spec.locale_hint,
        currency=spec.currency,
        date_format=spec.date_format,
        degradation=degradation,
        expected_fields=expected_fields,
    )

    return SourceItem(
        doc_type="synthetic_invoice",
        mime_type="application/pdf",
        raw_bytes=scanned_pdf_bytes,
        source_uri=f"synthetic://{seed}/{idx}/{spec.invoice_number}",
        filename=f"synthetic_{seed}_{idx}.pdf",
        locale_hint=spec.locale_hint,
        relative_dir=f"synthetic/{seed}",
        template_id=spec.template_id,
        synthetic_seed=seed,
        degradation_profile=degradation,
        truth=truth,
    )


def fetch_synthetic_batch(
    request: SourceRequest,
    _settings: IngestDocsSettings,
    logger: structlog.typing.FilteringBoundLogger,
) -> SourceBatch:
    """Generate a deterministic batch of synthetic invoice PDFs and truth sidecars."""
    if request.synthetic_count < 0:
        raise ValueError(f"synthetic_count must be >= 0, got {request.synthetic_count}")

    items = [
        generate_synthetic_invoice(request.seed, idx) for idx in range(request.synthetic_count)
    ]

    logger.info(
        "synthetic_batch_generated",
        seed=request.seed,
        count=len(items),
    )
    return SourceBatch(items=items)
