"""Pre-flight deterministic document router for DocForge."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_ROUTES: tuple[str, ...] = ("native_text", "ocr_llm", "multimodal_vlm")
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
)


@dataclass
class RouterConfig:
    """Thresholds and overrides governing pre-flight document routing."""

    min_chars_per_page: float = 150.0
    max_image_block_ratio: float = 0.5
    min_total_chars: int = 50
    force_mode: str | None = None


@dataclass
class DocumentSignals:
    """Deterministic pre-flight signals extracted from an input document."""

    file_path: str
    extension: str
    page_count: int
    total_chars: int
    chars_per_page: float
    image_block_ratio: float
    is_scanned_likely: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouteDecision:
    """Routing output pairing selected extraction route with explainable reason."""

    route: str
    route_reason: str
    signals: DocumentSignals

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "route_reason": self.route_reason,
            "signals": self.signals.to_dict(),
        }


def _inspect_pdf(path: Path, min_chars_per_page: float, max_image_ratio: float) -> DocumentSignals:
    """Inspect a PDF using PyMuPDF for text density and image block ratio."""
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF (pymupdf) is required to inspect PDF files. "
            "Install it with: .venv/bin/pip install pymupdf"
        ) from exc

    doc = pymupdf.open(str(path))
    try:
        page_count = len(doc)
        total_chars = 0
        total_blocks = 0
        image_blocks = 0

        for page in doc:
            text = page.get_text("text") or ""
            total_chars += len(text.strip())
            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                btype = block.get("type")
                if btype in (0, 1):
                    total_blocks += 1
                    if btype == 1:
                        image_blocks += 1

        chars_per_page = total_chars / max(page_count, 1)
        image_block_ratio = (image_blocks / total_blocks) if total_blocks > 0 else 0.0
        is_scanned = chars_per_page < min_chars_per_page or image_block_ratio >= max_image_ratio

        return DocumentSignals(
            file_path=str(path),
            extension=".pdf",
            page_count=page_count,
            total_chars=total_chars,
            chars_per_page=round(chars_per_page, 2),
            image_block_ratio=round(image_block_ratio, 4),
            is_scanned_likely=is_scanned,
        )
    finally:
        doc.close()


def inspect_document(
    file_path: str | Path,
    config: RouterConfig | None = None,
) -> DocumentSignals:
    """Compute pre-flight signals for .txt, .pdf, or image files."""
    cfg = config or RouterConfig()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        total_chars = len(text.strip())
        return DocumentSignals(
            file_path=str(path),
            extension=ext,
            page_count=1,
            total_chars=total_chars,
            chars_per_page=float(total_chars),
            image_block_ratio=0.0,
            is_scanned_likely=False,
        )

    if ext in IMAGE_EXTENSIONS:
        return DocumentSignals(
            file_path=str(path),
            extension=ext,
            page_count=1,
            total_chars=0,
            chars_per_page=0.0,
            image_block_ratio=1.0,
            is_scanned_likely=True,
        )

    if ext == ".pdf":
        return _inspect_pdf(path, cfg.min_chars_per_page, cfg.max_image_block_ratio)

    raise ValueError(f"Unsupported file extension '{ext}' for {path}")


def route_document(
    file_path: str | Path,
    config: RouterConfig | None = None,
    force_mode: str | None = None,
    signals: DocumentSignals | None = None,
) -> RouteDecision:
    """Route a document to native_text, ocr_llm, or multimodal_vlm with an explainable reason."""
    cfg = config or RouterConfig()
    override = force_mode if force_mode is not None else cfg.force_mode

    if override is not None and override not in VALID_ROUTES:
        raise ValueError(
            f"Invalid force_mode '{override}'. Must be one of {VALID_ROUTES}."
        )

    doc_signals = signals if signals is not None else inspect_document(file_path, cfg)

    if override is not None:
        return RouteDecision(
            route=override,
            route_reason=f"forced_override:{override}",
            signals=doc_signals,
        )

    ext = doc_signals.extension.lower()
    if ext == ".txt":
        return RouteDecision(
            route="native_text",
            route_reason="plain_text_input",
            signals=doc_signals,
        )

    if ext in IMAGE_EXTENSIONS:
        return RouteDecision(
            route="multimodal_vlm",
            route_reason="image_document_no_text_layer",
            signals=doc_signals,
        )

    if ext == ".pdf":
        low_text = (
            doc_signals.chars_per_page < cfg.min_chars_per_page
            or doc_signals.total_chars < cfg.min_total_chars
        )
        high_image = doc_signals.image_block_ratio >= cfg.max_image_block_ratio

        if low_text and high_image:
            return RouteDecision(
                route="multimodal_vlm",
                route_reason=(
                    f"scanned_image_heavy_pdf:"
                    f"chars_per_page={doc_signals.chars_per_page:.1f},"
                    f"image_ratio={doc_signals.image_block_ratio:.2f}"
                ),
                signals=doc_signals,
            )
        if low_text:
            return RouteDecision(
                route="ocr_llm",
                route_reason=f"low_text_density_pdf:chars_per_page={doc_signals.chars_per_page:.1f}",
                signals=doc_signals,
            )
        if high_image:
            return RouteDecision(
                route="multimodal_vlm",
                route_reason=f"visual_layout_heavy_pdf:image_ratio={doc_signals.image_block_ratio:.2f}",
                signals=doc_signals,
            )
        return RouteDecision(
            route="native_text",
            route_reason=f"dense_native_pdf_text:chars_per_page={doc_signals.chars_per_page:.1f}",
            signals=doc_signals,
        )

    raise ValueError(f"Unsupported file extension '{ext}' for {doc_signals.file_path}")
