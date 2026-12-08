"""Provider-agnostic multi-route document extractors for DocForge."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from src.router import IMAGE_EXTENSIONS, RouteDecision, route_document

# Approximate USD per 1M tokens (input, output) for cloud cost estimation.
# Local providers (local_vllm, local_ollama) always estimate $0.00.
DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "qwen/qwen-2.5-72b-instruct": (0.35, 0.40),
    "google/gemini-2.0-flash-001": (0.10, 0.40),
}

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


@dataclass
class ExtractionResult:
    """Structured extraction output paired with route and cost/latency telemetry."""

    candidates: dict[str, list[dict[str, Any]]]
    telemetry: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_env_expr(value: str) -> str:
    """Resolve ${VAR:-default} expressions in YAML config values."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) if match.group(2) is not None else ""
        return os.environ.get(var_name, default_val)

    return _ENV_PATTERN.sub(_replace, value)


def load_providers_config(path: str | Path = Path("configs/providers.yaml")) -> dict[str, Any]:
    """Load providers.yaml and resolve environment expressions."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for p_cfg in data.get("providers", {}).values():
        if isinstance(p_cfg, dict) and isinstance(p_cfg.get("base_url"), str):
            p_cfg["base_url"] = resolve_env_expr(p_cfg["base_url"])
    return data


def load_schema_fields(
    schema_path: str | Path = Path("schemas/cuad_contract.yaml"),
) -> list[dict[str, Any]]:
    """Load field definitions from a DocForge YAML schema profile."""
    data = yaml.safe_load(Path(schema_path).read_text(encoding="utf-8"))
    return list(data.get("fields", []))


def create_openai_client(provider_cfg: dict[str, Any], timeout_s: int = 120) -> Any:
    """Instantiate an OpenAI-compatible client from a provider config block."""
    from openai import OpenAI

    api_key_env = provider_cfg.get("api_key_env", "")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if not api_key:
        api_key = provider_cfg.get("api_key_fallback")
    if not api_key:
        raise RuntimeError(
            f"Missing API key: set environment variable '{api_key_env}' "
            f"or configure api_key_fallback in configs/providers.yaml."
        )

    return OpenAI(
        base_url=provider_cfg["base_url"],
        api_key=api_key,
        timeout=timeout_s,
    )


def estimate_cost_usd(
    provider_name: str,
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate USD cost from token counts; returns 0.0 for local providers."""
    if provider_name.startswith("local_"):
        return 0.0
    in_rate, out_rate = DEFAULT_PRICING_PER_1M.get(model_name, (0.0, 0.0))
    cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
    return round(cost, 6)


def extract_native_text_content(file_path: Path) -> str:
    """Extract text directly from .txt or native-text .pdf files with page locators."""
    ext = file_path.suffix.lower()
    if ext == ".txt":
        return file_path.read_text(encoding="utf-8", errors="replace")

    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(str(file_path))
        try:
            pages = []
            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                pages.append(f"[Page {idx}]\n{txt}")
            return "\n\n".join(pages)
        finally:
            doc.close()

    raise ValueError(f"native_text route cannot read extension '{ext}'")


def extract_ocr_text_content(file_path: Path, dpi: int = 150) -> str:
    """Render PDF pages or load image and run RapidOCR with clear fallback errors."""
    try:
        from rapidocr import RapidOCR  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "OCR route requires 'rapidocr' and 'onnxruntime'. "
            "Install with: .venv/bin/pip install rapidocr onnxruntime"
        ) from exc

    from PIL import Image
    import numpy as np

    ocr_engine = RapidOCR()
    ext = file_path.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        img = Image.open(file_path).convert("RGB")
        result = ocr_engine(np.array(img))
        lines = result.txts if hasattr(result, "txts") and result.txts else []
        return "[Page 1]\n" + "\n".join(lines)

    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(str(file_path))
        try:
            pages: list[str] = []
            zoom = dpi / 72.0
            mat = pymupdf.Matrix(zoom, zoom)
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(matrix=mat, alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                result = ocr_engine(np.array(img))
                lines = result.txts if hasattr(result, "txts") and result.txts else []
                pages.append(f"[Page {idx}]\n" + "\n".join(lines))
            return "\n\n".join(pages)
        finally:
            doc.close()

    raise ValueError(f"ocr_llm route cannot read extension '{ext}'")


def render_pages_to_base64(
    file_path: Path,
    max_pages: int = 12,
    dpi: int = 144,
) -> list[tuple[int, str]]:
    """Render PDF pages or image file into (page_num, base64_png) tuples for VLM input."""
    ext = file_path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        raw = file_path.read_bytes()
        return [(1, base64.b64encode(raw).decode("ascii"))]

    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(str(file_path))
        try:
            zoom = dpi / 72.0
            mat = pymupdf.Matrix(zoom, zoom)
            rendered: list[tuple[int, str]] = []
            for idx, page in enumerate(doc, start=1):
                if idx > max_pages:
                    break
                pix = page.get_pixmap(matrix=mat, alpha=False)
                b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                rendered.append((idx, b64))
            return rendered
        finally:
            doc.close()

    raise ValueError(f"multimodal_vlm route cannot render extension '{ext}'")


def _build_extraction_prompts(fields: list[dict[str, Any]]) -> tuple[str, str]:
    """Build system and schema-instruction prompts from cuad_contract.yaml fields."""
    system_prompt = (
        "You are DocForge, a precision legal document extraction engine. "
        "Extract ONLY facts and clauses explicitly present in the provided document. "
        "Every extracted item MUST include a verbatim_quote copied exactly from the source text. "
        "If a field or clause is absent, return an empty list [] for that field. "
        "Respond strictly with valid JSON."
    )
    field_specs = []
    for f in fields:
        field_specs.append(
            f"- {f['key']} ({f['cuad_column']}): {f['description']} "
            f"Guidance: {f.get('extraction_guidance', '').strip()}"
        )
    schema_instruction = (
        "Return a JSON object with top-level key 'fields' mapping each field key below "
        "to a list of objects {\"value\": str, \"verbatim_quote\": str, \"page_or_locator\": str}:\n"
        + "\n".join(field_specs)
    )
    return system_prompt, schema_instruction


def _parse_model_json(
    raw_content: str,
    field_keys: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Parse model JSON output into normalized {field_key: [candidate_dicts]}."""
    cleaned = (raw_content or "").strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    if not cleaned:
        raise ValueError("Model returned empty content after stripping thinking/code fences.")

    parsed = json.loads(cleaned)
    raw_fields = parsed.get("fields", parsed) if isinstance(parsed, dict) else {}

    normalized: dict[str, list[dict[str, Any]]] = {k: [] for k in field_keys}
    if not isinstance(raw_fields, dict):
        return normalized

    for key in field_keys:
        items = raw_fields.get(key)
        if not items:
            continue
        if isinstance(items, dict):
            items = [items]
        elif isinstance(items, str):
            items = [{"value": items, "verbatim_quote": items, "page_or_locator": ""}]
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    val = str(item.get("value", "")).strip()
                    quote = str(item.get("verbatim_quote", val)).strip()
                    loc = str(item.get("page_or_locator", "")).strip()
                    if val or quote:
                        normalized[key].append(
                            {
                                "value": val or quote,
                                "verbatim_quote": quote or val,
                                "page_or_locator": loc,
                            }
                        )
                elif isinstance(item, str) and item.strip():
                    s = item.strip()
                    normalized[key].append(
                        {"value": s, "verbatim_quote": s, "page_or_locator": ""}
                    )
    return normalized


def extract_document(
    file_path: str | Path,
    route_decision: RouteDecision | None = None,
    provider_name: str | None = None,
    providers_path: str | Path = Path("configs/providers.yaml"),
    schema_path: str | Path = Path("schemas/cuad_contract.yaml"),
    client: Any = None,
    max_chars: int = 80_000,
    max_vlm_pages: int = 12,
) -> ExtractionResult:
    """Run extraction along the routed path and return candidates + telemetry."""
    t0 = time.perf_counter()
    path = Path(file_path)
    decision = route_decision if route_decision is not None else route_document(path)
    route = decision.route

    providers_cfg = load_providers_config(providers_path)
    defaults = providers_cfg.get("defaults", {})
    chosen_provider = provider_name or providers_cfg.get("default_provider", "local_vllm")
    p_cfg = providers_cfg["providers"][chosen_provider]

    fields = load_schema_fields(schema_path)
    field_keys = [f["key"] for f in fields]
    system_prompt, schema_instruction = _build_extraction_prompts(fields)

    use_vlm = route == "multimodal_vlm"
    if use_vlm and not p_cfg.get("supports_vision", False):
        raise RuntimeError(f"Provider '{chosen_provider}' does not support vision for multimodal_vlm.")

    model_name = p_cfg["vlm_model"] if use_vlm else p_cfg["default_model"]
    active_client = client or create_openai_client(
        p_cfg, timeout_s=int(defaults.get("timeout_s", 120))
    )

    if route == "native_text":
        doc_text = extract_native_text_content(path)[:max_chars]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{schema_instruction}\n\n--- DOCUMENT ---\n{doc_text}"},
        ]
    elif route == "ocr_llm":
        ocr_text = extract_ocr_text_content(path)[:max_chars]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{schema_instruction}\n\n--- OCR DOCUMENT ---\n{ocr_text}"},
        ]
    elif route == "multimodal_vlm":
        pages_b64 = render_pages_to_base64(path, max_pages=max_vlm_pages)
        content_blocks: list[dict[str, Any]] = [
            {"type": "text", "text": schema_instruction},
        ]
        for page_num, b64 in pages_b64:
            content_blocks.append({"type": "text", "text": f"[Page {page_num}]"})
            content_blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_blocks},
        ]
    else:
        raise ValueError(f"Unknown route '{route}'")

    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": float(defaults.get("temperature", 0.0)),
        "max_tokens": int(defaults.get("max_tokens", 4096)),
    }
    if p_cfg.get("supports_structured_outputs", False):
        kwargs["response_format"] = {"type": "json_object"}
    if p_cfg.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = p_cfg["reasoning_effort"]
    if isinstance(p_cfg.get("extra_body"), dict) and p_cfg["extra_body"]:
        kwargs["extra_body"] = p_cfg["extra_body"]

    response = active_client.chat.completions.create(**kwargs)
    latency_sec = round(time.perf_counter() - t0, 4)

    choice = response.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    raw_text = getattr(choice.message, "content", None) or ""

    if finish_reason == "length":
        raise ValueError(
            f"Model '{model_name}' truncated output (finish_reason='length', "
            f"content_len={len(raw_text)}). Increase max_tokens or disable reasoning."
        )
    if not raw_text.strip():
        raise ValueError(
            f"Model '{model_name}' returned empty message.content "
            f"(finish_reason={finish_reason!r})."
        )

    candidates = _parse_model_json(raw_text, field_keys)

    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    cost_usd = estimate_cost_usd(chosen_provider, model_name, input_tokens, output_tokens)

    telemetry = {
        "route_used": route,
        "route_reason": decision.route_reason,
        "provider": chosen_provider,
        "model": model_name,
        "finish_reason": finish_reason,
        "latency_sec": latency_sec,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost_usd,
    }
    return ExtractionResult(candidates=candidates, telemetry=telemetry)
