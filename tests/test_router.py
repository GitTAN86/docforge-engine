"""Unit tests for src/router.py and telemetry/cost accounting in src/extractors.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.extractors import estimate_cost_usd, extract_document
from src.router import DocumentSignals, RouterConfig, inspect_document, route_document


def _make_signals(
    *,
    extension: str = ".pdf",
    page_count: int = 5,
    total_chars: int = 5000,
    chars_per_page: float = 1000.0,
    image_block_ratio: float = 0.0,
    is_scanned_likely: bool = False,
) -> DocumentSignals:
    return DocumentSignals(
        file_path=f"dummy{extension}",
        extension=extension,
        page_count=page_count,
        total_chars=total_chars,
        chars_per_page=chars_per_page,
        image_block_ratio=image_block_ratio,
        is_scanned_likely=is_scanned_likely,
    )


class TestRoutingHeuristics:
    def test_txt_routes_to_native_text(self) -> None:
        sig = _make_signals(extension=".txt", page_count=1, total_chars=2500, chars_per_page=2500.0)
        dec = route_document("contract.txt", signals=sig)
        assert dec.route == "native_text"
        assert dec.route_reason == "plain_text_input"

    def test_image_routes_to_multimodal_vlm(self) -> None:
        sig = _make_signals(
            extension=".png",
            page_count=1,
            total_chars=0,
            chars_per_page=0.0,
            image_block_ratio=1.0,
            is_scanned_likely=True,
        )
        dec = route_document("scan.png", signals=sig)
        assert dec.route == "multimodal_vlm"
        assert dec.route_reason == "image_document_no_text_layer"

    def test_dense_pdf_routes_to_native_text(self) -> None:
        sig = _make_signals(
            extension=".pdf",
            page_count=10,
            total_chars=18000,
            chars_per_page=1800.0,
            image_block_ratio=0.05,
        )
        dec = route_document("dense.pdf", signals=sig)
        assert dec.route == "native_text"
        assert dec.route_reason.startswith("dense_native_pdf_text:")

    def test_low_density_pdf_routes_to_ocr_llm(self) -> None:
        sig = _make_signals(
            extension=".pdf",
            page_count=4,
            total_chars=120,
            chars_per_page=30.0,
            image_block_ratio=0.1,
            is_scanned_likely=True,
        )
        dec = route_document("low_text.pdf", signals=sig)
        assert dec.route == "ocr_llm"
        assert dec.route_reason.startswith("low_text_density_pdf:")

    def test_scanned_image_heavy_pdf_routes_to_multimodal_vlm(self) -> None:
        sig = _make_signals(
            extension=".pdf",
            page_count=3,
            total_chars=0,
            chars_per_page=0.0,
            image_block_ratio=0.95,
            is_scanned_likely=True,
        )
        dec = route_document("scanned.pdf", signals=sig)
        assert dec.route == "multimodal_vlm"
        assert dec.route_reason.startswith("scanned_image_heavy_pdf:")

    def test_force_mode_override_and_invalid_mode(self) -> None:
        sig = _make_signals(extension=".txt")
        for mode in ("native_text", "ocr_llm", "multimodal_vlm"):
            dec = route_document("contract.txt", force_mode=mode, signals=sig)
            assert dec.route == mode
            assert dec.route_reason == f"forced_override:{mode}"

        with pytest.raises(ValueError, match="Invalid force_mode"):
            route_document("contract.txt", force_mode="invalid_route", signals=sig)

    def test_real_dev_pdf_inspection(self) -> None:
        dev_split = Path("data/splits/dev_40.json")
        if not dev_split.exists():
            pytest.skip("data/splits/dev_40.json not present")
        first_pdf = json.loads(dev_split.read_text(encoding="utf-8"))["contracts"][0]["pdf_path"]
        sig = inspect_document(first_pdf)
        assert sig.extension == ".pdf"
        assert sig.page_count >= 1
        assert sig.total_chars > 0


class TestTelemetryAndCost:
    def test_estimate_cost_local_vs_cloud(self) -> None:
        assert estimate_cost_usd("local_vllm", "Qwen/Qwen2.5-14B-Instruct", 10_000, 1_000) == 0.0
        assert estimate_cost_usd("local_ollama", "qwen2.5:14b", 10_000, 1_000) == 0.0
        # gpt-4o-mini: $0.15/1M input, $0.60/1M output
        cost = estimate_cost_usd("cloud_openai", "gpt-4o-mini", 1_000_000, 500_000)
        assert cost == pytest.approx(0.45, rel=1e-6)

    def test_extract_document_returns_candidates_and_telemetry(self, tmp_path: Path) -> None:
        sample_txt = tmp_path / "sample.txt"
        sample_txt.write_text("MASTER SERVICES AGREEMENT\nGoverned by Delaware law.", encoding="utf-8")

        mock_payload = {
            "fields": {
                "document_name": [
                    {
                        "value": "MASTER SERVICES AGREEMENT",
                        "verbatim_quote": "MASTER SERVICES AGREEMENT",
                        "page_or_locator": "line 1",
                    }
                ],
                "governing_law": [
                    {
                        "value": "Delaware",
                        "verbatim_quote": "Governed by Delaware law.",
                        "page_or_locator": "line 2",
                    }
                ],
            }
        }
        mock_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(mock_payload)))],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50),
        )
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: mock_response))
        )

        result = extract_document(
            sample_txt,
            provider_name="cloud_openai",
            client=mock_client,
        )
        assert result.candidates["document_name"][0]["verbatim_quote"] == "MASTER SERVICES AGREEMENT"
        assert result.candidates["cap_on_liability"] == []
        assert result.telemetry["route_used"] == "native_text"
        assert result.telemetry["route_reason"] == "plain_text_input"
        assert result.telemetry["input_tokens"] == 200
        assert result.telemetry["output_tokens"] == 50
        assert result.telemetry["estimated_cost_usd"] > 0.0
        assert result.telemetry["latency_sec"] >= 0.0


class TestBenchmarkSelection:
    def test_select_contracts_filters_and_sorts(self) -> None:
        from src.run_benchmark import select_contracts

        contracts = [
            {"contract_id": "long_a", "filename": "long_a.pdf", "char_length": 25000},
            {"contract_id": "mid_b", "filename": "mid_b.pdf", "char_length": 6500},
            {"contract_id": "short_c", "filename": "short_c.pdf", "char_length": 1200},
        ]

        # Backwards-compatible default: preserves order and limits
        assert [c["contract_id"] for c in select_contracts(contracts, limit=2)] == [
            "long_a",
            "mid_b",
        ]

        # max_chars + sort_by_length
        filtered = select_contracts(contracts, limit=5, max_chars=8000, sort_by_length=True)
        assert [c["contract_id"] for c in filtered] == ["short_c", "mid_b"]

        # contract_ids comma-separated (matches contract_id or filename)
        by_id = select_contracts(contracts, limit=5, contract_ids="long_a, short_c.pdf")
        assert [c["contract_id"] for c in by_id] == ["long_a", "short_c"]

    def test_extra_body_and_think_tag_stripping_and_finish_reason(self, tmp_path: Path) -> None:
        sample_txt = tmp_path / "sample2.txt"
        sample_txt.write_text("JOINT FILING AGREEMENT", encoding="utf-8")

        captured_kwargs: dict = {}

        def _create(**kwargs):
            captured_kwargs.update(kwargs)
            content = (
                "<think>internal reasoning</think>\n"
                '{"fields": {"document_name": [{"value": "JOINT FILING AGREEMENT", '
                '"verbatim_quote": "JOINT FILING AGREEMENT", "page_or_locator": "p1"}]}}'
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=content),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
            )

        mock_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        result = extract_document(sample_txt, provider_name="local_ollama", client=mock_client)

        assert captured_kwargs.get("reasoning_effort") == "none"
        assert result.telemetry["finish_reason"] == "stop"
        assert result.candidates["document_name"][0]["value"] == "JOINT FILING AGREEMENT"

    def test_raises_on_length_truncation_or_empty_content(self, tmp_path: Path) -> None:
        sample_txt = tmp_path / "sample3.txt"
        sample_txt.write_text("SHORT CONTRACT", encoding="utf-8")

        trunc_resp = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=4096),
        )
        trunc_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: trunc_resp))
        )
        with pytest.raises(ValueError, match="finish_reason='length'"):
            extract_document(sample_txt, provider_name="local_ollama", client=trunc_client)

        empty_resp = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="   "))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=1),
        )
        empty_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: empty_resp))
        )
        with pytest.raises(ValueError, match="empty message.content"):
            extract_document(sample_txt, provider_name="local_ollama", client=empty_client)
