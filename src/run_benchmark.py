"""Benchmark runner for comparing DocForge routing modes on a dev split subset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.eval import evaluate_predictions, format_report
from src.extractors import extract_document
from src.router import RouterConfig, route_document


def candidates_to_eval_fields(
    candidates: dict[str, list[dict[str, Any]]],
) -> dict[str, list[str]]:
    """Convert structured extractor candidates into span lists for src.eval."""
    out: dict[str, list[str]] = {}
    for key, items in candidates.items():
        spans = [
            (item.get("verbatim_quote") or item.get("value") or "").strip()
            for item in items
            if (item.get("verbatim_quote") or item.get("value") or "").strip()
        ]
        out[key] = spans
    return out


def _get_char_length(contract: dict[str, Any]) -> int:
    """Return cached char_length or compute it from txt_path."""
    if "char_length" in contract and contract["char_length"] is not None:
        return int(contract["char_length"])
    txt_path = contract.get("txt_path")
    if txt_path and Path(txt_path).exists():
        return len(Path(txt_path).read_text(encoding="utf-8", errors="replace").strip())
    return 0


def select_contracts(
    contracts: list[dict[str, Any]],
    limit: int | None = 10,
    max_chars: int | None = None,
    sort_by_length: bool = False,
    contract_ids: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter and order contracts by IDs, max character length, and length sorting."""
    selected = list(contracts)

    if contract_ids:
        if isinstance(contract_ids, str):
            wanted = {part.strip() for part in contract_ids.split(",") if part.strip()}
        else:
            wanted = {str(part).strip() for part in contract_ids if str(part).strip()}
        selected = [
            c
            for c in selected
            if c.get("contract_id") in wanted or c.get("filename") in wanted
        ]

    if max_chars is not None:
        selected = [c for c in selected if _get_char_length(c) <= max_chars]

    if sort_by_length:
        selected.sort(key=_get_char_length)

    if limit is not None and limit >= 0:
        selected = selected[:limit]

    return selected


def run_benchmark(
    split_path: Path,
    limit: int = 10,
    mode: str = "auto",
    provider: str | None = None,
    input_type: str = "pdf",
    threshold: float = 0.5,
    out_dir: Path = Path("data/results"),
    client: Any = None,
    max_chars: int | None = None,
    sort_by_length: bool = False,
    contract_ids: str | list[str] | None = None,
) -> dict[str, Any]:
    """Run routing + extraction on a subset of a split and score with src.eval."""
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    contracts = select_contracts(
        split_data["contracts"],
        limit=limit,
        max_chars=max_chars,
        sort_by_length=sort_by_length,
        contract_ids=contract_ids,
    )
    subset_split = {
        "metadata": {
            **split_data["metadata"],
            "num_contracts": len(contracts),
            "split": f"{split_data['metadata'].get('split', 'split')}_top{len(contracts)}",
        },
        "contracts": contracts,
    }

    force_mode = None if mode == "auto" else mode
    router_cfg = RouterConfig(force_mode=force_mode)

    predictions: dict[str, dict[str, list[str]]] = {}
    telemetry_rows: list[dict[str, Any]] = []
    route_counts: Counter[str] = Counter()

    for contract in contracts:
        cid = contract["contract_id"]
        file_path = contract["pdf_path"] if input_type == "pdf" else contract["txt_path"]
        decision = route_document(file_path, config=router_cfg)
        result = extract_document(
            file_path=file_path,
            route_decision=decision,
            provider_name=provider,
            client=client,
        )
        predictions[cid] = candidates_to_eval_fields(result.candidates)
        telemetry_rows.append({"contract_id": cid, **result.telemetry})
        route_counts[result.telemetry["route_used"]] += 1

    eval_report = evaluate_predictions(subset_split, predictions, threshold=threshold)

    total_latency = sum(r["latency_sec"] for r in telemetry_rows)
    total_in = sum(r["input_tokens"] for r in telemetry_rows)
    total_out = sum(r["output_tokens"] for r in telemetry_rows)
    total_cost = sum(r["estimated_cost_usd"] for r in telemetry_rows)

    summary = {
        "mode": mode,
        "input_type": input_type,
        "provider": telemetry_rows[0]["provider"] if telemetry_rows else provider,
        "num_contracts": len(contracts),
        "route_distribution": dict(route_counts),
        "total_latency_sec": round(total_latency, 4),
        "mean_latency_sec": round(total_latency / max(len(contracts), 1), 4),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_estimated_cost_usd": round(total_cost, 6),
        "evaluation": eval_report,
        "per_contract_telemetry": telemetry_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"benchmark_{mode}_{input_type}_n{len(contracts)}"
    json_out = out_dir / f"{stem}.json"
    md_out = out_dir / f"{stem}.md"

    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_lines = [
        f"# DocForge Benchmark Summary (`{mode}`, `{input_type}`, n={len(contracts)})",
        "",
        f"- **Provider**: `{summary['provider']}`",
        f"- **Route distribution**: `{summary['route_distribution']}`",
        f"- **Total latency**: `{summary['total_latency_sec']:.2f}s` (mean `{summary['mean_latency_sec']:.2f}s/doc`)",
        f"- **Tokens**: `{total_in}` input / `{total_out}` output",
        f"- **Estimated cost**: `${summary['total_estimated_cost_usd']:.6f}`",
        "",
        "```text",
        format_report(eval_report),
        "```",
    ]
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocForge extraction benchmark.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/dev_40.json"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=["auto", "native_text", "ocr_llm", "multimodal_vlm"],
        default="auto",
    )
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--input-type", choices=["pdf", "txt"], default="pdf")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out-dir", type=Path, default=Path("data/results"))
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Keep only contracts with char_length <= max_chars",
    )
    parser.add_argument(
        "--sort-by-length",
        action="store_true",
        help="Sort selected contracts ascending by char_length before applying --limit",
    )
    parser.add_argument(
        "--contract-ids",
        type=str,
        default=None,
        help="Comma-separated list of contract IDs or filenames to evaluate",
    )
    args = parser.parse_args()

    summary = run_benchmark(
        split_path=args.split,
        limit=args.limit,
        mode=args.mode,
        provider=args.provider,
        input_type=args.input_type,
        threshold=args.threshold,
        out_dir=args.out_dir,
        max_chars=args.max_chars,
        sort_by_length=args.sort_by_length,
        contract_ids=args.contract_ids,
    )
    print(format_report(summary["evaluation"]))
    print(
        f"\nRoutes: {summary['route_distribution']} | "
        f"Latency: {summary['total_latency_sec']:.2f}s | "
        f"Cost: ${summary['total_estimated_cost_usd']:.6f}"
    )


if __name__ == "__main__":
    main()
