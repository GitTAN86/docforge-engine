"""Evaluation harness for DocForge CUAD extraction predictions."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

NULL_SENTINELS = {"", "null", "none", "n/a", "na", "not applicable", "[]"}

SNAKE_TO_CUAD: dict[str, str] = {
    "document_name": "Document Name",
    "parties": "Parties",
    "agreement_date": "Agreement Date",
    "effective_date": "Effective Date",
    "expiration_date": "Expiration Date",
    "governing_law": "Governing Law",
    "renewal_term": "Renewal Term",
    "notice_period_to_terminate_renewal": "Notice Period To Terminate Renewal",
    "termination_for_convenience": "Termination For Convenience",
    "cap_on_liability": "Cap On Liability",
}


def normalize_text(text: str) -> str:
    """Normalize text for span comparison: NFKC, lowercase, strip punctuation & extra spaces."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize(text: str) -> list[str]:
    """Split normalized text into whitespace-delimited tokens."""
    norm = normalize_text(text)
    return norm.split() if norm else []


def token_jaccard(pred: str, gold: str) -> float:
    """Compute token-level Jaccard similarity between two strings."""
    pred_tokens = set(tokenize(pred))
    gold_tokens = set(tokenize(gold))
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    intersection = len(pred_tokens & gold_tokens)
    union = len(pred_tokens | gold_tokens)
    return intersection / union


def coerce_spans(value: Any) -> list[str]:
    """Normalize a predicted or ground-truth field value into a list of non-empty spans."""
    if value is None:
        return []
    if isinstance(value, dict):
        if "spans" in value:
            return coerce_spans(value["spans"])
        if "value" in value:
            return coerce_spans(value["value"])
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in NULL_SENTINELS:
            return []
        return [stripped]
    if isinstance(value, (list, tuple)):
        spans: list[str] = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s and s.lower() not in NULL_SENTINELS:
                spans.append(s)
        return spans
    s = str(value).strip()
    return [] if s.lower() in NULL_SENTINELS else [s]


def best_span_similarity(pred_spans: list[str], gold_spans: list[str]) -> tuple[float, bool]:
    """Return (max_token_jaccard, exact_normalized_match) across span pairs and joined text."""
    if not pred_spans and not gold_spans:
        return 1.0, True
    if not pred_spans or not gold_spans:
        return 0.0, False

    best_jaccard = 0.0
    exact_match = False

    for p in pred_spans:
        p_norm = normalize_text(p)
        for g in gold_spans:
            g_norm = normalize_text(g)
            if p_norm and p_norm == g_norm:
                exact_match = True
            j = token_jaccard(p, g)
            if j > best_jaccard:
                best_jaccard = j

    # Also compare concatenated spans in case multi-span boundaries differ
    joined_pred = " ".join(pred_spans)
    joined_gold = " ".join(gold_spans)
    if normalize_text(joined_pred) == normalize_text(joined_gold):
        exact_match = True
    joined_jaccard = token_jaccard(joined_pred, joined_gold)
    best_jaccard = max(best_jaccard, joined_jaccard)

    return best_jaccard, exact_match


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den > 0 else default


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return precision, recall, f1


def _normalize_predictions_map(
    raw_predictions: dict[str, Any] | list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Convert list or dict predictions into {contract_id: {cuad_category: value}}."""
    if isinstance(raw_predictions, list):
        by_id: dict[str, dict[str, Any]] = {}
        for item in raw_predictions:
            cid = item.get("contract_id") or item.get("filename")
            if cid:
                fields = item.get("predictions", item.get("fields", item))
                by_id[str(cid)] = fields
        raw_map = by_id
    else:
        raw_map = raw_predictions

    normalized: dict[str, dict[str, Any]] = {}
    for cid, fields in raw_map.items():
        if not isinstance(fields, dict):
            normalized[cid] = {}
            continue
        mapped: dict[str, Any] = {}
        for k, v in fields.items():
            canonical = SNAKE_TO_CUAD.get(k, k)
            mapped[canonical] = v
        normalized[cid] = mapped
    return normalized


def evaluate_predictions(
    split_data: dict[str, Any],
    raw_predictions: dict[str, Any] | list[dict[str, Any]],
    threshold: float = 0.5,
    field_thresholds: dict[str, float] | None = None,
    max_error_samples: int = 5,
) -> dict[str, Any]:
    """Evaluate predictions against a CUAD split and return detailed metrics & error breakdown."""
    categories: list[str] = split_data["metadata"]["categories"]
    contracts: list[dict[str, Any]] = split_data["contracts"]
    preds_by_id = _normalize_predictions_map(raw_predictions)
    thresholds = field_thresholds or {}

    per_category: dict[str, dict[str, Any]] = {}
    total_tp = total_tn = total_fp_spurious = total_fp_mismatch = total_fn_missed = 0

    for cat in categories:
        cat_thresh = thresholds.get(cat, threshold)
        tp = tn = fp_spurious = fp_mismatch = fn_missed = exact_matches = 0
        jaccards: list[float] = []
        error_samples: list[dict[str, Any]] = []

        for contract in contracts:
            cid = contract["contract_id"]
            gold_spans = coerce_spans(contract["ground_truth"].get(cat, {}).get("spans", []))
            pred_map = preds_by_id.get(cid, preds_by_id.get(contract.get("filename", ""), {}))
            pred_spans = coerce_spans(pred_map.get(cat))

            if not gold_spans and not pred_spans:
                tn += 1
                jaccards.append(1.0)
            elif not gold_spans and pred_spans:
                fp_spurious += 1
                jaccards.append(0.0)
                if len(error_samples) < max_error_samples:
                    error_samples.append(
                        {
                            "contract_id": cid,
                            "error_type": "fp_spurious",
                            "pred": pred_spans,
                            "gold": [],
                            "jaccard": 0.0,
                        }
                    )
            elif gold_spans and not pred_spans:
                fn_missed += 1
                jaccards.append(0.0)
                if len(error_samples) < max_error_samples:
                    error_samples.append(
                        {
                            "contract_id": cid,
                            "error_type": "fn_missed",
                            "pred": [],
                            "gold": gold_spans,
                            "jaccard": 0.0,
                        }
                    )
            else:
                sim, is_exact = best_span_similarity(pred_spans, gold_spans)
                jaccards.append(sim)
                if is_exact:
                    exact_matches += 1
                if sim >= cat_thresh:
                    tp += 1
                else:
                    fp_mismatch += 1
                    if len(error_samples) < max_error_samples:
                        error_samples.append(
                            {
                                "contract_id": cid,
                                "error_type": "fp_mismatch",
                                "pred": pred_spans,
                                "gold": gold_spans,
                                "jaccard": round(sim, 4),
                            }
                        )

        fp = fp_spurious + fp_mismatch
        fn = fn_missed + fp_mismatch
        precision, recall, f1 = _compute_prf(tp, fp, fn)
        null_acc = _safe_div(tn, tn + fp_spurious, default=1.0)
        presence_acc = _safe_div(tp + fp_mismatch + tn, len(contracts), default=0.0)
        non_null_gold = tp + fp_mismatch + fn_missed

        per_category[cat] = {
            "threshold": cat_thresh,
            "support_positive": non_null_gold,
            "support_negative": tn + fp_spurious,
            "tp": tp,
            "tn": tn,
            "fp_spurious": fp_spurious,
            "fp_mismatch": fp_mismatch,
            "fn_missed": fn_missed,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "exact_match_rate": round(_safe_div(exact_matches, non_null_gold), 4),
            "mean_jaccard": round(_safe_div(sum(jaccards), len(jaccards)), 4),
            "null_handling_accuracy": round(null_acc, 4),
            "presence_accuracy": round(presence_acc, 4),
            "sample_errors": error_samples,
        }

        total_tp += tp
        total_tn += tn
        total_fp_spurious += fp_spurious
        total_fp_mismatch += fp_mismatch
        total_fn_missed += fn_missed

    micro_fp = total_fp_spurious + total_fp_mismatch
    micro_fn = total_fn_missed + total_fp_mismatch
    micro_p, micro_r, micro_f1 = _compute_prf(total_tp, micro_fp, micro_fn)

    n_cats = len(categories) or 1
    macro_p = sum(m["precision"] for m in per_category.values()) / n_cats
    macro_r = sum(m["recall"] for m in per_category.values()) / n_cats
    macro_f1 = sum(m["f1"] for m in per_category.values()) / n_cats
    macro_null = sum(m["null_handling_accuracy"] for m in per_category.values()) / n_cats
    micro_null = _safe_div(total_tn, total_tn + total_fp_spurious, default=1.0)

    return {
        "summary": {
            "split": split_data["metadata"].get("split", "unknown"),
            "num_contracts": len(contracts),
            "default_threshold": threshold,
            "micro": {
                "precision": round(micro_p, 4),
                "recall": round(micro_r, 4),
                "f1": round(micro_f1, 4),
                "null_handling_accuracy": round(micro_null, 4),
                "tp": total_tp,
                "tn": total_tn,
                "fp_spurious": total_fp_spurious,
                "fp_mismatch": total_fp_mismatch,
                "fn_missed": total_fn_missed,
            },
            "macro": {
                "precision": round(macro_p, 4),
                "recall": round(macro_r, 4),
                "f1": round(macro_f1, 4),
                "null_handling_accuracy": round(macro_null, 4),
            },
        },
        "per_category": per_category,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format evaluation report as a human-readable CLI table."""
    s = report["summary"]
    lines = [
        f"DocForge Evaluation Report — split={s['split']} (n={s['num_contracts']}, threshold={s['default_threshold']})",
        f"Micro: P={s['micro']['precision']:.3f}  R={s['micro']['recall']:.3f}  F1={s['micro']['f1']:.3f}  NullAcc={s['micro']['null_handling_accuracy']:.3f}",
        f"Macro: P={s['macro']['precision']:.3f}  R={s['macro']['recall']:.3f}  F1={s['macro']['f1']:.3f}  NullAcc={s['macro']['null_handling_accuracy']:.3f}",
        "",
        f"{'Category':36s} | {'P':>5s} | {'R':>5s} | {'F1':>5s} | {'NullAcc':>7s} | {'TP':>3s} {'TN':>3s} {'FPs':>3s} {'FPm':>3s} {'FN':>3s}",
        "-" * 92,
    ]
    for cat, m in report["per_category"].items():
        lines.append(
            f"{cat:36s} | {m['precision']:5.3f} | {m['recall']:5.3f} | {m['f1']:5.3f} | "
            f"{m['null_handling_accuracy']:7.3f} | {m['tp']:3d} {m['tn']:3d} "
            f"{m['fp_spurious']:3d} {m['fp_mismatch']:3d} {m['fn_missed']:3d}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocForge predictions on a CUAD split.")
    parser.add_argument("--split", type=Path, required=True, help="Path to dev_40.json or test_60.json")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions JSON")
    parser.add_argument("--threshold", type=float, default=0.5, help="Token-Jaccard match threshold")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for JSON report")
    args = parser.parse_args()

    split_data = json.loads(args.split.read_text(encoding="utf-8"))
    raw_preds = json.loads(args.predictions.read_text(encoding="utf-8"))

    report = evaluate_predictions(split_data, raw_preds, threshold=args.threshold)
    print(format_report(report))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out}")


if __name__ == "__main__":
    main()
