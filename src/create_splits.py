"""Create deterministic, stratified dev (40) and test (60) splits from CUAD master_clauses.csv."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import unicodedata
from pathlib import Path
from typing import Any

TARGET_CATEGORIES: list[str] = [
    "Document Name",
    "Parties",
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Governing Law",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Termination For Convenience",
    "Cap On Liability",
]


def _normalize_name(name: str) -> str:
    """Normalize filename for case-insensitive and Unicode-safe matching."""
    return unicodedata.normalize("NFC", name).strip().lower()


def _build_file_index(root: Path, pattern: str) -> dict[str, Path]:
    """Index files under root by normalized basename."""
    index: dict[str, Path] = {}
    for path in sorted(root.rglob(pattern)):
        if path.is_file():
            index[_normalize_name(path.name)] = path
    return index


def _parse_spans(raw_value: str) -> list[str]:
    """Parse CUAD stringified list column into a clean list of non-empty spans."""
    val = (raw_value or "").strip()
    if not val or val == "[]":
        return []
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    return [val]


def _get_answer_column(row: dict[str, str], category: str) -> str:
    """Handle CUAD's inconsistent '-Answer' vs '- Answer' header naming."""
    for suffix in ("-Answer", "- Answer"):
        col = f"{category}{suffix}"
        if col in row:
            return (row[col] or "").strip()
    return ""


def load_valid_contracts(
    csv_path: Path,
    txt_dir: Path,
    pdf_dir: Path,
    repo_root: Path,
    categories: list[str],
) -> tuple[list[dict[str, Any]], int]:
    """Load CUAD rows that resolve cleanly to both .txt and .pdf files on disk."""
    txt_index = _build_file_index(txt_dir, "*.txt")
    pdf_index = _build_file_index(pdf_dir, "*")

    contracts: list[dict[str, Any]] = []
    skipped = 0

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = (row.get("Filename") or "").strip()
            if not filename:
                skipped += 1
                continue

            stem = Path(filename).stem
            txt_path = txt_index.get(_normalize_name(f"{stem}.txt"))
            pdf_path = pdf_index.get(_normalize_name(filename))
            if txt_path is None or pdf_path is None:
                skipped += 1
                continue

            ground_truth: dict[str, dict[str, Any]] = {}
            presence: dict[str, int] = {}
            for cat in categories:
                spans = _parse_spans(row.get(cat, ""))
                answer = _get_answer_column(row, cat)
                ground_truth[cat] = {"spans": spans, "answer": answer}
                presence[cat] = 1 if spans else 0

            contracts.append(
                {
                    "contract_id": stem,
                    "filename": filename,
                    "txt_path": str(txt_path.relative_to(repo_root)),
                    "pdf_path": str(pdf_path.relative_to(repo_root)),
                    "ground_truth": ground_truth,
                    "_presence": presence,
                }
            )

    return contracts, skipped


def stratified_subsample(
    contracts: list[dict[str, Any]],
    categories: list[str],
    dev_size: int,
    test_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Greedily select disjoint dev and test splits matching dataset prevalence."""
    if dev_size + test_size > len(contracts):
        raise ValueError(
            f"Requested dev({dev_size}) + test({test_size}) > available({len(contracts)})"
        )

    rng = random.Random(seed)
    pool = list(contracts)
    rng.shuffle(pool)

    total = len(pool)
    prevalence = {
        cat: sum(c["_presence"][cat] for c in pool) / total for cat in categories
    }

    dev_target = {cat: round(prevalence[cat] * dev_size) for cat in categories}
    test_target = {cat: round(prevalence[cat] * test_size) for cat in categories}

    dev_counts = {cat: 0 for cat in categories}
    test_counts = {cat: 0 for cat in categories}
    dev_split: list[dict[str, Any]] = []
    test_split: list[dict[str, Any]] = []
    used: set[int] = set()

    def _deficit_score(
        candidate: dict[str, Any],
        counts: dict[str, int],
        targets: dict[str, int],
    ) -> float:
        """Higher score means the candidate reduces more weighted positive deficits."""
        score = 0.0
        for cat in categories:
            rem_deficit = targets[cat] - counts[cat]
            has_cat = candidate["_presence"][cat]
            # Weight rarer categories higher so they are balanced first
            weight = 1.0 / max(prevalence[cat], 0.05)
            if has_cat and rem_deficit > 0:
                score += weight * (rem_deficit / max(targets[cat], 1))
            elif has_cat and rem_deficit <= 0:
                score -= 0.25 * weight
        return score

    # Alternate assigning to dev and test proportional to their target sizes
    total_needed = dev_size + test_size
    for step in range(total_needed):
        need_dev = len(dev_split) < dev_size
        need_test = len(test_split) < test_size
        if need_dev and need_test:
            # Maintain ~dev_size : test_size ratio during selection
            assign_dev = (len(dev_split) / dev_size) <= (len(test_split) / test_size)
        else:
            assign_dev = need_dev

        counts = dev_counts if assign_dev else test_counts
        targets = dev_target if assign_dev else test_target

        best_idx = -1
        best_score = float("-inf")
        for idx, cand in enumerate(pool):
            if idx in used:
                continue
            s = _deficit_score(cand, counts, targets)
            if s > best_score:
                best_score = s
                best_idx = idx

        chosen = pool[best_idx]
        used.add(best_idx)
        for cat in categories:
            counts[cat] += chosen["_presence"][cat]
        if assign_dev:
            dev_split.append(chosen)
        else:
            test_split.append(chosen)

    return dev_split, test_split


def _summarize_split(
    split_name: str,
    split_contracts: list[dict[str, Any]],
    categories: list[str],
    seed: int,
    source_csv: str,
) -> dict[str, Any]:
    """Format split payload with metadata and clean contract records."""
    n = len(split_contracts)
    prevalence = {}
    for cat in categories:
        cnt = sum(1 for c in split_contracts if c["ground_truth"][cat]["spans"])
        prevalence[cat] = {"count": cnt, "rate": round(cnt / n, 4) if n else 0.0}

    clean_contracts = [
        {
            "contract_id": c["contract_id"],
            "filename": c["filename"],
            "txt_path": c["txt_path"],
            "pdf_path": c["pdf_path"],
            "ground_truth": c["ground_truth"],
        }
        for c in sorted(split_contracts, key=lambda x: x["contract_id"])
    ]

    return {
        "metadata": {
            "split": split_name,
            "seed": seed,
            "num_contracts": n,
            "source_csv": source_csv,
            "categories": categories,
            "category_prevalence": prevalence,
        },
        "contracts": clean_contracts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create deterministic stratified dev_40 and test_60 CUAD splits."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-size", type=int, default=40)
    parser.add_argument("--test-size", type=int, default=60)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/raw/master_clauses.csv"),
    )
    parser.add_argument(
        "--txt-dir",
        type=Path,
        default=Path("data/raw/full_contract_txt"),
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("data/raw/full_contract_pdf"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/splits"),
    )
    args = parser.parse_args()

    repo_root = Path(".").resolve()
    csv_path = (repo_root / args.csv).resolve()
    txt_dir = (repo_root / args.txt_dir).resolve()
    pdf_dir = (repo_root / args.pdf_dir).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    contracts, skipped = load_valid_contracts(
        csv_path, txt_dir, pdf_dir, repo_root, TARGET_CATEGORIES
    )
    print(
        f"Loaded {len(contracts)} valid contracts (skipped {skipped} with missing txt/pdf)."
    )

    dev_contracts, test_contracts = stratified_subsample(
        contracts, TARGET_CATEGORIES, args.dev_size, args.test_size, args.seed
    )

    dev_payload = _summarize_split(
        f"dev_{args.dev_size}", dev_contracts, TARGET_CATEGORIES, args.seed, str(args.csv)
    )
    test_payload = _summarize_split(
        f"test_{args.test_size}",
        test_contracts,
        TARGET_CATEGORIES,
        args.seed,
        str(args.csv),
    )

    dev_out = out_dir / f"dev_{args.dev_size}.json"
    test_out = out_dir / f"test_{args.test_size}.json"
    dev_out.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")
    test_out.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")

    print(f"\nWrote {dev_out} ({len(dev_contracts)}) and {test_out} ({len(test_contracts)})")
    print(f"\n{'Category':38s} | {'Full':>7s} | {'Dev':>7s} | {'Test':>7s}")
    print("-" * 68)
    for cat in TARGET_CATEGORIES:
        full_rate = sum(c["_presence"][cat] for c in contracts) / len(contracts)
        dev_rate = dev_payload["metadata"]["category_prevalence"][cat]["rate"]
        test_rate = test_payload["metadata"]["category_prevalence"][cat]["rate"]
        print(
            f"{cat:38s} | {full_rate*100:6.1f}% | {dev_rate*100:6.1f}% | {test_rate*100:6.1f}%"
        )


if __name__ == "__main__":
    main()
