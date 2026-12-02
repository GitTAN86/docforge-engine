"""Unit tests for src/eval.py metrics, normalization, null-handling, and error breakdown."""

import unittest

from src.eval import (
    best_span_similarity,
    coerce_spans,
    evaluate_predictions,
    format_report,
    normalize_text,
    token_jaccard,
)


def _make_split(contracts: list[dict]) -> dict:
    return {
        "metadata": {
            "split": "unit_test",
            "categories": [
                "Document Name",
                "Cap On Liability",
                "Renewal Term",
            ],
        },
        "contracts": contracts,
    }


class TestTextNormalizationAndJaccard(unittest.TestCase):
    def test_normalize_text_punctuation_and_quotes(self) -> None:
        raw = "  “MARKETING AFFILIATE AGREEMENT” — May 8, 2014!  "
        self.assertEqual(normalize_text(raw), "marketing affiliate agreement may 8 2014")

    def test_token_jaccard_exact_and_partial(self) -> None:
        self.assertEqual(token_jaccard("State of Delaware", "State of Delaware."), 1.0)
        self.assertEqual(token_jaccard("", ""), 1.0)
        self.assertEqual(token_jaccard("Delaware", ""), 0.0)
        # overlap: {delaware} / {state, of, delaware, law} = 1/4 = 0.25
        self.assertAlmostEqual(
            token_jaccard("Delaware law", "State of Delaware"), 0.25, places=4
        )

    def test_coerce_spans_handles_null_sentinels(self) -> None:
        self.assertEqual(coerce_spans(None), [])
        self.assertEqual(coerce_spans(""), [])
        self.assertEqual(coerce_spans("N/A"), [])
        self.assertEqual(coerce_spans([]), [])
        self.assertEqual(coerce_spans(["null", "  Valid Span  "]), ["Valid Span"])
        self.assertEqual(coerce_spans({"spans": ["Clause A"]}), ["Clause A"])

    def test_best_span_similarity_multi_span_join(self) -> None:
        sim, exact = best_span_similarity(
            ["Company liability is capped at $100,000"],
            ["Company liability", "is capped at $100,000"],
        )
        self.assertEqual(sim, 1.0)
        self.assertTrue(exact)


class TestEvaluatePredictions(unittest.TestCase):
    def setUp(self) -> None:
        self.split = _make_split(
            [
                {
                    "contract_id": "c1",
                    "filename": "c1.pdf",
                    "ground_truth": {
                        "Document Name": {"spans": ["MASTER SERVICES AGREEMENT"]},
                        "Cap On Liability": {
                            "spans": ["Liability shall not exceed fees paid in the prior 12 months."]
                        },
                        "Renewal Term": {"spans": []},
                    },
                },
                {
                    "contract_id": "c2",
                    "filename": "c2.pdf",
                    "ground_truth": {
                        "Document Name": {"spans": ["LICENSE AGREEMENT"]},
                        "Cap On Liability": {"spans": []},
                        "Renewal Term": {"spans": ["Automatically renews for one year terms."]},
                    },
                },
            ]
        )

    def test_perfect_predictions(self) -> None:
        preds = {
            "c1": {
                "document_name": "MASTER SERVICES AGREEMENT",
                "cap_on_liability": ["Liability shall not exceed fees paid in the prior 12 months."],
                "renewal_term": None,
            },
            "c2": {
                "Document Name": "LICENSE AGREEMENT",
                "Cap On Liability": [],
                "Renewal Term": ["Automatically renews for one year terms."],
            },
        }
        report = evaluate_predictions(self.split, preds, threshold=0.5)
        micro = report["summary"]["micro"]
        self.assertEqual(micro["precision"], 1.0)
        self.assertEqual(micro["recall"], 1.0)
        self.assertEqual(micro["f1"], 1.0)
        self.assertEqual(micro["null_handling_accuracy"], 1.0)
        self.assertEqual(micro["tn"], 2)

    def test_error_breakdown_spurious_missed_and_mismatch(self) -> None:
        preds = {
            "c1": {
                "Document Name": "MASTER SERVICES AGREEMENT",  # TP
                "Cap On Liability": "Completely unrelated text about governing law",  # FP_mismatch
                "Renewal Term": "Renews for 5 years",  # FP_spurious (GT is empty)
            },
            "c2": {
                "Document Name": "LICENSE AGREEMENT",  # TP
                "Cap On Liability": None,  # TN
                "Renewal Term": None,  # FN_missed
            },
        }
        report = evaluate_predictions(self.split, preds, threshold=0.5)
        micro = report["summary"]["micro"]
        self.assertEqual(micro["tp"], 2)
        self.assertEqual(micro["tn"], 1)
        self.assertEqual(micro["fp_spurious"], 1)
        self.assertEqual(micro["fp_mismatch"], 1)
        self.assertEqual(micro["fn_missed"], 1)
        # Precision = 2 / (2 + 1 + 1) = 0.5; Recall = 2 / (2 + 1 + 1) = 0.5
        self.assertEqual(micro["precision"], 0.5)
        self.assertEqual(micro["recall"], 0.5)
        self.assertEqual(micro["f1"], 0.5)
        # Null accuracy = TN / (TN + FP_spurious) = 1 / 2 = 0.5
        self.assertEqual(micro["null_handling_accuracy"], 0.5)

        cap_err = report["per_category"]["Cap On Liability"]["sample_errors"]
        self.assertEqual(len(cap_err), 1)
        self.assertEqual(cap_err[0]["error_type"], "fp_mismatch")

        rendered = format_report(report)
        self.assertIn("DocForge Evaluation Report", rendered)


if __name__ == "__main__":
    unittest.main()
