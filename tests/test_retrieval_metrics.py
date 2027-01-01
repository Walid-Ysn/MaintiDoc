from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from retrieval_metrics import mean_ranking_metrics, mrr_at_k, ndcg_at_k
from scripts.evaluate_reranker import load_queries, score_model
from scripts.finetune_reranker import load_pairs
from scripts.generate_reranker_candidates import _clean_page_text


class RetrievalMetricsTests(unittest.TestCase):
    def test_candidate_generator_masks_email_addresses(self) -> None:
        cleaned = _clean_page_text("Contact: jane.doe@example.com for details.")
        self.assertNotIn("jane.doe@example.com", cleaned)
        self.assertIn("[EMAIL_MASQUE]", cleaned)

    def test_perfect_ranking_has_unit_scores(self) -> None:
        self.assertEqual(ndcg_at_k([3, 1, 0], 5), 1.0)
        self.assertEqual(mrr_at_k([3, 1, 0], 10), 1.0)

    def test_reversed_ranking_is_penalized(self) -> None:
        self.assertLess(ndcg_at_k([0, 1, 3], 5), 1.0)
        self.assertEqual(mrr_at_k([0, 3, 1], 10), 0.5)

    def test_no_relevant_results_score_zero(self) -> None:
        self.assertEqual(mean_ranking_metrics([[0, 0], [0]]), {"nDCG@5": 0.0, "MRR@10": 0.0})

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ndcg_at_k([-1], 5)
        with self.assertRaises(ValueError):
            mrr_at_k([1], 0)
        with self.assertRaises(ValueError):
            mean_ranking_metrics([])

    def test_reranker_training_data_requires_verified_binary_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "pairs.jsonl"
            data_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in (
                        {"query": "question", "passage": "pertinent", "relevance": 1, "verified": True},
                        {"query": "question", "passage": "non pertinent", "relevance": 0, "verified": True},
                    )
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(load_pairs(data_path)), 2)

            data_path.write_text(
                json.dumps({"query": "question", "passage": "texte", "relevance": 2, "verified": True}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "relevance 0/1"):
                load_pairs(data_path)

            data_path.write_text(
                json.dumps({"query": "question", "passage": "texte", "relevance": 1, "verified": False}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "verified=true"):
                load_pairs(data_path)

    def test_evaluator_scores_the_original_candidate_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "evaluation.jsonl"
            data_path.write_text(
                json.dumps(
                    {
                        "query": "question",
                        "results": [
                            {"text": "pertinent", "relevance": 2},
                            {"text": "non pertinent", "relevance": 0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            queries = load_queries(data_path)
            self.assertEqual(score_model(queries, "none"), {"nDCG@5": 1.0, "MRR@10": 1.0})


if __name__ == "__main__":
    unittest.main()