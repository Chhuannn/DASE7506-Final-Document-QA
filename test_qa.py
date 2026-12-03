"""Small correctness checks for scoring, leakage boundaries and fixed retrieval."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import qa


class CorrectnessTests(unittest.TestCase):
    def test_official_squad_metric_parity(self):
        path = qa.RAW / "evaluate-v1.1.py"
        spec = importlib.util.spec_from_file_location("official", path)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        fixtures = [("The Eiffel Tower!", "Eiffel Tower"), ("red blue", "blue green"),
                    ("", "Paris"), ("NO_ANSWER", "2010"), ("10,000", "10000"),
                    ("the", "a"), ("U.S.", "US"), ("a cat cat", "cat dog")]
        for pred, gold in fixtures:
            actual = qa.metrics(pred, [{"text": gold}])
            self.assertEqual(actual["em"], float(official.exact_match_score(pred, gold)))
            self.assertAlmostEqual(actual["f1"], official.f1_score(pred, gold))
        questions = qa.jsonl(qa.DATA / "dev.jsonl")
        for q in questions:
            for pred in ["", q["answers"][0]["text"], q["question"]]:
                golds = [a["text"] for a in q["answers"]]
                actual = qa.metrics(pred, q["answers"])
                self.assertEqual(actual["em"], official.metric_max_over_ground_truths(official.exact_match_score, pred, golds))
                self.assertAlmostEqual(actual["f1"], official.metric_max_over_ground_truths(official.f1_score, pred, golds))

    def test_bm25_formula_ties_and_prefixes(self):
        corpus = [{"id": "b", "text": "rare common"}, {"id": "a", "text": "rare common"},
                  {"id": "c", "text": "common other"}]
        index = qa.BM25(corpus)
        ranking = index.search("rare", k=3)
        self.assertEqual([r["id"] for r in ranking], ["a", "b", "c"])
        self.assertAlmostEqual(ranking[0]["score"], qa.math.log(1 + 1.5 / 2.5))
        self.assertEqual(index.search("rare rare", 3), ranking)
        self.assertEqual(index.search("rare", 1), ranking[:1])

    def test_schema_uses_only_supplied_ids(self):
        schema = qa.output_schema(["p2", "p1"])
        self.assertEqual(schema["properties"]["citation"]["enum"], ["", "p2", "p1"])
        self.assertEqual(qa.output_schema([])["properties"]["citation"]["enum"], [""])
        self.assertEqual(schema["required"], ["answer", "citation"])

    def test_data_isolation_and_complete_evidence(self):
        qa.verify_data()
        corpus = qa.jsonl(qa.DATA / "corpus.jsonl")
        dev = qa.jsonl(qa.DATA / "dev.jsonl")
        test = qa.jsonl(qa.DATA / "test_candidates.jsonl")
        self.assertEqual(len(corpus), 1000)
        self.assertEqual(len(dev), 20)
        self.assertEqual(len({r["text"] for r in corpus}), 1000)
        self.assertTrue(all(set(r) == {"id", "text"} for r in corpus))
        self.assertFalse({q["article_id"] for q in dev} & {q["article_id"] for q in test})
        self.assertFalse({q["id"] for q in dev} & {q["id"] for q in test})
        ids = {r["id"] for r in corpus}
        self.assertTrue(all(q["gold_paragraph_id"] in ids for q in dev + test))

    def test_invalid_and_missing_predictions_count_as_zero(self):
        q = qa.jsonl(qa.DATA / "dev.jsonl")[0]
        with tempfile.TemporaryDirectory(dir=qa.ROOT) as temp:
            out = Path(temp)
            qa.write(out / "run.json", {"split": "dev", "question_ids": [q["id"]],
                "conditions": ["closed", "top1"], "config": qa.config()})
            qa.write_jsonl(out / "predictions.jsonl", [{"question_id": q["id"],
                "condition": "closed", "answer": q["answers"][0]["text"], "citation": "", "retrieved": [],
                "response": {}, "wall_seconds": 1, "error": "invalid_schema"}])
            summary = qa.score(out)
            self.assertEqual(summary["conditions"]["closed"]["em"], 0)
            self.assertEqual(summary["conditions"]["top1"]["em"], 0)
            self.assertEqual(summary["conditions"]["top1"]["invalid_outputs"], 1)


if __name__ == "__main__":
    unittest.main()
