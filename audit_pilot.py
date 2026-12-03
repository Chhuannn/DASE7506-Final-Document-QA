"""Audit actual saved calls, compare aggregate scoring, and freeze formal size."""
import argparse
import importlib.util
import statistics

import qa


def audit(run_dir, freeze=False):
    run_dir = qa.Path(run_dir)
    cfg = qa.config()
    qa.verify_data()
    meta = qa.read(run_dir / "run.json")
    assert meta["split"] == "dev"
    assert meta["config_sha256"] == qa.digest(qa.ROOT / "config.json")
    assert meta["code_sha256"] == qa.digest(qa.ROOT / "qa.py")
    assert meta["conditions"] == cfg["conditions"]
    questions = qa.jsonl(qa.DATA / "dev.jsonl")
    assert meta["question_ids"] == [q["id"] for q in questions]
    by_qid = {q["id"]: q for q in questions}
    corpus = qa.jsonl(qa.DATA / "corpus.jsonl")
    by_pid = {p["id"]: p for p in corpus}
    index = qa.BM25(corpus, **cfg["bm25"])
    records = qa.jsonl(run_dir / "predictions.jsonl")
    assert len(records) == len(questions) * len(cfg["conditions"])
    assert len({(r["question_id"], r["condition"]) for r in records}) == len(records)
    for r in records:
        q = by_qid[r["question_id"]]
        ranking = index.search(q["question"])
        assert r["ranking_top5"] == ranking
        condition = r["condition"]
        ids = ([q["gold_paragraph_id"]] if condition == "oracle"
            else [p["id"] for p in ranking[:int(condition[-1])]] if condition.startswith("top") else [])
        assert [p["id"] for p in r["retrieved"]] == ids
        assert r["request"]["prompt"] == qa.make_prompt(q["question"], [by_pid[p] for p in ids])
        assert r["request"]["system"] == cfg["system_prompt"]
        assert r["request"]["options"] == cfg["options"]
        assert r["request"]["format"] == qa.output_schema(ids)
        assert r["response"].get("prompt_eval_count", 0) + cfg["options"]["num_predict"] < cfg["options"]["num_ctx"]
        if not r["error"]:
            assert r["citation"] in ids + [""]
    summary = qa.score(run_dir)
    spec = importlib.util.spec_from_file_location("official", qa.RAW / "evaluate-v1.1.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    squad_subset = [{"paragraphs": [{"qas": [{"id": q["id"], "answers": q["answers"]}]} for q in questions]}]
    for c in cfg["conditions"]:
        predictions = {r["question_id"]: r["answer"] if not r["error"] else "" for r in records if r["condition"] == c}
        reference_scores = official.compute_score(squad_subset, predictions)
        assert abs(reference_scores["exact_match"] - summary["conditions"][c]["em"]) < 1e-9
        assert abs(reference_scores["f1"] - summary["conditions"][c]["f1"]) < 1e-9
    scored = qa.jsonl(run_dir / "scored.jsonl")
    breakdown = {}
    for c in ["top1", "top3", "top5"]:
        group = [r for r in scored if r["condition"] == c]
        hits = [r for r in group if r["retrieval_hit"]]
        misses = [r for r in group if not r["retrieval_hit"]]
        breakdown[c] = {"hit_n": len(hits), "hit_em": 100 * statistics.mean(r["em"] for r in hits) if hits else None,
            "miss_n": len(misses), "miss_em": 100 * statistics.mean(r["em"] for r in misses) if misses else None,
            "citation_id_valid_n": sum(r["citation_id_valid"] for r in group),
            "citation_is_gold_n": sum(r["citation_is_gold"] for r in group)}
    audit_result = {"created_utc": qa.now(), "complete_calls": len(records),
        "ranking_prompt_schema_and_token_checks": "passed", "official_aggregate_scoring_parity": "passed",
        "max_actual_input_tokens": max(r["response"].get("prompt_eval_count", 0) for r in records),
        "max_conservative_token_bound": max(r["input_byte_token_upper_bound"] for r in records),
        "retrieval_breakdown": breakdown, "pilot_gate_passed": summary["pilot_gate_passed"],
        "prediction_sha256": qa.digest(run_dir / "predictions.jsonl")}
    qa.write(run_dir / "audit.json", audit_result)
    if freeze:
        if not summary["pilot_gate_passed"]:
            raise ValueError("Pilot failed gate: do not freeze a formal experiment yet")
        candidates = qa.jsonl(qa.DATA / "test_candidates.jsonl")
        max_bounds = {c: 0 for c in cfg["conditions"]}
        for q in candidates:
            ranking = index.search(q["question"])
            for c in cfg["conditions"]:
                ids = ([q["gold_paragraph_id"]] if c == "oracle" else
                    [p["id"] for p in ranking[:int(c[-1])]] if c.startswith("top") else [])
                prompt = qa.make_prompt(q["question"], [by_pid[p] for p in ids])
                bound = len((cfg["system_prompt"] + prompt).encode("utf-8")) + 256 + cfg["options"]["num_predict"]
                max_bounds[c] = max(max_bounds[c], bound)
        assert max(max_bounds.values()) < cfg["options"]["num_ctx"], "A formal condition would exceed the context window"
        qa.write(qa.ROOT / "formal_input_preflight.json", {"max_byte_token_bounds": max_bounds, "passed": True,
            "note": "Checks inputs only, including diagnostic source paragraphs; no formal model calls or answer-based selection."})
        seconds_per_question = sum(s["mean_seconds"] for s in summary["conditions"].values())
        test_size = cfg["candidate_test_size"]
        plan = {"created_utc": qa.now(), "status": "frozen_not_run", "test_size": test_size,
            "corpus_size": cfg["corpus_size"], "conditions": cfg["conditions"],
            "model_calls": test_size * len(cfg["conditions"]), "pilot_source": str(run_dir.relative_to(qa.ROOT) if run_dir.is_absolute() else run_dir),
            "pilot_prediction_sha256": audit_result["prediction_sha256"], "pilot_gate_passed": True,
            "config_sha256": qa.digest(qa.ROOT / "config.json"), "code_sha256": qa.digest(qa.ROOT / "qa.py"),
            "manifest_sha256": qa.digest(qa.DATA / "manifest.json"),
            "model_digest": meta["model_digest"], "runtime": meta["environment"]["ollama"],
            "question_ids": [q["id"] for q in candidates[:test_size]],
            "estimated_minutes": seconds_per_question * test_size / 60,
            "planning_minutes_with_50_percent_margin": seconds_per_question * test_size * 1.5 / 60,
            "estimated_input_tokens": sum(s["mean_input_tokens"] for s in summary["conditions"].values()) * test_size,
            "estimated_output_tokens": sum(s["mean_output_tokens"] for s in summary["conditions"].values()) * test_size,
            "selection_reason": "200 unique question paragraphs across 38 held-out articles, with 1000 corpus paragraphs; improves precision over 100 questions while measured local runtime remains manageable. No formal model answers inspected.",
            "primary_comparisons": [["closed", "top1"], ["top1", "top3"], ["top3", "top5"]],
            "analysis_plan": "Report EM, token F1, original-source Recall@k, input/output tokens and latency for all questions; oracle separately. Use same-question differences and 10000 paired article-cluster bootstrap resamples (seed 20261203) for accuracy/F1 intervals; Holm-adjust the three primary pairwise EM comparisons if testing significance. Do not claim small pilot differences are significant. Manually inspect 20 preselected test question IDs (first 20 in the frozen order), all 3 retrieval conditions, for citation support after scoring; publish supporting/unsupported/unclear labels and criteria.",
            "limitations": ["Public old data may have been in model training", "Custom 1000-paragraph corpus, not official full SQuAD evaluation", "Single model, quantization, seed and hardware", "Only 20 development questions; no promise of formal accuracy", "Source hit and citation ID equality do not establish semantic support", "Articles are statistical clusters; raw question count overstates independent topics"]}
        target = qa.ROOT / "formal_plan.json"
        if target.exists():
            raise FileExistsError("Formal plan already exists; preserve existing preregistration")
        qa.write(target, plan)
        print(f"Frozen {test_size} test questions, {plan['model_calls']} calls; estimate {plan['estimated_minutes']:.1f} minutes, reserve {plan['planning_minutes_with_50_percent_margin']:.1f} minutes")
    print("Pilot audit passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    audit(args.run, args.freeze)
