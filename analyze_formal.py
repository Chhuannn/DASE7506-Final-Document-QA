"""Audit saved formal predictions and generate English results; no model calls."""
from collections import Counter, defaultdict
from datetime import datetime
import importlib.util
import math
from pathlib import Path
import random
import statistics

import qa


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[min(lower + 1, len(ordered) - 1)] * fraction


def interval(values):
    return [percentile(values, .025), percentile(values, .975)]


def main():
    run_dir = qa.ROOT / "runs/formal"
    output = run_dir / "analysis"
    plan = qa.read(qa.ROOT / "formal_plan.json")
    meta = qa.read(run_dir / "run.json")
    summary = qa.read(run_dir / "summary.json")
    status = qa.read(run_dir / "status.json")
    completion = qa.read(run_dir / "completion_check.json")
    cfg = meta["config"]
    qa.verify_data()
    for path, key in [(qa.ROOT / "qa.py", "code_sha256"), (qa.ROOT / "config.json", "config_sha256"),
                      (qa.DATA / "manifest.json", "manifest_sha256")]:
        assert qa.digest(path) == plan[key] == meta[key]
    assert qa.digest(run_dir / "predictions.jsonl") == completion["predictions_sha256"]
    assert meta["question_ids"] == plan["question_ids"]
    assert meta["conditions"] == plan["conditions"]
    assert meta["model_digest"] == plan["model_digest"]
    records = qa.jsonl(run_dir / "predictions.jsonl")
    scored = qa.jsonl(run_dir / "scored.jsonl")
    questions = {q["id"]: q for q in qa.jsonl(qa.DATA / "test_candidates.jsonl")}
    conditions = plan["conditions"]
    expected_order = []
    for i, qid in enumerate(plan["question_ids"]):
        shift = i % len(conditions)
        expected_order.extend((qid, c) for c in conditions[shift:] + conditions[:shift])
    assert [(r["question_id"], r["condition"]) for r in records] == expected_order
    assert len(records) == len(set(expected_order)) == plan["model_calls"] == 1000
    by_score = {(r["question_id"], r["condition"]): r for r in scored}
    assert set(by_score) == set(expected_order) and len(scored) == len(records)
    corpus = qa.jsonl(qa.DATA / "corpus.jsonl")
    by_pid = {p["id"]: p for p in corpus}
    index = qa.BM25(corpus, **cfg["bm25"])
    rankings = {qid: index.search(questions[qid]["question"]) for qid in plan["question_ids"]}
    errors = []
    for r in records:
        qid, c = r["question_id"], r["condition"]
        q = questions[qid]
        ranking = rankings[qid]
        ids = ([q["gold_paragraph_id"]] if c == "oracle" else
            [p["id"] for p in ranking[:int(c[-1])]] if c.startswith("top") else [])
        assert r["ranking_top5"] == ranking
        assert [p["id"] for p in r["retrieved"]] == ids
        assert r["request"]["prompt"] == qa.make_prompt(q["question"], [by_pid[pid] for pid in ids])
        assert r["request"]["options"] == cfg["options"]
        assert r["request"]["system"] == cfg["system_prompt"]
        assert r["request"]["format"] == qa.output_schema(ids)
        assert r["response"].get("prompt_eval_count", 0) + cfg["options"]["num_predict"] < cfg["options"]["num_ctx"]
        actual = qa.metrics(r["answer"], q["answers"]) if not r["error"] else {"em": 0, "f1": 0}
        for metric in ["em", "f1"]:
            assert abs(actual[metric] - by_score[qid, c][metric]) < 1e-12
        if r["error"]:
            errors.append({"question_id": qid, "condition": c, "question": q["question"], "error": r["error"],
                "raw_output": r["response"].get("response"), "done_reason": r["response"].get("done_reason"),
                "output_tokens": r["response"].get("eval_count")})
        else:
            parsed = qa.json.loads(r["response"]["response"])
            assert parsed["answer"].strip() == r["answer"]
            assert parsed["citation"].strip() == r["citation"]
            assert r["citation"] in ids + [""]
    spec = importlib.util.spec_from_file_location("official", qa.RAW / "evaluate-v1.1.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    dataset = [{"paragraphs": [{"qas": [{"id": qid, "answers": questions[qid]["answers"]}]} for qid in plan["question_ids"]]}]
    for c in conditions:
        predictions = {r["question_id"]: r["answer"] if not r["error"] else "" for r in records if r["condition"] == c}
        reference = official.compute_score(dataset, predictions)
        assert abs(reference["exact_match"] - summary["conditions"][c]["em"]) < 1e-9
        assert abs(reference["f1"] - summary["conditions"][c]["f1"]) < 1e-9

    articles = sorted({questions[qid]["article_id"] for qid in plan["question_ids"]})
    cluster_questions = {a: [qid for qid in plan["question_ids"] if questions[qid]["article_id"] == a] for a in articles}
    cluster_sums = {a: {c: {m: sum(by_score[qid, c][m] for qid in cluster_questions[a]) for m in ["em", "f1"]}
        for c in conditions} for a in articles}
    bootstrap = {c: {m: [] for m in ["em", "f1"]} for c in conditions}
    rng = random.Random(cfg["seed"])
    for _ in range(10000):
        sample = rng.choices(articles, k=len(articles))
        denominator = sum(len(cluster_questions[a]) for a in sample)
        for c in conditions:
            for m in ["em", "f1"]:
                bootstrap[c][m].append(100 * sum(cluster_sums[a][c][m] for a in sample) / denominator)
    intervals = {c: {m: interval(bootstrap[c][m]) for m in ["em", "f1"]} for c in conditions}
    comparisons = []
    for left, right in plan["primary_comparisons"] + [["top1", "top5"]]:
        paired = {}
        for m in ["em", "f1"]:
            paired[m] = {"difference_pp": summary["conditions"][right][m] - summary["conditions"][left][m],
                "ci95_pp": interval([b - a for a, b in zip(bootstrap[left][m], bootstrap[right][m])])}
        gained = sum(by_score[qid, left]["em"] == 0 and by_score[qid, right]["em"] == 1 for qid in plan["question_ids"])
        lost = sum(by_score[qid, left]["em"] == 1 and by_score[qid, right]["em"] == 0 for qid in plan["question_ids"])
        comparisons.append({"from": left, "to": right, "primary": [left, right] in plan["primary_comparisons"],
            "exact_matches_gained": gained, "exact_matches_lost": lost, "paired": paired})

    breakdown = {}
    for c in ["top1", "top3", "top5"]:
        group = [r for r in scored if r["condition"] == c]
        hits = [r for r in group if r["retrieval_hit"]]
        misses = [r for r in group if not r["retrieval_hit"]]
        breakdown[c] = {"source_hit_n": len(hits), "source_miss_n": len(misses),
            "em_on_source_hits": 100 * statistics.mean(r["em"] for r in hits),
            "em_on_source_misses": 100 * statistics.mean(r["em"] for r in misses),
            "valid_citation_id_n": sum(r["citation_id_valid"] for r in group),
            "citation_matches_source_n": sum(r["citation_is_gold"] for r in group)}
    oracle_nonmatches = [r for r in scored if r["condition"] == "oracle" and r["em"] == 0]
    cost = {"top5_vs_top1_input_token_ratio": summary["conditions"]["top5"]["mean_input_tokens"] / summary["conditions"]["top1"]["mean_input_tokens"],
        "top5_vs_top1_latency_ratio": summary["conditions"]["top5"]["mean_seconds"] / summary["conditions"]["top1"]["mean_seconds"],
        "total_input_tokens": sum(r["input_tokens"] for r in scored), "total_output_tokens": sum(r["output_tokens"] for r in scored),
        "actual_wall_minutes": status["elapsed_seconds"] / 60}
    result = {"created_utc": qa.now(), "prediction_sha256": qa.digest(run_dir / "predictions.jsonl"),
        "audit": "Frozen code, configuration, data, order, all rankings/prompts, raw answer parsing, scores, coverage and standard metric parity passed.",
        "n_questions": len(plan["question_ids"]), "n_calls": len(records), "n_article_clusters": len(articles),
        "bootstrap": {"resamples": 10000, "seed": cfg["seed"], "unit": "source article, paired across conditions",
            "method": "sample 38 articles with replacement; retain all sampled questions; recompute question-weighted means; linear-interpolated percentile 95% intervals",
            "multiplicity": "Pointwise intervals, not simultaneous familywise intervals. No p-values or significance tests computed; Holm is therefore not applied."},
        "condition_ci95": intervals, "comparisons": comparisons, "retrieval_breakdown": breakdown, "cost": cost,
        "invalid_outputs": errors, "oracle_non_exact_n": len(oracle_nonmatches),
        "oracle_non_exact_zero_word_overlap_n": sum(r["f1"] == 0 for r in oracle_nonmatches),
        "manual_citation_review": "pending; 60 outputs preselected by the frozen plan"}
    qa.write(output / "results.json", result)
    qa.write_jsonl(output / "oracle_non_exact.jsonl", [{**r, "question": questions[r["question_id"]]["question"]} for r in oracle_nonmatches])
    qa.write_jsonl(output / "citation_review_queue.jsonl", [
        {"question_id": r["question_id"], "condition": r["condition"], "question": r["question"], "answer": r["answer"],
            "citation": r["citation"], "passages": [by_pid[p["id"]] for p in r["retrieved"]],
            "review_label": None, "review_reason": None}
        for r in records if r["question_id"] in set(plan["question_ids"][:20]) and r["condition"].startswith("top")])
    write_report(output, result, summary, status, comparisons)
    print(qa.json.dumps({"audit": "passed", "calls": len(records), "article_clusters": len(articles), "invalid": len(errors),
        "comparisons": comparisons, "cost": cost, "oracle_non_exact_n": len(oracle_nonmatches)}, indent=2))


def write_report(output, result, summary, status, comparisons):
    names = {"closed": "No passages", "top1": "Top 1", "top3": "Top 3", "top5": "Top 5", "oracle": "Annotated source (diagnostic)"}
    lines = ["Formal Experiment Results: Document Question Answering", "",
        "All 200 questions and 1,000 question-condition calls are present, unique, and consistent with the frozen plan.",
        "Recomputed rankings, prompts, raw answer parsing, and per-question scores passed the audit. Aggregate scores match the standard SQuAD implementation.",
        f"Start (UTC): {status['started_utc']}; finish (UTC): {status['finished_utc']}.",
        f"Actual elapsed time: {result['cost']['actual_wall_minutes']:.1f} minutes. There was one output-length failure in Top 5, retained as a zero score.", "",
        "Condition | Exact matches / 200 | EM (%) | Token F1 (%) | Source Recall (%) | Mean input tokens | Mean seconds",
    ]
    for c, s in summary["conditions"].items():
        hit = "N/A" if s["retrieval_hit_rate"] is None else f"{s['retrieval_hit_rate']:.1f}"
        lines.append(f"{names[c]} | {round(s['em']*2)}/200 | {s['em']:.1f} | {s['f1']:.1f} | {hit} | {s['mean_input_tokens']:.1f} | {s['mean_seconds']:.2f}")
    lines.extend(["", "Interpretation",
        "Providing retrieved evidence substantially improved reference matching compared with no passages.",
        "Retrieving more passages increased source recall from 81% (Top 1) to 92% (Top 5), but did not increase average EM or token F1 in this run.",
        f"Top 5 used {result['cost']['top5_vs_top1_input_token_ratio']:.2f} times the input tokens and {result['cost']['top5_vs_top1_latency_ratio']:.2f} times the mean latency of Top 1.",
        "Top 1 has the highest observed EM among normal retrieval conditions, but the paired uncertainty intervals below do not establish that it is generally more accurate.",
        "The source-only diagnostic reached 65.5% EM and 79.6% F1, lower than the pilot's 85% and 92.1%. The 20-question pilot was optimistic for this formal sample.",
        "The model's reading and answer-formatting limitations matter in addition to retrieval misses. EM and token F1 are reference-matching metrics, not exhaustive judgments of semantic correctness.", "",
        "Paired differences: second condition minus first, percentage points",
        "Intervals use 10,000 paired article-cluster bootstrap resamples across 38 articles with seed 20261203.",
        "These are pointwise 95% percentile intervals. No p-values or significance tests were computed; no multiple-testing-adjusted significance claim is made.",
    ])
    for comp in comparisons:
        em, f1 = comp["paired"]["em"], comp["paired"]["f1"]
        label = "primary" if comp["primary"] else "secondary"
        lines.append(f"{comp['from']} -> {comp['to']} ({label}): EM {em['difference_pp']:+.2f} pp, CI [{em['ci95_pp'][0]:+.2f}, {em['ci95_pp'][1]:+.2f}]; F1 {f1['difference_pp']:+.2f} pp, CI [{f1['ci95_pp'][0]:+.2f}, {f1['ci95_pp'][1]:+.2f}]; exact matches gained/lost: {comp['exact_matches_gained']}/{comp['exact_matches_lost']}.")
    lines.extend(["", "Failure handling",
        "One Top 5 response reached the 128-token output limit before completing its JSON. It was not repaired, retried, or dropped.",
        "There were no context rejections. The completion state completed_with_invalid_outputs means all calls finished with one invalid result, not that the run is incomplete.",
        "The summary field pilot_gate_passed is mechanically computed even for the formal split. Its false value reflects lower formal diagnostic scores and one invalid output; it is not a coverage or scoring-verification failure.", "",
        "Remaining work and reporting limits",
        "Manual semantic citation review is still pending. The frozen first-20-question review queue contains 60 outputs; labels remain null.",
        "Do not change the frozen model, prompts, question list, or scoring rules after inspecting these formal results.",
        "Any later model or prompt improvement must be presented as a separate experiment, with transparent development and evaluation data usage.",
        "This is one small local model, one seed, a custom 1,000-passage corpus, and old public SQuAD data that may overlap model training.",
        "Latency depends on system load and input caching. Source recall does not prove citation support. Article-cluster intervals do not solve model-training contamination or selection limitations.", "",
        "Suggested English result statement",
        "On a fixed 200-question SQuAD-derived retrieval benchmark, increasing BM25 retrieval from one to five passages improved annotated-source recall from 81.0% to 92.0%, while EM changed from 53.5% to 50.0% and token F1 remained approximately 66%. Input tokens increased 3.19-fold. Paired article-cluster intervals included zero for the answer-quality differences between retrieval settings. These results show no measured answer-quality gain from retrieving more passages under the tested model and setup.", "",
        "Reproduce this saved-output analysis: python analyze_formal.py",
        "This command reads stored outputs and makes no model calls. A full experimental rerun remains a separate procedure.",
    ])
    (qa.ROOT / "FORMAL_RESULTS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
