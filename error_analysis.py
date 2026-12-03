"""Derive fixed-subset error diagnostics from saved formal scores, without inference."""
import statistics
import qa


def main():
    root = qa.ROOT / "runs/formal/analysis"
    plan = qa.read(qa.ROOT / "formal_plan.json")
    records = {(r["question_id"], r["condition"]): r for r in qa.jsonl(qa.ROOT / "runs/formal/predictions.jsonl")}
    scores = {(r["question_id"], r["condition"]): r for r in qa.jsonl(qa.ROOT / "runs/formal/scored.jsonl")}
    qids = plan["question_ids"]
    common = [qid for qid in qids if scores[qid, "top1"]["retrieval_hit"]]
    newly_found = [qid for qid in qids if not scores[qid, "top1"]["retrieval_hit"] and scores[qid, "top5"]["retrieval_hit"]]
    def group_stats(ids):
        return {"n": len(ids), "conditions": {c: {"exact_n": sum(scores[qid,c]["em"] for qid in ids),
            "em": 100 * statistics.mean(scores[qid,c]["em"] for qid in ids),
            "f1": 100 * statistics.mean(scores[qid,c]["f1"] for qid in ids)} for c in ["top1","top3","top5","oracle"]}}
    oracle_nonexact = [scores[qid,"oracle"] for qid in qids if not scores[qid,"oracle"]["em"]]
    same_requests = [qid for qid in common if records[qid,"top1"]["request"] == records[qid,"oracle"]["request"]]
    result = {"created_utc": qa.now(), "same_top1_source_hit_questions": group_stats(common),
        "additional_source_hits_top5_over_top1": group_stats(newly_found),
        "source_only_nonexact": {"n": len(oracle_nonexact), "zero_word_overlap_n": sum(r["f1"] == 0 for r in oracle_nonexact),
            "positive_word_overlap_n": sum(r["f1"] > 0 for r in oracle_nonexact),
            "note": "Word overlap bins are not semantic error labels; paraphrases and incomplete spans can be penalized."},
        "identical_top1_oracle_requests": {"n":len(same_requests),
            "identical_raw_answers_n": sum(records[qid,"top1"]["response"]["response"] == records[qid,"oracle"]["response"]["response"] for qid in same_requests),
            "different_exact_match_outcomes_n": sum(scores[qid,"top1"]["em"] != scores[qid,"oracle"]["em"] for qid in same_requests)},
        "analysis_status": "post-run descriptive diagnostics, not additional preregistered primary comparisons"}
    qa.write(root / "error_diagnostics.json", result)
    print(qa.json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
