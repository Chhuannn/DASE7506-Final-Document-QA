"""Generate an English pilot report from audited results, without model calls."""
import qa


def main():
    run_dir = qa.ROOT / "runs/pilot-v3"
    summary = qa.read(run_dir / "summary.json")
    audit = qa.read(run_dir / "audit.json")
    plan = qa.read(qa.ROOT / "formal_plan.json")
    execution_path = qa.ROOT / "runs/formal/status.json"
    execution = qa.read(execution_path) if execution_path.exists() else None
    formal_state_note = ("Formal execution state at report generation: " + execution["state"] + "; see runs/formal/status.json for live progress."
        if execution else "The formal experiment is planned and frozen, but its model calls have not started.")
    old = qa.read(qa.ROOT / "runs/pilot-oracle-v1/summary.json")
    env = qa.read(qa.ROOT / "environment.json")
    questions = {q["id"]: q for q in qa.jsonl(qa.DATA / "dev.jsonl")}
    scored = qa.jsonl(run_dir / "scored.jsonl")
    memory = qa.read(qa.ROOT / "memory-during-pilot.json")
    conditions = summary["conditions"]
    total = sum(s["total_seconds"] for s in conditions.values())
    process_rss = sum(p["WorkingSet64"] for p in memory["ollama_processes"]) / 2**30
    free_ram = memory["operating_system"]["FreePhysicalMemory"] / 1024**2
    lines = [
        "Document QA Final Project: Pilot Results and Formal Experiment Plan",
        "Experiment date: 3 December 2026 (Asia/Shanghai)", "",
        "Plain-language conclusion",
        "The computer can run this experiment with the existing small model. The basic reading check passed.",
        "The retrieval system still misses useful evidence. Giving the model more passages did not improve this small pilot.",
        formal_state_note, "",
        "1. What the system does",
        "It takes a question, searches a fixed collection of passages, and asks a local model for a short answer.",
        "A separate scorer compares that answer with human references. The model does not receive those reference answers.",
        "Questions, source passages, reference answers, model instructions, and recorded model answers are in English.",
        "English SQuAD 1.1 data is used directly, without translation.", "",
        "2. What was run",
        "The collection contains 1,000 distinct passages. A fixed seed selected 20 development questions from 10 articles.",
        "The same questions were answered with no passages, Top 1, Top 3, Top 5, and the annotated source passage.",
        "Top k means the first k passages from the same BM25 ranking. BM25 searches using word matches.",
        "The annotated-source condition (oracle) is a reading diagnostic. It bypasses retrieval and is reported separately.",
        "The final complete pilot contains 100 real local-model calls. Earlier development attempts are saved separately.", "",
        "3. Results",
        "Condition | Exact matches | EM | Token F1 | Source hit rate | Mean input tokens | Mean output tokens | Mean seconds",
    ]
    names = {"closed": "No passages", "top1": "Top 1", "top3": "Top 3", "top5": "Top 5", "oracle": "Annotated source (diagnostic)"}
    for c, s in conditions.items():
        hit = "N/A" if s["retrieval_hit_rate"] is None else f"{s['retrieval_hit_rate']:.1f}%"
        count = round(s["em"] * s["n"] / 100)
        lines.append(f"{names[c]} | {count}/{s['n']} | {s['em']:.1f}% | {s['f1']:.1f}% | {hit} | {s['mean_input_tokens']:.1f} | {s['mean_output_tokens']:.1f} | {s['mean_seconds']:.2f}")
    lines.extend([
        "", "EM measures exact reference matching after standard normalization. Token F1 measures overlap between answer words.",
        "F1 is not the percentage of fully correct answers. Both metrics can penalize reasonable paraphrases.",
        "With the annotated source supplied, 17/20 answers matched exactly and token F1 was 92.1%.",
        "With Top 1 retrieval, 13/20 matched. With Top 3 or Top 5, 11/20 matched.",
        "All three retrieval conditions found the annotated source for the same 14/20 questions.",
        "Extra passages did not recover more annotated sources in this sample; some answers became worse.",
        "Top 5 used about 2.9 times the input tokens of Top 1. This does not prove Top 1 is generally best.",
        f"Total measured question-call time: {total/60:.1f} minutes. The separately saved warmup is excluded.",
        f"Invalid outputs: {sum(s['invalid_outputs'] for s in conditions.values())}. Context rejections: {sum(s['context_rejections'] for s in conditions.values())}.",
        "Input caching, system load, and thermal effects influence timing. Input tokens and measured latency are reported separately.", "",
        "4. RAM and feasibility",
        "The current model and sequential setup completed the pilot. The same setup can be used for the formal run.",
        "Hardware: AMD Ryzen 7 5800H, 8 cores / 16 logical processors, about 13.87 GiB usable physical RAM.",
        "Software: Python 3.12.10 and Ollama " + env["ollama"]["version"] + ".",
        "Model: qwen2.5:1.5b-instruct, 1,543,714,304 parameters, Q4_K_M; CPU inference with 8 threads.",
        "Model digest: " + env["model"]["digest"],
        f"During one pilot snapshot, Ollama process working sets summed to about {process_rss:.2f} GiB; system free RAM was about {free_ram:.2f} GiB.",
        "These are point-in-time measurements, not measured peaks or guarantees about maximum memory use.",
        "The 200 formal questions run one at a time and reuse the same loaded model. More questions mainly increase running time.",
        "The program does not load 200 models or put all 200 questions into one context. The corpus stays at 1,000 passages.",
        "Close memory-heavy applications before the long run. The available margin is modest; this assessment applies to the current model and settings.",
        "The window is 16,384 tokens. Every planned formal input, including the diagnostic condition, passed a conservative length check.",
        f"Largest actual pilot input: {audit['max_actual_input_tokens']} tokens. Oversized inputs are rejected rather than silently clipped.", "",
        "5. Checks and development fixes",
        "Five checks passed: scoring parity, BM25 ordering, data isolation, failed/missing outputs scoring zero, and citation-ID constraints.",
        "A complete run audit checked retrieval rankings, Top k prefixes, actual prompts, generation settings, and token limits.",
        "All condition-level aggregate scores matched the SQuAD 1.1 scoring implementation distributed by Hugging Face.",
        f"The first source-only attempt had EM {old['conditions']['oracle']['em']:.1f}% and F1 {old['conditions']['oracle']['f1']:.1f}%, but two responses were invalid because quotations were written in the citation-ID field.",
        "A JSON schema now restricts citations to supplied passage IDs or an empty string. It does not constrain answers using reference labels.",
        "A second attempt was stopped when an 8,192-token window failed the conservative length guard for a Top 5 input.",
        "The window was increased to 16,384, input lengths were checked, and the complete comparison was rerun.",
        "The final pilot is runs/pilot-v3. Different settings were not combined into one score.",
        "The gate was specified before inference: source-only EM >= 80%, F1 >= 85%, and no invalid outputs or context rejections in the final comparison.",
        "Final gate result: " + ("PASS." if summary["pilot_gate_passed"] else "FAIL."), "",
        "6. Source-only answers without exact matches",
    ])
    for r in scored:
        if r["condition"] == "oracle" and r["em"] < 1:
            lines.extend(["Question ID: " + r["question_id"], "Question: " + questions[r["question_id"]]["question"],
                "Model answer: " + r["answer"], "References: " + " / ".join(dict.fromkeys(r["references"])),
                f"Token F1: {100*r['f1']:.1f}%", ""])
    lines.extend([
        "The percentage question contains a numerical error. The other two cases concern answer boundaries and an incomplete name.",
        "Keep these cases in the error analysis rather than reporting only successes.", "",
        "7. Formal experiment size",
        f"Frozen plan: {plan['test_size']} questions x {len(plan['conditions'])} conditions = {plan['model_calls']} calls; {plan['corpus_size']} corpus passages.",
        "Formal questions come from 38 articles separate from the 10 development articles. Each selected question has a distinct source paragraph.",
        f"Estimated runtime: {plan['estimated_minutes']:.0f} minutes; with a 50% allowance: {plan['planning_minutes_with_50_percent_margin']:.0f} minutes. Reserve about three hours.",
        f"Estimated input tokens: {plan['estimated_input_tokens']:,.0f}; output tokens: {plan['estimated_output_tokens']:,.0f}.",
        "These are estimates, not completed formal results. Formal questions can take a different amount of time.",
        "Choosing 200 rather than 100 questions reduces the influence of individual examples while keeping the measured workload manageable.",
        "Question IDs, model, prompts, data hashes, and generation settings are frozen in formal_plan.json and its referenced files.",
        "Use 10,000 paired article-cluster bootstrap resamples for uncertainty intervals on same-question differences.",
        "Primary comparisons: no passages vs Top 1, Top 1 vs Top 3, and Top 3 vs Top 5. Apply Holm correction if testing significance across these comparisons.",
        "After formal scoring, manually inspect the first 20 frozen questions under all three retrieval conditions: 60 outputs.",
        "Use supported / unsupported / unclear citation labels, and publish evidence and criteria. Correct IDs alone do not prove support.", "",
        "8. Next stage and reproduction",
        "Run the formal experiment, analyze errors, and write the final paper in English. The final paper has not been written yet.",
        "Deadline: 10 December 2026, 23:59 Asia/Shanghai. Main text: at most eight pages. The abstract needs the public GitHub repository link.",
        "Full rerun: python qa.py run --split test --output runs/formal",
        "Rescore saved outputs: python qa.py score --output runs/formal",
        "The first command performs retrieval and model calls; the second only reads saved replies. See README.md for setup.", "",
        "9. Limitations",
        "SQuAD is an old public dataset; the model may have encountered some content in training.",
        "This custom subset and corpus are not the full official SQuAD benchmark.",
        "One model, quantization, generation seed, and machine were tested. Pilot accuracy is not a guarantee of formal accuracy.",
        "Source recall and citation-ID matching do not establish semantic support. Articles are statistical clusters.",
        "Pilot rankings are not confirmed formal findings. Formal execution status is recorded separately in runs/formal/status.json.", "",
        "Sources",
        "SQuAD: https://rajpurkar.github.io/SQuAD-explorer/ (dataset license: CC BY-SA 4.0).",
        "Scoring: https://github.com/huggingface/evaluate/blob/main/metrics/squad/compute_score.py.",
        "Data, prepared-file, model, and prediction hashes are preserved in project artifacts.",
        "Active project documents and future report prose use English. The original Chinese handoff remains historical input.",
    ])
    (qa.ROOT / "PILOT_REPORT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated English PILOT_REPORT.txt")


if __name__ == "__main__":
    main()
