"""Record a disclosed, provisional Codex qualitative review of 60 frozen outputs.

Labels below were assigned after reading the cited paragraphs and questions,
not inferred from reference-answer equality or passage-ID equality.
This is an AI-assisted audit, not independent human annotation.
"""
from collections import Counter
import qa


def d(label, reason, evidence=""):
    return {"label": label, "reason": reason, "evidence_quote": evidence}


S, U, C = "supported", "unsupported", "unclear"


def decisions():
    return {
        1: {"top1": d(U, "The cited paragraph describes Newton's second law and mass, but does not identify it as the basis of general relativity.", "Newton's Second Law asserts the direct proportionality of acceleration to force"),
            "top3": d(C, "The paragraph explicitly links equivalence of accelerated and inertial frames to general relativity. The answer names accelerated frames but omits the equivalence relation, so its completeness is ambiguous.", "This principle of equivalence was one of the foundational underpinnings"),
            "top5": d(U, "The cited paragraph does not support Newton's second law as the requested basis of general relativity.", "Newton's Second Law asserts the direct proportionality of acceleration to force")},
        2: {c: d(S, "The passage directly describes Southern Californian communities as suburban; the added word communities does not change the claim.", "large, spread-out, suburban communities") for c in ["top1", "top3", "top5"]},
        3: {c: d(S, "The passage explicitly attributes the invention of keyed Northumbrian smallpipes to John Dunn.", "John Dunn, inventor of keyed Northumbrian smallpipes") for c in ["top1", "top3", "top5"]},
        4: {"top1": d(U, "The answer has no citation, so no cited evidence supports it. This label does not itself establish that the answer is false."),
            "top3": d(U, "The cited paragraph concerns bacterial secretion systems and contains no support for defensins as the requested invertebrate cell type.", "Bacteria often overcome physical barriers by secreting enzymes"),
            "top5": d(U, "The cited paragraph discusses pathogen evasion and secretion systems, not phagocytic cells in invertebrates.", "Bacteria often overcome physical barriers by secreting enzymes")},
        5: {c: d(S, "The water feature is explicitly described as elliptical.", "there is an elliptical water feature lined in stone") for c in ["top1", "top3", "top5"]},
        6: {"top1": d(S, "The passage provides this definition of construction managers. The answer is verbose but grounded.", "firms engaged in managing construction projects without assuming direct financial responsibility"),
            "top3": d(S, "The cited paragraph gives the same definition. Extra wording affects extraction scoring rather than citation support.", "firms engaged in managing construction projects without assuming direct financial responsibility"),
            "top5": d(U, "The answer gives a plausible definition, but the cited paragraph is about building Fort Duquesne and does not contain that definition.", "continue building what became Fort Duquesne")},
        7: {c: d(S, "The cited first sentence directly describes fluid-inclusion data and high-temperature/pressure experiments. The long answer remains supported.", "use fluid inclusion data and perform high temperature and pressure physical experiments") for c in ["top1", "top3", "top5"]},
        8: {c: d(S, "The passage says plague entered Norway in 1349 when a ship landed.", "It was introduced in Norway in 1349 when a ship landed") for c in ["top1", "top3", "top5"]},
        9: {"top1": d(U, "The paragraph discusses legal theories and explicitly argues that the stated test-case action was not civil disobedience; it does not describe an action at a test site.", "that act did not constitute civil disobedience"),
            "top3": d(U, "The cited legal-theory paragraph does not mention stepping over a line at a test site. A matching answer elsewhere would not repair this citation.", "that act did not constitute civil disobedience"),
            "top5": d(U, "The cited paragraph does not describe crossing a test-site line or immediate arrest.", "that act did not constitute civil disobedience")},
        10: {c: d(S, "The passage directly identifies Metro Trains Melbourne as operating this electrified passenger system.", "an extensive, electrified, passenger system") for c in ["top1", "top3", "top5"]},
        11: {"top1": d(S, "Carbon release is explicitly identified as an environmental concern.", "release of the carbon contained within the vegetation"),
            "top3": d(S, "The answer copies the carbon store identified in the passage.", "release of the carbon contained within the vegetation"),
            "top5": d(S, "Both biodiversity loss and carbon release are stated concerns. The answer includes an extra concern beyond the requested released substance, but its factual content is grounded.", "Environmentalists are concerned about loss of biodiversity")},
        12: {c: d(U, "The paragraph concerns pharmacy symbols, not the name of O3. Its mention of the proposed symbol cannot support an answer to the chemical question.", "two symbols most commonly associated with pharmacy") for c in ["top1", "top3", "top5"]},
        13: {"top1": d(U, "The cited agreement concerns French soldiers not serving again in the war, not trade between natives and the British.", "they were not to serve again in the present war"),
            "top3": d(U, "The cited agreement is the European Coal and Steel Community, not the requested native-British trade arrangement. A true quotation about another agreement is not responsive support.", "European Coal and Steel Community"),
            "top5": d(U, "The cited Treaty of Rome and EEC competition rules do not concern the native-British trade agreement in the question.", "competition in the common market is not distorted")},
        14: {"top1": d(S, "The passage names random-access machines as an example of a model different from the standard multi-tape Turing machine.", "for example random access machines"),
            "top3": d(U, "The citation names random-access machines and says these models are deterministic; it does not support the proposed probabilistic Turing machine.", "the machines operate deterministically"),
            "top5": d(U, "The cited passage does not identify a probabilistic Turing machine as its example.", "the machines operate deterministically")},
        15: {c: d(S, "The passage explicitly calls imperialism an international disease in its account of Hobson.", "international disease of imperialism") for c in ["top1", "top3", "top5"]},
        16: {"top1": d(C, "NO_ANSWER is an abstention with no substantive cited answer. It is retained in the all-output denominator but is not counted as supported."),
            "top3": d(U, "The cited geology paragraph discusses seismic images of Earth's interior, not the audience of the Earth-Moon transmission.", "image the interior of the Earth"),
            "top5": d(S, "The cited Apollo 8 paragraph directly estimates that one-quarter of the world population saw the transmission.", "An estimated one-quarter of the population of the world")},
        17: {c: d(S, "The passage gives a Pell Grant reserve of $4.093 million. The Top 5 answer inserts a space after the decimal point but refers to the same amount.", "Pell Grant reserve of $4.093 million available for disbursement") for c in ["top1", "top3", "top5"]},
        18: {"top1": d(U, "The paragraph distinguishes prime ideals, which generalize prime elements, from primary ideals, which generalize prime powers. The model selects the wrong notion.", "Prime ideals, which generalize prime elements"),
            "top3": d(U, "The cited paragraph discusses prime fields and other prime structures but does not support primary ideals as the generalization of prime elements.", "the prime field is the smallest subfield"),
            "top5": d(U, "The cited paragraph does not support the proposed primary ideals relation.", "the prime field is the smallest subfield")},
        19: {"top1": d(S, "The election of Temujin as khan in 1186 is stated directly.", "In 1186, Temüjin was elected khan of the Mongols"),
            "top3": d(S, "The cited passage directly gives the 1186 election date.", "In 1186, Temüjin was elected khan of the Mongols"),
            "top5": d(U, "The answer gives the election year, but its citation concerns Temujin's birth and family, not the 1186 election.", "Temüjin was probably born in 1162")},
        20: {c: d(S, "The final sentence explicitly links the High Court proceedings to carriage of the parties' basic channels.", "relating to the carriage of their respective basic channels") for c in ["top1", "top3", "top5"]},
    }


def main():
    root = qa.ROOT / "runs/formal/analysis"
    plan = qa.read(qa.ROOT / "formal_plan.json")
    queue_path = root / "citation_review_queue.jsonl"
    queue = qa.jsonl(queue_path)
    indexed = {(r["question_id"], r["condition"]): r for r in queue}
    rows = []
    for number, qid in enumerate(plan["question_ids"][:20], 1):
        for condition in ["top1", "top3", "top5"]:
            source = indexed[qid, condition]
            verdict = decisions()[number][condition]
            cited = next((p["text"] for p in source["passages"] if p["id"] == source["citation"]), "")
            assert not verdict["evidence_quote"] or verdict["evidence_quote"] in cited
            rows.append({"question_number": number, "question_id": qid, "condition": condition,
                "question": source["question"], "answer": source["answer"], "citation": source["citation"],
                **verdict, "reviewer": "Codex AI assistant", "independent_human_verified": False})
    assert len(rows) == len(indexed) == 60
    qa.write_jsonl(root / "citation_review_ai.jsonl", rows)
    counts = {c: dict(Counter(r["label"] for r in rows if r["condition"] == c)) for c in ["top1", "top3", "top5"]}
    result = {"created_utc": qa.now(), "review_type": "single-reviewer AI-assisted qualitative audit",
        "independent_human_verified": False, "not_a_validated_ground_truth_metric": True,
        "subset": "first 20 frozen formal question IDs, all three retrieval conditions, 60 outputs",
        "queue_sha256": qa.digest(queue_path), "predictions_sha256": qa.digest(qa.ROOT / "runs/formal/predictions.jsonl"),
        "rubric": {
            "supported": "The actual cited passage supports the substantive answer as an answer to the question. Verbosity alone is not a failure.",
            "unsupported": "Missing citation, wrong passage, contradiction, or a true quotation about a different question/topic/agreement.",
            "unclear": "Abstention with no substantive answer, or partial/ambiguous support that cannot confidently establish a complete answer.",
            "denominator": "All 20 outputs per condition; unsupported and unclear are retained. Labels measure citation grounding, not exact-match correctness.",
            "scope": "Only the cited paragraph is credited; support elsewhere in retrieved context does not repair the cited evidence.",
            "limits": "Assigned after results by one AI assistant, no independent human review or inter-annotator reliability. Small fixed subset; descriptive only."},
        "counts": counts, "total_counts": dict(Counter(r["label"] for r in rows)),
        "decision_file": "runs/formal/analysis/citation_review_ai.jsonl"}
    qa.write(root / "citation_review_ai_summary.json", result)
    lines = ["Provisional AI-assisted Citation Audit", "",
        "This is a qualitative review by Codex, not independent human annotation or an automatic validated faithfulness score.",
        "The frozen first 20 formal questions were inspected under Top 1, Top 3 and Top 5, for 60 outputs.",
        "Supported means the cited paragraph supports the answer in relation to the question; word-for-word matching is not required.",
        "Unsupported includes missing citations, wrong passages, contradictions, and quotations about unrelated questions.",
        "Unclear includes an abstention and an incomplete equivalence-principle answer. All outputs remain in the denominator.", "",
        "Condition | Supported | Unsupported | Unclear | Supported / all outputs"]
    for c, count in counts.items():
        lines.append(f"{c} | {count.get(S,0)} | {count.get(U,0)} | {count.get(C,0)} | {count.get(S,0)}/20")
    lines.extend(["", "Each label, English rationale, and verbatim evidence anchor is in citation_review_ai.jsonl.",
        "A correct-looking construction-manager definition cited a Fort Duquesne paragraph (Q6, Top 5).",
        "The correct 1186 election year cited a birth-and-family paragraph (Q19, Top 5).",
        "The petrology answer was lengthy but directly supported (Q7, all conditions).",
        "The audit therefore distinguishes citation failure from extraction-boundary penalties.",
        "A human should review these labels before they are treated as human-validated findings. No labels have been silently promoted to human ground truth."])
    (qa.ROOT / "CITATION_AUDIT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(qa.json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
