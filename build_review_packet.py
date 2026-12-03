"""Create an English, readable citation packet for the author's human review."""
from collections import defaultdict
import qa


def main():
    root = qa.ROOT / "runs/formal/analysis"
    queue = qa.jsonl(root / "citation_review_queue.jsonl")
    verdicts = qa.jsonl(root / "citation_review_ai.jsonl")
    by_key = {(r["question_id"], r["condition"]): r for r in queue}
    grouped = defaultdict(list)
    for r in verdicts:
        grouped[r["question_number"]].append(r)
    lines = ["HUMAN REVIEW PACKET: CITATION SUPPORT", "",
        "This file is for CHEN CHUHAN to inspect. AI judgments below are provisional.",
        "It covers the first 20 frozen formal questions, each under Top 1 / Top 3 / Top 5 (60 outputs).", "",
        "HOW TO REVIEW",
        "1. Read the question and model answer.",
        "2. Read the full paragraph actually cited. Paragraphs are printed at the end of each question group.",
        "3. Check whether THAT paragraph supports the answer as a response to the question.",
        "4. Inspect the AI label and reason. Agree or correct it in the blank author fields.",
        "5. You may also send feedback in chat using an identifier such as Q06/top5 and your reason.", "",
        "LABELS",
        "supported: the cited paragraph supports the substantive answer. Extra words alone are not a failure.",
        "unsupported: missing citation, wrong paragraph, contradiction, or text about another question/topic.",
        "unclear: ambiguous/incomplete support or NO_ANSWER without a substantive answer to assess.",
        "Do not judge by citation-ID existence or exact reference matching alone.",
        "Keep unsupported/unclear outputs in the denominator. This packet does not alter model scores or predictions.", "",
        "SUGGESTED STARTING EXAMPLES",
        "Q06/top5 and Q19/top5: reference-matching answers with questionable citations.",
        "Q07: a long but grounded answer.",
        "Q01/top3 and Q16/top1: the two unclear judgments.", "",
        "All author fields below are blank. No completed human review is claimed.", ""]
    for number, group in sorted(grouped.items()):
        lines.extend(["=" * 84, f"Q{number:02d} | {group[0]['question_id']}", "QUESTION: " + group[0]["question"], ""])
        passages = {}
        for row in sorted(group, key=lambda r: r["condition"]):
            original = by_key[row["question_id"], row["condition"]]
            lines.extend([f"--- Q{number:02d}/{row['condition']} ---", "MODEL ANSWER: " + row["answer"],
                "CITED PARAGRAPH ID: " + (row["citation"] or "[none]"), "AI LABEL: " + row["label"],
                "AI REASON: " + row["reason"], "EVIDENCE ANCHOR: " + (row["evidence_quote"] or "[none]"),
                "YOUR LABEL (supported / unsupported / unclear): ____________________",
                "YOUR REASON / CORRECTION: __________________________________________", ""])
            for paragraph in original["passages"]:
                if paragraph["id"] == row["citation"]:
                    passages[paragraph["id"]] = paragraph["text"]
        lines.append("FULL CITED PARAGRAPHS FOR THIS QUESTION")
        for pid, text in passages.items():
            lines.extend(["[" + pid + "]", text, ""])
        if not passages:
            lines.extend(["No supplied paragraph was cited.", ""])
    destination = qa.ROOT / "CITATION_REVIEW_FOR_AUTHOR.txt"
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(destination))


if __name__ == "__main__":
    main()
