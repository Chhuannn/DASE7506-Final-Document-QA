"""Print the frozen citation-review subset for an explicitly disclosed AI audit."""
import argparse
import importlib.util
import qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=7)
    parser.add_argument("--runtime", action="store_true")
    args = parser.parse_args()
    if args.runtime:
        for name in ["reportlab", "matplotlib", "pypdf", "fitz", "pdfplumber"]:
            print(name, bool(importlib.util.find_spec(name)))
    plan = qa.read(qa.ROOT / "formal_plan.json")
    queue = qa.jsonl(qa.ROOT / "runs/formal/analysis/citation_review_queue.jsonl")
    for i, qid in enumerate(plan["question_ids"][:20]):
        if not args.start <= i < args.stop:
            continue
        group = sorted((r for r in queue if r["question_id"] == qid), key=lambda r: r["condition"])
        print(f"\nQ{i+1:02d} {qid}\nQUESTION: {group[0]['question']}")
        passages = {}
        for row in group:
            print(f"{row['condition']} ANSWER: {row['answer']} | CITATION: {row['citation']!r}")
            for p in row["passages"]:
                if p["id"] == row["citation"]:
                    passages[p["id"]] = p["text"]
        for pid, text in passages.items():
            print(f"CITED PASSAGE [{pid}]: {text}")


if __name__ == "__main__":
    main()
