"""Reproducible SQuAD 1.1 retrieval-size pilot; Python 3.12, stdlib only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import statistics
import string
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
DATA = ROOT / "data/prepared"
URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
EVAL_URL = "https://raw.githubusercontent.com/huggingface/evaluate/main/metrics/squad/compute_score.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def config():
    return read(ROOT / "config.json")


def api(path, body=None, timeout=300):
    cfg = config()
    req = urllib.request.Request(cfg["base_url"] + path,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    # Local requests should not be redirected through system proxy configuration.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            blob = response.read()
        target.write_bytes(blob)


def prepare():
    cfg = config()
    download(URL, RAW / "dev-v1.1.json")
    download(EVAL_URL, RAW / "evaluate-v1.1.py")
    raw = read(RAW / "dev-v1.1.json")
    rng = random.Random(cfg["seed"])
    articles = list(range(len(raw["data"])))
    rng.shuffle(articles)
    dev_articles = set(articles[:cfg["dev_article_count"]])
    groups = defaultdict(list)
    paragraphs = {}
    provenance = {}
    seen = set()
    for ai, article in enumerate(raw["data"]):
        for pi, paragraph in enumerate(article["paragraphs"]):
            text = paragraph["context"]
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash in seen:
                continue
            seen.add(text_hash)
            pid = f"a{ai:03d}_p{pi:04d}"
            paragraphs[pid] = {"id": pid, "text": text}
            provenance[pid] = {"article_id": ai, "title": article["title"], "paragraph_index": pi, "text_sha256": text_hash}
            for q in paragraph["qas"]:
                assert q["answers"]
                for answer in q["answers"]:
                    start = answer["answer_start"]
                    assert text[start:start + len(answer["text"])] == answer["text"]
            groups[ai].append((pid, paragraph["qas"]))

    def sample_questions(article_ids, count):
        # Round robin over shuffled articles; one question per unique paragraph.
        pools = {ai: list(groups[ai]) for ai in sorted(article_ids)}
        for pool in pools.values():
            rng.shuffle(pool)
        order = sorted(article_ids)
        rng.shuffle(order)
        result = []
        while len(result) < count:
            progressed = False
            for ai in order:
                if len(result) == count:
                    break
                if not pools[ai]:
                    continue
                pid, questions = pools[ai].pop()
                q = rng.choice(questions)
                result.append({"id": q["id"], "question": q["question"], "gold_paragraph_id": pid,
                    "article_id": ai, "answers": q["answers"]})
                progressed = True
            if not progressed:
                raise ValueError("Not enough unique paragraphs")
        return result

    dev = sample_questions(dev_articles, cfg["dev_size"])
    test = sample_questions(set(articles) - dev_articles, cfg["candidate_test_size"])
    required = {q["gold_paragraph_id"] for q in dev + test}
    distractors = sorted(set(paragraphs) - required)
    rng.shuffle(distractors)
    selected = sorted(required | set(distractors[:cfg["corpus_size"] - len(required)]))
    assert len(selected) == cfg["corpus_size"]
    assert not {q["article_id"] for q in dev} & {q["article_id"] for q in test}
    assert len({q["gold_paragraph_id"] for q in dev + test}) == len(dev) + len(test)
    write_jsonl(DATA / "corpus.jsonl", [paragraphs[p] for p in selected])
    write_jsonl(DATA / "dev.jsonl", dev)
    write_jsonl(DATA / "test_candidates.jsonl", test)
    write(DATA / "provenance.json", {p: provenance[p] for p in selected})
    manifest = {"source": URL, "dataset_license": "CC BY-SA 4.0",
        "source_sha256": digest(RAW / "dev-v1.1.json"), "official_evaluator_source": EVAL_URL,
        "official_evaluator_sha256": digest(RAW / "evaluate-v1.1.py"),
        "seed": cfg["seed"], "corpus_size": len(selected), "dev_size": len(dev),
        "candidate_test_size": len(test), "dev_article_ids": sorted(dev_articles),
        "test_article_ids": sorted(set(articles) - dev_articles),
        "sampling": "Exact-text dedup; shuffle article IDs; 10 dev articles; round-robin articles, shuffled paragraphs, one random question per paragraph; include all gold paragraphs then random distractors; no outcome-based selection.",
        "files": {p.name: digest(p) for p in [DATA / "corpus.jsonl", DATA / "dev.jsonl", DATA / "test_candidates.jsonl", DATA / "provenance.json"]}}
    lock_path = ROOT / "data_lock.json"
    lock = {"source_sha256": manifest["source_sha256"], "official_evaluator_sha256": manifest["official_evaluator_sha256"], "prepared_files": manifest["files"]}
    if lock_path.exists():
        assert read(lock_path) == lock, "Downloaded data, evaluator or sampling differs from frozen data lock"
    else:
        write(lock_path, lock)
    write(DATA / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ["source_sha256", "corpus_size", "dev_size", "candidate_test_size"]}), flush=True)


def doctor():
    cfg = config()
    tags = api("/api/tags")
    model = next(m for m in tags["models"] if m["name"] == cfg["model"])
    show = api("/api/show", {"name": cfg["model"]})
    details = {"created_utc": now(), "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "ollama": api("/api/version"), "model": model, "show": show}
    if platform.system() == "Windows":
        command = "@{computer=Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory,NumberOfLogicalProcessors;cpu=Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores;gpu=Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM} | ConvertTo-Json -Depth 6"
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True)
        try:
            details["hardware"] = json.loads(proc.stdout)
        except ValueError:
            details["hardware_error"] = proc.stderr
    target = ROOT / "environment.json"
    if target.exists() and read(target)["model"]["digest"] != model["digest"]:
        raise ValueError("Model changed; preserve prior environment file before refreshing")
    write(target, details)
    print(json.dumps({"model": model["name"], "digest": model["digest"], "runtime": details["ollama"]}), flush=True)


def tokenize(text):
    """Lowercase ASCII word runs, no stopwords/stemming: [a-z0-9]+."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Positive Robertson IDF: log(1+(N-df+.5)/(df+.5)); query terms counted once."""
    def __init__(self, corpus, k1=1.5, b=.75):
        self.corpus = sorted(corpus, key=lambda row: row["id"])
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = []
        for i, row in enumerate(self.corpus):
            tokens = tokenize(row["text"])
            self.lengths.append(len(tokens))
            for term, count in Counter(tokens).items():
                self.postings[term].append((i, count))
        self.avg = statistics.mean(self.lengths)

    def search(self, question, k=5):
        scores = [0.0] * len(self.corpus)
        for term in sorted(set(tokenize(question))):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (len(self.corpus) - len(postings) + .5) / (len(postings) + .5))
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.corpus[i]["id"]))[:k]
        return [{"id": self.corpus[i]["id"], "score": scores[i]} for i in order]


def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def metrics(prediction, answers):
    pred = normalize(prediction)
    em, f1 = 0.0, 0.0
    for reference in answers:
        gold = normalize(reference["text"])
        em = max(em, float(pred == gold))
        p, g = pred.split(), gold.split()
        overlap = sum((Counter(p) & Counter(g)).values())
        score = 2 * overlap / (len(p) + len(g)) if overlap else 0.0
        f1 = max(f1, score)
    return {"em": em, "f1": f1}


def make_prompt(question, passages):
    context = "\n\n".join(f"[{p['id']}]\n{p['text']}" for p in passages) or "(No passages supplied.)"
    return f"Passages:\n{context}\n\nQuestion: {question}\nReturn JSON with answer and citation:"


def output_schema(passage_ids):
    # IDs come only from the passages sent to the model, never from answer labels.
    return {"type": "object", "properties": {"answer": {"type": "string"},
        "citation": {"type": "string", "enum": [""] + list(passage_ids)}},
        "required": ["answer", "citation"], "additionalProperties": False}


def preflight():
    """Inspect question/context lengths, never model predictions or answer text."""
    cfg = config()
    verify_data()
    corpus = jsonl(DATA / "corpus.jsonl")
    by_id = {p["id"]: p for p in corpus}
    index = BM25(corpus, **cfg["bm25"])
    result = {"context_window": cfg["options"]["num_ctx"], "split_max_byte_token_bounds": {}}
    for split, path in [("dev", "dev.jsonl"), ("test_candidates", "test_candidates.jsonl")]:
        largest = 0
        for q in jsonl(DATA / path):
            ranking = index.search(q["question"])
            prompt = make_prompt(q["question"], [by_id[p["id"]] for p in ranking])
            bound = len((cfg["system_prompt"] + prompt).encode("utf-8")) + 256 + cfg["options"]["num_predict"]
            largest = max(largest, bound)
        result["split_max_byte_token_bounds"][split] = largest
    result["passed"] = max(result["split_max_byte_token_bounds"].values()) < cfg["options"]["num_ctx"]
    write(ROOT / "preflight.json", result)
    print(json.dumps(result), flush=True)
    if not result["passed"]:
        raise ValueError("Context window too small; do not start inference")


def verify_data():
    manifest = read(DATA / "manifest.json")
    assert digest(RAW / "dev-v1.1.json") == manifest["source_sha256"]
    for name, expected in manifest["files"].items():
        assert digest(DATA / name) == expected, f"Data file changed: {name}"
    return manifest


def run(split, output, conditions=None):
    cfg = config()
    manifest = verify_data()
    env = read(ROOT / "environment.json")
    model = next(m for m in api("/api/tags")["models"] if m["name"] == cfg["model"])
    assert model["digest"] == env["model"]["digest"], "Model digest mismatch"
    conditions = conditions or cfg["conditions"]
    if split == "test":
        plan = read(ROOT / "formal_plan.json")
        assert plan["config_sha256"] == digest(ROOT / "config.json")
        assert plan["code_sha256"] == digest(Path(__file__))
        assert plan["manifest_sha256"] == digest(DATA / "manifest.json")
        assert plan["model_digest"] == model["digest"]
        questions = jsonl(DATA / "test_candidates.jsonl")[:plan["test_size"]]
    else:
        questions = jsonl(DATA / "dev.jsonl")
    assert set(conditions) <= set(cfg["conditions"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "predictions.jsonl"
    if records_path.exists():
        raise FileExistsError("Use a new output directory: previous model calls must remain unchanged")
    corpus = jsonl(DATA / "corpus.jsonl")
    by_id = {r["id"]: r for r in corpus}
    index = BM25(corpus, **cfg["bm25"])
    write(output / "run.json", {"created_utc": now(), "split": split, "n_questions": len(questions),
        "conditions": conditions, "config": cfg, "config_sha256": digest(ROOT / "config.json"),
        "code_sha256": digest(Path(__file__)), "manifest_sha256": digest(DATA / "manifest.json"),
        "environment": env, "model_digest": model["digest"], "question_ids": [q["id"] for q in questions],
        "execution_order": "question order; rotate supplied condition order by question index; no conversation state or answer repair/retry"})
    # Real warmup, excluded from measured question times and saved separately.
    warmup_request = {"model": cfg["model"], "prompt": "Return JSON: {\"answer\":\"ready\",\"citation\":\"\"}",
        "system": cfg["system_prompt"], "format": output_schema([]), "stream": False,
        "keep_alive": "30m", "options": cfg["options"]}
    write(output / "warmup.json", {"request": warmup_request, "response": api("/api/generate", warmup_request)})
    with records_path.open("x", encoding="utf-8", buffering=1) as handle:
        for qi, q in enumerate(questions):
            t0 = time.perf_counter()
            ranking = index.search(q["question"])
            retrieval_seconds = time.perf_counter() - t0
            offset = qi % len(conditions)
            for condition in conditions[offset:] + conditions[:offset]:
                selected = ([{"id": q["gold_paragraph_id"], "score": None}] if condition == "oracle"
                    else ranking[:int(condition[-1])] if condition.startswith("top") else [])
                passages = [by_id[p["id"]] for p in selected]
                prompt = make_prompt(q["question"], passages)
                request = {"model": cfg["model"], "system": cfg["system_prompt"], "prompt": prompt,
                    "format": output_schema([p["id"] for p in passages]), "stream": False, "keep_alive": "30m", "options": cfg["options"]}
                record = {"question_id": q["id"], "question": q["question"], "condition": condition,
                    "retrieved": selected, "ranking_top5": ranking, "retrieval_seconds": retrieval_seconds,
                    "request": request, "started_utc": now(), "error": None}
                t1 = time.perf_counter()
                response = {}
                # Byte-token upper bound for byte BPE plus conservative template overhead.
                # Fail before sending; never clip a passage to make a condition fit.
                upper_bound = len((cfg["system_prompt"] + prompt).encode("utf-8")) + 256 + cfg["options"]["num_predict"]
                record["input_byte_token_upper_bound"] = upper_bound
                try:
                    if upper_bound >= cfg["options"]["num_ctx"]:
                        raise ValueError("context_guard: conservative byte-token bound exceeds window")
                    response = api("/api/generate", request)
                    if not response.get("done"):
                        raise ValueError("Incomplete model response")
                    if response.get("done_reason") == "length" or response.get("eval_count", 0) >= cfg["options"]["num_predict"]:
                        raise ValueError("Output token limit reached")
                    parsed = json.loads(response["response"])
                    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str) or not isinstance(parsed.get("citation"), str):
                        raise ValueError("Invalid answer/citation schema")
                    if not parsed["answer"].strip():
                        raise ValueError("Empty answer")
                    record["answer"] = parsed["answer"].strip()
                    record["citation"] = parsed["citation"].strip()
                except Exception as exc:
                    record.update(answer="", citation="", error=f"{type(exc).__name__}: {exc}")
                record["wall_seconds"] = time.perf_counter() - t1
                # Token arrays are unnecessary; request and complete raw text/statistics retained.
                record["response"] = {k: v for k, v in response.items() if k != "context"}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"{qi + 1}/{len(questions)} {condition}: {record['answer']} ({record['wall_seconds']:.2f}s) {record['error'] or ''}", flush=True)
    score(output)


def score(output):
    output = Path(output)
    meta = read(output / "run.json")
    questions = jsonl(DATA / ("dev.jsonl" if meta["split"] == "dev" else "test_candidates.jsonl"))
    by_qid = {q["id"]: q for q in questions}
    records = jsonl(output / "predictions.jsonl")
    by_key = {(r["question_id"], r["condition"]): r for r in records}
    assert len(by_key) == len(records), "Duplicate model calls"
    expected_keys = {(qid, c) for qid in meta["question_ids"] for c in meta["conditions"]}
    assert set(by_key) <= expected_keys, "Unexpected prediction"
    rows = []
    for qid in meta["question_ids"]:
        q = by_qid[qid]
        for condition in meta["conditions"]:
            r = by_key.get((qid, condition), {"answer": "", "citation": "", "retrieved": [], "response": {}, "wall_seconds": 0, "error": "missing_prediction"})
            valid = not r["error"]
            scores = metrics(r["answer"], q["answers"]) if valid else {"em": 0, "f1": 0}
            rows.append({"question_id": qid, "condition": condition, **scores, "answer": r["answer"],
                "references": [a["text"] for a in q["answers"]], "error": r["error"],
                "retrieval_hit": q["gold_paragraph_id"] in [p["id"] for p in r["retrieved"]] if condition.startswith("top") else None,
                "citation_id_valid": r["citation"] in [p["id"] for p in r["retrieved"]] if condition != "closed" else None,
                "citation_is_gold": r["citation"] == q["gold_paragraph_id"] if condition != "closed" else None,
                "input_tokens": r["response"].get("prompt_eval_count", 0), "output_tokens": r["response"].get("eval_count", 0),
                "wall_seconds": r["wall_seconds"], "context_rejected": bool(r["error"] and "context_guard" in r["error"])})
    summary = {"split": meta["split"], "n_questions": len(meta["question_ids"]), "actual_calls": len(records), "conditions": {}}
    for condition in meta["conditions"]:
        group = [r for r in rows if r["condition"] == condition]
        summary["conditions"][condition] = {"n": len(group),
            "em": 100 * statistics.mean(r["em"] for r in group), "f1": 100 * statistics.mean(r["f1"] for r in group),
            "retrieval_hit_rate": 100 * statistics.mean(r["retrieval_hit"] for r in group) if condition.startswith("top") else None,
            "invalid_outputs": sum(bool(r["error"]) for r in group), "context_rejections": sum(r["context_rejected"] for r in group),
            "mean_input_tokens": statistics.mean(r["input_tokens"] for r in group), "mean_output_tokens": statistics.mean(r["output_tokens"] for r in group),
            "mean_seconds": statistics.mean(r["wall_seconds"] for r in group), "total_seconds": sum(r["wall_seconds"] for r in group)}
    if "oracle" in summary["conditions"]:
        oracle = summary["conditions"]["oracle"]
        gate = meta["config"]["pilot_gate"]
        summary["pilot_gate_passed"] = oracle["em"] >= gate["oracle_em_min"] and oracle["f1"] >= gate["oracle_f1_min"] and sum(c["invalid_outputs"] for c in summary["conditions"].values()) <= gate["invalid_outputs_max"]
    write(output / "summary.json", summary)
    write_jsonl(output / "scored.jsonl", rows)
    headers = ["Condition", "N", "EM (%)", "F1 (%)", "Hit (%)", "Input tokens", "Output tokens", "Seconds", "Invalid"]
    table = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    for c, s in summary["conditions"].items():
        hit = "-" if s["retrieval_hit_rate"] is None else f"{s['retrieval_hit_rate']:.1f}"
        table.append(f"| {c} | {s['n']} | {s['em']:.1f} | {s['f1']:.1f} | {hit} | {s['mean_input_tokens']:.1f} | {s['mean_output_tokens']:.1f} | {s['mean_seconds']:.2f} | {s['invalid_outputs']} |")
    (output / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("doctor")
    sub.add_parser("preflight")
    runp = sub.add_parser("run")
    runp.add_argument("--split", choices=["dev", "test"], default="dev")
    runp.add_argument("--output", required=True)
    runp.add_argument("--conditions", nargs="+", choices=["closed", "top1", "top3", "top5", "oracle"])
    scorep = sub.add_parser("score")
    scorep.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "doctor":
        doctor()
    elif args.command == "preflight":
        preflight()
    elif args.command == "run":
        run(args.split, args.output, args.conditions)
    else:
        score(args.output)


if __name__ == "__main__":
    main()
