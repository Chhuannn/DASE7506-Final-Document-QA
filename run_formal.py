"""Supervise the frozen formal run from an independent local terminal."""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import qa


def validate_setup():
    plan = qa.read(qa.ROOT / "formal_plan.json")
    assert qa.digest(qa.ROOT / "qa.py") == plan["code_sha256"], "Frozen experiment code changed"
    assert qa.digest(qa.ROOT / "config.json") == plan["config_sha256"], "Frozen configuration changed"
    assert qa.digest(qa.DATA / "manifest.json") == plan["manifest_sha256"], "Frozen manifest changed"
    qa.verify_data()
    cfg = qa.config()
    assert cfg["conditions"] == plan["conditions"]
    candidates = qa.jsonl(qa.DATA / "test_candidates.jsonl")[:plan["test_size"]]
    assert [q["id"] for q in candidates] == plan["question_ids"], "Frozen question order changed"
    assert qa.api("/api/version") == plan["runtime"], "Ollama version differs from the frozen plan"
    model = next(m for m in qa.api("/api/tags")["models"] if m["name"] == cfg["model"])
    assert model["digest"] == plan["model_digest"], "Model digest differs from the frozen plan"
    assert qa.read(qa.ROOT / "formal_input_preflight.json")["passed"]
    return plan


def verify_completed(output, plan):
    records = qa.jsonl(output / "predictions.jsonl")
    expected = {(qid, c) for qid in plan["question_ids"] for c in plan["conditions"]}
    keys = [(r["question_id"], r["condition"]) for r in records]
    assert len(keys) == len(set(keys)) == plan["model_calls"], "Incomplete or duplicate model calls"
    assert set(keys) == expected, "Saved calls do not match the frozen plan"
    meta = qa.read(output / "run.json")
    assert meta["question_ids"] == plan["question_ids"]
    assert meta["conditions"] == plan["conditions"]
    assert meta["code_sha256"] == plan["code_sha256"]
    assert meta["config_sha256"] == plan["config_sha256"]
    assert qa.digest(qa.RAW / "evaluate-v1.1.py") == qa.read(qa.ROOT / "data_lock.json")["official_evaluator_sha256"]
    spec = importlib.util.spec_from_file_location("official_squad", qa.RAW / "evaluate-v1.1.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    by_qid = {q["id"]: q for q in qa.jsonl(qa.DATA / "test_candidates.jsonl")}
    dataset = [{"paragraphs": [{"qas": [{"id": qid, "answers": by_qid[qid]["answers"]}]} for qid in plan["question_ids"]]}]
    summary = qa.read(output / "summary.json")
    for condition in plan["conditions"]:
        predictions = {r["question_id"]: r["answer"] if not r["error"] else "" for r in records if r["condition"] == condition}
        reference = official.compute_score(dataset, predictions)
        actual = summary["conditions"][condition]
        assert abs(reference["exact_match"] - actual["em"]) < 1e-9
        assert abs(reference["f1"] - actual["f1"]) < 1e-9
    result = {"verified_utc": qa.now(), "expected_calls": len(expected), "actual_calls": len(records),
        "coverage": "complete, unique, frozen question-condition pairs", "standard_scoring_parity": "passed",
        "predictions_sha256": qa.digest(output / "predictions.jsonl"),
        "invalid_outputs": sum(bool(r["error"]) for r in records)}
    qa.write(output / "completion_check.json", result)
    return result


def save_status(output, status):
    status["updated_utc"] = qa.now()
    temp = output / "status.tmp"
    qa.write(temp, status)
    for attempt in range(10):
        try:
            os.replace(temp, output / "status.json")
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    plan = validate_setup()
    if args.check_only:
        print("PASS: frozen code, data, questions, runtime, model digest, and input checks.")
        return
    output = qa.ROOT / "runs/formal"
    output.mkdir(parents=True, exist_ok=True)
    # A persistent exclusive marker prevents accidental duplicate formal launches.
    with (output / "controller.lock").open("x", encoding="utf-8") as lock:
        json.dump({"pid": os.getpid(), "started_utc": qa.now()}, lock)
    if (output / "predictions.jsonl").exists():
        raise FileExistsError("Existing predictions are preserved. Do not launch a duplicate run.")
    started = time.monotonic()
    status = {"state": "starting", "started_utc": qa.now(), "controller_pid": os.getpid(),
        "parent_terminal_pid": os.getppid(), "expected_calls": plan["model_calls"],
        "completed_calls": 0, "completed_questions": 0, "invalid_outputs": 0,
        "launch_mode": "independent Windows PowerShell terminal", "automatic_resume": False,
        "stdout_log": "runs/formal/console.log", "estimated_minutes_from_pilot": plan["estimated_minutes"]}
    child = None
    keep_awake = False
    try:
        if platform.system() == "Windows":
            # Keep this system awake only while this supervisor is running.
            keep_awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        status["system_sleep_prevention_active"] = keep_awake
        save_status(output, status)
        print("Starting the frozen formal experiment: 200 questions, 5 conditions, 1000 calls.", flush=True)
        print("This terminal runs locally and does not require a live Codex conversation.", flush=True)
        print("Keep this terminal and Ollama open. Do not manually put the computer to sleep.", flush=True)
        env = os.environ.copy()
        env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        command = [sys.executable, "-u", str(qa.ROOT / "qa.py"), "run", "--split", "test", "--output", str(output)]
        child = subprocess.Popen(command, cwd=qa.ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        status.update(state="running", experiment_pid=child.pid, command=command)
        save_status(output, status)
        with (output / "console.log").open("x", encoding="utf-8", buffering=1) as logfile:
            for line in child.stdout:
                logfile.write(line)
                print(line, end="", flush=True)
                predictions = output / "predictions.jsonl"
                if predictions.exists():
                    records = qa.jsonl(predictions)
                    counts = qa.Counter(r["question_id"] for r in records)
                    status.update(completed_calls=len(records),
                        completed_questions=sum(n == len(plan["conditions"]) for n in counts.values()),
                        invalid_outputs=sum(bool(r["error"]) for r in records), elapsed_seconds=time.monotonic() - started)
                save_status(output, status)
        code = child.wait()
        status["exit_code"] = code
        if code:
            raise RuntimeError(f"Experiment process exited with code {code}; saved outputs were preserved")
        status["state"] = "verifying"
        save_status(output, status)
        completion = verify_completed(output, plan)
        status.update(state="completed" if completion["invalid_outputs"] == 0 else "completed_with_invalid_outputs",
            completed_calls=completion["actual_calls"], completed_questions=plan["test_size"],
            invalid_outputs=completion["invalid_outputs"], finished_utc=qa.now(),
            elapsed_seconds=time.monotonic() - started, completion_check="runs/formal/completion_check.json")
        print("COMPLETE: all frozen calls saved and standard scoring parity verified.", flush=True)
    except BaseException as exc:
        status.update(state="failed_or_interrupted", error=f"{type(exc).__name__}: {exc}", finished_utc=qa.now())
        (output / "supervisor_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(traceback.format_exc(), flush=True)
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
        raise
    finally:
        if keep_awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        status["system_sleep_prevention_active"] = False
        save_status(output, status)


if __name__ == "__main__":
    main()
