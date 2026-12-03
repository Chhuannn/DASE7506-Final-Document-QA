"""Reconstruct locked data bytes on any host without changing frozen qa.py."""
import json
from pathlib import Path
import shutil
import qa


def _write_frozen_text(path, text):
    """Keep the original Windows CRLF serialization, including on LF hosts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\r\n")


def _write_frozen_json(path, value):
    _write_frozen_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _write_frozen_jsonl(path, rows):
    _write_frozen_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main():
    source = qa.ROOT / "vendor/squad_compute_score.py"
    expected = qa.read(qa.ROOT / "data_lock.json")["official_evaluator_sha256"]
    assert qa.digest(source) == expected, "Vendored evaluator hash mismatch"
    target = qa.RAW / "evaluate-v1.1.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert qa.digest(target) == expected, "Cached evaluator differs from the locked version"
    else:
        shutil.copyfile(source, target)
    # qa.prepare resolves its writers at call time. Preserve its selection,
    # formatting and lock checks, changing only explicit newline translation.
    original_write, original_write_jsonl = qa.write, qa.write_jsonl
    try:
        qa.write, qa.write_jsonl = _write_frozen_json, _write_frozen_jsonl
        qa.prepare()
    finally:
        qa.write, qa.write_jsonl = original_write, original_write_jsonl


if __name__ == "__main__":
    main()
