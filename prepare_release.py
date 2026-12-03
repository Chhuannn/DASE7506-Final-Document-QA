"""Prepare locked data using the vendored, byte-identical standard evaluator."""
from pathlib import Path
import shutil
import qa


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
    qa.prepare()


if __name__ == "__main__":
    main()
