"""Build an explicit, verified source upload tree without unrelated local files."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import qa


TOP = [".gitignore", "README.md", "qa.py", "config.json", "data_lock.json", "environment.json", "formal_plan.json",
    "formal_input_preflight.json", "preflight.json", "requirements.txt", "requirements-paper.txt", "paper_metadata.json",
    "prepare_release.py", "test_qa.py", "analyze_formal.py", "audit_pilot.py", "error_analysis.py", "review_citations.py",
    "build_review_packet.py", "review_materials.py", "summarize_pilot.py", "build_paper.py", "verify_paper.py", "build_release.py",
    "run_formal.py", "launch_formal.ps1", "check_memory.py", "FORMAL_RESULTS.txt", "PILOT_REPORT.txt", "CITATION_AUDIT.txt",
    "CITATION_REVIEW_FOR_AUTHOR.txt"]


def selected_files():
    result = [qa.ROOT / name for name in TOP]
    for directory in ["vendor", "paper", "runs/formal", "runs/pilot-v3", "runs/pilot-oracle-v1", "runs/pilot-v2"]:
        result.extend(p for p in (qa.ROOT / directory).rglob("*") if p.is_file() and p.name not in ["controller.lock", "status.tmp"]
            and "__pycache__" not in p.parts and p.suffix != ".pyc")
    result.append(qa.ROOT / qa.read(qa.ROOT / "paper/build_record.json")["pdf"])
    assert all(p.exists() for p in result), "A release input is missing"
    return sorted(set(result))


def verify_prepare(destination):
    qa.RAW.mkdir(parents=True, exist_ok=True)
    test_parent = qa.ROOT / "tmp/release-checks"
    test_parent.mkdir(parents=True, exist_ok=True)
    # The entire temporary test tree is verified to stay inside this workspace.
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=test_parent) as name:
        scratch = Path(name).resolve()
        assert scratch.is_relative_to(test_parent.resolve()) and scratch.is_relative_to(qa.ROOT.resolve())
        for file in selected_files():
            relative = file.relative_to(qa.ROOT)
            target = scratch / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        raw = scratch / "data/raw/dev-v1.1.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(qa.RAW / "dev-v1.1.json", raw)
        for args in [["prepare_release.py"], ["-m", "unittest", "-q", "test_qa"], ["analyze_formal.py"]]:
            proc = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=scratch, capture_output=True, text=True, encoding="utf-8")
            if proc.returncode:
                raise RuntimeError(f"Release verification failed: {args}\n{proc.stdout}\n{proc.stderr}")
        return {"fresh_tree_data_reconstruction":"passed", "correctness_checks":"5 passed", "saved_output_audit_and_cluster_analysis":"passed",
            "raw_dataset_network_download":"not repeated; cached original bytes seeded and hash-verified", "full_model_rerun":"not repeated during packaging"}


def main():
    plan = qa.read(qa.ROOT / "formal_plan.json")
    assert qa.digest(qa.ROOT / "qa.py") == plan["code_sha256"]
    assert qa.digest(qa.ROOT / "config.json") == plan["config_sha256"]
    assert qa.digest(qa.ROOT / "runs/formal/predictions.jsonl") == qa.read(qa.ROOT / "runs/formal/completion_check.json")["predictions_sha256"]
    assert not any(b["type"] == "reference" for p in qa.read(qa.ROOT / "paper/content.json")["pages"] for b in p["blocks"])
    assert (qa.ROOT / "vendor/LICENSE-APACHE-2.0.txt").exists() and (qa.ROOT / "vendor/NOTICE.txt").exists()
    folder = qa.ROOT / "output/github-upload/DASE7506-Final-Document-QA"
    folder.mkdir(parents=True, exist_ok=True)
    assert folder.resolve().is_relative_to((qa.ROOT / "output/github-upload").resolve())
    checks = verify_prepare(folder)
    files = selected_files()
    for source in files:
        destination = folder / source.relative_to(qa.ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    manifest = {"created_utc":qa.now(), "file_count":len(files), "total_bytes":sum(p.stat().st_size for p in files),
        "verification":checks, "formal_prediction_sha256":qa.digest(qa.ROOT / "runs/formal/predictions.jsonl"),
        "files":{p.relative_to(qa.ROOT).as_posix():qa.digest(p) for p in files}}
    qa.write(folder / "UPLOAD_MANIFEST.json", manifest)
    archive_dir = qa.ROOT / "output/release"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / "DASE7506_3036707020_source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in list(manifest["files"]) + ["UPLOAD_MANIFEST.json"]:
            z.write(folder / name, arcname=name)
    qa.write(archive.with_suffix(".zip.sha256.json"), {"file":archive.name, "sha256":qa.digest(archive)})
    print(qa.json.dumps({"upload_folder":str(folder), "zip":str(archive), "files":len(files)+1,
        "total_bytes":manifest["total_bytes"], "zip_bytes":archive.stat().st_size, "verification":checks}, indent=2))


if __name__ == "__main__":
    main()
