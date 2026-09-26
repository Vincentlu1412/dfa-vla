"""Audit DFA-VLA checkpoint manifests for paper-ready provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_qv_lora(hidden_size=4096, layers=32, rank=8):
    return layers * 2 * rank * (hidden_size + hidden_size)


def audit_manifest(path: Path):
    manifest = read_json(path)
    root = path.parent
    files = manifest.get("files", {})
    missing = []
    mismatched = []
    for rel, expected in files.items():
        p = root / rel
        if not p.exists():
            missing.append(rel)
            continue
        actual = sha256(p)
        if actual != expected:
            mismatched.append(rel)
    training = manifest.get("training", {})
    rank = int(training.get("lora_rank", 8))
    lora_expected = expected_qv_lora(rank=rank)
    audit = manifest.get("parameter_audit", {})
    trainable = audit.get("trainable")
    return {
        "manifest": str(path),
        "method": manifest.get("method"),
        "variant": manifest.get("variant"),
        "dataset_name": manifest.get("dataset_name"),
        "base_checkpoint": manifest.get("base_checkpoint"),
        "base_revision": manifest.get("base_revision"),
        "top_k": manifest.get("method_config", {}).get("top_k"),
        "rho": manifest.get("method_config", {}).get("rho"),
        "optimizer_steps": training.get("optimizer_steps"),
        "learning_rate": training.get("learning_rate"),
        "effective_batch_size": training.get("effective_batch_size"),
        "lora_rank": rank,
        "lora_qv_expected_params": lora_expected,
        "manifest_trainable_params": trainable,
        "file_count": len(files),
        "missing_files": missing,
        "hash_mismatches": mismatched,
        "ok": not missing and not mismatched and str(manifest.get("method", "")).startswith("DFA-VLA"),
    }


def markdown(rows):
    cols = [
        "variant", "dataset_name", "top_k", "rho", "optimizer_steps",
        "learning_rate", "effective_batch_size", "lora_rank",
        "lora_qv_expected_params", "manifest_trainable_params", "file_count", "ok",
    ]
    out = ["# DFA-VLA checkpoint manifest audit\n", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    out.append("\n")
    for r in rows:
        if r["missing_files"] or r["hash_mismatches"]:
            out.append(f"- `{r['manifest']}` problems: missing={r['missing_files']}, mismatched={r['hash_mismatches']}\n")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifests = sorted(args.root.rglob("manifest.json"))
    rows = [audit_manifest(path) for path in manifests]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out.write_text(markdown(rows), encoding="utf-8")
    print(args.out)
    print(args.out.with_suffix(".json"))
    print(f"audited_manifests={len(rows)}")


if __name__ == "__main__":
    main()
