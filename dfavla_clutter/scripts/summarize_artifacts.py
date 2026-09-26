"""Summarize DFA-VLA experiment artifacts into copyable JSON and Markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def maybe_round(value):
    if isinstance(value, float):
        return round(value, 3)
    return value


def latency_rows(runs: Path):
    rows = []
    for path in sorted(runs.rglob("*latency*.json")):
        try:
            data = read_json(path)
        except Exception:
            continue
        for scope, value in data.items():
            if isinstance(value, dict) and {"median_ms", "p95_ms", "mean_ms"} <= set(value):
                rows.append(
                    {
                        "file": str(path.relative_to(runs)),
                        "scope": scope,
                        "median_ms": maybe_round(value["median_ms"]),
                        "p95_ms": maybe_round(value["p95_ms"]),
                        "mean_ms": maybe_round(value["mean_ms"]),
                    }
                )
        measurement = data.get("measurement")
        if isinstance(measurement, dict) and "median_ms" in measurement:
            rows.append(
                {
                    "file": str(path.relative_to(runs)),
                    "scope": data.get("scope", "pipeline"),
                    "median_ms": maybe_round(measurement["median_ms"]),
                    "p95_ms": maybe_round(measurement.get("p95_ms")),
                    "mean_ms": maybe_round(measurement.get("mean_ms")),
                }
            )
    return rows


def completed_rows(runs: Path):
    rows = []
    for path in sorted(runs.rglob("completed.json")):
        try:
            data = read_json(path)
        except Exception:
            continue
        rows.append({"run": str(path.parent.relative_to(runs)), **{k: maybe_round(v) for k, v in data.items()}})
    return rows


def train_tail_rows(runs: Path):
    rows = []
    for path in sorted(runs.rglob("train.jsonl")):
        last = None
        count = 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                last = json.loads(line)
                count += 1
            except Exception:
                continue
        if last:
            rows.append({"run": str(path.parent.relative_to(runs)), "records": count, "last": {k: maybe_round(v) for k, v in last.items()}})
    return rows


def markdown_table(rows, columns):
    if not rows:
        return "_No rows._\n"
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = args.runs
    summary = {
        "latency": latency_rows(runs),
        "completed": completed_rows(runs),
        "train_tails": train_tail_rows(runs),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = ["# DFA-VLA experiment artifact summary\n"]
    md += ["## Latency\n", markdown_table(summary["latency"], ["file", "scope", "median_ms", "p95_ms", "mean_ms"]), "\n"]
    md += ["## Completed runs\n", markdown_table(summary["completed"], ["run", "optimizer_steps", "micro_steps", "elapsed_seconds", "cuda_peak_bytes"]), "\n"]
    md += ["## Training tails\n"]
    for row in summary["train_tails"]:
        md.append(f"- `{row['run']}`: records={row['records']}, last={row['last']}\n")
    args.out.write_text("".join(md), encoding="utf-8")
    print(args.out)
    print(args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
