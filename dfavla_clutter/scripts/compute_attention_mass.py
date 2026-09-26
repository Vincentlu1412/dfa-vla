"""Compute target attention mass from exported attention tensors.

Input `.npz` files must contain:
- attention: [heads, keys], already normalized over all valid keys
- footprint_overlap: [visual_keys], each value in [0, 1]
- visual_indices: [visual_keys], key indices corresponding to visual tokens
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dfavla.diagnostics import target_attention_mass


def summarize(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as data:
            result = target_attention_mass(
                data["attention"], data["footprint_overlap"], data["visual_indices"]
            )
        rows.append({"file": str(path), **result})
    summary = {
        "rows": rows,
        "summary": {
            key: summarize([row[key] for row in rows if row[key] is not None])
            for key in ["target_mass_absolute", "visual_mass", "target_mass_given_visual"]
        },
        "definition": "direct attention from declared action query/layer; not causal influence",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
