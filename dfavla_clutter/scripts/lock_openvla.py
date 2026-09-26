"""Resolve and persist one immutable public model revision before any evaluation."""
from pathlib import Path
from huggingface_hub import model_info
import argparse

p=argparse.ArgumentParser()
p.add_argument('--suite',choices=['spatial','object','goal','10'],default='spatial')
a=p.parse_args()
dest = Path(f"checkpoints/openvla_{a.suite}_revision.txt")
dest.parent.mkdir(exist_ok=True)
if dest.exists():
    print("Keeping existing revision:", dest.read_text().strip())
else:
    sha = model_info(f"openvla/openvla-7b-finetuned-libero-{a.suite}").sha
    dest.write_text(sha + "\n")
    print(sha)
