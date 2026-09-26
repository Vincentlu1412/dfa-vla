"""Fetch public sources at audited commits without GitHub login."""
import subprocess
from pathlib import Path

REPOS = {
    "LIBERO": ("https://github.com/Lifelong-Robot-Learning/LIBERO.git", "8f1084e3132a39270c3a13ebe37270a43ece2a01"),
    "openvla": ("https://github.com/openvla/openvla.git", "c8f03f48af692657d3060c19588038c7220e9af9"),
    "MobileSAM": ("https://github.com/ChaoningZhang/MobileSAM.git", "f706ad9c4eb7f219c00d9050e46328518ffb65d2"),
    "segment-anything": ("https://github.com/facebookresearch/segment-anything.git", "dca509fe793f601edb92606367a655c15ac00fdf"),
    "dlimp_openvla": ("https://github.com/moojink/dlimp_openvla.git", "040105d256bd28866cc6620621a3d5f7b6b91b46"),
}
Path("vendor").mkdir(exist_ok=True)
for name, (url, commit) in REPOS.items():
    dest = Path("vendor") / name
    if not dest.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", url, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", commit], check=True)
    actual = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise SystemExit(f"Existing {dest} at {actual}; expected {commit}. Use a fresh vendor directory.")
    print(name, actual)
