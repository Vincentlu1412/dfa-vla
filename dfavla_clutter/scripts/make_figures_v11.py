from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
INK = "#203248"
BLUE = "#e8f0fa"
GREEN = "#e7f3ef"
GOLD = "#fff2d7"
EDGE = "#6d8194"


def setup():
    figure, axes = plt.subplots(figsize=(12, 6.0))
    figure.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.025)
    axes.set_xlim(0, 12)
    axes.set_ylim(0, 6)
    axes.axis("off")
    return figure, axes


def box(axes, x, y, width, height, title, body, color=BLUE):
    axes.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.035,rounding_size=.09",
            facecolor=color, edgecolor=EDGE, linewidth=1.3,
        )
    )
    axes.text(x + width / 2, y + height - 0.24, title, ha="center", va="top", size=14.5, weight="bold", color=INK)
    axes.text(x + width / 2, y + height / 2 - 0.15, body, ha="center", va="center", size=12.2, color=INK, linespacing=1.35)


def arrow(axes, start, end, color=INK):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, linewidth=1.5, color=color))


def save(figure, name):
    for extension in ("svg", "pdf", "png"):
        figure.savefig(OUT / f"{name}.{extension}", dpi=300, facecolor="white")
    plt.close(figure)


figure, axes = setup()
axes.text(0.1, 5.75, "Multi-scale candidates with the pretrained OpenVLA visual path", size=19, weight="bold", color=INK)
box(axes, 0.15, 2.35, 1.55, 1.3, "RGB frame", "224 x 224\npolicy view")
box(axes, 2.05, 3.55, 2.75, 1.7, "OpenVLA fused vision", "frozen DINOv2 + SigLIP\npretrained projector\n256 x 4096 global tokens", GREEN)
box(axes, 2.05, 0.55, 2.75, 2.05, "MobileSAM", "automatic masks\nM <= 16 proposals\nquality and stability order", GREEN)
box(axes, 5.35, 0.55, 2.7, 2.05, "Masked local crops", "neutral background\nsame image processor\nsame fused vision + projector")
box(axes, 5.35, 3.55, 2.7, 1.7, "Global candidates", "256 pretrained tokens\nposition retained by ViTs", BLUE)
box(axes, 8.65, 2.0, 3.05, 2.55, "Candidate set", "global: 256 x 4096\nlocal: M x 4096\n+ zero-init xyxy on local\nN = 256 + M", GOLD)
arrow(axes, (1.7, 3.2), (2.05, 4.35))
arrow(axes, (1.7, 2.7), (2.05, 1.65))
arrow(axes, (4.8, 4.4), (5.35, 4.4))
arrow(axes, (4.8, 1.65), (5.35, 1.65))
arrow(axes, (8.05, 4.35), (8.65, 3.75))
arrow(axes, (8.05, 1.65), (8.65, 2.65))
axes.text(6.7, 2.85, "mean projected\npatches per crop", ha="center", size=11.5, color=EDGE)
axes.text(10.15, 1.25, "No new visual projection is learned.\nThe OpenVLA visual space is reused.", ha="center", size=12.2, color=INK)
arrow(axes, (10.15, 2.0), (10.15, 1.7))
axes.text(0.15, 0.1, "If MobileSAM returns no valid mask, retrieval uses the 256 global candidates only.", size=11.3, color=EDGE)
save(figure, "figure1_openvla_candidates_v11")


figure, axes = setup()
axes.text(0.1, 5.75, "DFA-VLA sparse prefix while retaining OpenVLA action decoding", size=19, weight="bold", color=INK)
box(axes, 0.15, 3.35, 2.25, 1.55, "Visual candidates", "N = 256 + M\npretrained 4096-D space")
box(axes, 2.85, 3.35, 2.45, 1.55, "Retrieve Top-K", "signed cosine(V, t)\ndefault K = 5\nrestore candidate order")
box(axes, 5.75, 3.35, 2.25, 1.55, "Scalar gates", "alpha initialized at rho\nF = alpha * Vselected\ngate target penalty", GOLD)
box(axes, 8.55, 3.35, 3.15, 1.55, "OpenVLA prefix layout", "[BOS ; F ; remaining prompt]\noriginal action token labels")
box(axes, 0.15, 0.65, 2.25, 1.65, "Instruction", "input embeddings only\nexclude BOS and actions\nmasked mean t", GREEN)
box(axes, 5.75, 0.65, 2.25, 1.65, "LLaMA 2 7B", "frozen base weights\nrank-8 q/v LoRA\ncausal action-token loss", GREEN)
box(axes, 8.55, 0.65, 3.15, 1.65, "Action output", "original OpenVLA tokens\ncheckpoint normalization\nLIBERO gripper conversion", GOLD)
for start, end in ((2.4, 2.85), (5.3, 5.75), (8.0, 8.55)):
    arrow(axes, (start, 4.12), (end, 4.12))
arrow(axes, (2.4, 1.85), (3.6, 3.35))
axes.text(2.65, 2.6, "t", size=14, color=INK)
arrow(axes, (2.4, 1.45), (5.75, 3.42))
axes.text(4.25, 2.35, "t", size=14, color=INK)
arrow(axes, (10.15, 3.35), (7.15, 2.3))
arrow(axes, (8.0, 1.48), (8.55, 1.48))
axes.text(0.15, 0.08, "Matched controls: published OpenVLA | LoRA-dense | LoRA-sparse-global | DFA-VLA.", size=11.3, color=EDGE)
save(figure, "figure2_sparse_prefix_v11")
