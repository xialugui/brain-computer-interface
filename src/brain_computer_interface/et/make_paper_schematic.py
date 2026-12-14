"""Generate the schematic and efficiency figures for PAPER_ET_ENERGY_LANDSCAPE.md.

Self-contained (matplotlib + numpy only) so the paper figures can be rebuilt
without a GPU or the training stack.

Outputs (written to ``paper_figures/``):
    * fig_arch.png          architecture comparison, Conformer vs pure/hybrid ET
    * fig_efficiency.png    parameter decomposition, accuracy-parameter frontier,
                            and sequence-core parameter counts
    * fig_alpha_three.png   learned alpha vs subject accuracy for three ET variants
    * fig_energy_check.png  copy of the synthetic energy-descent self-check
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "conv": "#4C72B0",
    "transformer": "#C44E52",
    "et": "#DD8452",
    "head": "#55A868",
    "alpha": "#8172B3",
    "grey": "#666666",
}


def draw_box(ax, x, y, w, h, text, facecolor, edgecolor=None, fontsize=8.2):
    """Draw a rounded box centered at (x, y) with width w and height h."""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=1.1,
        facecolor=facecolor,
        edgecolor=edgecolor or facecolor,
        alpha=0.92,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="white" if facecolor != "#F7F7F7" else "#222222",
        linespacing=1.25,
    )
    return patch


def draw_arrow(ax, x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.1,
        color="#444444",
    )
    ax.add_patch(arrow)


def panel_architecture(ax, title, blocks, note):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8, loc="left")
    n = len(blocks)
    top, bottom = 0.90, 0.14
    gap = (top - bottom) / n
    centers = [top - (i + 0.5) * gap for i in range(n)]
    heights = [min(gap * 0.72 * scale, 0.16) for _, _, scale in blocks]
    for i, (text, color, _) in enumerate(blocks):
        draw_box(ax, 0.5, centers[i], 0.86, heights[i], text, color)
        if i < n - 1:
            draw_arrow(
                ax,
                0.5,
                centers[i] - heights[i] / 2,
                0.5,
                centers[i + 1] + heights[i + 1] / 2,
            )
    ax.text(
        0.5,
        0.025,
        note,
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F4F4", edgecolor="#CCCCCC"),
    )


def fig_arch():
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 6.2))

    panel_architecture(
        axes[0],
        "A  EEG Conformer",
        [
            ("Input EEG\n22 channels × 1000 samples (2–6 s)", COLORS["conv"], 0.72),
            ("Conv patch stem\nTemporal 40×25 → Spatial 40×22\nBN / ELU → AvgPool 75/15 → 1×1\n[38,000 params]", COLORS["conv"], 1.28),
            ("Tokens: 61 × 40\n(no positional embedding)", "#F7F7F7", 0.72),
            ("Transformer encoder × 6\n10 heads, FFN 4×, pre-LN\n[118,320 params]", COLORS["transformer"], 1.02),
            ("Flatten classification head\n2440 → 256 → 32 → 4\n[633,252 params]", COLORS["head"], 1.02),
            ("Logits (4 classes)", "#F7F7F7", 0.56),
        ],
        "Total: 789,572 parameters\nSame data / augmentation / evaluation protocol",
    )

    panel_architecture(
        axes[1],
        "B  Pure ET-Conformer (recommended: M=80)",
        [
            ("Input EEG\n22 channels × 1000 samples (2–6 s)", COLORS["conv"], 0.72),
            ("Conv patch stem (identical front-end)\n[38,000 params]", COLORS["conv"], 1.00),
            ("Tokens: 61 × 40 + learned positions\n[2,440 params]", "#F7F7F7", 0.78),
            ("ET energy descent × K=8 (shared θ)\nE = E_ATT + E_HN;  X^{k+1} = X^k − α∇E\nW_q, W_k, Ξ (M=80): [6,400 params]", COLORS["et"], 1.35),
            ("Same flatten head\n2440 → 256 → 32 → 4 + learnable α\n[633,253 params]", COLORS["head"], 1.02),
            ("Logits (4 classes)", "#F7F7F7", 0.56),
        ],
        "Total: 680,094 parameters (M=80)\nCore: 6,400 vs 118,320 transformer params",
    )

    panel_architecture(
        axes[2],
        "C  Hybrid ET-Conformer (2 transformer + ET)",
        [
            ("Input EEG\n22 channels × 1000 samples (2–6 s)", COLORS["conv"], 0.72),
            ("Conv patch stem (identical front-end)\n[38,000 params]", COLORS["conv"], 1.00),
            ("Tokens: 61 × 40 + learned positions\n[2,440 params]", "#F7F7F7", 0.78),
            ("Transformer encoder × d\n(d=2: [39,440]; d=6: [118,320])", COLORS["transformer"], 0.90),
            ("ET refinement × K=8\nE = E_ATT + E_HN; [9,600 params]", COLORS["et"], 0.98),
            ("Same flatten head\n2440 → 256 → 32 → 4", COLORS["head"], 0.98),
            ("Logits (4 classes)", "#F7F7F7", 0.52),
        ],
        "Total: d=2 722,734; d=6 801,613\nET refines a Transformer-shaped representation",
    )

    fig.suptitle(
        "EEG Conformer vs ET-Conformer: same convolution front-end and readout, different sequence core",
        fontsize=12.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "fig_arch.png", dpi=190)
    plt.close(fig)


def fig_efficiency():
    fig, axes = plt.subplots(
        1, 3, figsize=(15.0, 4.6), gridspec_kw={"width_ratios": [1.25, 1.1, 0.95]}
    )

    models = [
        "EEG Conformer",
        "Pure ET (M=160)",
        "Pure ET (M=80)",
        "Hybrid d2",
        "Hybrid d6",
    ]
    front = np.array([38.0, 38.0, 38.0, 38.0, 38.0])
    pos = np.array([0.0, 2.44, 2.44, 2.44, 2.44])
    core = np.array([118.32, 9.602, 6.402, 49.042, 127.921])
    head = np.array([633.252, 633.252, 633.252, 633.252, 633.252])
    totals = front + pos + core + head

    y = np.arange(len(models))
    left = np.zeros(len(models))
    components = [
        ("Conv front-end", front, COLORS["conv"]),
        ("Positional embed.", pos, "#999999"),
        ("Sequence core", core, COLORS["et"]),
        ("Flatten head", head, COLORS["head"]),
    ]
    for label, values, color in components:
        bars = axes[0].barh(
            y, values, left=left, height=0.62, color=color, label=label, edgecolor="white"
        )
        if label == "Sequence core":
            for bar, value in zip(bars, values):
                axes[0].text(
                    bar.get_x() + value / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:,.1f}k",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color="black",
                )
        left = left + values
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models, fontsize=8.5)
    axes[0].set_ylim(4.55, -0.95)
    axes[0].set_xlabel("parameters (thousands)")
    axes[0].set_title("A  Parameter decomposition", loc="left", fontsize=11.3)
    axes[0].legend(
        fontsize=7.0,
        loc="upper right",
        ncol=2,
        framealpha=0.95,
        borderaxespad=0.2,
    )
    axes[0].grid(axis="x", alpha=0.25)
    for yi, total in zip(y, totals):
        axes[0].text(total + 8, yi, f"{total:,.0f}", va="center", fontsize=7.6)
    axes[0].set_xlim(0, max(totals) * 1.18)

    points = [
        ("EEG Conformer", 789.572, 78.16, COLORS["conv"], "o", None, None),
        ("EEG Conformer", 789.572, 77.62, COLORS["conv"], "s", None, None),
        ("EEG Conformer", 789.572, 77.31, COLORS["conv"], "^", None, None),
        ("Pure ET M=80 @1200", 680.094, 76.39, COLORS["et"], "o", (8, 8), "left"),
        ("Pure ET M=160 @2000", 683.294, 73.69, "#B07AA1", "s", (8, -14), "left"),
        ("Hybrid d2 + learn α", 722.734, 73.92, "#E15759", "D", (-10, 10), "right"),
        ("Hybrid d6 @500", 801.613, 71.68, "#E15759", "v", (-10, -14), "right"),
    ]
    for label, x, yval, color, marker, offset, ha in points:
        axes[1].scatter(x, yval, color=color, marker=marker, s=48, zorder=3, alpha=0.92)
        if offset is not None:
            axes[1].annotate(
                label,
                (x, yval),
                textcoords="offset points",
                xytext=offset,
                fontsize=6.9,
                color="#222222",
                ha=ha,
            )
    axes[1].text(
        800,
        80.3,
        "EEG Conformer (2000 / ≤1200 / ≤1000)\n78.16 / 77.62 / 77.31",
        fontsize=6.7,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
    )
    axes[1].set_xlim(640, 860)
    axes[1].set_ylim(69, 84)
    axes[1].set_xlabel("total parameters (thousands)")
    axes[1].set_ylabel("best test accuracy (%)")
    axes[1].set_title("B  Accuracy–parameter frontier", loc="left", fontsize=11.3)
    axes[1].grid(alpha=0.25)

    core_models = [
        "Transformer ×6\n(Conformer)",
        "Hybrid d2 core\n(2 Transformer + ET)",
        "Pure ET M=160",
        "Pure ET M=80",
    ]
    core_values = np.array([118.32, 49.042, 9.602, 6.402])
    colors = [COLORS["transformer"], "#9C6B8E", COLORS["et"], COLORS["et"]]
    bars = axes[2].barh(np.arange(len(core_models)), core_values, color=colors, height=0.62)
    axes[2].set_xscale("log")
    axes[2].set_yticks(np.arange(len(core_models)))
    axes[2].set_yticklabels(core_models, fontsize=7.8)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("sequence-core parameters (log scale)")
    axes[2].set_title("C  Core capacity", loc="left", fontsize=11.3)
    axes[2].grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, core_values):
        axes[2].text(
            value * 1.12,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,.1f}k",
            va="center",
            fontsize=7.8,
        )
    axes[2].set_xlim(3, 300)

    fig.suptitle(
        "ET is parameter-efficient in its sequence core: 6.4k vs 118.3k parameters",
        fontsize=12.2,
        fontweight="bold",
        y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_efficiency.png", dpi=190)
    plt.close(fig)


def fig_alpha_three():
    variants = [
        (
            "A  Pure ET (M=160, A4, 2000 ep)",
            np.array([0.2937, 0.2642, 0.3090, 0.2449, 0.2255, 0.2556, 0.2955, 0.3157, 0.2834]),
            np.array([87.85, 55.21, 91.67, 72.92, 47.57, 56.25, 84.38, 84.38, 82.99]),
            0.860,
            0.0030,
            "#D95F02",
            "o",
        ),
        (
            "B  Pure ET (M=80, 1200 ep)",
            np.array([0.1886, 0.1623, 0.1899, 0.1819, 0.1431, 0.1850, 0.1929, 0.1940, 0.1942]),
            np.array([88.54, 53.82, 90.97, 77.08, 55.21, 60.07, 90.62, 85.07, 86.11]),
            0.823,
            0.0064,
            "#1B9E77",
            "s",
        ),
        (
            "C  Hybrid d2 + learnable α",
            np.array([0.1652, 0.1342, 0.1626, 0.1354, 0.1264, 0.1480, 0.1605, 0.1670, 0.1515]),
            np.array([87.85, 52.08, 91.67, 76.04, 46.53, 60.07, 86.11, 82.29, 82.64]),
            0.849,
            0.0038,
            "#7570B3",
            "^",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    for ax, (title, alpha, acc, r, p, color, marker) in zip(axes, variants):
        ax.scatter(alpha, acc, color=color, marker=marker, s=42, zorder=3)
        coef = np.polyfit(alpha, acc, 1)
        xs = np.linspace(alpha.min() * 0.97, alpha.max() * 1.03, 50)
        ax.plot(xs, np.polyval(coef, xs), color=color, linestyle="--", linewidth=1.1, alpha=0.9)
        for idx, (xval, yval) in enumerate(zip(alpha, acc), start=1):
            ax.annotate(
                f"{idx:02d}",
                (xval, yval),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=6.6,
            )
        ax.set_title(title, loc="left", fontsize=9.8)
        ax.set_xlabel("learned $\\alpha$")
        ax.set_ylabel("best accuracy (%)")
        ax.set_ylim(42, 97)
        ax.grid(alpha=0.25)
        ax.text(
            0.03,
            0.96,
            f"Pearson r = {r:.3f}, p = {p:.4f}",
            transform=ax.transAxes,
            fontsize=8.2,
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
        )
    fig.suptitle(
        "Learned energy step α is a subject-level time scale: it tracks accuracy in every ET variant",
        fontsize=12.0,
        fontweight="bold",
        y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_alpha_three.png", dpi=190)
    plt.close(fig)


def copy_energy_check():
    src = ROOT / "outputs" / "et" / "energy_check" / "energy_descent.png"
    if not src.exists():
        print(f"skip energy check copy: {src} does not exist")
        return
    shutil.copyfile(src, OUT / "fig_energy_check.png")


if __name__ == "__main__":
    fig_arch()
    fig_efficiency()
    fig_alpha_three()
    copy_energy_check()
    print(f"figures written to {OUT}")
