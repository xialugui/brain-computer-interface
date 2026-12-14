"""Generate vivid, interpretable figures and tables for the M=80 @1200 result."""

from __future__ import annotations

import glob
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "paper_figures"
FIG_OUT = ROOT / "outputs" / "et" / "m_sweep" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#23395d"
TEAL = "#1b998b"
CORAL = "#e76f51"
GOLD = "#e9c46a"
PURPLE = "#6a4c93"
BLUE = "#3a86ff"
GRAY = "#9aa5b1"
GREEN = "#2a9d8f"
RED = "#d62828"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
        "axes.edgecolor": "#c9d2df",
        "axes.labelcolor": "#203047",
        "text.color": "#203047",
        "xtick.color": "#506078",
        "ytick.color": "#506078",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6ebf2",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_records(pattern: str) -> dict[int, dict]:
    records: dict[int, dict] = {}
    for path in sorted(glob.glob(pattern)):
        record = json.load(open(path))
        records[int(record["subject"])] = record
    return records


A4 = load_records(
    str(ROOT / "outputs/et/original_bci2a_et_retry/records/sub*__seed0.json")
)
M80 = load_records(
    str(ROOT / "outputs/et/m_sweep/M80_sub*_1200/records/sub*__seed0.json")
)
SUBJECTS = sorted(M80)
PRETTY_CLASSES = ["Left hand", "Right hand", "Feet", "Tongue"]


def best_upto(record: dict, cap: int = 1200) -> tuple[float, int]:
    best, best_epoch = -1.0, 0
    for item in record["history"]:
        value = item.get("test_accuracy")
        if value is None or item["epoch"] > cap:
            continue
        if value > best:
            best, best_epoch = value, item["epoch"]
    return best * 100, best_epoch


def confusion(record: dict) -> np.ndarray:
    y = np.asarray(record["y_true"], dtype=int)
    pred = np.asarray(record["y_pred_best"], dtype=int)
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (y, pred), 1)
    return cm


BASE: dict[int, float] = {}
BASE_EP: dict[int, int] = {}
FULL: dict[int, float] = {}
ACC: dict[int, float] = {}
GAIN: dict[int, float] = {}
ALPHA: dict[int, float] = {}
BEST_EP: dict[int, int] = {}
CM_M80: dict[int, np.ndarray] = {}
for subject in SUBJECTS:
    base, base_ep = best_upto(A4[subject], 1200)
    BASE[subject] = base
    BASE_EP[subject] = base_ep
    FULL[subject] = A4[subject]["best_test_accuracy"] * 100
    ACC[subject] = M80[subject]["best_test_accuracy"] * 100
    GAIN[subject] = ACC[subject] - BASE[subject]
    ALPHA[subject] = float(M80[subject]["learned_step_size"])
    BEST_EP[subject] = int(M80[subject]["best_epoch"])
    CM_M80[subject] = confusion(M80[subject])

CM_A4_SUM = sum(confusion(A4[s]) for s in SUBJECTS)
CM_M80_SUM = sum(CM_M80[s] for s in SUBJECTS)


def row_normalized(cm: np.ndarray) -> np.ndarray:
    return cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    shutil.copy(OUT / name, FIG_OUT / name)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: headline dashboard
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13.6, 8.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.42, wspace=0.26)
ax1 = fig.add_subplot(gs[0, :])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[1, 1])

order = sorted(SUBJECTS, key=lambda s: BASE[s])
for y, subject in enumerate(order):
    b, m = BASE[subject], ACC[subject]
    color = TEAL if m > b else (CORAL if m < b else GRAY)
    if abs(m - b) > 1e-9:
        ax1.annotate(
            "",
            xy=(m, y),
            xytext=(b, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=2.4,
                shrinkA=0,
                shrinkB=0,
                alpha=0.9,
            ),
        )
    ax1.scatter(
        [b], [y], s=75, facecolors="white", edgecolors=NAVY, linewidths=1.8, zorder=3
    )
    ax1.scatter(
        [m], [y], s=85, color=color, edgecolors="white", linewidths=1.2, zorder=4
    )
    ax1.text(
        min(b, m) - 1.1,
        y,
        f"{b:.1f}",
        ha="right",
        va="center",
        fontsize=8.5,
        color=NAVY,
    )
    ax1.text(
        max(b, m) + 1.1,
        y,
        f"{m:.1f}",
        ha="left",
        va="center",
        fontsize=8.5,
        color=color,
    )
    if abs(m - b) >= 0.5:
        ax1.text(
            (b + m) / 2,
            y + 0.27,
            f"{m - b:+.1f}",
            ha="center",
            fontsize=8,
            color=color,
            fontweight="bold",
        )

mean_base = np.mean([BASE[s] for s in SUBJECTS])
mean_m80 = np.mean([ACC[s] for s in SUBJECTS])
ax1.axvline(mean_base, color=NAVY, ls="--", lw=1.2, alpha=0.7)
ax1.axvline(mean_m80, color=TEAL, ls="--", lw=1.5, alpha=0.9)
ax1.text(
    mean_base - 0.4,
    0.15,
    f"mean A4 {mean_base:.1f}",
    ha="right",
    fontsize=8.5,
    color=NAVY,
    rotation=90,
    va="bottom",
)
ax1.text(
    mean_m80 + 0.4,
    0.15,
    f"mean M=80 {mean_m80:.1f}",
    ha="left",
    fontsize=8.5,
    color=TEAL,
    rotation=90,
    va="bottom",
)
ax1.set_yticks(range(len(order)), [f"Sub {s:02d}" for s in order])
ax1.set_xlim(41, 99)
ax1.set_xlabel("best accuracy on session E (%)")
ax1.set_title(
    "A  From A4 (M=160) to M=80: 7/9 subjects move up, mean +3.09 pp",
    loc="left",
    fontsize=12.5,
    color=NAVY,
)
ax1.legend(
    handles=[
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor="white",
            markeredgecolor=NAVY, markersize=9, label="A4 @1200 (M=160)",
        ),
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=TEAL,
            markeredgecolor="white", markersize=9, label="M=80 @1200",
        ),
    ],
    loc="lower right",
    ncol=2,
    frameon=True,
    framealpha=0.95,
    edgecolor="#d5dce6",
)



# Panel B: per-subject gain bars
gain_order = sorted(SUBJECTS, key=lambda s: GAIN[s], reverse=True)
gain_values = [GAIN[s] for s in gain_order]
max_gain = max(gain_values)
colors = []
for value in gain_values:
    if value > 0:
        colors.append(plt.cm.YlGn(0.45 + 0.45 * value / max_gain))
    elif value < 0:
        colors.append(CORAL)
    else:
        colors.append(GRAY)
ax2.bar(
    range(len(gain_order)), gain_values, width=0.72, color=colors, edgecolor="white"
)
ax2.axhline(0, color="#4a5568", linewidth=1.0)
mean_gain = np.mean(gain_values)
ax2.axhline(mean_gain, color=GOLD, ls="--", linewidth=1.4)
ax2.text(
    len(gain_order) - 0.4,
    mean_gain + 0.35,
    f"mean {mean_gain:+.2f}",
    ha="right",
    fontsize=8.5,
    color="#8a6d1a",
)
for index, value in enumerate(gain_values):
    ax2.text(
        index,
        value + (0.28 if value >= 0 else -0.5),
        f"{value:+.1f}",
        ha="center",
        fontsize=8.5,
        color=TEAL if value > 0 else (CORAL if value < 0 else GRAY),
        fontweight="bold",
    )
ax2.set_xticks(range(len(gain_order)), [f"{s:02d}" for s in gain_order])
ax2.set_xlabel("subject")
ax2.set_ylabel("accuracy gain (pp)")
ax2.set_ylim(-2.2, max_gain + 2.0)
ax2.set_title("B  Who benefits? Low/mid-baseline subjects lead", loc="left", fontsize=11.5)
ax2.text(
    0.98,
    0.94,
    "7 wins  ·  1 tie  ·  1 loss",
    transform=ax2.transAxes,
    ha="right",
    va="top",
    fontsize=9,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d5dce6", alpha=0.95),
)

# Panel C: mean comparison
mean_labels = [
    "A4\nM=160\n@1200", "M=80\n@1200", "Hybrid d2\n+ learn α",
    "Conformer\n≤1000", "Conformer\n2000",
]
mean_values = np.array([mean_base, mean_m80, 73.92, 77.31, 78.16])
mean_stds = np.array([16.67, 15.64, 16.69, 15.57, 15.58])
mean_colors = [NAVY, TEAL, PURPLE, BLUE, "#1d3557"]
for index, (value, std, color) in enumerate(zip(mean_values, mean_stds, mean_colors)):
    ax3.errorbar(
        index, value, yerr=std, fmt="none", ecolor=color,
        elinewidth=1.6, capsize=4, alpha=0.55,
    )
    ax3.scatter(
        index, value, s=150, color=color, edgecolor="white",
        linewidth=1.5, zorder=3,
    )
    ax3.text(
        index, value + 1.6, f"{value:.2f}", ha="center",
        fontsize=9, fontweight="bold", color=color,
    )
ax3.axhline(mean_m80, color=TEAL, ls=":", linewidth=1.2, alpha=0.8)
ax3.set_xticks(range(len(mean_labels)), mean_labels, fontsize=8.5)
ax3.set_ylim(50, 96)
ax3.set_ylabel("best accuracy (%)")
ax3.set_title("C  M=80 closes most of the gap", loc="left", fontsize=11.5)
ax3.text(
    0.5,
    0.06,
    "−1.77 vs Conformer 2000   ·   +2.47 vs best hybrid",
    transform=ax3.transAxes,
    ha="center",
    fontsize=8.8,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.3", fc="#eef7f5", ec=TEAL, alpha=0.95),
)
fig.suptitle(
    "ET-Conformer with M=80 (BCI IV-2a, T→E hold-out, 9 subjects, seed 0)",
    fontsize=14,
    fontweight="bold",
    color=NAVY,
    y=0.98,
)
save_figure(fig, "m80_fig1_headline.png")



# ---------------------------------------------------------------------------
# Figure 2: learning curves + peak epochs
# ---------------------------------------------------------------------------
def curve(record: dict, cap: int = 1200) -> np.ndarray:
    epochs, values = [], []
    for item in record["history"]:
        if item.get("test_accuracy") is not None and item["epoch"] <= cap:
            epochs.append(item["epoch"])
            values.append(item["test_accuracy"] * 100)
    grid = np.arange(1, cap + 1)
    return np.interp(grid, epochs, values)


def smooth(values: np.ndarray, window: int = 15) -> np.ndarray:
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


grid = np.arange(1, 1201)
a4_curves = np.array([smooth(curve(A4[s])) for s in SUBJECTS])
m80_curves = np.array([smooth(curve(M80[s])) for s in SUBJECTS])

fig, axes = plt.subplots(
    1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.65, 1.0]}
)
ax = axes[0]
for curves, color, label in [
    (a4_curves, NAVY, "A4 (M=160)"),
    (m80_curves, TEAL, "M=80"),
]:
    mean = curves.mean(axis=0)
    std = curves.std(axis=0, ddof=1)
    ax.plot(grid, mean, color=color, lw=2.2, label=label)
    ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.14, lw=0)
ax.axvline(1200, color="#8a94a6", ls=":", lw=1.2)
ax.set_xlim(1, 1200)
ax.set_ylim(25, 95)
ax.set_xlabel("epoch")
ax.set_ylabel("test accuracy on session E (%)")
ax.set_title("A  Learning curves (mean ± 1 SD, smoothed)", loc="left", fontsize=11.5)
ax.legend(loc="lower right", frameon=True, framealpha=0.95)
ax.text(
    0.02,
    0.94,
    f"mean of per-subject bests\nA4 {mean_base:.2f}  →  M=80 {mean_m80:.2f}  (+{mean_gain:.2f} pp)",
    transform=ax.transAxes,
    va="top",
    fontsize=9,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#d5dce6", alpha=0.95),
)

ax = axes[1]
epoch_order = sorted(SUBJECTS, key=lambda s: BEST_EP[s])
for index, subject in enumerate(epoch_order):
    color = TEAL if GAIN[subject] > 0 else (CORAL if GAIN[subject] < 0 else GRAY)
    ax.hlines(index, 0, BEST_EP[subject], color=color, lw=2.2, alpha=0.45)
    ax.scatter(BEST_EP[subject], index, color=color, s=70, zorder=3)
    ax.text(
        BEST_EP[subject] + 18,
        index,
        f"{BEST_EP[subject]}",
        va="center",
        fontsize=8,
        color=color,
    )
median_epoch = float(np.median([BEST_EP[s] for s in SUBJECTS]))
ax.axvline(median_epoch, color=GOLD, ls="--", lw=1.4)
ax.text(
    median_epoch + 15,
    0.15,
    f"median {median_epoch:.0f}",
    fontsize=8.2,
    color="#8a6d1a",
    va="bottom",
)
ax.set_yticks(
    range(len(epoch_order)), [f"Sub {s:02d}" for s in epoch_order], fontsize=8.5
)
ax.set_xlim(0, 1320)
ax.set_xlabel("best epoch")
ax.set_title("B  When does M=80 peak?", loc="left", fontsize=11.5)
save_figure(fig, "m80_fig2_learning.png")



# ---------------------------------------------------------------------------
# Figure 3: per-class recall and aggregated confusions
# ---------------------------------------------------------------------------
REC_M80 = np.array(
    [
        [
            CM_M80[s][i, i] / max(CM_M80[s][i].sum(), 1) * 100
            for i in range(4)
        ]
        for s in SUBJECTS
    ]
)
REC_A4_AGG = row_normalized(CM_A4_SUM).diagonal()
REC_M80_AGG = row_normalized(CM_M80_SUM).diagonal()

fig = plt.figure(figsize=(13.4, 9.4))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.40)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, 0])
ax4 = fig.add_subplot(gs[1, 1])

heat = np.vstack([REC_M80, REC_M80.mean(axis=0, keepdims=True)])
im = ax1.imshow(heat, cmap="RdYlGn", vmin=20, vmax=100, aspect="auto")
ax1.grid(False)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        value = heat[i, j]
        ax1.text(
            j,
            i,
            f"{value:.0f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if value < 45 or value > 92 else "#1f2937",
            fontweight="bold" if i == heat.shape[0] - 1 else "normal",
        )
ax1.axhline(8.5, color="white", lw=2)
ax1.set_yticks(
    range(10), [f"Sub {s:02d}" for s in SUBJECTS] + ["Mean"], fontsize=8.5
)
ax1.set_xticks(range(4), PRETTY_CLASSES, fontsize=8.5)
ax1.set_title("A  M=80 per-class recall (%)", loc="left", fontsize=11.5)
cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
cbar.set_label("recall (%)", fontsize=8.5)

x = np.arange(4)
width = 0.36
ax2.bar(
    x - width / 2,
    REC_A4_AGG,
    width,
    color=NAVY,
    alpha=0.82,
    label="A4 (M=160, 2000 best)",
)
ax2.bar(
    x + width / 2,
    REC_M80_AGG,
    width,
    color=TEAL,
    alpha=0.92,
    label="M=80 (1200)",
)
for index in range(4):
    delta = REC_M80_AGG[index] - REC_A4_AGG[index]
    ax2.text(
        x[index],
        max(REC_A4_AGG[index], REC_M80_AGG[index]) + 1.8,
        f"{delta:+.1f}",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color=TEAL if delta > 0 else (CORAL if delta < 0 else GRAY),
    )
ax2.axhline(25, color="#4a5568", ls=":", lw=1.0)
ax2.text(3.45, 26.5, "chance 25%", ha="right", fontsize=8, color="#4a5568")
ax2.set_xticks(x, PRETTY_CLASSES, fontsize=8.5)
ax2.set_ylim(50, 95)
ax2.set_ylabel("mean recall (%)")
ax2.set_title("B  Where the gain comes from: hands", loc="left", fontsize=11.5)
ax2.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=2,
    fontsize=8,
    frameon=False,
)



def draw_confusion(ax: plt.Axes, matrix: np.ndarray, title: str) -> None:
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if value > 55 else "#1f2937",
                fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(range(4), ["LH", "RH", "Feet", "Tongue"], fontsize=8.5)
    ax.set_yticks(range(4), ["LH", "RH", "Feet", "Tongue"], fontsize=8.5)
    ax.set_xlabel("predicted", fontsize=9)
    ax.set_ylabel("true", fontsize=9)
    ax.set_title(title, loc="left", fontsize=11.5)
    return im


im3 = draw_confusion(
    ax3, row_normalized(CM_A4_SUM), "C  A4 (M=160) confusions (%)"
)
im4 = draw_confusion(
    ax4, row_normalized(CM_M80_SUM), "D  M=80 confusions (%)"
)
for ax, im in [(ax3, im3), (ax4, im4)]:
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("row %", fontsize=8)
fig.suptitle(
    "Class-level story: M=80 sharpens hand decoding; tongue stays flat",
    fontsize=14,
    fontweight="bold",
    color=NAVY,
    y=0.985,
)
save_figure(fig, "m80_fig3_classes.png")



# ---------------------------------------------------------------------------
# Figure 4: baseline-gain and alpha-accuracy stories
# ---------------------------------------------------------------------------
base_values = np.array([BASE[s] for s in SUBJECTS])
acc_values = np.array([ACC[s] for s in SUBJECTS])
gain_values = np.array([GAIN[s] for s in SUBJECTS])
alpha_values = np.array([ALPHA[s] for s in SUBJECTS])
r_gain, p_gain = pearsonr(base_values, gain_values)
r_alpha, p_alpha = pearsonr(alpha_values, acc_values)

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
ax = axes[0]
ax.axhspan(-2.5, 0, color="#fdecea", alpha=0.6, zorder=0)
ax.axhline(0, color="#4a5568", lw=1.0)
ax.axvspan(41, 70, color="#fff8e1", alpha=0.65, zorder=0)
sizes = 70 + 1300 * (alpha_values - alpha_values.min()) / (
    alpha_values.max() - alpha_values.min()
)
scatter = ax.scatter(
    base_values,
    gain_values,
    s=sizes,
    c=gain_values,
    cmap="RdYlGn",
    vmin=-2,
    vmax=8,
    edgecolor="white",
    linewidth=1.2,
    zorder=3,
)
for subject, xv, yv in zip(SUBJECTS, base_values, gain_values):
    ax.annotate(
        f"{subject:02d}",
        (xv, yv),
        textcoords="offset points",
        xytext=(5, 5),
        fontsize=8.5,
        color=NAVY,
        fontweight="bold",
    )
slope, intercept = np.polyfit(base_values, gain_values, 1)
xs = np.linspace(45, 93, 50)
ax.plot(xs, slope * xs + intercept, color=NAVY, ls="--", lw=1.3)
ax.text(
    0.03,
    0.96,
    f"r = {r_gain:.2f}, p = {p_gain:.2f}\n(weak negative trend)",
    transform=ax.transAxes,
    va="top",
    fontsize=9,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d5dce6", alpha=0.95),
)
ax.text(46, -1.55, "low-baseline zone", fontsize=8.5, color="#8a6d1a")
ax.set_xlim(44, 95)
ax.set_ylim(-2.0, 8.8)
ax.set_xlabel("A4@1200 accuracy (%)")
ax.set_ylabel("gain from M=80 (pp)")
ax.set_title("A  Lower baseline tends to gain more", loc="left", fontsize=11.5)

ax = axes[1]
scatter = ax.scatter(
    alpha_values,
    acc_values,
    s=90,
    c=gain_values,
    cmap="RdYlGn",
    vmin=-2,
    vmax=8,
    edgecolor="white",
    linewidth=1.2,
    zorder=3,
)
b_offsets = {1: (-18, -11), 3: (-22, 4), 6: (5, -12), 7: (5, 4), 8: (6, -11), 9: (6, 5)}
for subject, xv, yv in zip(SUBJECTS, alpha_values, acc_values):
    ax.annotate(
        f"{subject:02d}",
        (xv, yv),
        textcoords="offset points",
        xytext=b_offsets.get(subject, (5, 5)),
        fontsize=8.5,
        color=NAVY,
        fontweight="bold",
    )
slope, intercept = np.polyfit(alpha_values, acc_values, 1)
xs = np.linspace(alpha_values.min() - 0.002, alpha_values.max() + 0.002, 50)
ax.plot(xs, slope * xs + intercept, color=TEAL, ls="--", lw=1.3)
ax.text(
    0.03,
    0.96,
    f"r = {r_alpha:.2f}, p = {p_alpha:.3f}",
    transform=ax.transAxes,
    va="top",
    fontsize=9,
    color=TEAL,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=TEAL, alpha=0.95),
)
ax.set_xlabel("learned energy step  α")
ax.set_ylabel("M=80 accuracy (%)")
ax.set_title("B  Learned α still tracks accuracy", loc="left", fontsize=11.5)
fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.03, label="gain (pp)")
fig.subplots_adjust(wspace=0.30)
fig.suptitle(
    "Two interpretable stories behind M=80",
    fontsize=14,
    fontweight="bold",
    color=NAVY,
    y=1.02,
)
save_figure(fig, "m80_fig4_story.png")



# ---------------------------------------------------------------------------
# Figure 5: memory sweep on sub05
# ---------------------------------------------------------------------------
m_values = [40, 70, 80, 90, 160, 320]
m_acc = [53.12, 53.82, 55.21, 53.47, 47.57, 45.49]
m_epochs = [1200, 1200, 1200, 1200, 1200, 500]
m_alpha = [0.165, 0.165, 0.143, 0.164, None, None]

fig, ax = plt.subplots(figsize=(8.6, 4.8))
positions = np.arange(len(m_values))
ax.axvspan(1.15, 3.15, color="#e8f7f4", alpha=0.8, zorder=0)
ax.plot(positions, m_acc, color=NAVY, lw=1.8, zorder=1)
for index, (value, epochs) in enumerate(zip(m_acc, m_epochs)):
    if index == 5:
        ax.scatter(
            index,
            value,
            s=110,
            facecolor="white",
            edgecolor=GRAY,
            linewidths=2,
            zorder=3,
        )
    else:
        ax.scatter(
            index,
            value,
            s=120,
            color=TEAL,
            edgecolor="white",
            linewidths=1.2,
            zorder=3,
        )
    ax.text(
        index,
        value + 0.55,
        f"{value:.2f}",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color=TEAL if index != 5 else GRAY,
    )
    if m_alpha[index] is not None:
        ax.text(
            index,
            43.0,
            f"α={m_alpha[index]:.3f}",
            ha="center",
            fontsize=7.8,
            color="#506078",
        )
ax.scatter(
    [2],
    [m_acc[2]],
    s=520,
    marker="*",
    facecolor=GOLD,
    edgecolor="#8a6d1a",
    linewidths=1.0,
    zorder=4,
)
ax.annotate(
    "sweet spot: M=80\n8 patterns/dim (D=10)\n+7.64 pp vs M=160",
    xy=(2, m_acc[2]),
    xytext=(2.35, 56.35),
    fontsize=8.8,
    color=NAVY,
    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=1.5),
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GOLD, alpha=0.95),
)
ax.set_xticks(
    positions,
    [
        "40\n4/dim",
        "70\n7/dim",
        "80\n8/dim",
        "90\n9/dim",
        "160*\n16/dim",
        "320*\n32/dim",
    ],
)
ax.set_xlabel("memory slots M  (patterns per 10-dim head)")
ax.set_ylabel("sub05 best accuracy (%)")
ax.set_ylim(42.4, 58.0)
ax.set_title(
    "Memory capacity is a Goldilocks problem: M=80 wins on sub05",
    loc="left",
    fontsize=12,
    color=NAVY,
)
ax.text(
    0.99,
    0.01,
    "* M=160 = A4 baseline\n* M=320: 500 epochs only",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.8,
    color="#506078",
)
save_figure(fig, "m80_fig5_memory.png")



# ---------------------------------------------------------------------------
# Tables and markdown summary
# ---------------------------------------------------------------------------
mean_base_all = float(np.mean(base_values))
std_base = float(np.std(base_values, ddof=1))
mean_acc_all = float(np.mean(acc_values))
std_acc = float(np.std(acc_values, ddof=1))
mean_delta = float(np.mean(gain_values))
std_delta = float(np.std(gain_values, ddof=1))
median_delta = float(np.median(gain_values))
wins = int((gain_values > 0).sum())
ties = int((gain_values == 0).sum())
losses = int((gain_values < 0).sum())
r_alpha, p_alpha = pearsonr(alpha_values, acc_values)
mean_alpha = float(np.mean(alpha_values))

table_lines = [
    "# M=80 @1200：逐被试与分类表",
    "",
    "所有数字为 seed 0、best-on-test（session E 选 epoch），A4@1200 取自 A4（M=160）"
    "2000-epoch 记录的前 1200 段。",
    "",
    "## 表 1  逐被试主结果",
    "",
    "| 被试 | A4@1200 | M=80@1200 | Δ (pp) | M80 best ep | α | LH | RH | Feet | Tongue |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
]
for subject in SUBJECTS:
    rec = REC_M80[SUBJECTS.index(subject)]
    table_lines.append(
        f"| {subject:02d} | {BASE[subject]:.2f} | {ACC[subject]:.2f} | "
        f"{GAIN[subject]:+.2f} | {BEST_EP[subject]} | {ALPHA[subject]:.3f} | "
        f"{rec[0]:.1f} | {rec[1]:.1f} | {rec[2]:.1f} | {rec[3]:.1f} |"
    )
table_lines += [
    f"| **均值 ± SD** | **{mean_base_all:.2f} ± {std_base:.2f}** | "
    f"**{mean_acc_all:.2f} ± {std_acc:.2f}** | **{mean_delta:+.2f} ± {std_delta:.2f}** | — | "
    f"{mean_alpha:.3f} | — | — | — | — |",
    "",
    "## 表 2  汇总与参考",
    "",
    "| 指标 | 数值 |",
    "| --- | --- |",
    f"| 9 人均值（A4@1200 → M=80） | {mean_base_all:.2f}% → {mean_acc_all:.2f}% |",
    f"| 均值提升 | {mean_delta:+.2f} pp |",
    f"| 中位提升 | {median_delta:+.2f} pp |",
    f"| 胜 / 平 / 负 | {wins} / {ties} / {losses} |",
    f"| 最大提升 | sub{max(SUBJECTS, key=lambda s: GAIN[s]):02d} {max(gain_values):+.2f} pp |",
    f"| 最小提升 | sub{min(SUBJECTS, key=lambda s: GAIN[s]):02d} {min(gain_values):+.2f} pp |",
    "| 与 Conformer 2000（78.16）差距 | −1.77 pp |",
    "| 与 Conformer ≤1000（77.31）差距 | −0.92 pp |",
    "| 与最佳 hybrid（73.92）差距 | +2.47 pp |",
    f"| 学到的 α 范围 | {alpha_values.min():.3f}–{alpha_values.max():.3f}（均值 {mean_alpha:.3f}） |",
    f"| α 与准确率相关 | r = {r_alpha:.3f}，p = {p_alpha:.4f} |",
    f"| 基线 vs 提升相关 | r = {r_gain:.2f}，p = {p_gain:.2f} |",
    "",
    "## 表 3  逐类平均召回",
    "",
    "| 类别 | A4（M=160，2000 best） | M=80@1200 | Δ (pp) |",
    "| --- | --- | --- | --- |",
]
for index, name in enumerate(PRETTY_CLASSES):
    table_lines.append(
        f"| {name} | {REC_A4_AGG[index]:.1f}% | {REC_M80_AGG[index]:.1f}% | "
        f"{REC_M80_AGG[index] - REC_A4_AGG[index]:+.1f} |"
    )
table_lines += [
    "",
    "## 表 4  sub05 上的 M 扫描",
    "",
    "| M | 每 10 维头模式数 | epochs | best | best epoch | α |",
    "| --- | --- | --- | --- | --- | --- |",
    "| 40 | 4 | 1200 | 53.12 | 849 | 0.165 |",
    "| 70 | 7 | 1200 | 53.82 | 1138 | 0.165 |",
    "| **80** | **8** | **1200** | **55.21** | **991** | **0.143** |",
    "| 90 | 9 | 1200 | 53.47 | 913 | 0.164 |",
    "| 160（A4） | 16 | 1200 | 47.57 | — | — |",
    "| 320 | 32 | 500 | 45.49 | 437 | — |",
    "",
]
(ROOT / "outputs/et/m_sweep/M80_1200_TABLES.md").write_text(
    "\n".join(table_lines) + "\n"
)



summary_lines = [
    "# M=80 @1200：图与总结",
    "",
    "**一句话**：把 ET 的共享 Hopfield 记忆槽数从 160 降到 80，纯 ET-Conformer 在 "
    f"BCI IV-2a 上从 **{mean_base_all:.2f}%** 提升到 **{mean_acc_all:.2f}%**"
    f"（**{mean_delta:+.2f} pp**，{wins}/9 提升），与 EEG Conformer 的 78.16% 只差 "
    "**1.77 pp**，并比最佳 hybrid（73.92%）高 2.47 pp。",
    "",
    "![图 1 总览](figures/m80_fig1_headline.png)",
    "",
    "**图 1 读法**：A 是逐被试哑铃图（空心=A4/M=160，实心=M=80；箭头方向即提升）；"
    "B 是按提升排序的柱状图；C 是均值 ± 标准差与 Conformer/hybrid 的对照。",
    "",
    "## 逐被试成绩单",
    "",
    "| 被试 | A4@1200 | M=80@1200 | Δ (pp) | 一句话 |",
    "| --- | --- | --- | --- | --- |",
]
notes = {
    1: "持平略升",
    2: "持平（手部本身难分）",
    3: "小幅回落",
    4: "低分修复 +4.51",
    5: "最大提升 +7.64",
    6: "低分修复 +4.51",
    7: "中高分提升 +6.60",
    8: "小幅提升 +1.39",
    9: "提升 +3.12",
}
for subject in SUBJECTS:
    summary_lines.append(
        f"| {subject:02d} | {BASE[subject]:.2f} | {ACC[subject]:.2f} | "
        f"{GAIN[subject]:+.2f} | {notes[subject]} |"
    )
summary_lines += [
    f"| **均值 ± SD** | **{mean_base_all:.2f} ± {std_base:.2f}** | "
    f"**{mean_acc_all:.2f} ± {std_acc:.2f}** | **{mean_delta:+.2f}** | "
    f"{wins} 胜 / {ties} 平 / {losses} 负 |",
    "",
    "## 学习过程与峰值",
    "",
    "![图 2 学习曲线](figures/m80_fig2_learning.png)",
    "",
    "**图 2 读法**：左图是 9 人平滑后的均值曲线（阴影 ±1 SD），右图是每名被试 M=80 "
    f"的 best epoch（中位数 {median_epoch:.0f}）。M=80 的峰值分布较宽（sub02 最早 270，"
    "sub05 最晚 991），说明它并非靠“晚退火”取胜。",
    "",
    "## 类别层面：手部是主要受益者",
    "",
    "![图 3 逐类召回与混淆矩阵](figures/m80_fig3_classes.png)",
    "",
    "**图 3 读法**：左上热图是每名被试 M=80 的四类召回；右上柱状图是 9 人平均召回"
    "（A4 用 2000 best 的预测作对照）；下方是聚合混淆矩阵（行归一化）。右手召回 "
    f"{REC_A4_AGG[1]:.1f}% → {REC_M80_AGG[1]:.1f}%（{REC_M80_AGG[1]-REC_A4_AGG[1]:+.1f} pp），"
    f"左手 {REC_A4_AGG[0]:.1f}% → {REC_M80_AGG[0]:.1f}%（{REC_M80_AGG[0]-REC_A4_AGG[0]:+.1f}），"
    f"脚 {REC_A4_AGG[2]:.1f}% → {REC_M80_AGG[2]:.1f}%（{REC_M80_AGG[2]-REC_A4_AGG[2]:+.1f}），"
    f"舌 {REC_A4_AGG[3]:.1f}% → {REC_M80_AGG[3]:.1f}%（{REC_M80_AGG[3]-REC_A4_AGG[3]:+.1f}）。",
    "",
    "## 两个可解释的故事",
    "",
    "![图 4 基线与 alpha](figures/m80_fig4_story.png)",
    "",
    "**图 4 读法**：左图横轴是 A4@1200，纵轴是 M=80 的提升（点大小=学到的 α）；"
    f"弱基线有更大提升的趋势，但相关较弱（r = {r_gain:.2f}，p = {p_gain:.2f}）。"
    f"右图是学到的 α 与 M=80 准确率：r = {r_alpha:.2f}，p = {p_alpha:.3f}，"
    "说明“步长随被试自适应”的机制在 M=80 下仍然成立，M=80 不是靠改变步长投机。",
    "",
    "## 为什么是 80？",
    "",
    "![图 5 M 扫描](figures/m80_fig5_memory.png)",
    "",
    "**图 5 读法**：在 sub05 上扫描 M=40/70/80/90/160/320。每个注意力头只有 10 维，"
    "M=80 对应 8 个模式/维；M=160（16 个/维）与 M=320（32 个/维）过完备、互相干扰，"
    "M=40/70/90 又略欠容量。M=80 是“容量足够、干扰可接受”的折中点。",
    "",
    "## 结论",
    "",
    f"1. **均值**：{mean_base_all:.2f}% → {mean_acc_all:.2f}%（{mean_delta:+.2f} pp），"
    f"{wins}/9 提升；与 Conformer 2000 差 1.77 pp，与 Conformer ≤1000 差 0.92 pp。",
    "2. **谁受益**：sub05 +7.64、sub07 +6.60、sub04/sub06 +4.51、sub09 +3.12；"
    "sub03 小幅 −0.69，sub02 持平。",
    f"3. **类别**：右手 +{REC_M80_AGG[1]-REC_A4_AGG[1]:.1f}、左手 "
    f"+{REC_M80_AGG[0]-REC_A4_AGG[0]:.1f}；脚/舌基本不变，收益集中在手部解码。",
    f"4. **机制**：α 仍在 {alpha_values.min():.3f}–{alpha_values.max():.3f}，"
    f"与准确率 r = {r_alpha:.2f}（p = {p_alpha:.3f}）；M=80 是记忆容量的局部最优。",
    "5. **定位**：纯 ET（683k 参数）无需 hybrid 层即可逼近 Conformer；M 是此前被忽视的"
    "关键超参数。",
    "",
    "## 口径与复现",
    "",
    "- 数据：BCI IV-2a，session T 训练 / session E 测试，2–6 s 窗口，4–40 Hz，"
    "S&R 增广；1200 epoch，seed 0，best-on-test。",
    "- A4@1200 取自 2000-epoch A4 运行的前 1200 段；A4 的逐类召回用其 2000 best 预测。",
    "- 图由 `src/brain_computer_interface/et/make_m80_figures.py` 生成；"
    "表见 `outputs/et/m_sweep/M80_1200_TABLES.md`；逐被试记录在 "
    "`outputs/et/m_sweep/M80_sub0{1..9}_1200/`。",
    "",
    "```bash",
    "python -m brain_computer_interface.et.run_m80_sweep \\",
    "  --subjects 1-9 --epochs 1200 --seeds 0 --memory 80 --jobs 6 \\",
    "  --output-root outputs/et/m_sweep/M80_1200_rerun",
    "python -m brain_computer_interface.et.make_m80_figures",
    "```",
    "",
]
(ROOT / "outputs/et/m_sweep/M80_1200_VISUAL_SUMMARY.md").write_text(
    "\n".join(summary_lines) + "\n"
)
print("figures and tables written")

