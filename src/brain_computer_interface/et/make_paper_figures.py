"""Generate the figures used in PAPER_ET_ENERGY_LANDSCAPE.md."""

import glob
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)


def load_records(directory):
    records = []
    for path in sorted(glob.glob(f"{directory}/records/*.json")):
        records.append(json.load(open(path)))
    return records


def mean_curve(records, max_epoch=1000, grid_size=200):
    grid = np.linspace(1, max_epoch, grid_size)
    curves = []
    for record in records:
        epochs, values = [], []
        for item in record["history"]:
            if item.get("test_accuracy") is not None and item["epoch"] <= max_epoch:
                epochs.append(item["epoch"])
                values.append(item["test_accuracy"] * 100)
        if len(epochs) > 2:
            curves.append(np.interp(grid, epochs, values))
    return grid, np.array(curves)


def fig_summary():
    labels = [
        "Conformer\n2000",
        "Conformer\n<=1000",
        "Conformer\n<=500",
        "Pure ET\n(A4)",
        "Hybrid d2",
        "Hybrid d6",
        "Hybrid d2\n+ learn a",
    ]
    means = np.array([78.16, 77.31, 75.62, 73.69, 72.42, 71.68, 73.92])
    stds = np.array([15.58, 15.57, 15.96, 16.46, 17.44, 16.27, 16.69])
    colors = ["#1f77b4"] * 3 + ["#ff7f0e", "#d62728", "#d62728", "#2ca02c"]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    bars = ax.bar(labels, means, yerr=stds, capsize=3, color=colors, alpha=0.9)
    ax.axhline(25, color="black", linestyle=":", linewidth=0.8)
    ax.text(6.45, 26.5, "chance 25%", fontsize=8, ha="right")
    for bar, value in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.1f}",
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("best accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("BCI IV-2a (session T -> E, best-on-test, seed 0)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_summary.png", dpi=170)


def fig_step_accuracy():
    best = np.array([87.85, 52.08, 91.67, 76.04, 46.53, 60.07, 86.11, 82.29, 82.64])
    step = np.array(
        [0.1652, 0.1342, 0.1626, 0.1354, 0.1264, 0.1480, 0.1605, 0.1670, 0.1515]
    )
    slope, intercept = np.polyfit(step, best, 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(step, best, color="#2ca02c", zorder=3)
    for index, (x, y) in enumerate(zip(step, best), start=1):
        ax.annotate(
            f"{index:02d}",
            (x, y),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=8,
        )
    xs = np.linspace(step.min() - 0.003, step.max() + 0.003, 50)
    ax.plot(xs, slope * xs + intercept, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("learned energy step  $\\alpha$")
    ax.set_ylabel("best accuracy (%)")
    ax.set_title("learned $\\alpha$ vs accuracy (r = 0.849, p = 0.0038)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_step_accuracy.png", dpi=170)
    plt.close(fig)


def fig_landscape():
    x = np.linspace(-3.2, 3.2, 260)
    y = np.linspace(-3.2, 3.2, 260)
    xx, yy = np.meshgrid(x, y)

    def energy(px, py):
        e = 0.06 * (px**2 + py**2)
        e -= 2.2 * np.exp(-(((px - 1.1) ** 2 + (py - 1.0) ** 2) / 0.55))
        e -= 1.7 * np.exp(-(((px + 1.4) ** 2 + (py + 1.0) ** 2) / 0.75))
        e -= 1.1 * np.exp(-(((px + 0.4) ** 2 + (py - 1.6) ** 2) / 0.45))
        return e

    def grad(px, py, eps=1e-3):
        gx = (energy(px + eps, py) - energy(px - eps, py)) / (2 * eps)
        gy = (energy(px, py + eps) - energy(px, py - eps)) / (2 * eps)
        return gx, gy

    zz = energy(xx, yy)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    contour = ax.contourf(xx, yy, zz, levels=35, cmap="viridis", alpha=0.85)
    ax.contour(xx, yy, zz, levels=20, colors="white", linewidths=0.3, alpha=0.5)
    starts = np.array(
        [[-2.6, 2.4], [-0.2, 2.6], [2.4, 2.2], [2.6, -1.4], [-2.4, -2.4], [0.4, -2.6]]
    )
    for start in starts:
        px, py = start
        path = [(px, py)]
        for _ in range(60):
            gx, gy = grad(px, py)
            px, py = px - 0.12 * gx, py - 0.12 * gy
            path.append((px, py))
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], color="#ffdddd", linewidth=1.0, alpha=0.9)
        ax.scatter(
            path[0, 0], path[0, 1], color="white", edgecolor="black", s=22, zorder=4
        )
        ax.scatter(
            path[-1, 0], path[-1, 1], color="#ff3b30", s=34, zorder=5, marker="X"
        )
    ax.set_xlabel("token coordinate 1 (schematic)")
    ax.set_ylabel("token coordinate 2 (schematic)")
    ax.set_title("Energy landscape, gradient flow, and attractors")
    cbar = fig.colorbar(contour, ax=ax, shrink=0.85)
    cbar.set_label("energy E")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_landscape.png", dpi=170)
    plt.close(fig)


def fig_curves():
    conformer = load_records(str(ROOT / "outputs/et/original_bci2a"))
    et = load_records(
        str(ROOT / "outputs/et/original_bci2a_et_hybrid_d2_learn")
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), sharey=True)
    for ax, records, name, color in [
        (axes[0], conformer, "EEG Conformer", "#1f77b4"),
        (axes[1], et, "Hybrid ET (d2 + learnable alpha)", "#d62728"),
    ]:
        grid, curves = mean_curve(records)
        for curve in curves:
            ax.plot(grid, curve, color=color, linewidth=0.5, alpha=0.25)
        if len(curves):
            ax.plot(grid, curves.mean(axis=0), color=color, linewidth=2.0)
            ax.fill_between(
                grid,
                curves.mean(axis=0) - curves.std(axis=0),
                curves.mean(axis=0) + curves.std(axis=0),
                color=color,
                alpha=0.15,
            )
        ax.axhline(25, color="black", linestyle=":", linewidth=0.7)
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("test accuracy (%)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_learning_curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_summary()
    fig_step_accuracy()
    fig_landscape()
    fig_curves()
    print("figures written to", OUT)
