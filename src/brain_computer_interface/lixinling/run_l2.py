"""L2 数据级能量景观分析与 AD vs HC 对比图。

读取 ``outputs/lixinling/preprocessed/*_resting_eeg.fif``，对每名被试：

1. 计算 8 个节点（4 区 × theta/alpha）的包络，按**被试内中位数**二值化
   （两名被试整体幅度差 3–6 倍，不能共用绝对阈值）；
2. 拟合 pairwise MEM，求吸引子、吸引域、势垒、占用率与 dwell time；
3. 检查文献先验的 AD 异常模式（theta 额/颞升高 + 后部 alpha 降低）：既看
   连续频带指标（theta 占比、theta/alpha、绝对功率比），也看该模式在
   状态空间里的占比与是否为吸引子；
4. 写出 ``outputs/lixinling/l2/summary.json`` 与三张对比图。

Usage
-----
    python -m brain_computer_interface.lixinling.run_l2
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from loguru import logger
from matplotlib.colors import ListedColormap

from brain_computer_interface.lixinling.dataset import list_subjects, select_subjects
from brain_computer_interface.lixinling.landscape import (
    DEFAULT_BIN_SECONDS,
    PRIOR_AD_TEMPLATE,
    REGIONS,
    analyze_landscape,
    binarize,
    compute_node_envelopes,
    median_thresholds,
    node_names,
)

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "l2"
COLORS = {"AD": "#d62728", "HC": "#1f77b4"}
NODE_LABELS = ("Fθ", "Cθ", "Tθ", "Pθ", "Fα", "Cα", "Tα", "Pα")
REGION_LABELS = ("frontal", "central", "temporal", "posterior")
# 图中吸引子的固定顺序：全高、全低、先验模式（theta 高 alpha 低）、反向
ATTRACTOR_DISPLAY = (
    ((1, 1, 1, 1, 1, 1, 1, 1), "all-high"),
    ((0, 0, 0, 0, 0, 0, 0, 0), "all-low"),
    ((1, 1, 1, 1, 0, 0, 0, 0), "θ-hi/α-lo (prior)"),
    ((0, 0, 0, 0, 1, 1, 1, 1), "θ-lo/α-hi"),
)


def _load_all_records(out_dir: Path) -> list[dict]:
    """从 ``*_record.json`` 拼出全部记录（按组、subject_id 排序）。"""
    records: list[dict] = []
    for path in sorted(Path(out_dir).glob("*_record.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    records.sort(key=lambda item: (item["group"], item["subject_id"]))
    return records


def collect(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    bin_seconds: float = DEFAULT_BIN_SECONDS,
    l2: float = 0.01,
    subjects=None,
) -> list[dict]:
    """对每名被试做 L2 分析，保存状态数组与 ``summary.json``。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subject_list = subjects if subjects is not None else list_subjects()
    for subject in subject_list:
        fif = Path(preprocessed_dir) / f"{subject.display_name}_resting_eeg.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"缺少预处理文件 {fif}，请先跑 run_qc")
        logger.info("L2 分析 {}", subject.display_name)
        raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
        envelopes = compute_node_envelopes(raw, bin_seconds=bin_seconds)
        del raw

        thresholds = median_thresholds(envelopes)
        states = binarize(envelopes, thresholds)
        result = analyze_landscape(
            states, node_names(), l2=l2, bin_seconds=bin_seconds
        )
        np.savez_compressed(
            out_dir / f"{subject.display_name}_landscape.npz",
            states=states,
            basin_labels=result.basin_labels.astype(np.int16),
            thresholds=thresholds,
        )

        powers = dict(zip(node_names(), (envelopes.values ** 2).mean(axis=0)))
        band_summary = {}
        for region in REGIONS:
            theta = float(powers[f"{region}_theta"])
            alpha = float(powers[f"{region}_alpha"])
            band_summary[region] = {
                "theta_power_uv2": theta,
                "alpha_power_uv2": alpha,
                "theta_alpha_ratio": theta / alpha,
                "theta_share": theta / (theta + alpha),
            }

        record = {
            "subject_id": subject.subject_id,
            "group": subject.group,
            "label": subject.label,
            "bin_seconds": bin_seconds,
            "node_names": list(node_names()),
            "thresholds_uv": thresholds.tolist(),
            "node_power_uv2": {k: float(v) for k, v in powers.items()},
            "band_summary": band_summary,
            "node_high_rate": states.mean(axis=0).tolist(),
            "fit": result.fit,
            "metrics": result.metrics,
            "prior": result.prior,
            "attractors": [asdict(a) for a in result.attractors],
            "h": result.mem.h.tolist(),
            "J": result.mem.J.tolist(),
            "saddle_levels": result.saddle_levels.tolist(),
            "transitions": result.transitions.tolist(),
        }
        (out_dir / f"{subject.display_name}_record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "  吸引子 {} 个，accuracy {:.2f}，KL {:.3f}，先验状态占用 {:.3f}",
            result.metrics["n_attractors"],
            result.fit["prediction_accuracy"],
            result.fit["kl_emp_model"],
            result.prior["occupancy"],
        )

    records = _load_all_records(out_dir)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("汇总已写入 {}（{} 名被试）", summary_path, len(records))
    return records


def _group_mean(records: list[dict], extract) -> dict[str, np.ndarray]:
    """按组对 ``extract(record) -> 1D array`` 求平均（单被试时为本身）。"""
    out: dict[str, np.ndarray] = {}
    for group in ("AD", "HC"):
        values = [np.asarray(extract(r), dtype=float) for r in records if r["group"] == group]
        if values:
            out[group] = np.mean(values, axis=0)
    return out


def plot_prior_check(records: list[dict], path: Path) -> None:
    """先验异常检查：连续频带指标（相对 theta、theta/alpha、绝对功率比）。"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(REGION_LABELS))
    width = 0.36
    share = _group_mean(
        records, lambda r: [r["band_summary"][g]["theta_share"] for g in REGION_LABELS]
    )
    ratio = _group_mean(
        records,
        lambda r: [r["band_summary"][g]["theta_alpha_ratio"] for g in REGION_LABELS],
    )
    for i, group in enumerate(("AD", "HC")):
        if group not in share:
            continue
        axes[0].bar(x + (i - 0.5) * width, share[group], width, color=COLORS[group], label=group)
        axes[1].bar(x + (i - 0.5) * width, ratio[group], width, color=COLORS[group], label=group)
    axes[0].axhline(0.5, color="grey", ls="--", lw=1)
    for ax, ylabel, title in (
        (axes[0], "θ / (θ + α) power share", "relative theta share by region"),
        (axes[1], "θ / α power ratio", "theta / alpha ratio by region"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(REGION_LABELS)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)

    power = _group_mean(records, lambda r: [r["node_power_uv2"][n] for n in node_names()])
    if "AD" in power and "HC" in power:
        abs_ratio = power["AD"] / power["HC"]
        axes[2].bar(np.arange(len(abs_ratio)), abs_ratio, color="#8c564b")
    axes[2].axhline(1.0, color="grey", ls="--", lw=1)
    axes[2].set_xticks(np.arange(len(NODE_LABELS)))
    axes[2].set_xticklabels(NODE_LABELS)
    axes[2].set_ylabel("AD / HC absolute power ratio")
    axes[2].set_title("absolute band power ratio (AD / HC)")
    fig.suptitle(
        "Prior AD EEG abnormality check (published pattern: frontal/temporal θ↑, posterior α↓)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_landscape(records: list[dict], path: Path) -> None:
    """组水平：各被试 4 个典型吸引子模式的占用热图 + 吸引子个数分布。"""
    patterns = [p for p, _ in ATTRACTOR_DISPLAY]
    labels = [lab for _, lab in ATTRACTOR_DISPLAY]
    ordered = sorted(
        records, key=lambda r: (0 if r["group"] == "AD" else 1, r["subject_id"])
    )
    matrix = np.full((len(ordered), len(patterns)), np.nan)
    for i, record in enumerate(ordered):
        for j, pattern in enumerate(patterns):
            attractor = _lookup_pattern(record, pattern)
            if attractor is not None:
                matrix[i, j] = attractor["occupancy_basin"]

    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 6.5), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    ax = axes[0]
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(
        [f"{r['group']} {r['subject_id']}" for r in ordered], fontsize=7
    )
    upper = np.nanmax(matrix) if np.isfinite(matrix).any() else 1.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color="#555555")
            else:
                ax.text(
                    j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if value < 0.55 * upper else "#222222",
                )
    ax.set_title("attractor basin occupancy by pattern (blank = no such attractor)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02).set_label("basin occupancy")

    ax2 = axes[1]
    hc_counts = [r["metrics"]["n_attractors"] for r in records if r["group"] == "HC"]
    ad_counts = [r["metrics"]["n_attractors"] for r in records if r["group"] == "AD"]
    all_counts = hc_counts + ad_counts
    if all_counts:
        grid = np.arange(min(all_counts), max(all_counts) + 1)
        ax2.bar(grid, [hc_counts.count(int(k)) for k in grid], color=COLORS["HC"], label="HC")
        for value in ad_counts:
            ax2.axvline(value, color=COLORS["AD"], ls="--", lw=2, label="AD")
    ax2.set_xlabel("number of attractors")
    ax2.set_ylabel("subjects")
    ax2.set_title("attractor count")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _lookup_pattern(record: dict, bits: tuple[int, ...]) -> dict | None:
    """按位模式找对应的吸引子记录（找不到返回 None）。"""
    for attractor in record["attractors"]:
        if tuple(attractor["bits"]) == tuple(bits):
            return attractor
    return None


def plot_dynamics(records: list[dict], path: Path) -> None:
    """吸引子占用率、dwell time 与先验模式占用率的组间对比。"""
    patterns = [p for p, _ in ATTRACTOR_DISPLAY]
    labels = [lab for _, lab in ATTRACTOR_DISPLAY]
    x = np.arange(len(patterns))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    for i, group in enumerate(("AD", "HC")):
        group_records = [r for r in records if r["group"] == group]
        if not group_records:
            continue
        occupancy = np.nanmean(
            [
                [(_lookup_pattern(r, p) or {}).get("occupancy_basin", np.nan) for p in patterns]
                for r in group_records
            ],
            axis=0,
        )
        dwell = np.nanmean(
            [
                [(_lookup_pattern(r, p) or {}).get("dwell_seconds", np.nan) for p in patterns]
                for r in group_records
            ],
            axis=0,
        )
        axes[0].bar(x + (i - 0.5) * width, occupancy, width, color=COLORS[group], label=group)
        axes[1].bar(x + (i - 0.5) * width, dwell, width, color=COLORS[group], label=group)
    for ax, ylabel, title in (
        (axes[0], "occupancy (basin)", "attractor basin occupancy"),
        (axes[1], "dwell time (s)", "mean dwell time in attractor basin"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)

    keys = (
        ("state occ.", "occupancy"),
        ("attractor occ.", "attractor_occupancy"),
        ("model prob.", "model_probability"),
    )
    xs = np.arange(len(keys))
    for i, group in enumerate(("AD", "HC")):
        group_records = [r for r in records if r["group"] == group]
        if not group_records:
            continue
        values = [np.mean([r["prior"][key] for r in group_records]) for _, key in keys]
        axes[2].bar(xs + (i - 0.5) * width, values, width, color=COLORS[group], label=group)
    axes[2].axhline(0.125, color="grey", ls="--", lw=1)
    axes[2].text(2.35, 0.128, "random = 0.125", ha="right", va="bottom", fontsize=7, color="grey")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([k for k, _ in keys], fontsize=8, rotation=15)
    axes[2].set_ylabel("fraction")
    axes[2].set_title("prior AD pattern (θF=1, θT=1, αP=0)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_landscape_metrics(records: list[dict], path: Path) -> None:
    """景观指标的组水平对比：HC 分布（箱线 + 散点）与 AD 标记点。"""
    extractors = [
        ("saddle from global min", lambda r: r["metrics"]["mean_saddle_from_global_min"]),
        ("energy span", lambda r: r["metrics"]["energy_span"]),
        ("basin entropy (norm)", lambda r: r["metrics"]["basin_entropy_normalized"]),
        (
            "occupancy entropy (norm)",
            lambda r: r["metrics"]["occupancy_entropy_normalized"],
        ),
        ("mean dwell (s)", lambda r: r["metrics"]["mean_dwell_seconds"]),
        ("switching / min", lambda r: r["metrics"]["switching_rate_per_minute"]),
        ("prior-state occupancy", lambda r: r["prior"]["occupancy"]),
        ("prior-attractor occupancy", lambda r: r["prior"]["attractor_occupancy"]),
    ]
    fig, axes = plt.subplots(1, len(extractors), figsize=(20, 3.6))
    rng = np.random.default_rng(0)
    for ax, (title, extract) in zip(axes, extractors):
        hc = [float(extract(r)) for r in records if r["group"] == "HC"]
        ad = [float(extract(r)) for r in records if r["group"] == "AD"]
        if hc:
            ax.boxplot([hc], positions=[1], widths=0.5, showfliers=False)
            ax.scatter(
                1 + rng.normal(0, 0.05, len(hc)), hc,
                s=16, color=COLORS["HC"], alpha=0.75, zorder=3,
            )
        if ad:
            ax.scatter(
                [1], ad, s=70, color=COLORS["AD"], marker="D", zorder=5, label="AD"
            )
        ax.set_xticks([1])
        ax.set_xticklabels(["HC"])
        ax.set_title(title, fontsize=9)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Landscape metrics: HC distribution (box + points) and AD (red diamond)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all(records: list[dict], out_dir: Path) -> None:
    """画出四张对比图。"""
    out_dir = Path(out_dir)
    plot_prior_check(records, out_dir / "fig1_prior_check.png")
    plot_landscape(records, out_dir / "fig2_landscape.png")
    plot_dynamics(records, out_dir / "fig3_dynamics.png")
    plot_landscape_metrics(records, out_dir / "fig4_landscape_metrics.png")


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bin-seconds", type=float, default=DEFAULT_BIN_SECONDS)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument(
        "--only", type=str, default=None, help="逗号分隔的 display_name / subject_id"
    )
    parser.add_argument(
        "--no-compute", action="store_true", help="不重算，只用已有文件画图"
    )
    args = parser.parse_args()

    mne.set_log_level("ERROR")
    out_dir = Path(args.out_dir)
    if not args.no_compute:
        selected = select_subjects(list_subjects(), args.only)
        collect(
            args.preprocessed_dir,
            out_dir,
            bin_seconds=args.bin_seconds,
            l2=args.l2,
            subjects=selected,
        )
    records = _load_all_records(out_dir)
    if records:
        plot_all(records, out_dir)
    for record in records:
        metrics = record["metrics"]
        print(
            f"{record['group']:>2} {record['subject_id']:<14} "
            f"K={metrics['n_attractors']} "
            f"acc={record['fit']['prediction_accuracy']:.2f} "
            f"KL={record['fit']['kl_emp_model']:.3f} "
            f"saddle={metrics['mean_saddle_from_global_min']:.2f} "
            f"dwell={metrics['mean_dwell_seconds']:.2f}s "
            f"switch/min={metrics['switching_rate_per_minute']:.1f} "
            f"prior_occ={record['prior']['occupancy']:.3f}"
        )


if __name__ == "__main__":
    main()
