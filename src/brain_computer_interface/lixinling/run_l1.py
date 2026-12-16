"""L1 传统 EEG 特征分析与 AD vs HC 对比图。

读取 ``outputs/lixinling/preprocessed/*_resting_eeg.fif``，对每名被试计算：

1. **频谱**：逐导 Welch PSD、5 个频带绝对/相对功率、常用比值、
   后部 ROI 的 IAF、2–40 Hz 的 1/f 指数；
2. **连接**：delta/theta/alpha/beta 四个频带的 wPLI 矩阵与图论指标
   （固定密度 20% 的二值图；小世界性用度保持随机网络归一化）；
3. **复杂性**：全 62 导的排列熵（PE）与 DFA；20 个 10–20 标准导的
   Lempel-Ziv 复杂度（LZ76，2 s epoch）和 sample entropy（10 s epoch）；
   后部 ROI 的多尺度熵（MSE，尺度 1–10）。

结果写到 ``outputs/lixinling/l1/summary.json``、每名被试一个
``*_features.npz`` 以及 4 张对比图。

Usage
-----
    python -m brain_computer_interface.lixinling.run_l1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from loguru import logger

from brain_computer_interface.lixinling.dataset import list_subjects, select_subjects
from brain_computer_interface.lixinling.features import (
    CONNECTIVITY_BANDS,
    TEN_TWENTY_CHANNELS,
    aperiodic_exponent,
    band_power,
    band_ratios,
    channel_psd,
    dfa_exponent,
    graph_metrics_from_weights,
    iaf_summary,
    lempel_ziv_complexity,
    multiscale_entropy,
    permutation_entropy,
    region_connectivity_summary,
    region_mean,
    relative_band_power,
    sample_entropy,
    wpli_connectivity,
)
from brain_computer_interface.lixinling.preprocess import (
    BANDS,
    POSTERIOR_CHANNELS,
)

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "l1"
COLORS = {"AD": "#d62728", "HC": "#1f77b4"}
# 复杂性分析的降采样：500 Hz -> 125 Hz（信号已被预处理低通到 45 Hz）
DECIMATION = 4
LZC_EPOCH_SECONDS = 2.0
SAMPEN_EPOCH_SECONDS = 10.0
MSE_SCALES = tuple(range(1, 11))


def _decimated_eeg(
    raw: mne.io.BaseRaw, factor: int = DECIMATION
) -> tuple[np.ndarray, list[str], float]:
    """取 EEG 数据并做整数倍抽取，返回 ``(data[n_ch, n_t], names, sfreq)``。"""
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[i] for i in picks]
    data = raw.get_data(picks=picks) * 1e6
    return data[:, ::factor], names, float(raw.info["sfreq"]) / factor


def analyse_subject(
    raw: mne.io.BaseRaw, *, n_random: int = 20, seed: int = 0
) -> tuple[dict, dict]:
    """计算一名被试的 L1 特征，返回 ``(record, arrays)``。"""
    # ---------------- 频谱
    freqs, psd, names = channel_psd(raw)
    powers = band_power(freqs, psd)
    relative = relative_band_power(powers)
    ratios = band_ratios(powers)
    exponent, _ = aperiodic_exponent(freqs, psd)
    iaf = iaf_summary(freqs, psd, names)

    spectral = {
        "iaf": iaf,
        "band_power_mean": {b: float(v.mean()) for b, v in powers.items()},
        "relative_band_power_mean": {b: float(v.mean()) for b, v in relative.items()},
        "band_power_region": {b: region_mean(v, names) for b, v in powers.items()},
        "relative_band_power_region": {
            b: region_mean(v, names) for b, v in relative.items()
        },
        "ratio_region": {k: region_mean(v, names) for k, v in ratios.items()},
        "aperiodic_exponent_mean": float(exponent.mean()),
        "aperiodic_exponent_region": region_mean(exponent, names),
    }

    # ---------------- 连接
    connectivity: dict = {}
    graph: dict = {}
    wpli_matrices: dict[str, np.ndarray] = {}
    for band in CONNECTIVITY_BANDS:
        matrix = wpli_connectivity(raw, BANDS[band])
        connectivity[band] = region_connectivity_summary(matrix, names)
        graph[band] = graph_metrics_from_weights(matrix, n_random=n_random, seed=seed)
        wpli_matrices[band] = matrix.astype(np.float16)

    # ---------------- 复杂性
    data125, names125, sfreq125 = _decimated_eeg(raw)
    pe = np.array([permutation_entropy(data125[i]) for i in range(len(names125))])
    dfa = np.array([dfa_exponent(data125[i]) for i in range(len(names125))])

    n_lzc = int(round(LZC_EPOCH_SECONDS * sfreq125))
    n_se = int(round(SAMPEN_EPOCH_SECONDS * sfreq125))
    lzc_values: list[float] = []
    sampen_values: list[float] = []
    for ch in TEN_TWENTY_CHANNELS:
        if ch not in names125:
            continue
        signal = data125[names125.index(ch)]
        n_epochs = signal.size // n_lzc
        segments = signal[: n_epochs * n_lzc].reshape(n_epochs, n_lzc)
        lzc_values.append(
            float(np.nanmean([lempel_ziv_complexity(seg) for seg in segments]))
        )
        n_epochs_se = signal.size // n_se
        segments_se = signal[: n_epochs_se * n_se].reshape(n_epochs_se, n_se)
        sampen_values.append(
            float(np.nanmean([sample_entropy(seg) for seg in segments_se]))
        )

    posterior_idx = [names125.index(ch) for ch in POSTERIOR_CHANNELS if ch in names125]
    posterior_signal = data125[posterior_idx].mean(axis=0)
    mse = multiscale_entropy(
        posterior_signal,
        scales=MSE_SCALES,
        epoch_seconds=SAMPEN_EPOCH_SECONDS,
        sfreq=sfreq125,
    )

    complexity = {
        "permutation_entropy_mean": float(pe.mean()),
        "permutation_entropy_region": region_mean(pe, names125),
        "dfa_mean": float(dfa.mean()),
        "dfa_region": region_mean(dfa, names125),
        "lzc_mean": float(np.nanmean(lzc_values)),
        "sampen_mean": float(np.nanmean(sampen_values)),
        "lzc_channels": list(TEN_TWENTY_CHANNELS),
        "mse_scales": list(MSE_SCALES),
        "mse_curve": mse.tolist(),
        "mse_auc": float(np.nansum(mse)),
    }

    record = {
        "n_channels": len(names),
        "spectral": spectral,
        "connectivity": connectivity,
        "graph": graph,
        "complexity": complexity,
    }
    arrays = {
        "names": np.array(names),
        "freqs": freqs,
        "psd": psd,
        "band_power": np.stack([powers[b] for b in BANDS], axis=1),
        "relative_band_power": np.stack([relative[b] for b in BANDS], axis=1),
        "aperiodic_exponent": exponent,
        "pe": pe,
        "dfa": dfa,
        "mse": mse,
        **{f"wpli_{band}": wpli_matrices[band] for band in CONNECTIVITY_BANDS},
    }
    return record, arrays


def _load_all_records(out_dir: Path) -> list[dict]:
    """从 ``*_record.json`` 重新拼出全部记录（按组、subject_id 排序）。"""
    records: list[dict] = []
    for path in sorted(Path(out_dir).glob("*_record.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    records.sort(key=lambda item: (item["group"], item["subject_id"]))
    return records


def load_arrays(out_dir: Path) -> dict[str, dict]:
    """读取 ``*_features.npz``，返回 ``{display_name: {key: array}}``。"""
    arrays: dict[str, dict] = {}
    for path in sorted(Path(out_dir).glob("*_features.npz")):
        key = path.name.replace("_features.npz", "")
        with np.load(path) as data:
            arrays[key] = {name: data[name] for name in data.files}
    return arrays


def collect(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    n_random: int = 20,
    subjects=None,
) -> tuple[list[dict], dict[str, dict]]:
    """逐被试计算 L1 特征并落盘（``subjects`` 非空时只处理给定被试）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays_by_subject: dict[str, dict] = {}
    subject_list = subjects if subjects is not None else list_subjects()
    for subject in subject_list:
        fif = Path(preprocessed_dir) / f"{subject.display_name}_resting_eeg.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"缺少预处理文件 {fif}，请先跑 run_qc")
        logger.info("L1 特征 {}", subject.display_name)
        raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
        record, arrays = analyse_subject(raw, n_random=n_random)
        record = {
            "subject_id": subject.subject_id,
            "group": subject.group,
            "label": subject.label,
            **record,
        }
        arrays_by_subject[subject.display_name] = arrays
        np.savez_compressed(out_dir / f"{subject.display_name}_features.npz", **arrays)
        (out_dir / f"{subject.display_name}_record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "  theta/alpha={:.2f}  1/f={:.2f}  PE={:.3f}  LZC={:.2f}  SampEn={:.2f}",
            record["spectral"]["ratio_region"]["theta_alpha"]["posterior"],
            record["spectral"]["aperiodic_exponent_mean"],
            record["complexity"]["permutation_entropy_mean"],
            record["complexity"]["lzc_mean"],
            record["complexity"]["sampen_mean"],
        )

    summary_records = _load_all_records(out_dir)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("汇总已写入 {}（{} 名被试）", summary_path, len(summary_records))
    return summary_records, arrays_by_subject


def _display_name(record: dict) -> str:
    """``records`` 里的被试名 → ``arrays_by_subject`` 的键。"""
    return f"{record['group']}-{record['subject_id']}"


def _group_mean(records: list[dict], extract) -> dict[str, np.ndarray]:
    """按组对 ``extract(record) -> 1D array`` 求平均。"""
    out: dict[str, np.ndarray] = {}
    for group in ("AD", "HC"):
        values = [
            np.asarray(extract(r), dtype=float) for r in records if r["group"] == group
        ]
        if values:
            out[group] = np.mean(values, axis=0)
    return out


def plot_spectral(records: list[dict], arrays: dict[str, dict], path: Path) -> None:
    """频谱对比：后部 PSD、相对频带功率、theta/alpha、1/f 指数。"""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0))

    # A：后部 ROI 平均 PSD
    for group in ("AD", "HC"):
        curves = []
        freqs = None
        for record in records:
            if record["group"] != group:
                continue
            arr = arrays[_display_name(record)]
            names = [str(n) for n in arr["names"]]
            idx = [names.index(c) for c in POSTERIOR_CHANNELS if c in names]
            curves.append(np.asarray(arr["psd"][idx].mean(axis=0), dtype=float))
            freqs = np.asarray(arr["freqs"], dtype=float)
        if curves and freqs is not None:
            mean_psd = np.mean(curves, axis=0)
            sel = (freqs >= 1.0) & (freqs <= 45.0)
            axes[0].loglog(freqs[sel], mean_psd[sel], color=COLORS[group], label=group)
    axes[0].set_xlabel("frequency (Hz)")
    axes[0].set_ylabel("PSD (µV²/Hz)")
    axes[0].set_title("posterior ROI PSD")
    axes[0].legend(fontsize=8)

    # B：相对频带功率（全导平均）
    bands = list(BANDS)
    x = np.arange(len(bands))
    width = 0.36
    relative = _group_mean(
        records,
        lambda r: [r["spectral"]["relative_band_power_mean"][b] for b in bands],
    )
    for i, group in enumerate(("AD", "HC")):
        if group in relative:
            axes[1].bar(x + (i - 0.5) * width, relative[group], width, color=COLORS[group], label=group)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bands)
    axes[1].set_ylabel("relative power")
    axes[1].set_title("relative band power (mean over channels)")
    axes[1].legend(fontsize=8)

    # C：theta / alpha 比（按脑区）
    regions = list(records[0]["spectral"]["ratio_region"]["theta_alpha"].keys())
    xr = np.arange(len(regions))
    ratio = _group_mean(
        records,
        lambda r: [r["spectral"]["ratio_region"]["theta_alpha"][g] for g in regions],
    )
    for i, group in enumerate(("AD", "HC")):
        if group in ratio:
            axes[2].bar(xr + (i - 0.5) * width, ratio[group], width, color=COLORS[group], label=group)
    axes[2].set_xticks(xr)
    axes[2].set_xticklabels(regions)
    axes[2].set_ylabel("theta / alpha")
    axes[2].set_title("theta/alpha ratio by region")
    axes[2].legend(fontsize=8)

    # D：1/f 指数（按脑区）
    expo = _group_mean(
        records,
        lambda r: [r["spectral"]["aperiodic_exponent_region"][g] for g in regions],
    )
    for i, group in enumerate(("AD", "HC")):
        if group in expo:
            axes[3].bar(xr + (i - 0.5) * width, expo[group], width, color=COLORS[group], label=group)
    axes[3].set_xticks(xr)
    axes[3].set_xticklabels(regions)
    axes[3].set_ylabel("1/f exponent")
    axes[3].set_title("aperiodic exponent by region")
    axes[3].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_connectivity(
    records: list[dict], arrays: dict[str, dict], path: Path
) -> None:
    """theta / alpha 的 wPLI 矩阵：AD、HC 与差值（AD − HC）。"""
    bands = ("theta", "alpha")
    fig, axes = plt.subplots(len(bands), 3, figsize=(13, 8.5), squeeze=False)
    for row, band in enumerate(bands):
        per_group: dict[str, list[np.ndarray]] = {}
        for record in records:
            per_group.setdefault(record["group"], []).append(
                np.asarray(arrays[_display_name(record)][f"wpli_{band}"], dtype=float)
            )
        matrices = {group: np.mean(value, axis=0) for group, value in per_group.items()}
        vmax = max(float(m.max()) for m in matrices.values()) if matrices else 1.0
        for col, group in enumerate(("AD", "HC")):
            matrix = matrices.get(group)
            if matrix is None:
                continue
            image = axes[row, col].imshow(matrix, cmap="viridis", vmin=0.0, vmax=vmax)
            axes[row, col].set_title(f"{group}: wPLI {band}")
            fig.colorbar(image, ax=axes[row, col], fraction=0.046, pad=0.04)
        ad, hc = matrices.get("AD"), matrices.get("HC")
        if ad is not None and hc is not None:
            diff = ad - hc
            limit = float(np.max(np.abs(diff))) or 1.0
            image = axes[row, 2].imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit)
            axes[row, 2].set_title(f"AD − HC: wPLI {band}")
            fig.colorbar(image, ax=axes[row, 2], fraction=0.046, pad=0.04)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("62 EEG channels", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_graph_metrics(records: list[dict], path: Path) -> None:
    """图论指标对比（theta、alpha 两个频带）。"""
    metrics = (
        ("clustering", "clustering"),
        ("path_length", "path length"),
        ("global_efficiency", "global efficiency"),
        ("modularity", "modularity"),
        ("small_world_sigma", "small-world σ"),
    )
    bands = ("theta", "alpha")
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 3.6))
    x = np.arange(len(bands))
    width = 0.36
    for ax, (metric, title) in zip(axes, metrics):
        for i, group in enumerate(("AD", "HC")):
            values = []
            for band in bands:
                vals = [
                    r["graph"][band][metric] for r in records if r["group"] == group
                ]
                values.append(float(np.nanmean(vals)) if vals else np.nan)
            ax.bar(x + (i - 0.5) * width, values, width, color=COLORS[group], label=group)
        ax.set_xticks(x)
        ax.set_xticklabels(bands)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Graph metrics (wPLI, binary density = 20%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_complexity(
    records: list[dict], arrays: dict[str, dict], path: Path
) -> None:
    """复杂性对比：PE、LZC、SampEn、DFA 与后部多尺度熵（MSE）曲线。"""
    panels = (
        ("permutation_entropy_mean", "permutation entropy"),
        ("lzc_mean", "Lempel-Ziv (LZ76)"),
        ("sampen_mean", "sample entropy"),
        ("dfa_mean", "DFA exponent"),
    )
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    for ax, (key, title) in zip(axes[:4], panels):
        for i, group in enumerate(("AD", "HC")):
            values = [r["complexity"][key] for r in records if r["group"] == group]
            if values:
                ax.bar(i, float(np.mean(values)), 0.7, color=COLORS[group])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["AD", "HC"])
        ax.set_title(title)

    ax = axes[4]
    for group in ("AD", "HC"):
        curves = [
            np.asarray(arrays[_display_name(r)]["mse"], dtype=float)
            for r in records
            if r["group"] == group
        ]
        if curves:
            curve = np.mean(curves, axis=0)
            ax.plot(np.arange(1, len(curve) + 1), curve, marker="o", color=COLORS[group], label=group)
    ax.set_xlabel("scale")
    ax.set_ylabel("sample entropy")
    ax.set_title("MSE (posterior ROI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all(records: list[dict], arrays: dict[str, dict], out_dir: Path) -> None:
    """画出 4 张 L1 对比图。"""
    out_dir = Path(out_dir)
    plot_spectral(records, arrays, out_dir / "fig1_spectral.png")
    plot_connectivity(records, arrays, out_dir / "fig2_connectivity.png")
    plot_graph_metrics(records, out_dir / "fig3_graph_metrics.png")
    plot_complexity(records, arrays, out_dir / "fig4_complexity.png")


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-random", type=int, default=20)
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
            n_random=args.n_random,
            subjects=selected,
        )
    records = _load_all_records(out_dir)
    arrays = load_arrays(out_dir)
    if records:
        plot_all(records, arrays, out_dir)
    for record in records:
        spectral = record["spectral"]
        graph = record["graph"]
        complexity = record["complexity"]
        print(
            f"{record['group']:>2} {record['subject_id']:<14} "
            f"th/a(post)={spectral['ratio_region']['theta_alpha']['posterior']:.2f} "
            f"1/f={spectral['aperiodic_exponent_mean']:.2f} "
            f"wPLIα={record['connectivity']['alpha']['mean_all']:.3f} "
            f"σ(θ)={graph['theta']['small_world_sigma']:.2f} "
            f"PE={complexity['permutation_entropy_mean']:.3f} "
            f"LZC={complexity['lzc_mean']:.2f} "
            f"SampEn={complexity['sampen_mean']:.2f} "
            f"DFA={complexity['dfa_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
