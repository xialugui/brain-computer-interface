"""Klepl 等 (2022) 的 EEG 能量景观「吸引子」特征：AD vs HC。

对每名被试、6 个频带计算 pMEM 能量景观的 4 个吸引子特征：

* ``n_minima``：局部极小（LM = 吸引子）的数量；
* ``energy_diff_mean``：全局极小 GM 与其它 LM 的平均能量差；
* ``basin_sd``：basin size 的标准差；
* ``gm_basin_fraction_mcmc``：MCMC 模拟落在 GM basin 的时间比例。

另记录拟合检查 ``fit_r`` 与 ``fit_prediction_accuracy``。
逐被试结果写到 ``outputs/lixinling/klepl/<display>_record.json``，
汇总写到 ``summary.json``，对比图写到 ``fig_klepl_features.png``。

Usage
-----
    python -m brain_computer_interface.lixinling.run_klepl
    python -m brain_computer_interface.lixinling.run_klepl --only HC-sub2,AD-9-licuihua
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
from brain_computer_interface.lixinling.klepl import (
    KLEPL_BANDS,
    KLEPL_CHANNELS,
    analyse_subject,
)

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "klepl"
COLORS = {"AD": "#d62728", "HC": "#1f77b4"}
BANDS_ORDER = tuple(KLEPL_BANDS)
FEATURES = (
    ("n_minima", "number of local minima (attractors)"),
    ("energy_diff_mean", "mean energy diff. GM vs LM"),
    ("basin_sd", "SD of basin sizes"),
    ("gm_basin_fraction_mcmc", "MCMC time in GM basin"),
)


def _load_all_records(out_dir: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(Path(out_dir).glob("*_record.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    records.sort(key=lambda item: (item["group"], item["subject_id"]))
    return records


def collect(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    subjects=None,
) -> list[dict]:
    """对给定被试计算 Klepl 式吸引子特征。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subject_list = subjects if subjects is not None else list_subjects()
    for subject in subject_list:
        fif = Path(preprocessed_dir) / f"{subject.display_name}_resting_eeg.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"缺少预处理文件 {fif}，请先跑 run_qc")
        logger.info("Klepl 特征 {}", subject.display_name)
        raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
        band_features = analyse_subject(raw)
        record = {
            "subject_id": subject.subject_id,
            "group": subject.group,
            "label": subject.label,
            "channels": list(KLEPL_CHANNELS),
            "bands": band_features,
        }
        (out_dir / f"{subject.display_name}_record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "  LM={}  E_diff={:.2f}  basin_sd={:.0f}  GM_MCMC={:.2f}",
            {b: band_features[b]["n_minima"] for b in BANDS_ORDER},
            float(np.mean([band_features[b]["energy_diff_mean"] for b in BANDS_ORDER])),
            float(np.mean([band_features[b]["basin_sd"] for b in BANDS_ORDER])),
            float(np.mean([band_features[b]["gm_basin_fraction_mcmc"] for b in BANDS_ORDER])),
        )

    records = _load_all_records(out_dir)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("汇总已写入 {}（{} 名被试）", summary_path, len(records))
    return records


def plot_features(records: list[dict], path: Path) -> None:
    """4 个特征 × 6 个频带：HC 箱线 + 散点，AD 为红菱形。"""
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(20, 4.2))
    rng = np.random.default_rng(0)
    x = np.arange(len(BANDS_ORDER))
    for ax, (key, title) in zip(axes, FEATURES):
        for i, band in enumerate(BANDS_ORDER):
            hc = [
                r["bands"][band][key]
                for r in records
                if r["group"] == "HC" and band in r["bands"]
            ]
            ad = [
                r["bands"][band][key]
                for r in records
                if r["group"] == "AD" and band in r["bands"]
            ]
            if hc:
                ax.boxplot([hc], positions=[i], widths=0.55, showfliers=False)
                ax.scatter(
                    i + rng.normal(0, 0.05, len(hc)), hc,
                    s=14, color=COLORS["HC"], alpha=0.7, zorder=3,
                )
            if ad:
                ax.scatter(
                    [i], ad, s=55, color=COLORS["AD"], marker="D", zorder=5,
                    label="AD" if i == 0 else None,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(BANDS_ORDER)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Klepl-type energy-landscape attractor features: HC distribution vs AD",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--no-compute", action="store_true")
    args = parser.parse_args()

    mne.set_log_level("ERROR")
    out_dir = Path(args.out_dir)
    if not args.no_compute:
        selected = select_subjects(list_subjects(), args.only)
        collect(args.preprocessed_dir, out_dir, subjects=selected)
    records = _load_all_records(out_dir)
    if records:
        plot_features(records, out_dir / "fig_klepl_features.png")
    for record in records:
        bands = record["bands"]
        print(
            f"{record['group']:>2} {record['subject_id']:<14} "
            + " ".join(
                f"{band}:LM{bands[band]['n_minima']}"
                f"/Ed{bands[band]['energy_diff_mean']:.2f}"
                f"/SD{bands[band]['basin_sd']:.0f}"
                f"/GM{bands[band]['gm_basin_fraction_mcmc']:.2f}"
                for band in BANDS_ORDER
            )
        )


if __name__ == "__main__":
    main()
