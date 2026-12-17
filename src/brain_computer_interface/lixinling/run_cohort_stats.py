"""全队列（AD n=7、HC n=16）的频谱/复杂性特征与组间 Mann–Whitney U 检验。

读取 ``outputs/lixinling/preprocessed/*_resting_eeg.fif`` 与
``outputs/lixinling/qc/summary.json``，对每名被试计算：

* 全脑（62 导平均）与后部 ROI（``POSTERIOR_CHANNELS``）的 5 个频带相对功率；
* 后部 θ/α 比与四个脑区（``landscape.REGIONS``）的 θ/α 比；
* 后部 IAF、IAF 突出度与 1/f 指数（2–40 Hz 的 log–log 线性拟合）；
* 62 导平均的排列熵（PE）与 DFA 指数（125 Hz 抽取后计算）。

组间比较用双侧 Mann–Whitney U 检验（``scipy.stats.mannwhitneyu``），不做
多重比较校正。结果写到 ``outputs/lixinling/cohort_stats.json``，并在终端
打印 Markdown 表格（对应 ``data/readme.md`` 第 6–7 节）。

Usage
-----
    python -m brain_computer_interface.lixinling.run_cohort_stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mne
import numpy as np
from loguru import logger
from scipy import stats

from brain_computer_interface.lixinling.dataset import list_subjects
from brain_computer_interface.lixinling.features import (
    aperiodic_exponent,
    band_power,
    band_ratios,
    channel_psd,
    dfa_exponent,
    iaf_summary,
    permutation_entropy,
    region_mean,
    relative_band_power,
)
from brain_computer_interface.lixinling.preprocess import BANDS, POSTERIOR_CHANNELS

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_QC_SUMMARY = Path("outputs") / "lixinling" / "qc" / "summary.json"
DEFAULT_OUT_PATH = Path("outputs") / "lixinling" / "cohort_stats.json"
DECIMATION = 4  # 500 Hz -> 125 Hz
REGION_LABELS = (
    ("额区", "frontal"),
    ("中央区", "central"),
    ("颞区", "temporal"),
    ("顶枕区", "posterior"),
)

# (展示名, 提取函数)：与 data/readme.md 第 6 节的表格逐行对应
METRICS = (
    ("全脑相对 delta 功率", lambda r: r["rel_all"]["delta"]),
    ("全脑相对 theta 功率", lambda r: r["rel_all"]["theta"]),
    ("全脑相对 alpha 功率", lambda r: r["rel_all"]["alpha"]),
    ("全脑相对 beta 功率", lambda r: r["rel_all"]["beta"]),
    ("全脑相对 gamma 功率", lambda r: r["rel_all"]["gamma"]),
    ("后部 ROI 相对 delta 功率", lambda r: r["rel_post"]["delta"]),
    ("后部 ROI 相对 theta 功率", lambda r: r["rel_post"]["theta"]),
    ("后部 ROI 相对 alpha 功率", lambda r: r["rel_post"]["alpha"]),
    ("后部 ROI 相对 beta 功率", lambda r: r["rel_post"]["beta"]),
    ("后部 ROI 相对 gamma 功率", lambda r: r["rel_post"]["gamma"]),
    ("后部 θ/α 比", lambda r: r["theta_alpha_post"]),
    *[
        (f"{label} θ/α 比", lambda r, g=key: r["theta_alpha_region"][g])
        for label, key in REGION_LABELS
    ],
    ("IAF（后部 alpha 峰频，Hz）", lambda r: r["iaf_hz"]),
    ("IAF 突出度", lambda r: r["iaf_prominence"]),
    ("1/f 指数（2–40 Hz）", lambda r: r["aperiodic_exponent_mean"]),
    ("排列熵（PE，62 导均值）", lambda r: r["permutation_entropy_mean"]),
    ("DFA 指数（62 导均值）", lambda r: r["dfa_exponent_mean"]),
)


def compute_subject_features(raw: mne.io.BaseRaw) -> dict:
    """计算一名被试的频谱与复杂性特征（可直接 JSON 化的 dict）。"""
    freqs, psd, names = channel_psd(raw)
    powers = band_power(freqs, psd)
    relative = relative_band_power(powers)
    ratios = band_ratios(powers)
    exponent, _ = aperiodic_exponent(freqs, psd)
    iaf = iaf_summary(freqs, psd, names)

    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    data = raw.get_data(picks=picks)[:, ::DECIMATION] * 1e6  # µV, 125 Hz
    pe = np.array([permutation_entropy(channel) for channel in data])
    dfa = np.array([dfa_exponent(channel) for channel in data])

    posterior_idx = [names.index(ch) for ch in POSTERIOR_CHANNELS if ch in names]
    return {
        "n_channels": len(names),
        "iaf_hz": iaf["iaf_hz"],
        "iaf_prominence": iaf["iaf_prominence"],
        "theta_alpha_post": float(ratios["theta_alpha"][posterior_idx].mean()),
        "theta_alpha_region": region_mean(ratios["theta_alpha"], names),
        "aperiodic_exponent_mean": float(exponent.mean()),
        "aperiodic_exponent_region": region_mean(exponent, names),
        "rel_all": {band: float(relative[band].mean()) for band in BANDS},
        "rel_post": {
            band: float(relative[band][posterior_idx].mean()) for band in BANDS
        },
        "permutation_entropy_mean": float(pe.mean()),
        "dfa_exponent_mean": float(dfa.mean()),
    }


def collect(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    qc_summary: Path = DEFAULT_QC_SUMMARY,
    out_path: Path = DEFAULT_OUT_PATH,
) -> list[dict]:
    """逐被试计算特征并合并 QC 摘要，写出 ``cohort_stats.json``。"""
    qc_records = json.loads(Path(qc_summary).read_text(encoding="utf-8"))
    qc_by_key = {(r["group"], r["subject_id"]): r for r in qc_records}

    records: list[dict] = []
    for subject in list_subjects():
        fif = Path(preprocessed_dir) / f"{subject.display_name}_resting_eeg.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"缺少预处理文件 {fif}，请先跑 run_qc")
        logger.info("队列统计 {}", subject.display_name)
        raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
        features = compute_subject_features(raw)
        del raw
        qc = qc_by_key[(subject.group, subject.subject_id)]
        records.append(
            {
                "subject_id": subject.subject_id,
                "group": subject.group,
                "label": subject.label,
                "display_name": subject.display_name,
                "duration_s": qc["raw_amplitude"]["duration_s"],
                "raw_std_median_uv": qc["raw_amplitude"]["std_uv"]["median"],
                "raw_line_noise_median": qc["raw_line_noise_50hz"]["median"],
                "post_line_noise_median": qc["post_line_noise_50hz"]["median"],
                "bad_channels": qc["bad_channels"],
                "ica_excluded": qc["ica_excluded_components"],
                **features,
            }
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("已写入 {}（{} 名被试）", out_path, len(records))
    return records


def mann_whitney(records: list[dict]) -> list[dict]:
    """对 :data:`METRICS` 逐项做 AD vs HC 的双侧 Mann–Whitney U 检验。"""
    rows: list[dict] = []
    for label, extract in METRICS:
        ad = np.array([extract(r) for r in records if r["group"] == "AD"], dtype=float)
        hc = np.array(
            [extract(r) for r in records if r["group"] == "HC"], dtype=float
        )
        _, p_value = stats.mannwhitneyu(ad, hc, alternative="two-sided")
        rows.append(
            {
                "metric": label,
                "ad_mean": float(ad.mean()),
                "ad_sd": float(ad.std(ddof=1)) if ad.size > 1 else float("nan"),
                "hc_mean": float(hc.mean()),
                "hc_sd": float(hc.std(ddof=1)) if hc.size > 1 else float("nan"),
                "p": float(p_value),
            }
        )
    return rows


def print_markdown(records: list[dict], rows: list[dict]) -> None:
    """打印第 6 节指标表与第 7 节逐被试明细表（Markdown）。"""
    # Windows 控制台默认 GBK 编码不含 µ，打印表头前切到 UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("| 指标 | AD（n=7）均值 ± SD | HC（n=16）均值 ± SD | p |")
    print("| --- | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['metric']} | {row['ad_mean']:.3f} ± {row['ad_sd']:.3f} "
            f"| {row['hc_mean']:.3f} ± {row['hc_sd']:.3f} | {row['p']:.4f} |"
        )
    print()
    print(
        "| 被试 | 组别 | 时长（s） | 坏导 | ICA 剔除成分 | 原始 50 Hz 峰值比 "
        "| 预处理后 50 Hz 峰值比 | 原始 std 中位（µV） | IAF（Hz） | 后部 θ/α "
        "| 后部 alpha 相对功率 | 1/f 指数 | PE | DFA |"
    )
    columns = "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    print(columns)
    ordered = sorted(
        records, key=lambda r: (0 if r["group"] == "AD" else 1, r["subject_id"])
    )
    for record in ordered:
        bad = ", ".join(record["bad_channels"]) or "无"
        ica = ", ".join(map(str, record["ica_excluded"])) or "无"
        print(
            f"| `{record['display_name']}` | {record['group']} "
            f"| {record['duration_s']:.1f} | {bad} | {ica} "
            f"| {record['raw_line_noise_median']:.1f} "
            f"| {record['post_line_noise_median']:.3f} "
            f"| {record['raw_std_median_uv']:.1f} | {record['iaf_hz']:.1f} "
            f"| {record['theta_alpha_post']:.2f} "
            f"| {record['rel_post']['alpha']:.3f} "
            f"| {record['aperiodic_exponent_mean']:.2f} "
            f"| {record['permutation_entropy_mean']:.3f} "
            f"| {record['dfa_exponent_mean']:.2f} |"
        )


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--qc-summary", type=Path, default=DEFAULT_QC_SUMMARY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument(
        "--no-compute", action="store_true", help="只读已有 JSON 打印表格"
    )
    args = parser.parse_args()

    mne.set_log_level("ERROR")
    if args.no_compute:
        records = json.loads(Path(args.out).read_text(encoding="utf-8"))
    else:
        records = collect(args.preprocessed_dir, args.qc_summary, args.out)
    print_markdown(records, mann_whitney(records))


if __name__ == "__main__":
    main()
