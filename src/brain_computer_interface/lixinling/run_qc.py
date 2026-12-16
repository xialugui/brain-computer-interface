"""对 lixinling 静息态数据做读取校验、预处理与 QC，并写出汇总结果。

对 ``data/ad`` 与 ``data/hc`` 里的每个 zip：

1. 读取静息态 ``.cdt``（直接从 zip，不解压）并转成 MNE ``Raw``；
2. 记录原始数据的量级、直流偏移与工频噪声；
3. 跑 :func:`preprocess_resting`（陷波、降采样、带通、坏导、ICA、平均参考）；
4. 记录预处理后的频谱摘要并保存预处理后的 ``Raw``；
5. 汇总写到 ``outputs/lixinling/qc/summary.json``。

Usage
-----
    python -m brain_computer_interface.lixinling.run_qc
    python -m brain_computer_interface.lixinling.run_qc --no-ica --no-save-raw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from loguru import logger

from brain_computer_interface.lixinling.dataset import (
    DATA_ROOT,
    list_subjects,
    select_subjects,
)
from brain_computer_interface.lixinling.preprocess import (
    HIGH_FREQ,
    ICA_EOG_CORRELATION,
    LINE_FREQ,
    LOW_FREQ,
    NOTCH_FREQS,
    OCULAR_PROXY_CHANNELS,
    TARGET_SFREQ,
    load_resting,
    preprocess_resting,
)
from brain_computer_interface.lixinling.qc import (
    amplitude_summary,
    line_noise_ratios,
    spectral_summary,
)

DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "qc"


def _line_noise_summary(raw, top_k: int = 5) -> dict:
    """工频噪声的汇总（中位数、最大值、最差的几导）。"""
    ratios = line_noise_ratios(raw, freq=LINE_FREQ)
    worst = sorted(ratios.items(), key=lambda kv: -kv[1])[:top_k]
    return {
        "median": float(np.median(list(ratios.values()))),
        "max": float(max(ratios.values())),
        "worst_channels": [[name, round(value, 1)] for name, value in worst],
    }


def _print_summary(records: list[dict]) -> None:
    """在终端打印一张紧凑的汇总表。"""
    print(
        f"{'subject':<16}{'group':<5}{'dur_s':>7}  {'bad':<10}{'ica':<8}"
        f"{'theta/a':>8}{'IAF':>6}{'rel-alpha':>10}"
    )
    for record in records:
        sp = record["spectral"]
        print(
            f"{record['subject_id']:<16}{record['group']:<5}"
            f"{record['raw_amplitude']['duration_s']:>7.1f}  "
            f"{','.join(record['bad_channels']) or '-':<10}"
            f"{','.join(map(str, record['ica_excluded_components'])) or '-':<8}"
            f"{sp['theta_alpha_ratio']:>8.2f}{sp['iaf_hz']:>6.1f}"
            f"{sp['band_relative']['alpha']:>10.3f}"
        )


def run(
    data_root: Path = DATA_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    apply_ica: bool = True,
    save_raw: bool = True,
    subjects=None,
) -> list[dict]:
    """对所有被试跑一遍 QC，返回并落盘汇总记录。

    ``subjects`` 为 ``None`` 时处理 ``data_root`` 下的全部被试；否则只处理
    传入的 :class:`RestingSubject` 列表（用于分批跑）。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = out_dir.parent / "preprocessed"
    if save_raw:
        preproc_dir.mkdir(parents=True, exist_ok=True)

    subject_list = subjects if subjects is not None else list_subjects(data_root)
    records: list[dict] = []
    for subject in subject_list:
        logger.info("处理 {}", subject.display_name)
        raw = load_resting(subject)
        record: dict = {
            "subject_id": subject.subject_id,
            "group": subject.group,
            "label": subject.label,
            "resting_stem": subject.resting_stem,
            "raw_amplitude": amplitude_summary(raw),
            "raw_line_noise_50hz": _line_noise_summary(raw),
        }

        result = preprocess_resting(raw, apply_ica=apply_ica)
        record["bad_channels"] = result.bad_channels
        record["dropped_channels"] = result.dropped_channels
        record["ica_excluded_components"] = result.ica_excluded
        record["preprocess_params"] = {
            "notch_freqs_hz": list(NOTCH_FREQS),
            "target_sfreq_hz": TARGET_SFREQ,
            "bandpass_hz": [LOW_FREQ, HIGH_FREQ],
            "apply_ica": apply_ica,
            "ica_ocular_proxy_channels": list(OCULAR_PROXY_CHANNELS),
            "ica_eog_correlation_threshold": ICA_EOG_CORRELATION,
            "reference": "average",
        }
        record["post_line_noise_50hz"] = _line_noise_summary(result.raw)
        record["spectral"] = spectral_summary(result.raw)

        if save_raw:
            path = preproc_dir / f"{subject.display_name}_resting_eeg.fif"
            result.raw.save(path, overwrite=True, fmt="single", verbose=False)
            record["preprocessed_path"] = str(path)

        sp = record["spectral"]
        logger.info(
            "  bad={} ica_excl={} theta/alpha={:.2f} iaf={:.1f}Hz rel_alpha={:.3f}",
            result.bad_channels,
            result.ica_excluded,
            sp["theta_alpha_ratio"],
            sp["iaf_hz"],
            sp["band_relative"]["alpha"],
        )
        records.append(record)
        (out_dir / f"{subject.display_name}_qc.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 从所有逐被试 JSON 重新拼 summary，便于分批跑时自动合并
    summary_records: list[dict] = []
    for path in sorted(out_dir.glob("*_qc.json")):
        summary_records.append(json.loads(path.read_text(encoding="utf-8")))
    summary_records.sort(key=lambda item: (item["group"], item["subject_id"]))
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("汇总已写入 {}（{} 名被试）", summary_path, len(summary_records))
    return summary_records


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-ica", action="store_true", help="跳过 ICA 去眼电")
    parser.add_argument("--no-save-raw", action="store_true", help="不保存预处理后的 Raw")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="逗号分隔的 display_name 或 subject_id，只处理这些被试",
    )
    args = parser.parse_args()
    all_subjects = list_subjects(args.data_root)
    selected = select_subjects(all_subjects, args.only)
    records = run(
        data_root=args.data_root,
        out_dir=args.out_dir,
        apply_ica=not args.no_ica,
        save_raw=not args.no_save_raw,
        subjects=selected,
    )
    _print_summary([r for r in records if r["subject_id"] in {s.subject_id for s in selected}])


if __name__ == "__main__":
    main()
