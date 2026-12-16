"""静息态时频图（Morlet TFR）：后部 ROI 与额部 ROI，AD vs HC。

对预处理后的双极参考（平均参考）EEG：

* 后部 ROI：``O1, O2, Oz, P3, P4, Pz``（alpha 最相关）；
* 额部 ROI：``landscape.REGIONS["frontal"]``（theta / 慢活动最相关）。

每个 ROI 内先对每导分别做 Morlet 小波 TFR（µV²），再对导联取平均；
频率取 1–45 Hz 的 30 个对数等距点，``n_cycles = max(f/2, 3)``，
时间方向抽取 ``decim=10``（500 → 50 Hz）。

输出：
- ``outputs/lixinling/tfr/fig1_tfr_posterior_full.png``：全段 dB 功率 + 逐频 z 分数
- ``outputs/lixinling/tfr/fig2_tfr_posterior_zoom.png``：0–60 s、60–120 s 局部
- ``outputs/lixinling/tfr/fig3_tfr_frontal_full.png``：额部 ROI 全段 dB 功率
- ``outputs/lixinling/tfr/*_tfr.npz``：每名被试两个 ROI 的 TFR 功率与时间轴
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from loguru import logger
from matplotlib import ticker
from mne.time_frequency import tfr_array_morlet

from brain_computer_interface.lixinling.dataset import list_subjects, select_subjects
from brain_computer_interface.lixinling.landscape import REGIONS
from brain_computer_interface.lixinling.preprocess import POSTERIOR_CHANNELS

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "tfr"
COLORS = {"AD": "#d62728", "HC": "#1f77b4"}

FREQS = np.geomspace(1.0, 45.0, 30)
N_CYCLES = np.maximum(FREQS / 2.0, 3.0)
DECIM = 10  # 500 Hz -> 50 Hz
BLOCK_FULL = 1.0  # 全段图：每 1 s 做块平均
BLOCK_ZOOM = 0.25  # 局部图：每 0.25 s 做块平均
ROIS: dict[str, tuple[str, ...]] = {
    "posterior": tuple(POSTERIOR_CHANNELS),
    "frontal": tuple(REGIONS["frontal"]),
}
Y_TICKS = (1.0, 2.0, 4.0, 8.0, 13.0, 20.0, 30.0, 45.0)
BAND_EDGES = (4.0, 8.0, 13.0, 30.0)


def _display_name(record: dict) -> str:
    return f"{record['group']}-{record['subject_id']}"


def _roi_tfr(
    raw: mne.io.BaseRaw, channels: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """ROI 内各导做 Morlet TFR 后对功率求平均，返回 ``(power[n_freq, n_t], times)``。"""
    picks = [ch for ch in channels if ch in raw.ch_names]
    data = raw.get_data(picks=picks) * 1e6  # µV
    sfreq = float(raw.info["sfreq"])
    power = tfr_array_morlet(
        data[None],
        sfreq=sfreq,
        freqs=FREQS,
        n_cycles=N_CYCLES,
        output="power",
        decim=DECIM,
    )[0]  # (n_ch, n_freq, n_t)
    times = np.arange(power.shape[-1]) * (DECIM / sfreq)
    return power.mean(axis=0), times


def _block_reduce(
    power: np.ndarray, times: np.ndarray, block_seconds: float
) -> tuple[np.ndarray, np.ndarray]:
    """时间方向做块平均（对功率线性平均，再换算 dB）。"""
    dt = float(times[1] - times[0])
    factor = max(1, int(round(block_seconds / dt)))
    n = power.shape[1] // factor
    blocked = power[:, : n * factor].reshape(power.shape[0], n, factor).mean(axis=2)
    t = times[: n * factor].reshape(n, factor).mean(axis=1)
    return t, blocked


def _to_db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, 1e-30))


def compute(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    subjects=None,
) -> tuple[list[dict], dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """对每名被试的两个 ROI 计算 TFR，并落盘 ``*_tfr.npz``。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    tfr_by_subject: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    subject_list = subjects if subjects is not None else list_subjects()
    for subject in subject_list:
        fif = Path(preprocessed_dir) / f"{subject.display_name}_resting_eeg.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"缺少预处理文件 {fif}，请先跑 run_qc")
        logger.info("TFR {}", subject.display_name)
        raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
        per_roi: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        times = None
        for roi, channels in ROIS.items():
            power, times = _roi_tfr(raw, channels)
            per_roi[roi] = (power.astype(np.float32), times)
        tfr_by_subject[subject.display_name] = per_roi
        records.append(
            {
                "subject_id": subject.subject_id,
                "group": subject.group,
                "label": subject.label,
                "display_name": subject.display_name,
            }
        )
        np.savez_compressed(
            out_dir / f"{subject.display_name}_tfr.npz",
            freqs=FREQS,
            times=times,
            posterior_power=per_roi["posterior"][0],
            frontal_power=per_roi["frontal"][0],
        )
        logger.info(
            "  posterior shape {}  frontal shape {}",
            per_roi["posterior"][0].shape,
            per_roi["frontal"][0].shape,
        )
    return records, tfr_by_subject


def _style_tfr_axis(ax) -> None:
    """对数频率轴 + 频带边界虚线。"""
    ax.set_yscale("log")
    ax.set_yticks(list(Y_TICKS))
    ax.set_yticklabels([f"{value:g}" for value in Y_TICKS])
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    for edge in BAND_EDGES:
        ax.axhline(edge, color="w", lw=0.5, ls="--", alpha=0.6)
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("time (s)")


def plot_full(
    records: list[dict],
    tfr_by_subject: dict,
    roi: str,
    path: Path,
    title: str,
) -> None:
    """全段时频图（左：dB 功率；右：逐频 z 分数）。"""
    panels = []
    for record in records:
        power, times = tfr_by_subject[record["display_name"]][roi]
        t, blocked = _block_reduce(np.asarray(power, dtype=float), times, BLOCK_FULL)
        db = _to_db(blocked)
        z = (db - db.mean(axis=1, keepdims=True)) / (
            db.std(axis=1, keepdims=True) + 1e-12
        )
        panels.append((record, t, db, z))
    all_db = np.concatenate([p[2].ravel() for p in panels])
    vmin, vmax = np.percentile(all_db, [1, 99])

    fig, axes = plt.subplots(
        len(panels), 2, figsize=(15, 3.8 * len(panels)), squeeze=False
    )
    for row, (record, t, db, z) in enumerate(panels):
        mesh = axes[row, 0].pcolormesh(
            t, FREQS, db, shading="nearest", cmap="viridis", vmin=vmin, vmax=vmax
        )
        _style_tfr_axis(axes[row, 0])
        axes[row, 0].set_title(
            f"{record['group']} {record['subject_id']}: power (dB re 1 µV²)"
        )
        fig.colorbar(mesh, ax=axes[row, 0], fraction=0.046, pad=0.02, label="dB")

        mesh2 = axes[row, 1].pcolormesh(
            t, FREQS, z, shading="nearest", cmap="RdBu_r", vmin=-2.5, vmax=2.5
        )
        _style_tfr_axis(axes[row, 1])
        axes[row, 1].set_title(
            f"{record['group']} {record['subject_id']}: z-score across time"
        )
        fig.colorbar(mesh2, ax=axes[row, 1], fraction=0.046, pad=0.02, label="z")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_zoom(
    records: list[dict],
    tfr_by_subject: dict,
    roi: str,
    path: Path,
    windows: tuple[tuple[float, float], ...] = ((0.0, 60.0), (60.0, 120.0)),
) -> None:
    """局部时间段放大（默认 0–60 s 与 60–120 s），便于看清瞬时结构。"""
    blocked = {}
    for record in records:
        power, times = tfr_by_subject[record["display_name"]][roi]
        t, reduced = _block_reduce(np.asarray(power, dtype=float), times, BLOCK_ZOOM)
        blocked[record["display_name"]] = (t, _to_db(reduced))
    all_db = np.concatenate([value[1].ravel() for value in blocked.values()])
    vmin, vmax = np.percentile(all_db, [1, 99])

    fig, axes = plt.subplots(
        len(records),
        len(windows),
        figsize=(7.6 * len(windows), 3.8 * len(records)),
        squeeze=False,
    )
    for row, record in enumerate(records):
        t, db = blocked[record["display_name"]]
        for col, (start, stop) in enumerate(windows):
            sel = (t >= start) & (t < stop)
            mesh = axes[row, col].pcolormesh(
                t[sel], FREQS, db[:, sel], shading="nearest",
                cmap="viridis", vmin=vmin, vmax=vmax,
            )
            _style_tfr_axis(axes[row, col])
            axes[row, col].set_title(
                f"{record['group']} {record['subject_id']}: {start:g}–{stop:g} s"
            )
            fig.colorbar(mesh, ax=axes[row, col], fraction=0.046, pad=0.02, label="dB")
    fig.suptitle(f"{roi} ROI TFR zoom (dB re 1 µV²)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_tfr(out_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """读取全部 ``*_tfr.npz``，返回 ``{display: {times, posterior, frontal}}``。"""
    out: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(Path(out_dir).glob("*_tfr.npz")):
        key = path.name.replace("_tfr.npz", "")
        with np.load(path) as data:
            out[key] = {
                "times": data["times"],
                "posterior": data["posterior_power"].astype(float),
                "frontal": data["frontal_power"].astype(float),
            }
    return out


def plot_group(tfr: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    """组水平 TFR：AD、HC 均值与差值（AD − HC），时间轴截到最短被试。"""
    keys = list(tfr)
    groups = {
        "AD": [k for k in keys if k.startswith("AD")],
        "HC": [k for k in keys if k.startswith("HC")],
    }
    rois = ("posterior", "frontal")
    db: dict[str, dict[str, np.ndarray]] = {}
    times_common = None
    for roi in rois:
        per_subject = {}
        for key in keys:
            times = tfr[key]["times"]
            t, blocked = _block_reduce(tfr[key][roi], times, BLOCK_FULL)
            per_subject[key] = _to_db(blocked)
        n_bins = min(array.shape[1] for array in per_subject.values())
        db[roi] = {k: v[:, :n_bins] for k, v in per_subject.items()}
        times_common = t[:n_bins]

    means: dict[str, dict[str, np.ndarray]] = {}
    for roi in rois:
        means[roi] = {
            group: np.mean([db[roi][k] for k in members], axis=0)
            for group, members in groups.items()
            if members
        }
    all_db = np.concatenate([m.ravel() for roi in rois for m in means[roi].values()])
    vmin, vmax = np.percentile(all_db, [1, 99])

    fig, axes = plt.subplots(len(rois), 3, figsize=(15, 7.5), squeeze=False)
    for row, roi in enumerate(rois):
        ad = means[roi].get("AD")
        hc = means[roi].get("HC")
        for col, (matrix, name) in enumerate(((ad, "AD"), (hc, "HC mean"))):
            if matrix is None:
                continue
            mesh = axes[row, col].pcolormesh(
                times_common, FREQS, matrix, shading="nearest",
                cmap="viridis", vmin=vmin, vmax=vmax,
            )
            _style_tfr_axis(axes[row, col])
            axes[row, col].set_title(f"{roi} ROI — {name}")
            fig.colorbar(mesh, ax=axes[row, col], fraction=0.046, pad=0.02, label="dB")
        if ad is not None and hc is not None:
            diff = ad - hc
            limit = float(np.max(np.abs(diff))) or 1.0
            mesh = axes[row, 2].pcolormesh(
                times_common, FREQS, diff, shading="nearest", cmap="RdBu_r",
                vmin=-limit, vmax=limit,
            )
            _style_tfr_axis(axes[row, 2])
            axes[row, 2].set_title(f"{roi} ROI — AD − HC mean")
            fig.colorbar(mesh, ax=axes[row, 2], fraction=0.046, pad=0.02, label="dB")
    fig.suptitle(
        f"Group Morlet TFR (1–45 Hz, first {times_common[-1]:.0f} s; "
        f"AD n={len(groups['AD'])}, HC n={len(groups['HC'])})",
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
    parser.add_argument(
        "--only", type=str, default=None, help="逗号分隔的 display_name / subject_id"
    )
    parser.add_argument(
        "--no-compute", action="store_true", help="不重算，只用已有 npz 画图"
    )
    args = parser.parse_args()

    mne.set_log_level("ERROR")
    out_dir = Path(args.out_dir)
    if not args.no_compute:
        selected = select_subjects(list_subjects(), args.only)
        compute(args.preprocessed_dir, out_dir, subjects=selected)
    tfr = load_tfr(out_dir)
    if tfr:
        plot_group(tfr, out_dir / "fig_group_tfr.png")
        logger.info("组水平 TFR 图已写入 {}", out_dir)


if __name__ == "__main__":
    main()
