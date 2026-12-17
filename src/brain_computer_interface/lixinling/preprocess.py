"""静息态 EEG 预处理：从 CURRY 原始数据到可分析的 ``mne.io.Raw``。

固定约定（来自采集记录）：

* 62 导 EEG + 2 导 EOG（VEO、HEO）+ 1 导 Trigger；
* 在线参考 FCz、地线 AFz；FCz 不在 62 导列表里，所以记录本身以 FCz 为参考；
* 睁眼静息，1000 Hz 采样。

处理顺序：去掉 Trigger 与 VEO/HEO → 50/100/150/200 Hz 陷波 → 降采样到
500 Hz → 0.5–45 Hz 带通 → 坏导检测与插值 → ICA 去眼电 → 平均参考。

关于眼电：本数据里 VEO/HEO 两导幅度在 2–3 mV、高通后仍有约 200 µV，且与
Fp1/Fp2 的相关约为 0，判定为噪声通道，**不能用来定位眼电**。所以 ICA 的眼电
成分改用额极导联 ``Fp1``、``Fp2`` 作 proxy：取与 proxy 的滤波后相关绝对值
超过 ``ICA_EOG_CORRELATION``（默认 0.7）的成分。实测两名被试的 IC0 与
Fp1/Fp2 的相关为 0.85–0.98（额极载荷最大，是眨眼成分）；阈值 0.7 不会误伤
后部 alpha 等神经成分。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mne
import numpy as np

from brain_computer_interface.lixinling.curry import read_curry, to_mne_raw
from brain_computer_interface.lixinling.dataset import RestingSubject

TARGET_SFREQ = 500.0
LINE_FREQ = 50.0
NOTCH_FREQS = (50.0, 100.0, 150.0, 200.0)
LOW_FREQ = 0.5
HIGH_FREQ = 45.0

# 本数据里这两导眼电是噪声（见模块 docstring），预处理时直接丢弃
EOG_CHANNELS = ("VEO", "HEO")
# ICA 眼电成分的代理导联与相关阈值（|corr| > 阈值则排除）
OCULAR_PROXY_CHANNELS = ("Fp1", "Fp2")
ICA_EOG_CORRELATION = 0.7

# 频带定义：与本项目其它分析保持一致的常用边界
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
# 后部导联：alpha 与慢波最常用于 AD 比较的导联组
POSTERIOR_CHANNELS = ("O1", "O2", "Oz", "P3", "P4", "Pz")


@dataclass
class PreprocessResult:
    """预处理结果与诊断信息。"""

    raw: mne.io.Raw
    bad_channels: list[str] = field(default_factory=list)
    ica_excluded: list[int] = field(default_factory=list)
    dropped_channels: list[str] = field(default_factory=list)


def load_resting(subject: RestingSubject) -> mne.io.RawArray:
    """读取一名被试的静息态记录并转成 MNE ``RawArray``（单位 V）。"""
    recording = read_curry(subject.source_path, subject.resting_stem)
    return to_mne_raw(recording)


def _robust_z(values: np.ndarray) -> np.ndarray:
    """中位数 / MAD 定义的稳健 z 分数。"""
    median = np.median(values)
    mad = np.median(np.abs(values - median)) * 1.4826
    return (values - median) / (mad + 1e-12)


def detect_bad_channels(
    raw: mne.io.BaseRaw,
    *,
    z_amplitude: float = 4.0,
    flat_std_uv: float = 0.5,
    min_top_correlation: float = 0.2,
) -> list[str]:
    """检测坏导：只用“绝对异常”的判据，不用相对 z 的下尾。

    本数据在线参考为 FCz，FC1/FC2/Fz/Cz 等靠近参考的导联幅度天然偏低；
    若按“幅度低”或“相关偏低”的相对 z 分数判坏，会把这些正常导联误伤。
    所以只用三条：
    1. 高幅噪声：log(标准差) 的稳健 z 分数 > ``z_amplitude``（单侧）；
    2. 平坦导联：标准差 < ``flat_std_uv`` µV；
    3. 完全失联：与最相关的 5 个其它导的平均相关 < ``min_top_correlation``。
    """
    eeg_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[i] for i in eeg_idx]
    data = raw.get_data(picks=eeg_idx) * 1e6  # µV

    std = data.std(axis=1)
    z_amp = _robust_z(np.log(std + 1e-12))
    bad = {names[i] for i in np.nonzero(z_amp > z_amplitude)[0]}
    bad |= {names[i] for i in np.nonzero(std < flat_std_uv)[0]}

    # 抽稀到约 125 Hz 再算相关：稳定且省时间
    step = max(1, int(round(raw.info["sfreq"] / 125.0)))
    x = data[:, ::step]
    x = x - x.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(x))
    np.fill_diagonal(corr, 0.0)
    k = min(5, len(names) - 1)
    top_corr = np.sort(corr, axis=1)[:, -k:].mean(axis=1)
    bad |= {names[i] for i in np.nonzero(top_corr < min_top_correlation)[0]}
    return [name for name in names if name in bad]


def preprocess_resting(
    raw: mne.io.BaseRaw,
    *,
    apply_ica: bool = True,
    ica_components: int = 30,
    random_state: int = 0,
    verbose: bool | str | int | None = False,
) -> PreprocessResult:
    """静息态标准预处理，返回清洗后的 ``Raw`` 与诊断信息。

    Parameters
    ----------
    raw : mne.io.BaseRaw
        :func:`load_resting` 的输出（1000 Hz，含 Trigger 与 EOG）。
    apply_ica : bool
        是否做 ICA 去眼电；关闭时跳过 ICA 步骤（调参/调试用）。
    ica_components : int
        ICA 主成分数。
    random_state : int
        FastICA 的随机种子。
    """
    raw = raw.copy()
    dropped = [
        raw.ch_names[i] for i in mne.pick_types(raw.info, stim=True)
    ] + [name for name in EOG_CHANNELS if name in raw.ch_names]
    if dropped:
        raw.drop_channels(dropped)

    raw.notch_filter(
        freqs=list(NOTCH_FREQS), notch_widths=2.0, picks="data", verbose=verbose
    )
    raw.resample(TARGET_SFREQ, verbose=verbose)
    raw.filter(LOW_FREQ, HIGH_FREQ, picks="data", verbose=verbose)

    bad_channels = detect_bad_channels(raw)
    if bad_channels:
        raw.info["bads"] = list(bad_channels)
        raw.interpolate_bads(reset_bads=True, verbose=verbose)

    ica_excluded: list[int] = []
    if apply_ica:
        ica_raw = raw.copy().filter(1.0, None, picks="eeg", verbose=verbose)
        ica = mne.preprocessing.ICA(
            n_components=ica_components,
            rng=random_state,
            method="fastica",
            max_iter="auto",
        )
        ica.fit(ica_raw, picks="eeg", verbose=verbose)
        proxy = [name for name in OCULAR_PROXY_CHANNELS if name in raw.ch_names]
        if proxy:
            eog_indices, _ = ica.find_bads_eog(
                raw,
                ch_name=proxy,
                threshold=ICA_EOG_CORRELATION,
                measure="correlation",
                verbose=verbose,
            )
            ica.exclude = [int(i) for i in eog_indices]
            ica_excluded = [int(i) for i in eog_indices]
        raw = ica.apply(raw, verbose=verbose)

    raw.set_eeg_reference("average", projection=False, verbose=verbose)
    return PreprocessResult(
        raw=raw,
        bad_channels=bad_channels,
        ica_excluded=ica_excluded,
        dropped_channels=dropped,
    )
