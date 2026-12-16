"""静息态 QC 指标：频谱、工频噪声与 IAF。

所有函数都把 EEG 数据换算到 µV 再计算，返回值是可直接写 JSON 的普通类型。
"""

from __future__ import annotations

import mne
import numpy as np
from scipy.signal import welch

from brain_computer_interface.lixinling.preprocess import (
    BANDS,
    LINE_FREQ,
    POSTERIOR_CHANNELS,
)


def welch_psd(
    data: np.ndarray,
    sfreq: float,
    *,
    nperseg_s: float = 2.0,
    nfft_s: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """对 ``(n_ch, n_times)`` 数据做 Welch PSD（返回 freqs 与 µV²/Hz）。"""
    nperseg = int(round(nperseg_s * sfreq))
    nfft = int(round(nfft_s * sfreq))
    freqs, psd = welch(
        data,
        fs=sfreq,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=nfft,
        axis=-1,
        detrend="constant",
    )
    return freqs, psd


def spectral_summary(
    raw: mne.io.BaseRaw, channels: tuple[str, ...] = POSTERIOR_CHANNELS
) -> dict:
    """后部导联组的频带功率、相对功率、theta/alpha 与 IAF。"""
    names = [ch for ch in channels if ch in raw.ch_names]
    picks = [raw.ch_names.index(ch) for ch in names]
    data = raw.get_data(picks=picks) * 1e6  # µV
    freqs, psd = welch_psd(data, raw.info["sfreq"])
    mean_psd = psd.mean(axis=0)  # µV²/Hz
    df = freqs[1] - freqs[0]

    power = {
        name: float(mean_psd[(freqs >= lo) & (freqs < hi)].sum() * df)
        for name, (lo, hi) in BANDS.items()
    }
    total = sum(power.values())
    relative = {name: value / total for name, value in power.items()}

    alpha_sel = (freqs >= 8) & (freqs <= 13)
    peak_freq = float(freqs[alpha_sel][np.argmax(mean_psd[alpha_sel])])
    peak_height = float(mean_psd[alpha_sel].max())
    alpha_median = float(np.median(mean_psd[alpha_sel])) + 1e-30

    return {
        "channels": names,
        "band_power_uv2": power,
        "band_relative": relative,
        "theta_alpha_ratio": float(power["theta"] / max(power["alpha"], 1e-30)),
        "iaf_hz": peak_freq,
        "iaf_prominence": peak_height / alpha_median,
    }


def line_noise_ratios(
    raw: mne.io.BaseRaw, *, freq: float = LINE_FREQ, half_width: float = 1.0
) -> dict[str, float]:
    """每导工频峰值与邻近频带中位数之比，用来拍坏导和确认陷波效果。"""
    eeg_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[i] for i in eeg_idx]
    data = raw.get_data(picks=eeg_idx) * 1e6
    freqs, psd = welch_psd(data, raw.info["sfreq"])
    peak = (freqs >= freq - half_width) & (freqs <= freq + half_width)
    ref = (freqs >= freq - 5) & (freqs <= freq + 5) & ~peak
    ratio = psd[:, peak].mean(axis=1) / (np.median(psd[:, ref], axis=1) + 1e-30)
    return {name: float(value) for name, value in zip(names, ratio)}


def amplitude_summary(raw: mne.io.BaseRaw) -> dict:
    """EEG 导联的振幅概况（µV），用于记录原始数据的量级。"""
    eeg_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
    data = raw.get_data(picks=eeg_idx) * 1e6
    mean = data.mean(axis=1)
    std = data.std(axis=1)
    return {
        "n_eeg": int(len(eeg_idx)),
        "n_samples": int(raw.n_times),
        "duration_s": float(raw.n_times / raw.info["sfreq"]),
        "sfreq_hz": float(raw.info["sfreq"]),
        "dc_offset_uv": {"min": float(mean.min()), "max": float(mean.max())},
        "std_uv": {
            "min": float(std.min()),
            "median": float(np.median(std)),
            "max": float(std.max()),
        },
    }
