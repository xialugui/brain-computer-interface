"""Klepl 等 (2022) 的 EEG 能量景观「吸引子」分析（pMEM 局部极小）。

参考文献：Klepl et al., "Characterising Alzheimer's Disease with EEG-based
Energy Landscape Analysis", IEEE J. Biomed. Health Inform. 2022
（DOI 10.1109/JBHI.2021.3105397；代码 https://github.com/dominikklepl/AD-energy-landscape）。

按原文献/原代码的流程：

1. 选 10 个导联（原文献用熵滤波 + SVM wrapper 自动选；这里因只有 1 例 AD，
   固定用 10 个后部-中央 10–20 导：C3, C4, Cz, P3, P4, Pz, T7, T8, O1, O2）；
2. 分频带：delta 0.5–4、theta 4–8、alpha 8–14、beta 14–30、gamma 30–45
   （原文献 gamma 为 30–100，本数据在 45 Hz 已低通，故截断）、full 0.5–45；
3. Hilbert 包络 → 降采样到 100 Hz → 按 3.5 s 非重叠窗口的均值二值化
   （``<= 窗口均值`` 记 0，``> 均值`` 记 1；对应原代码的 time-varying threshold）；
4. 用 pairwise MEM（pseudo-likelihood）拟合 10 节点状态序列：能量
   ``E(x) = -sum h_i x_i - sum_{i<j} J_ij x_i x_j``；
5. 枚举 2^10 = 1024 个状态，求
   * **局部极小 LM**（能量低于所有 Hamming-1 邻居）——即文献中的吸引子；
   * **GM 与其它 LM 的平均能量差**（mean energy difference）；
   * **basin size 的 SD**（从每个状态最陡下降的终点归属）；
   * **MCMC 模拟落在 GM basin 的时间比例**（20000 步、去掉前 2000 步）。

关于 pMEM：文献用 ±1 的 σ；对 σ=2x−1 变换后，能量函数只差一个常数/
正比例（且 ``J`` 与 ``h`` 重新参数化），因此状态能量序与 LM/basin 不变，
这里直接沿用仓库里 0/1 版本的 L-BFGS 伪似然拟合（与文献的梯度上升是同一
个伪似然目标）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from brain_computer_interface.lixinling.landscape import (
    PairwiseMEM,
    empirical_state_distribution,
    enumerate_states,
    fit_pairwise_mem,
    kl_divergence,
    state_probabilities,
)

# 原文献 preprocess.R 的频带（本数据 45 Hz 以上已低通，gamma 截断）
KLEPL_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 30.0),
    "gamma": (30.0, 45.0),
    "full": (0.5, 45.0),
}

# 10 个后部-中央 10–20 导（替代文献的自动 channel selection）
KLEPL_CHANNELS = ("C3", "C4", "Cz", "P3", "P4", "Pz", "T7", "T8", "O1", "O2")

WINDOW_SECONDS = 3.5
DOWNSAMPLE_HZ = 100.0


def band_envelope(
    data_uv: np.ndarray, sfreq: float, band: tuple[float, float]
) -> np.ndarray:
    """带通后取 Hilbert 包络并按 ``DOWNSAMPLE_HZ`` 抽取；输入 ``(n_ch, n_t)``。"""
    x = np.asarray(data_uv, dtype=float)
    if band is None or (band[0] <= 0.5 and band[1] >= 45.0):
        filtered = x
    else:
        sos = butter(4, [band[0], band[1]], "bandpass", fs=sfreq, output="sos")
        filtered = sosfiltfilt(sos, x, axis=1)
    envelope = np.abs(hilbert(filtered, axis=1))
    step = max(1, int(round(sfreq / DOWNSAMPLE_HZ)))
    return envelope[:, ::step]


def binarize_by_window(envelope: np.ndarray, window_samples: int) -> np.ndarray:
    """Klepl 的 time-varying threshold：按窗口均值二值化（0/1）。

    ``<= 窗口均值`` 记 0，``> 均值`` 记 1；窗口为长度 ``window_samples`` 的非
    重叠窗口（对应原代码 ``ceiling(seq_along(x) / size)``）。返回 ``(n_ch, T)``。
    """
    x = np.asarray(envelope, dtype=float)
    n_ch, n_times = x.shape
    n_windows = n_times // window_samples
    trimmed = x[:, : n_windows * window_samples].reshape(
        n_ch, n_windows, window_samples
    )
    mean = trimmed.mean(axis=2, keepdims=True)
    return (trimmed > mean).reshape(n_ch, n_windows * window_samples)


def _basin_assignment(energies: np.ndarray, n_nodes: int) -> np.ndarray:
    """从每个状态出发做最陡下降（含自身），返回最终落到的状态编号。"""
    n_states = len(energies)
    ids = np.arange(n_states)
    current = ids.copy()
    for _ in range(10 * n_nodes):
        best = current.copy()
        best_energy = energies[current]
        for j in range(n_nodes):
            cand = current ^ (1 << j)
            e = energies[cand]
            better = e < best_energy - 1e-12
            best = np.where(better, cand, best)
            best_energy = np.where(better, e, best_energy)
        if np.array_equal(best, current):
            break
        current = best
    return current


def landscape_features_from_pmem(
    mem: PairwiseMEM,
    *,
    states: np.ndarray | None = None,
    n_mcmc: int = 20000,
    burn_in: int = 2000,
    seed: int = 0,
) -> dict:
    """计算 Klepl 2022 的 4 个能量景观特征（LM、E diff、basin SD、GM 停留）。"""
    n_nodes = mem.n_nodes
    all_states = enumerate_states(n_nodes)
    energies = mem.energies(all_states)
    n_states = len(all_states)
    ids = np.arange(n_states)

    # 局部极小：能量低于所有 Hamming-1 邻居
    neighbour_min = np.full(n_states, np.inf)
    for j in range(n_nodes):
        neighbour_min = np.minimum(neighbour_min, energies[ids ^ (1 << j)])
    local_min_mask = energies < neighbour_min
    lm_ids = ids[local_min_mask]
    gm_id = int(np.argmin(energies))
    n_minima = int(lm_ids.size)

    if n_minima > 1:
        others = lm_ids[lm_ids != gm_id]
        energy_diff = float(np.mean(energies[others] - energies[gm_id]))
    else:
        energy_diff = 0.0

    terminal = _basin_assignment(energies, n_nodes)
    basin_sizes = np.array(
        [(terminal == lm).sum() for lm in lm_ids], dtype=int
    )
    # 原代码在只有一个 LM 时把 basin_sd 设为状态总数
    basin_sd = (
        float(np.std(basin_sizes, ddof=1)) if n_minima > 1 else float(n_states)
    )

    probs = state_probabilities(mem)[1]
    gm_basin_probability = float(probs[terminal == gm_id].sum())

    rng = np.random.default_rng(seed)
    current = int(rng.integers(n_states))
    visited = np.empty(n_mcmc + burn_in, dtype=int)
    for t in range(n_mcmc + burn_in):
        visited[t] = current
        proposal = current ^ (1 << int(rng.integers(n_nodes)))
        delta = energies[proposal] - energies[current]
        if delta > 0:
            if rng.random() < np.exp(-delta):
                current = proposal
        else:
            current = proposal
    visited = visited[burn_in:]
    gm_basin_fraction = float(np.mean(terminal[visited] == gm_id))

    out: dict = {
        "n_minima": n_minima,
        "n_states": int(n_states),
        "energy_gm": float(energies[gm_id]),
        "energy_diff_mean": energy_diff,
        "basin_sd": basin_sd,
        "basin_sizes": basin_sizes.tolist(),
        "gm_basin_fraction_mcmc": gm_basin_fraction,
        "gm_basin_probability": gm_basin_probability,
    }
    if states is not None:
        states = np.asarray(states, dtype=np.uint8)
        empirical = empirical_state_distribution(states)
        marginal = states.mean(axis=0)
        independent = np.prod(
            np.where(all_states == 1, marginal, 1.0 - marginal), axis=1
        )
        d1 = kl_divergence(empirical, independent)
        d2 = kl_divergence(empirical, probs)
        out["fit_r"] = float((d1 - d2) / d1) if d1 > 0 else float("nan")
        out["fit_prediction_accuracy"] = float(mem.prediction_accuracy(states))
        out["n_samples"] = int(states.shape[0])
    return out


def analyse_subject(
    raw,
    *,
    channels: tuple[str, ...] = KLEPL_CHANNELS,
    window_seconds: float = WINDOW_SECONDS,
    bands: dict[str, tuple[float, float]] = KLEPL_BANDS,
    seed: int = 0,
) -> dict:
    """对一名被试计算 6 个频带的 Klepl 式吸引子特征。"""
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data(picks=list(channels)) * 1e6  # µV
    step = max(1, int(round(sfreq / DOWNSAMPLE_HZ)))
    sfreq_ds = sfreq / step
    window_samples = int(round(window_seconds * sfreq_ds))

    result: dict[str, dict] = {}
    for band, limits in bands.items():
        envelope = band_envelope(data, sfreq, limits)
        states = binarize_by_window(envelope, window_samples)  # (n_ch, T) 0/1
        states_t = states.T.astype(np.uint8)
        mem = fit_pairwise_mem(states_t, tuple(channels), l2=0.0)
        features = landscape_features_from_pmem(mem, states=states_t, seed=seed)
        features["window_seconds"] = window_seconds
        features["downsample_hz"] = sfreq_ds
        result[band] = features
    return result
