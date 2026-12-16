"""L1 传统 EEG 特征：频谱（含 1/f）、wPLI 连接/图论与复杂性。

输入都是预处理后的 ``mne.io.Raw``（62 导 EEG、500 Hz、平均参考）。返回值尽量
用 numpy / Python 原生类型，方便直接写 JSON 或 CSV。

三个特征族：

* **频谱**：Welch PSD、5 个频带绝对/相对功率、theta/alpha 等比值、后部导联
  IAF 与 1/f 指数（2–40 Hz 的 log-log 线性拟合）；
* **连接**：分频带 wPLI（weighted phase-lag index）矩阵，固定密度阈值化后
  的图论指标（聚类、全局效率、特征路径长度、模块度、小世界性 σ）；
* **复杂性**：permutation entropy、Lempel-Ziv（LZ76）、sample entropy、DFA
  指数，以及后部 ROI 的多尺度熵（MSE）曲线。
"""

from __future__ import annotations

from math import factorial

import mne
import numpy as np
from scipy.signal import butter, detrend as scipy_detrend, hilbert, sosfiltfilt
from scipy.spatial import cKDTree

from brain_computer_interface.lixinling.landscape import REGIONS
from brain_computer_interface.lixinling.preprocess import BANDS, POSTERIOR_CHANNELS
from brain_computer_interface.lixinling.qc import welch_psd

# 连接分析用的频带（gamma 信噪比差，先不做）
CONNECTIVITY_BANDS = ("delta", "theta", "alpha", "beta")
GRAPH_DENSITY = 0.20

# 10–20 标准 20 导：LZC 与 sample entropy 计算量较大，只在这 20 导上做
TEN_TWENTY_CHANNELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "Oz",
)


# ------------------------------------------------------------------------- 频谱


def channel_psd(
    raw: mne.io.BaseRaw, *, nperseg_s: float = 2.0, nfft_s: float = 4.0
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """每导的 Welch PSD，返回 ``(freqs, psd[n_ch, n_freq], ch_names)``（µV²/Hz）。"""
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[i] for i in picks]
    data = raw.get_data(picks=picks) * 1e6
    freqs, psd = welch_psd(
        data, float(raw.info["sfreq"]), nperseg_s=nperseg_s, nfft_s=nfft_s
    )
    return freqs, psd, names


def band_power(
    freqs: np.ndarray, psd: np.ndarray, bands: dict[str, tuple[float, float]] = BANDS
) -> dict[str, np.ndarray]:
    """把 PSD 在各自频带上积分，返回 ``{band: (n_ch,)}``（µV²）。"""
    df = float(freqs[1] - freqs[0])
    out: dict[str, np.ndarray] = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        out[name] = psd[:, mask].sum(axis=1) * df
    return out


def relative_band_power(
    powers: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """各频带功率除以频带总功率。"""
    total = np.sum(list(powers.values()), axis=0)
    return {name: values / np.maximum(total, 1e-30) for name, values in powers.items()}


def band_ratios(powers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """常用的频带功率比（逐导）。"""
    delta = powers["delta"]
    theta = powers["theta"]
    alpha = powers["alpha"]
    beta = powers["beta"]
    return {
        "theta_alpha": theta / np.maximum(alpha, 1e-30),
        "theta_beta": theta / np.maximum(beta, 1e-30),
        "delta_alpha": delta / np.maximum(alpha, 1e-30),
        "(delta+theta)/(alpha+beta)": (delta + theta) / np.maximum(alpha + beta, 1e-30),
    }


def aperiodic_exponent(
    freqs: np.ndarray, psd: np.ndarray, *, fmin: float = 2.0, fmax: float = 40.0
) -> tuple[np.ndarray, np.ndarray]:
    """对 ``log10(PSD) ~ log10(f)`` 做线性拟合，返回 ``(exponent, offset)``。

    因为 PSD ∝ 1/f^exponent，所以 exponent = -slope。本实现是简化的 1/f 斜率
    （没用 specparam 分离振荡峰），只用于粗略比较。
    """
    mask = (freqs >= fmin) & (freqs <= fmax)
    x = np.log10(freqs[mask])
    y = np.log10(psd[:, mask] + 1e-30)
    x_centered = x - x.mean()
    slope = (y - y.mean(axis=1, keepdims=True)) @ x_centered / float(
        x_centered @ x_centered
    )
    offset = y.mean(axis=1) - slope * x.mean()
    return -slope, offset


def iaf_summary(
    freqs: np.ndarray,
    psd: np.ndarray,
    ch_names: list[str],
    channels: tuple[str, ...] = POSTERIOR_CHANNELS,
) -> dict:
    """后部 ROI 平均 PSD 的 alpha 峰频（8–13 Hz）与峰突出度。"""
    idx = [ch_names.index(ch) for ch in channels if ch in ch_names]
    mean_psd = psd[idx].mean(axis=0)
    sel = (freqs >= 8.0) & (freqs <= 13.0)
    peak = float(freqs[sel][np.argmax(mean_psd[sel])])
    peak_height = float(mean_psd[sel].max())
    median = float(np.median(mean_psd[sel])) + 1e-30
    return {"iaf_hz": peak, "iaf_prominence": peak_height / median}


def region_mean(
    values: np.ndarray,
    ch_names: list[str],
    regions: dict[str, tuple[str, ...]] = REGIONS,
) -> dict[str, float]:
    """把逐导的一维数组按脑区求平均。"""
    array = np.asarray(values, dtype=float)
    out: dict[str, float] = {}
    for region, channels in regions.items():
        idx = [ch_names.index(ch) for ch in channels if ch in ch_names]
        out[region] = float(array[idx].mean())
    return out


# --------------------------------------------------------------------- 功能连接


def wpli_connectivity(raw: mne.io.BaseRaw, band: tuple[float, float]) -> np.ndarray:
    """计算 62 导 EEG 在某一频带上的 wPLI 矩阵，形状 ``(n_ch, n_ch)``。

    ``wPLI = |mean Im(z_i conj(z_j))| / mean |Im(z_i conj(z_j))|``，其中 z 是
    带通滤波后的 Hilbert 解析信号。为省时间/内存，对解析信号做抽取，Nyquist
    保持在 4 倍频带上限之上。
    """
    sfreq = float(raw.info["sfreq"])
    lo, hi = band
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    data = raw.get_data(picks=picks)
    sos = butter(4, [lo, hi], "bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, data, axis=1)
    analytic = hilbert(filtered, axis=1)
    del filtered

    decim = max(1, int(sfreq // (4.0 * hi)))
    a = np.ascontiguousarray(analytic.real[:, ::decim])
    b = np.ascontiguousarray(analytic.imag[:, ::decim])
    del analytic

    n_ch, n_t = a.shape
    mean_im = (b @ a.T - a @ b.T) / n_t
    abs_mean = np.empty((n_ch, n_ch), dtype=float)
    for i in range(n_ch):
        im = b[i][None, :] * a - a[i][None, :] * b
        abs_mean[i] = np.abs(im).mean(axis=1)
    wpli = np.abs(mean_im) / np.maximum(abs_mean, 1e-12)
    wpli = 0.5 * (wpli + wpli.T)
    np.fill_diagonal(wpli, 0.0)
    return np.clip(wpli, 0.0, 1.0)


def region_connectivity_summary(
    matrix: np.ndarray,
    ch_names: list[str],
    regions: dict[str, tuple[str, ...]] = REGIONS,
) -> dict:
    """区域内平均连接、全体平均连接，以及各脑区到其它区域的连接强度。"""
    idx = {
        region: [ch_names.index(ch) for ch in channels if ch in ch_names]
        for region, channels in regions.items()
    }
    all_index = np.arange(len(ch_names))
    within = {}
    to_others = {}
    for region, ii in idx.items():
        sub = matrix[np.ix_(ii, ii)]
        n = len(ii)
        within[region] = float(sub[~np.eye(n, dtype=bool)].mean()) if n > 1 else float("nan")
        other = np.setdiff1d(all_index, ii)
        to_others[region] = float(matrix[np.ix_(ii, other)].mean()) if len(other) else float("nan")
    iu = np.triu_indices(len(ch_names), 1)
    return {
        "mean_all": float(matrix[iu].mean()),
        "within": within,
        "to_other_regions": to_others,
    }


def graph_metrics_from_weights(
    weights: np.ndarray,
    *,
    density: float = GRAPH_DENSITY,
    n_random: int = 20,
    seed: int = 0,
) -> dict:
    """固定密度阈值化后计算图论指标，并用度保持随机网络做归一化。

    只用无权的二值图：在全部 ``n(n-1)/2`` 条边中保留 wPLI 最大的
    ``round(density * n_edges)`` 条。随机网络用 ``double_edge_swap`` 生成。
    """
    import networkx as nx

    n = weights.shape[0]
    iu = np.triu_indices(n, 1)
    edge_weights = weights[iu]
    n_edges = int(round(density * edge_weights.size))
    selected = np.argsort(-edge_weights)[:n_edges]

    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(
        zip(iu[0][selected].tolist(), iu[1][selected].tolist())
    )

    clustering = float(nx.average_clustering(graph))
    efficiency = float(nx.global_efficiency(graph))
    largest = max(nx.connected_components(graph), key=len)
    sub = graph.subgraph(largest)
    path_length = (
        float(nx.average_shortest_path_length(sub))
        if sub.number_of_nodes() > 1
        else float("nan")
    )
    communities = nx.community.louvain_communities(graph, weight=None, seed=seed)
    modularity = float(nx.community.modularity(graph, communities))

    rng = np.random.default_rng(seed)
    rand_cluster, rand_path = [], []
    for _ in range(n_random):
        shuffled = graph.copy()
        nswap = min(10 * graph.number_of_edges(), 5000)
        try:
            nx.double_edge_swap(
                shuffled,
                nswap=nswap,
                max_tries=100 * nswap,
                seed=int(rng.integers(1 << 30)),
            )
        except nx.NetworkXError:
            continue
        rand_cluster.append(nx.average_clustering(shuffled))
        sub_rand = shuffled.subgraph(max(nx.connected_components(shuffled), key=len))
        if sub_rand.number_of_nodes() > 1:
            rand_path.append(nx.average_shortest_path_length(sub_rand))
    c_rand = float(np.nanmean(rand_cluster)) if rand_cluster else float("nan")
    l_rand = float(np.nanmean(rand_path)) if rand_path else float("nan")
    c_norm = clustering / c_rand if c_rand else float("nan")
    l_norm = path_length / l_rand if l_rand else float("nan")
    sigma = c_norm / l_norm if l_norm else float("nan")

    return {
        "density": float(density),
        "n_edges": int(n_edges),
        "clustering": clustering,
        "path_length": path_length,
        "global_efficiency": efficiency,
        "modularity": modularity,
        "clustering_norm": float(c_norm),
        "path_length_norm": float(l_norm),
        "small_world_sigma": float(sigma),
    }


# ------------------------------------------------------------------------- 复杂性


def permutation_entropy(
    x: np.ndarray, *, order: int = 4, delay: int = 1, normalize: bool = True
) -> float:
    """排列熵（Bandt & Pompe 2002），默认 order=4、delay=1；归一到 [0, 1]。"""
    x = np.asarray(x, dtype=float)
    width = (order - 1) * delay + 1
    if x.size < width:
        return float("nan")
    windows = np.lib.stride_tricks.sliding_window_view(x, width)[:, ::delay]
    ranks = np.argsort(windows, axis=1, kind="stable")
    codes = ranks @ (order ** np.arange(order))
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    entropy = float(-(p * np.log(p)).sum())
    return entropy / np.log(factorial(order)) if normalize else entropy


def lempel_ziv_complexity(x: np.ndarray, *, normalize: bool = True) -> float:
    """LZ76 复杂度（Kaspar & Schuster 1987）：中位数二值化后统计短语数。"""
    sequence = np.asarray(x, dtype=float)
    if sequence.size < 2:
        return float("nan")
    bits = (sequence > np.median(sequence)).astype(np.uint8)
    n = bits.size
    c = 1
    l = 1
    i = 0
    k = 1
    k_max = 1
    while True:
        if l + k > n:
            c += 1
            break
        if bits[i + k - 1] == bits[l + k - 1]:
            k += 1
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    if normalize:
        return float(c / (n / np.log2(n)))
    return float(c)


def sample_entropy(x: np.ndarray, *, m: int = 2, r_factor: float = 0.2) -> float:
    """样本熵（Richman & Moorman 2000），容差 ``r = r_factor × SD``。"""
    x = np.asarray(x, dtype=float)
    if x.size < m + 3:
        return float("nan")
    r = r_factor * float(x.std())
    if r <= 0:
        return float("nan")
    templates_m = np.lib.stride_tricks.sliding_window_view(x, m)
    templates_m1 = np.lib.stride_tricks.sliding_window_view(x, m + 1)
    b = len(cKDTree(templates_m).query_pairs(r, p=np.inf, output_type="ndarray"))
    a = len(cKDTree(templates_m1).query_pairs(r, p=np.inf, output_type="ndarray"))
    if a == 0 or b == 0:
        return float("nan")
    return float(-np.log(a / b))


def dfa_exponent(
    x: np.ndarray, *, scale_min: int = 4, scale_max: int = 256, n_scales: int = 20
) -> float:
    """去趋势波动分析（DFA）的标度指数。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8 * scale_min:
        return float("nan")
    scale_max = int(min(scale_max, n // 4))
    y = np.cumsum(x - x.mean())
    scales = np.unique(
        np.round(np.geomspace(scale_min, scale_max, n_scales)).astype(int)
    )
    used: list[int] = []
    fluct: list[float] = []
    for scale in scales:
        n_win = n // scale
        if n_win < 2:
            continue
        segments = y[: n_win * scale].reshape(n_win, scale)
        resid = scipy_detrend(segments, axis=1, type="linear")
        used.append(int(scale))
        fluct.append(float(np.sqrt(np.mean(resid ** 2))))
    if len(used) < 3:
        return float("nan")
    slope = np.polyfit(np.log(used), np.log(np.maximum(fluct, 1e-30)), 1)[0]
    return float(slope)


def multiscale_entropy(
    x: np.ndarray,
    *,
    scales: tuple[int, ...] = tuple(range(1, 11)),
    m: int = 2,
    r_factor: float = 0.2,
    epoch_seconds: float = 10.0,
    sfreq: float = 500.0,
) -> np.ndarray:
    """多尺度熵：每个尺度先做粗粒化（相邻 ``scale`` 点取平均），再按 epoch
    计算 sample entropy 并平均。返回与 ``scales`` 同长的数组。"""
    x = np.asarray(x, dtype=float)
    epoch_len = int(round(epoch_seconds * sfreq))
    n_epochs = x.size // epoch_len
    if n_epochs < 1:
        epoch_len = x.size
        n_epochs = 1
    out = np.full(len(scales), np.nan, dtype=float)
    for si, scale in enumerate(scales):
        values: list[float] = []
        for epoch in range(n_epochs):
            seg = x[epoch * epoch_len:(epoch + 1) * epoch_len]
            usable = (seg.size // scale) * scale
            if usable < 10 * m:
                continue
            coarse = seg[:usable].reshape(-1, scale).mean(axis=1)
            values.append(sample_entropy(coarse, m=m, r_factor=r_factor))
        if values:
            out[si] = float(np.nanmean(values))
    return out
