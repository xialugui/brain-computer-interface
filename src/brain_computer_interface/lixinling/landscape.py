"""L2：数据级能量景观（pairwise maximum entropy model）分析。

流程：

1. 对预处理后的静息态 EEG 做 theta（4–8 Hz）与 alpha（8–13 Hz）带通，取
   Hilbert 包络，再按四个脑区（frontal / central / temporal / posterior）
   对导联求平均；
2. 按 ``bin_seconds``（默认 250 ms）分箱，得到 8 个节点（4 区 × 2 频带）的
   包络序列；用参考集（HC）每个节点的中位数做二值化，得到 0/1 状态序列；
3. 用伪似然 + L2 拟合 pairwise MEM：
   ``E(x) = -sum_i h_i x_i - sum_{i<j} J_ij x_i x_j``，``P(x) ∝ exp(-E(x))``；
4. 枚举 2^8 = 256 个状态做最陡下降，得到局部极小（吸引子）、吸引域大小，以及
   吸引子之间的最小最大路径（势垒 / saddle 水平）；
5. 把实际状态序列映射到吸引域，统计占用率、dwell time 与转移；
6. 用文献里已知的 AD 脑电异常模式（theta 额/颞升高 + 后部 alpha 降低）作为
   先验，检查该模式在状态空间中的占比与是否构成吸引子。

注意：pairwise MEM 是最大熵意义下的有效模型，能量是数学构造而不是脑的物理
能量；“吸引子”是 8 维粗粒化状态空间里的局部极小，解释要克制。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import mne
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, hilbert, sosfiltfilt

# 脑区 → 导联（覆盖全部 62 导，互不重叠）
REGIONS: dict[str, tuple[str, ...]] = {
    "frontal": (
        "Fp1", "Fp2", "Fpz", "F3", "F4", "Fz", "F1", "F2",
        "AF3", "AF4", "AF7", "AF8", "F5", "F6", "F7", "F8",
    ),
    "central": (
        "C3", "C4", "Cz", "C1", "C2", "C5", "C6",
        "FC1", "FC2", "FC3", "FC4", "FC5", "FC6",
        "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz",
    ),
    "temporal": ("T7", "T8", "FT7", "FT8", "TP7", "TP8", "TP9", "TP10"),
    "posterior": (
        "P3", "P4", "Pz", "P1", "P2", "P5", "P6", "P7", "P8",
        "PO3", "PO4", "PO7", "PO8", "POz", "O1", "O2", "Oz", "Iz",
    ),
}

# 只取与 AD 最相关的两个频带：theta 与 alpha
NODE_BANDS: dict[str, tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
}

# 先验的 AD 异常模式（文献：theta 额/颞升高、后部 alpha 降低）
PRIOR_AD_TEMPLATE: dict[str, int] = {
    "frontal_theta": 1,
    "temporal_theta": 1,
    "posterior_alpha": 0,
}

DEFAULT_BIN_SECONDS = 0.25


def node_names() -> tuple[str, ...]:
    """固定的 8 个节点名：theta 四区在前，alpha 四区在后。"""
    return tuple(f"{region}_{band}" for band in NODE_BANDS for region in REGIONS)


@dataclass(frozen=True)
class NodeEnvelopes:
    """按脑区与频带平均、分箱后的包络。

    Attributes
    ----------
    node_names : tuple[str, ...]
        8 个节点名。
    values : numpy.ndarray
        ``(n_bins, n_nodes)`` 的包络均值，单位 µV。
    bin_seconds : float
        每个时间箱的长度（秒）。
    """

    node_names: tuple[str, ...]
    values: np.ndarray
    bin_seconds: float


def compute_node_envelopes(
    raw: mne.io.BaseRaw, *, bin_seconds: float = DEFAULT_BIN_SECONDS
) -> NodeEnvelopes:
    """计算每个节点（脑区 × 频带）的 Hilbert 包络并按时间箱平均。"""
    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    data = raw.get_data(picks="eeg") * 1e6  # µV

    columns: list[np.ndarray] = []
    for band, (lo, hi) in NODE_BANDS.items():
        sos = butter(4, [lo, hi], "bandpass", fs=sfreq, output="sos")
        filtered = sosfiltfilt(sos, data, axis=1)
        envelope = np.abs(hilbert(filtered, axis=1))
        del filtered
        for region, channels in REGIONS.items():
            idx = [ch_names.index(ch) for ch in channels if ch in ch_names]
            columns.append(envelope[idx].mean(axis=0))
    values = np.stack(columns, axis=1)  # (n_times, n_nodes)

    step = int(round(bin_seconds * sfreq))
    n_bins = values.shape[0] // step
    binned = values[: n_bins * step].reshape(n_bins, step, -1).mean(axis=1)
    return NodeEnvelopes(
        node_names=node_names(), values=binned, bin_seconds=bin_seconds
    )


def median_thresholds(envelopes: NodeEnvelopes) -> np.ndarray:
    """每个节点在参考集上的中位数阈值（形状 ``(n_nodes,)``）。"""
    return np.median(envelopes.values, axis=0)


def binarize(envelopes: NodeEnvelopes, thresholds: np.ndarray) -> np.ndarray:
    """按阈值把包络二值化成 ``(n_bins, n_nodes)`` 的 0/1 数组。"""
    return (envelopes.values > np.asarray(thresholds)[None, :]).astype(np.uint8)


# --------------------------------------------------------------------- pairwise MEM


@dataclass(frozen=True)
class PairwiseMEM:
    """拟合好的 pairwise maximum entropy model。

    ``E(x) = -sum_i h_i x_i - sum_{i<j} J_ij x_i x_j``，``P(x) = exp(-E)/Z``。
    """

    node_names: tuple[str, ...]
    h: np.ndarray
    J: np.ndarray
    l2: float
    converged: bool

    @property
    def n_nodes(self) -> int:
        return len(self.h)

    def energies(self, states: np.ndarray) -> np.ndarray:
        """计算一批状态的绝对能量，参数字典化后可批量算。"""
        x = np.asarray(states, dtype=float)
        return -(x @ self.h + 0.5 * np.sum((x @ self.J) * x, axis=1))

    def conditional_logits(self, states: np.ndarray) -> np.ndarray:
        """每个节点在给定其它节点时的条件 logit，形状同 ``states``。"""
        x = np.asarray(states, dtype=float)
        return self.h[None, :] + x @ self.J

    def pseudo_log_likelihood(self, states: np.ndarray) -> float:
        """逐样本、逐节点的伪对数似然平均值。"""
        x = np.asarray(states, dtype=float)
        a = self.conditional_logits(x)
        ll = np.where(x == 1, -np.logaddexp(0.0, -a), -np.logaddexp(0.0, a))
        return float(ll.mean())

    def prediction_accuracy(self, states: np.ndarray) -> float:
        """给定其它节点预测 ``x_i`` 的准确率（0.5 为阈值）。"""
        x = np.asarray(states, dtype=float)
        p = 1.0 / (1.0 + np.exp(-self.conditional_logits(x)))
        return float(((p >= 0.5) == (x == 1)).mean())


def _unpack_params(params: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """把一维参数向量拆成 ``h`` 与对称、零对角的 ``J``。"""
    h = params[:n_nodes]
    upper = np.triu_indices(n_nodes, 1)
    J = np.zeros((n_nodes, n_nodes))
    J[upper] = params[n_nodes:]
    return h, J + J.T


def _nll_and_grad(
    params: np.ndarray, states: np.ndarray, l2: float
) -> tuple[float, np.ndarray]:
    """负伪对数似然 + L2 惩罚，以及它对参数的梯度。"""
    n_nodes = states.shape[1]
    h, J = _unpack_params(params, n_nodes)
    a = h[None, :] + states @ J
    ll = np.where(states == 1, -np.logaddexp(0.0, -a), -np.logaddexp(0.0, a))
    upper = np.triu_indices(n_nodes, 1)
    loss = -float(ll.sum()) + l2 * float((J[upper] ** 2).sum())

    p = 1.0 / (1.0 + np.exp(-a))
    diff = p - states  # (T, N)
    grad_h = diff.sum(axis=0)
    grad_J = diff.T @ states
    grad_J = grad_J + grad_J.T
    grad = np.concatenate([grad_h, grad_J[upper] + 2.0 * l2 * J[upper]])
    return loss, grad


def fit_pairwise_mem(
    states: np.ndarray,
    node_names: tuple[str, ...] | None = None,
    *,
    l2: float = 0.01,
) -> PairwiseMEM:
    """用伪似然（L-BFGS-B）拟合 pairwise MEM。

    Parameters
    ----------
    states : numpy.ndarray
        ``(n_bins, n_nodes)`` 的 0/1 状态序列。
    node_names : tuple[str, ...] | None
        节点名，缺省用 :func:`node_names`。
    l2 : float
        对 ``J`` 的 L2 惩罚系数（``h`` 不惩罚）。
    """
    states = np.asarray(states, dtype=float)
    n_nodes = states.shape[1]
    marginal = np.clip(states.mean(axis=0), 1e-4, 1.0 - 1e-4)
    x0 = np.concatenate(
        [np.log(marginal / (1.0 - marginal)), np.zeros(n_nodes * (n_nodes - 1) // 2)]
    )
    result = minimize(
        _nll_and_grad,
        x0,
        args=(states, l2),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
    )
    h, J = _unpack_params(result.x, n_nodes)
    names = tuple(node_names) if node_names is not None else node_names_default(n_nodes)
    return PairwiseMEM(
        node_names=names, h=h, J=J, l2=float(l2), converged=bool(result.success)
    )


def node_names_default(n_nodes: int) -> tuple[str, ...]:
    """缺省节点名：优先用 :func:`node_names`，维度不一致时退回 ``node_0...``。"""
    names = node_names()
    if len(names) == n_nodes:
        return names
    return tuple(f"node_{i}" for i in range(n_nodes))


def enumerate_states(n_nodes: int) -> np.ndarray:
    """枚举 ``2^n_nodes`` 个 0/1 状态（第 j 列对应二进制第 j 位）。"""
    ids = np.arange(1 << n_nodes)
    return ((ids[:, None] >> np.arange(n_nodes)) & 1).astype(np.uint8)


def states_to_ids(states: np.ndarray) -> np.ndarray:
    """把 0/1 状态矩阵转成整数状态编号（第 j 位权重 ``2^j``）。"""
    weights = 1 << np.arange(states.shape[1])
    return np.asarray(states, dtype=np.int64) @ weights


def state_probabilities(mem: PairwiseMEM) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(energies, probabilities)``，两者都按 ``enumerate_states`` 顺序。"""
    all_states = enumerate_states(mem.n_nodes)
    energies = mem.energies(all_states)
    log_w = -(energies - energies.min())
    w = np.exp(log_w)
    return energies, w / w.sum()


def empirical_state_distribution(states: np.ndarray) -> np.ndarray:
    """经验状态分布（长度 ``2^n_nodes``）。"""
    n_nodes = states.shape[1]
    counts = np.bincount(states_to_ids(states), minlength=1 << n_nodes)
    return counts.astype(float) / counts.sum()


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """``KL(p || q)``；对 ``q`` 的零项忽略（``p=0`` 处不加）。"""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], 1e-300))))


# --------------------------------------------------------------------- 景观与吸引子


@dataclass(frozen=True)
class AttractorInfo:
    """一个局部极小（吸引子）及其吸引域、占用与停留统计。"""

    rank: int
    state_id: int
    bits: tuple[int, ...]
    energy: float
    energy_rel: float
    boltzmann_prob: float
    basin_size: int
    basin_fraction: float
    occupancy_basin: float
    occupancy_exact: float
    dwell_seconds: float
    in_prior_pattern: bool


@dataclass
class LandscapeResult:
    """一名被试的 L2 能量景观分析结果。"""

    node_names: tuple[str, ...]
    mem: PairwiseMEM
    states: np.ndarray
    basin_labels: np.ndarray
    attractors: list[AttractorInfo]
    saddle_levels: np.ndarray
    transitions: np.ndarray
    fit: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    prior: dict = field(default_factory=dict)
    bin_seconds: float = DEFAULT_BIN_SECONDS


def _descent_target(start: int, energies: np.ndarray, n_nodes: int) -> int:
    """从一个状态出发做最陡下降，返回最终落到的局部极小（状态编号）。"""
    cur = int(start)
    for _ in range(n_nodes * 2 + 2):
        best = cur
        best_energy = energies[cur]
        for i in range(n_nodes):
            candidate = cur ^ (1 << i)
            if energies[candidate] < best_energy - 1e-12:
                best_energy = energies[candidate]
                best = candidate
        if best == cur:
            break
        cur = best
    return cur


def _minimax_levels(start: int, energies: np.ndarray, n_nodes: int) -> np.ndarray:
    """从 ``start`` 到所有状态的最小最大（bottleneck）能量路径的 saddle 水平。"""
    n_states = len(energies)
    dist = np.full(n_states, np.inf)
    dist[start] = energies[start]
    heap: list[tuple[float, int]] = [(float(energies[start]), start)]
    while heap:
        level, u = heapq.heappop(heap)
        if level > dist[u] + 1e-12:
            continue
        for i in range(n_nodes):
            v = u ^ (1 << i)
            candidate = max(level, float(energies[v]))
            if candidate < dist[v] - 1e-12:
                dist[v] = candidate
                heapq.heappush(heap, (candidate, v))
    return dist


def _run_lengths(labels: np.ndarray) -> np.ndarray:
    """连续相同标签的游程长度。"""
    if len(labels) == 0:
        return np.zeros(0, dtype=int)
    change = np.nonzero(np.diff(labels) != 0)[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(labels)]])
    return ends - starts


def prior_pattern_mask(
    node_names: tuple[str, ...], template: dict[str, int] = PRIOR_AD_TEMPLATE
) -> np.ndarray:
    """在全部 2^N 个状态中，标记满足先验 AD 异常模式的那些状态。"""
    all_states = enumerate_states(len(node_names))
    idx = [node_names.index(name) for name in template]
    target = np.array([template[name] for name in template], dtype=np.uint8)
    return np.all(all_states[:, idx] == target[None, :], axis=1)


def analyze_landscape(
    states: np.ndarray,
    node_names: tuple[str, ...],
    *,
    l2: float = 0.01,
    bin_seconds: float = DEFAULT_BIN_SECONDS,
    prior_template: dict[str, int] = PRIOR_AD_TEMPLATE,
) -> LandscapeResult:
    """对一条 0/1 状态序列拟合 pairwise MEM 并做能量景观分析。"""
    states = np.asarray(states, dtype=np.uint8)
    n_nodes = states.shape[1]
    mem = fit_pairwise_mem(states, node_names, l2=l2)
    all_states = enumerate_states(n_nodes)
    energies, probabilities = state_probabilities(mem)

    targets = np.array(
        [_descent_target(int(s), energies, n_nodes) for s in range(len(all_states))]
    )
    attr_ids = np.unique(targets)
    attr_ids = attr_ids[np.argsort(energies[attr_ids])]
    attractor_position = {int(sid): k for k, sid in enumerate(attr_ids)}
    target_index = np.array([attractor_position[int(t)] for t in targets])

    n_attractors = len(attr_ids)
    basin_sizes = np.bincount(target_index, minlength=n_attractors)
    obs_ids = states_to_ids(states)
    labels = target_index[obs_ids]
    n_bins = len(labels)
    occupancy_basin = np.bincount(labels, minlength=n_attractors) / max(n_bins, 1)
    occupancy_exact = np.array(
        [float(np.mean(obs_ids == sid)) for sid in attr_ids], dtype=float
    )

    run_lengths = _run_lengths(labels)
    run_starts = np.concatenate([[0], np.nonzero(np.diff(labels) != 0)[0] + 1])
    run_labels = labels[run_starts]
    dwell = np.zeros(n_attractors)
    for k in range(n_attractors):
        mask = run_labels == k
        if mask.any():
            dwell[k] = run_lengths[mask].mean() * bin_seconds

    transitions = np.zeros((n_attractors, n_attractors), dtype=int)
    for a, b in zip(labels[:-1], labels[1:]):
        if a != b:
            transitions[int(a), int(b)] += 1

    saddle_levels = np.zeros((n_attractors, n_attractors))
    for k, sid in enumerate(attr_ids):
        dist = _minimax_levels(int(sid), energies, n_nodes)
        saddle_levels[k] = dist[attr_ids]

    prior_mask = prior_pattern_mask(node_names, prior_template)
    attractors = [
        AttractorInfo(
            rank=k,
            state_id=int(sid),
            bits=tuple(int(b) for b in all_states[sid]),
            energy=float(energies[sid]),
            energy_rel=float(energies[sid] - energies.min()),
            boltzmann_prob=float(probabilities[sid]),
            basin_size=int(basin_sizes[k]),
            basin_fraction=float(basin_sizes[k] / len(all_states)),
            occupancy_basin=float(occupancy_basin[k]),
            occupancy_exact=float(occupancy_exact[k]),
            dwell_seconds=float(dwell[k]),
            in_prior_pattern=bool(prior_mask[int(sid)]),
        )
        for k, sid in enumerate(attr_ids)
    ]
    empirical = empirical_state_distribution(states)
    marginal = states.mean(axis=0)
    independent = np.prod(np.where(all_states == 1, marginal, 1.0 - marginal), axis=1)
    fit = {
        "pseudo_log_likelihood": mem.pseudo_log_likelihood(states),
        "prediction_accuracy": mem.prediction_accuracy(states),
        "independent_accuracy": float(np.mean(np.maximum(marginal, 1.0 - marginal))),
        "kl_emp_model": kl_divergence(empirical, probabilities),
        "kl_emp_independent": kl_divergence(empirical, independent),
        "n_visited_states": int((empirical > 0).sum()),
        "converged": bool(mem.converged),
    }

    basin_fraction = basin_sizes / len(all_states)
    nonzero = basin_fraction[basin_fraction > 0]
    basin_entropy = float(-(nonzero * np.log(nonzero)).sum())
    occ_nonzero = occupancy_basin[occupancy_basin > 0]
    occupancy_entropy = float(-(occ_nonzero * np.log(occ_nonzero)).sum())
    total_seconds = n_bins * bin_seconds
    n_changes = int((labels[1:] != labels[:-1]).sum()) if n_bins > 1 else 0
    saddle_from_global = saddle_levels[0, 1:] if n_attractors > 1 else np.zeros(0)

    metrics = {
        "n_bins": int(n_bins),
        "total_seconds": float(total_seconds),
        "n_attractors": int(n_attractors),
        "basin_entropy": basin_entropy,
        "basin_entropy_normalized": float(basin_entropy / np.log(n_attractors))
        if n_attractors > 1
        else 0.0,
        "occupancy_entropy": occupancy_entropy,
        "occupancy_entropy_normalized": float(occupancy_entropy / np.log(n_attractors))
        if n_attractors > 1
        else 0.0,
        "energy_span": float(energies.max() - energies.min()),
        "mean_saddle_from_global_min": float(saddle_from_global.mean())
        if len(saddle_from_global)
        else 0.0,
        "max_saddle_from_global_min": float(saddle_from_global.max())
        if len(saddle_from_global)
        else 0.0,
        "mean_occupancy_basin": float(occupancy_basin.mean()),
        "max_occupancy_basin": float(occupancy_basin.max()),
        "mean_dwell_seconds": float(run_lengths.mean() * bin_seconds)
        if len(run_lengths)
        else 0.0,
        "switching_rate_per_minute": float(n_changes / (total_seconds / 60.0))
        if total_seconds > 0
        else 0.0,
    }

    prior = {
        "template": dict(prior_template),
        "state_space_fraction": float(prior_mask.mean()),
        "model_probability": float(probabilities[prior_mask].sum()),
        "occupancy": float(prior_mask[obs_ids].mean()),
        "attractor_ranks": [a.rank for a in attractors if a.in_prior_pattern],
        "attractor_occupancy": float(
            sum(a.occupancy_basin for a in attractors if a.in_prior_pattern)
        ),
    }

    return LandscapeResult(
        node_names=tuple(node_names),
        mem=mem,
        states=states,
        basin_labels=labels,
        attractors=attractors,
        saddle_levels=saddle_levels,
        transitions=transitions,
        fit=fit,
        metrics=metrics,
        prior=prior,
        bin_seconds=bin_seconds,
    )
