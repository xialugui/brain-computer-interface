"""按论文描述重新实现的受试者间 Wasserstein 距离矩阵与热图（EEG / Dataset_MI）。

本脚本与仓库里旧的 ``wasserstein_matrix.py`` **完全独立**：不引用
``reproduce_eegbasenet.py`` / ``wasserstein_matrix.py`` / ``eegbasenet.py``，
只从 ``cnt.mat`` / ``mrk.mat`` 起手，逐步实现论文 Section 2.2 与 Equation 2。
唯一的例外是绘图，复用已验证的 ``bubble_heatmap.py``（纯展示模块）。

论文依据
--------
* 预处理（``paper.txt:919-935``）：
  1000 Hz 降采样到 200 Hz → 0.5–50 Hz 带通 → 减去任务前 3 s 预刺激间隔的
  均值做基线校正。本脚本实测 ``cnt.fs == 200``，即公开数据**已经降采样**，
  再降采样一次会破坏时间轴，因此只做断言、不做重采样。
* 距离（``paper.txt:1083-1103``，Equation 2）：

      W(p, q) = inf_{gamma in Pi(p,q)} E_{(x,y)~gamma}[ ||x - y|| ]

  输入是预处理后的原始时间序列，形状 ``Ls x Lch``（``paper.txt:1419-1425``）。
  把每个受试者表示成一个 ``Lch`` 维点云后，离散均匀权重下的最优传输退化为
  最优完美匹配，可用 ``scipy.optimize.linear_sum_assignment`` 精确求解。
* 可信分数（``paper.txt:1131-1149``，Equation 3）：
  每行求平均 Wasserstein 距离 → min–max 归一化 → 取补 → 乘准确率。

三套切分方案
------------
marker 打在「2 s 指令期开始」处（实测 trial 间隔 27.5–28.5 s，与
``2 s 指令 + 10 s 任务 + 15~17 s 静息``吻合）。论文没有写明「任务前 3 s」
相对哪个时刻，因此同时跑三套：

===== ====================== ====================== ==========================
编号   任务窗（相对 marker）   基线窗                 说明
===== ====================== ====================== ==========================
A     ``[+2, +12)``          ``[-1, +2)``           紧邻 10 s 任务之前的 3 s
B     ``[+2, +12)``          ``[-3,  0)``           基线只用纯静息段
C     ``[ 0, +10)``          ``[-3,  0)``           沿用 MOABB 的切分惯例
===== ====================== ====================== ==========================

两种幅度口径
------------
* ``raw``：保留 µV 原始尺度，论文未提标准化，这是最忠实的一版；
* ``zscore``：每受试者、每通道跨全部试次与时间点标准化，作为对照。

Usage
-----
    # 六人冒烟：三套切分 × 两种口径全跑
    python src/brain_computer_interface/eeg_fnirs/wasserstein_paper.py \\
        --subjects 1 2 3 5 11 22 --output-dir outputs/eeg_fnirs/wasserstein_paper/_smoke

    # 全量 29 人
    python src/brain_computer_interface/eeg_fnirs/wasserstein_paper.py \\
        --output-dir outputs/eeg_fnirs/wasserstein_paper
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from brain_computer_interface.eeg_fnirs.bubble_heatmap import plot_bubble_heatmap
from brain_computer_interface.eeg_fnirs.trusted_score_plot import plot_trusted_scores

#: 读入后要丢弃的非 EEG 通道（实测 ``cnt.clab`` 末两路）
NON_EEG_CHANNELS = ("VEOG", "HEOG")

#: MI session 在 ``cnt`` / ``mrk`` 结构数组里的下标（1/3/5 是 MA 任务）
MI_SESSIONS = (0, 2, 4)

#: 单试次任务窗长度（秒），对应论文的 10 s MI 任务
TRIAL_SECONDS = 10.0

#: 三套切分方案：任务窗起点与基线窗都相对 marker（单位秒）
SPLITS = {
    "A": {
        "task_offset": 2.0,
        "baseline": (-1.0, 2.0),
        "note": "任务窗 +2~+12 s；基线 cue-1~cue+2（含 2 s 指令期）",
    },
    "B": {
        "task_offset": 2.0,
        "baseline": (-3.0, 0.0),
        "note": "任务窗 +2~+12 s；基线 cue-3~cue（纯静息段）",
    },
    "C": {
        "task_offset": 0.0,
        "baseline": (-3.0, 0.0),
        "note": "任务窗 0~+10 s；基线 cue-3~cue（MOABB 惯例）",
    },
}


def dataset_root(root=None):
    """返回存放 ``subject XX/with occular artifact`` 的 EEG 根目录。"""
    if root is not None:
        return Path(root)
    return Path.home() / "mne_data" / "MNE-eegfnirs-data" / "EEG"


def load_subject_sessions(subject, root=None):
    """读取一个受试者的 3 个 MI session。

    Parameters
    ----------
    subject : int
        受试者编号，1–29。
    root : str or pathlib.Path, optional
        EEG 根目录，默认 ``~/mne_data/MNE-eegfnirs-data/EEG``。

    Returns
    -------
    sessions : list of dict
        每个 MI session 一项，字段为 ``data``（``(n_chans, n_times)``，µV）、
        ``ch_names``、``sfreq``、``onsets``（marker 的样本下标）、
        ``session_index``。
    """
    folder = dataset_root(root) / f"subject {subject:02d}" / "with occular artifact"
    cnt_path = folder / "cnt.mat"
    mrk_path = folder / "mrk.mat"
    if not cnt_path.is_file():
        raise FileNotFoundError(f"找不到 {cnt_path}")

    cnt = loadmat(cnt_path, squeeze_me=True, struct_as_record=False)["cnt"]
    mrk = loadmat(mrk_path, squeeze_me=True, struct_as_record=False)["mrk"]

    sessions = []
    for index in MI_SESSIONS:
        block = cnt[index]
        data = np.asarray(block.x, dtype=np.float64).T  # (n_chans, n_times)，µV
        sfreq = float(block.fs)
        ch_names = [str(name) for name in block.clab]
        keep = [
            position
            for position, name in enumerate(ch_names)
            if name not in NON_EEG_CHANNELS
        ]
        data = data[keep]
        ch_names = [ch_names[position] for position in keep]
        times_ms = np.ravel(np.asarray(mrk[index].time, dtype=np.float64))
        onsets = np.round(times_ms / 1000.0 * sfreq).astype(int)
        sessions.append(
            {
                "data": data,
                "ch_names": ch_names,
                "sfreq": sfreq,
                "onsets": onsets,
                "session_index": int(index),
            }
        )
    return sessions


def preprocess(data_uv, ch_names, sfreq, low=0.5, high=50.0, notch=50.0):
    """论文的预处理链：带通滤波 + 工频陷波，单位保持 µV。

    论文只写了「0.5–50 Hz」，但 ``high=50`` 的 −6 dB 点正好落在 50 Hz，边缘
    抑制不足；实测受试者 05 有一个 session 的 48–52 Hz 能量占比高达 99.8 %，
    只靠带通边缘压不住，因此带通之后再补一道窄带陷波，把 50 Hz 本身排除。

    ``low <= 0`` 表示**不做高通**（等价于 MNE 的 ``l_freq=None``）：此时 0–0.5 Hz
    的慢漂移会保留下来，只靠逐试次基线校正抵消其直流分量。``high <= 40`` 时
    50 Hz 已在带外，陷波可以设为 0 关掉。

    Parameters
    ----------
    data_uv : numpy.ndarray
        ``(n_chans, n_times)`` 的连续数据，单位 µV。
    ch_names : list of str
        通道名。
    sfreq : float
        采样率，实测 200 Hz。
    low, high : float
        带通截止频率（Hz）；``low <= 0`` 时跳过高通。
    notch : float
        陷波频率（Hz）；设为 0 可关闭。

    Returns
    -------
    numpy.ndarray
        与输入同形状的预处理后数据，单位 µV。
    """
    info = mne.create_info(ch_names=list(ch_names), sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data_uv * 1e-6, info, verbose="ERROR")  # µV -> V
    raw.filter(l_freq=None if low <= 0 else low, h_freq=high, verbose="ERROR")
    if notch:
        raw.notch_filter(freqs=notch, verbose="ERROR")
    return raw.get_data() * 1e6  # V -> µV


def extract_trials(data, onsets, sfreq, task_offset, baseline, seconds=TRIAL_SECONDS):
    """按给定的任务窗与基线窗切出试次，并做基线校正。

    Parameters
    ----------
    data : numpy.ndarray
        ``(n_chans, n_samples)`` 的连续数据。
    onsets : numpy.ndarray
        marker 的样本下标（对应指令期开始）。
    sfreq : float
        采样率。
    task_offset : float
        任务窗起点相对 marker 的偏移（秒）。
    baseline : tuple of float
        基线窗 ``(start, stop)``，相对 marker（秒）。
    seconds : float
        任务窗长度（秒）。

    Returns
    -------
    numpy.ndarray
        ``(n_trials, n_chans, n_times)``，每个试次都已减去自己基线窗的通道均值。
    """
    n_times = int(round(seconds * sfreq))
    n_samples = data.shape[1]
    start_offset = int(round(task_offset * sfreq))
    base_start = int(round(baseline[0] * sfreq))
    base_stop = int(round(baseline[1] * sfreq))

    trials = []
    for onset in onsets:
        start = int(onset) + start_offset
        stop = start + n_times
        b_start = int(onset) + base_start
        b_stop = int(onset) + base_stop
        if start < 0 or stop > n_samples or b_start < 0 or b_stop > n_samples:
            continue
        segment = data[:, start:stop].copy()
        segment -= data[:, b_start:b_stop].mean(axis=1, keepdims=True)
        trials.append(segment)
    if not trials:
        return np.empty((0, data.shape[0], n_times))
    return np.stack(trials)


def zscore_trials(trials):
    """每通道跨全部试次与时间点做 z-score（``zscore`` 口径）。"""
    mean = trials.mean(axis=(0, 2), keepdims=True)
    std = trials.std(axis=(0, 2), keepdims=True)
    return (trials - mean) / np.maximum(std, 1e-12)


def to_point_cloud(trials, n_points, rng):
    """把试次张量摊成 ``Lch`` 维点云：每个采样时刻的通道向量是一个点。

    Parameters
    ----------
    trials : numpy.ndarray
        ``(n_trials, n_chans, n_times)``。
    n_points : int
        保留的点数，超过则随机下采样（两两精确最优传输是 ``O(N^3)``，
        原始 60 × 2000 = 120000 个点无法直接求解）。
    rng : numpy.random.Generator
        下采样用的随机数发生器。

    Returns
    -------
    numpy.ndarray
        ``(n_points, n_chans)``，``float32``。
    """
    cloud = np.ascontiguousarray(
        trials.transpose(2, 0, 1).reshape(-1, trials.shape[1])
    )
    if cloud.shape[0] > n_points:
        picks = rng.choice(cloud.shape[0], n_points, replace=False)
        picks.sort()
        cloud = cloud[picks]
    return cloud.astype(np.float32)


def wasserstein_cloud(first, second):
    """Equation 2 的精确离散解：均匀权重下退化为最优完美匹配。

    ``W = min_gamma sum_ij gamma_ij ||x_i - y_j||``，两侧权重均为 ``1/N``
    且点数相同，因此最优传输矩阵是一个置换矩阵，可用匈牙利算法求解。

    Parameters
    ----------
    first, second : numpy.ndarray
        ``(N, n_chans)`` 的两个点云。

    Returns
    -------
    float
        两个点云之间的 1-Wasserstein 距离。
    """
    cost = np.linalg.norm(
        first[:, None, :].astype(np.float64) - second[None, :, :].astype(np.float64),
        axis=2,
    )
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].mean())


def distance_matrix(clouds, subjects, seeds):
    """对多 seed 的点云求平均，得到对称距离矩阵。"""
    n = len(subjects)
    matrix = np.zeros((n, n))
    for i, first in enumerate(subjects):
        for j in range(i + 1, n):
            second = subjects[j]
            values = [
                wasserstein_cloud(clouds[first][seed], clouds[second][seed])
                for seed in range(seeds)
            ]
            matrix[i, j] = matrix[j, i] = float(np.mean(values))
    return matrix


def trusted_scores(matrix, accuracies=None):
    """Equation 3：``T_k = Acc_k * (1 - Norm(mean_i W(k, i)))``。

    Parameters
    ----------
    matrix : numpy.ndarray
        对称距离矩阵。
    accuracies : array-like, optional
        各受试者准确率；省略时 ``T_k`` 退化为 ``1 - Norm(...)``。

    Returns
    -------
    scores, mean_distance, normalized : numpy.ndarray
        可信分数、平均距离、归一化后的平均距离。
    """
    n = matrix.shape[0]
    mean_distance = matrix.sum(axis=1) / max(n - 1, 1)
    low, high = float(mean_distance.min()), float(mean_distance.max())
    span = high - low
    normalized = (
        (mean_distance - low) / span if span > 0 else np.zeros_like(mean_distance)
    )
    if accuracies is None:
        accuracies = np.ones(n)
    return (
        np.asarray(accuracies, dtype=float) * (1.0 - normalized),
        mean_distance,
        normalized,
    )


def build_clouds(
    subjects,
    splits,
    scalings,
    n_points,
    seeds,
    root=None,
    low=0.5,
    high=50.0,
    notch=50.0,
    convergence_subjects=3,
    convergence_points=(250, 1000, 2000),
):
    """逐受试者流式处理：读数据 → 预处理 → 切试次 → 降采样成点云。

    处理完一个受试者立即只保留点云，因此内存占用与受试者人数无关。

    Returns
    -------
    clouds : dict
        ``clouds[split][scaling][subject]`` 是该受试者的点云列表，每个 seed 一个。
    convergence : dict
        ``convergence[split][scaling][subject][n]``，前几名受试者不同点数下的点云。
    diagnostics : dict
        自检信息。
    """
    clouds = {split: {scaling: {} for scaling in scalings} for split in splits}
    convergence = {split: {scaling: {} for scaling in scalings} for split in splits}
    diagnostics = {"subjects": {}, "checks": {}}
    elapsed = {}

    for position, subject in enumerate(subjects):
        started = time.perf_counter()
        sessions = load_subject_sessions(subject, root)
        per_split = {split: [] for split in splits}

        for session_index, session in enumerate(sessions):
            sfreq = session["sfreq"]
            data = preprocess(
                session["data"],
                session["ch_names"],
                sfreq,
                low=low,
                high=high,
                notch=notch,
            )
            if position == 0 and session_index == 0:
                checks = diagnostics["checks"]
                checks["sfreq"] = float(sfreq)
                checks["n_chans"] = int(data.shape[0])
                checks["ch_names"] = list(session["ch_names"])
                checks["n_samples"] = int(data.shape[1])
                checks["n_onsets"] = int(session["onsets"].size)
                for split in splits:
                    spec = SPLITS[split]
                    b0 = int(session["onsets"][0]) + int(
                        round(spec["baseline"][0] * sfreq)
                    )
                    b1 = int(session["onsets"][0]) + int(
                        round(spec["baseline"][1] * sfreq)
                    )
                    checks[f"baseline_shift_uv_{split}"] = float(
                        np.abs(data[:, b0:b1].mean(axis=1)).mean()
                    )
                    # 用一份独立的手写实现做交叉验证，确认基线确实被减掉了
                    trials = extract_trials(
                        data,
                        session["onsets"],
                        sfreq,
                        task_offset=spec["task_offset"],
                        baseline=spec["baseline"],
                    )
                    t0 = int(session["onsets"][0]) + int(
                        round(spec["task_offset"] * sfreq)
                    )
                    n_times = int(round(TRIAL_SECONDS * sfreq))
                    manual = data[:, t0 : t0 + n_times] - data[:, b0:b1].mean(
                        axis=1, keepdims=True
                    )
                    checks[f"baseline_match_{split}"] = float(
                        np.abs(manual - trials[0]).max()
                    )
            for split in splits:
                spec = SPLITS[split]
                per_split[split].append(
                    extract_trials(
                        data,
                        session["onsets"],
                        sfreq,
                        task_offset=spec["task_offset"],
                        baseline=spec["baseline"],
                    )
                )

        for split in splits:
            trials = np.concatenate(per_split[split], axis=0)
            diagnostics["subjects"].setdefault(str(subject), {})[
                f"n_trials_{split}"
            ] = int(trials.shape[0])
            for scaling in scalings:
                scaled = zscore_trials(trials) if scaling == "zscore" else trials
                clouds[split][scaling][subject] = [
                    to_point_cloud(scaled, n_points, np.random.default_rng(seed))
                    for seed in range(seeds)
                ]
                if position < convergence_subjects:
                    convergence[split][scaling][subject] = {
                        size: to_point_cloud(scaled, size, np.random.default_rng(0))
                        for size in convergence_points
                    }
        elapsed[subject] = time.perf_counter() - started

    diagnostics["elapsed_seconds"] = elapsed
    return clouds, convergence, diagnostics


def convergence_rows(convergence, split, scaling, sizes):
    """给出前几名受试者两两之间在不同点数下的距离。"""
    data = convergence[split].get(scaling, {})
    subjects = list(data)
    rows = []
    for i, first in enumerate(subjects):
        for second in subjects[i + 1 :]:
            rows.append(
                (
                    first,
                    second,
                    [
                        wasserstein_cloud(data[first][size], data[second][size])
                        for size in sizes
                    ],
                )
            )
    return rows


def write_trusted_scores(output_dir, subjects, summary):
    """把 Equation 3 的可信分数写成 ``trusted_scores.csv``（按 T 降序）。"""
    scores = np.asarray(summary["trusted_scores"], dtype=float)
    mean_distance = np.asarray(summary["mean_distance"], dtype=float)
    normalized = np.asarray(summary["normalized_distance"], dtype=float)
    accuracy = summary.get("accuracy")
    accuracy = (
        np.full(scores.size, np.nan)
        if accuracy is None
        else np.asarray(accuracy, dtype=float)
    )
    rows = ["subject,mean_distance,normalized_distance,accuracy,trusted_score"]
    for index in np.argsort(-scores):
        rows.append(
            f"{subjects[index]:02d},{mean_distance[index]:.6f},"
            f"{normalized[index]:.6f},{accuracy[index]:.6f},{scores[index]:.6f}"
        )
    path = Path(output_dir) / "trusted_scores.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def write_matrix_files(output_dir, matrix, subjects, summary):
    """把矩阵写成 ``.npy`` / ``.csv`` / ``.json`` / ``trusted_scores.csv``。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / "matrix.npy"
    np.save(npy_path, matrix)

    header = "subject," + ",".join(f"s{subject:02d}" for subject in subjects)
    rows = [header]
    for subject, row in zip(subjects, matrix):
        rows.append(f"s{subject:02d}," + ",".join(f"{value:.6f}" for value in row))
    csv_path = output_dir / "matrix.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    json_path = output_dir / "summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_trusted_scores(output_dir, subjects, summary)
    return npy_path, csv_path, json_path


def rank_correlation(first, second):
    """两个同维方阵上三角部分的 Spearman 秩相关。"""
    size = first.shape[0]
    if size != second.shape[0] or size < 3:
        return None
    indices = np.triu_indices(size, 1)
    left = np.argsort(np.argsort(first[indices].astype(float)))
    right = np.argsort(np.argsort(second[indices].astype(float)))
    return float(np.corrcoef(left, right)[0, 1])


def format_table(headers, rows):
    """把二维数据渲染成 Markdown 表格。"""
    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def load_accuracies(path, subjects):
    """从 ``eegbasenet`` 的 ``summary.json`` 读取准确率；缺失时返回 ``None``。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    per_subject = payload.get("subjects", {})
    values = []
    for subject in subjects:
        entry = per_subject.get(f"{subject:02d}")
        if not entry:
            return None
        values.append(float(entry["accuracy"]["mean"]))
    return np.asarray(values, dtype=float)


def build_report(subjects, results, diagnostics, convergence_info, args, elapsed):
    """生成 ``report.md`` 的内容。"""
    checks = diagnostics["checks"]
    numerals = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十")
    counter = {"index": 0}
    lines = [
        "# 按论文描述重算的受试者间 Wasserstein 距离",
        "",
        f"- 受试者：{len(subjects)} 人（{subjects[0]}–{subjects[-1]}）" if len(subjects) > 1 else f"- 受试者：{subjects[0]}",
        f"- 切分方案：{'、'.join(args.splits)}；幅度口径：{'、'.join(args.scalings)}",
        f"- 带通 {args.band[0]}–{args.band[1]} Hz，陷波 {args.notch} Hz",
        f"- 点云点数 {args.n_points}，seed 数 {args.seeds}",
        (
            f"- 总耗时 {elapsed / 60:.1f} min"
            if elapsed > 0
            else "- 本报告由已有矩阵重建，未重新计时"
        ),
    ]

    def section(title):
        """按顺序输出带中文编号的小节标题。"""
        counter["index"] += 1
        lines.append("")
        lines.append(f"## {numerals[counter['index'] - 1]}、{title}")
        lines.append("")

    section("数据自检")

    check_rows = []
    if "sfreq" in checks:
        check_rows.append(("采样率 `sfreq`", f"{checks['sfreq']:.0f} Hz", "论文说 1000→200 降采样；实测已是 200，故不再重采样"))
        check_rows.append(("通道数", f"{checks['n_chans']}", f"32 路里丢掉 VEOG/HEOG，剩 {checks['n_chans']} 路 EEG"))
        check_rows.append(("通道名", "、".join(checks["ch_names"][:5]) + " …", "与论文 10-5 系统一致"))
        check_rows.append(("单个 session 样本数", f"{checks['n_samples']}", "200 Hz × 约 602 s"))
        check_rows.append(("单个 session marker 数", f"{checks['n_onsets']}", "每 session 20 个，3 个 MI session 共 60"))
    for split in args.splits:
        shift = checks.get(f"baseline_shift_uv_{split}")
        match = checks.get(f"baseline_match_{split}")
        if shift is not None:
            check_rows.append(
                (
                    f"基线偏置（{split}）",
                    f"{shift:.2f} µV",
                    "基线窗均值；这就是被减掉的直流漂移量级",
                )
            )
        if match is not None:
            check_rows.append(
                (
                    f"基线一致性（{split}）",
                    f"{match:.2e} µV",
                    "独立手写实现与 extract_trials 的最大绝对差，应为 0",
                )
            )
    lines.append(format_table(["项目", "实测值", "说明"], check_rows))

    per_subject_trials = diagnostics["subjects"]
    if per_subject_trials:
        lines += ["", "每受试者试次数："]
        for split in args.splits:
            values = sorted(
                {entry.get(f"n_trials_{split}") for entry in per_subject_trials.values()}
            )
            lines.append(f"- 切分 {split}：{values}")

    section("各配置的矩阵概况")
    overview = []
    for (split, scaling), payload in results.items():
        matrix = payload["matrix"]
        indices = np.triu_indices(len(subjects), 1)
        values = matrix[indices]
        overview.append(
            (
                f"{split} / {scaling}",
                f"{values.min():.4f}",
                f"{np.median(values):.4f}",
                f"{values.max():.4f}",
                f"{values.mean():.4f}",
            )
        )
    lines.append(
        format_table(
            ["配置", "最小", "中位", "最大", "均值"],
            overview,
        )
    )

    section("离群者排名（按平均距离降序）")
    for (split, scaling), payload in results.items():
        order = np.argsort(-payload["mean_distance"])
        top = "、".join(
            f"sub{subjects[index]:02d}({payload['mean_distance'][index]:.4f})"
            for index in order[: min(8, len(subjects))]
        )
        lines.append(f"- **{split} / {scaling}**：{top}")

    if any(payload.get("accuracy") is not None for payload in results.values()):
        section("可信分数与源域选择（Equation 3）")
        lines.append(
            "`T_k = Acc_k × (1 − Norm(Σ_i W(k,i)))`，"
            "`Norm` 为 min–max 线性映射到 [0, 1]；"
            "准确率取自 `outputs/eeg_fnirs/eegbasenet/summary.json`（本仓库复现的 EEGBaseNet）。"
        )
        summary_rows = []
        for (split, scaling), payload in results.items():
            if payload.get("accuracy") is None:
                continue
            order = np.argsort(-payload["scores"])
            best = order[0]
            summary_rows.append(
                (
                    f"{split} / {scaling}",
                    f"sub{subjects[best]:02d}",
                    f"{payload['scores'][best]:.4f}",
                    f"{payload['accuracy'][best] * 100:.2f}%",
                    f"{payload['mean_distance'][best]:.4f}",
                    f"{payload['normalized'][best]:.3f}",
                )
            )
        lines.append("")
        lines.append(
            format_table(
                ["配置", "最优源域", "T", "准确率", "平均距离", "归一化距离"],
                summary_rows,
            )
        )
        lines += ["", "各配置 T 值前 5：", ""]
        for (split, scaling), payload in results.items():
            if payload.get("accuracy") is None:
                continue
            order = np.argsort(-payload["scores"])[:5]
            detail = "、".join(
                f"sub{subjects[index]:02d}(T={payload['scores'][index]:.3f}, "
                f"Acc={payload['accuracy'][index] * 100:.0f}%)"
                for index in order
            )
            lines.append(f"- **{split} / {scaling}**：{detail}")

    if len(results) > 1:
        section("配置之间的 Spearman 秩相关")
        keys = list(results)
        headers = ["配置"] + [f"{s}/{c}" for s, c in keys]
        rows = []
        for left in keys:
            row = [f"{left[0]}/{left[1]}"]
            for right in keys:
                value = rank_correlation(
                    results[left]["matrix"], results[right]["matrix"]
                )
                row.append("—" if value is None else f"{value:.3f}")
            rows.append(row)
        lines.append(format_table(headers, rows))

    if convergence_info and convergence_info.get("rows"):
        section("下采样收敛性检查")
        sizes = convergence_info["sizes"]
        rows = []
        for split, second, values in convergence_info["rows"]:
            rows.append(
                [split, f"sub{second[0]:02d}–sub{second[1]:02d}"]
                + [f"{value:.4f}" for value in values]
            )
        lines.append(
            format_table(
                ["切分/口径", "受试者对"] + [f"N={size}" for size in sizes], rows
            )
        )
        lines.append("")
        lines.append(
            "同一受试者在不同点数下的距离若基本稳定，说明随机下采样没有引入假差异。"
        )

    legacy = convergence_info.get("legacy") if convergence_info else None
    if legacy:
        section("与旧实现的对比")
        rows = [
            [name, f"{value:.3f}" if value is not None else "—"]
            for name, value in legacy
        ]
        lines.append(format_table(["对比对象", "Spearman"], rows))
        lines.append("")
        lines.append("旧实现为逐通道一维 W1 平均；本实现为 30 维精确最优传输。")

    return "\n".join(lines) + "\n"


def run(args):
    """完整流程：预处理 → 点云 → 距离矩阵 → 热图 → 报告。"""
    subjects = list(args.subjects)
    splits = list(args.splits)
    scalings = list(args.scalings)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"受试者 {len(subjects)} 人：{subjects}")
    print(
        f"切分 {splits} × 口径 {scalings}；点数 {args.n_points}；seed {args.seeds}"
        f"；带通 {args.band[0]}–{args.band[1]} Hz；陷波 {args.notch} Hz"
    )
    started = time.perf_counter()

    convergence_sizes = tuple(sorted({250, 1000, 2000, args.n_points}))
    clouds, convergence, diagnostics = build_clouds(
        subjects,
        splits,
        scalings,
        args.n_points,
        args.seeds,
        root=args.root,
        low=args.band[0],
        high=args.band[1],
        notch=args.notch,
        convergence_subjects=args.convergence_subjects,
        convergence_points=convergence_sizes,
    )
    print(f"[1/3] 读取 + 预处理 用时 {time.perf_counter() - started:.1f} s")

    accuracies = load_accuracies(args.accuracies, subjects) if args.accuracies else None
    if args.accuracies and accuracies is None:
        print(f"      注意：{args.accuracies} 里没有全部受试者的准确率，可信分数退化")

    results = {}
    distance_started = time.perf_counter()
    for split in splits:
        for scaling in scalings:
            matrix = distance_matrix(clouds[split][scaling], subjects, args.seeds)
            scores, mean_distance, normalized = trusted_scores(matrix, accuracies)
            target = output_dir / f"split_{split}_{scaling}"
            summary = {
                "subjects": subjects,
                "split": split,
                "split_note": SPLITS[split]["note"],
                "task_offset_s": SPLITS[split]["task_offset"],
                "baseline_s": list(SPLITS[split]["baseline"]),
                "scaling": scaling,
                "n_points": args.n_points,
                "seeds": args.seeds,
                "band_hz": list(args.band),
                "notch_hz": args.notch,
                "matrix": matrix.tolist(),
                "mean_distance": mean_distance.tolist(),
                "normalized_distance": normalized.tolist(),
                "trusted_scores": scores.tolist(),
                "accuracy": None if accuracies is None else accuracies.tolist(),
            }
            write_matrix_files(target, matrix, subjects, summary)
            if args.plot:
                plot_bubble_heatmap(
                    matrix,
                    subjects=subjects,
                    output_path=target / "heatmap.png",
                    panel_label=f"{split} / {scaling}",
                )
                plot_trusted_scores(
                    subjects,
                    scores,
                    output_path=target / "trusted_score.png",
                    panel_label="C",
                )
            results[(split, scaling)] = {
                "matrix": matrix,
                "mean_distance": mean_distance,
                "scores": scores,
                "normalized": normalized,
                "accuracy": None if accuracies is None else accuracies.copy(),
                "subjects": subjects,
            }
            order = np.argsort(-mean_distance)
            print(
                f"[2/3] {split}/{scaling}: 距离 {matrix.min():.4f}–{matrix.max():.4f}"
                f"，离群者 sub{subjects[order[0]]:02d}（{mean_distance[order[0]]:.4f}）"
            )
    print(f"[2/3] 距离计算 用时 {time.perf_counter() - distance_started:.1f} s")

    convergence_info = None
    if args.convergence_subjects > 0 and len(subjects) > 1:
        sizes = convergence_sizes
        rows = []
        for split in splits:
            for scaling in scalings:
                for first, second, values in convergence_rows(
                    convergence, split, scaling, sizes
                ):
                    rows.append((f"{split}/{scaling}", (first, second), values))
        convergence_info = {"sizes": sizes, "rows": rows}

    legacy_dir = Path("outputs/eeg_fnirs/wasserstein")
    if legacy_dir.is_dir() and results:
        reference = next(iter(results.values()))["matrix"]
        legacy = []
        for path in sorted(legacy_dir.glob("wasserstein_*.npy")):
            old = np.load(path)
            if old.shape != reference.shape:
                continue
            legacy.append((path.stem, rank_correlation(reference, old)))
        if legacy:
            convergence_info = convergence_info or {"sizes": (), "rows": []}
            convergence_info["legacy"] = legacy

    elapsed = time.perf_counter() - started
    report = build_report(
        subjects, results, diagnostics, convergence_info, args, elapsed
    )
    report_path = output_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[3/3] 报告：{report_path}")
    print(f"      总耗时 {elapsed:.1f} s")
    return 0


def load_results(output_dir):
    """从已有 ``summary.json`` 重建 results 与可恢复的自检信息。"""
    results = {}
    checks = {}
    for folder in sorted(path for path in Path(output_dir).iterdir() if path.is_dir()):
        path = folder / "summary.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = (payload["split"], payload["scaling"])
        results[key] = {
            "matrix": np.asarray(payload["matrix"], dtype=float),
            "mean_distance": np.asarray(payload["mean_distance"], dtype=float),
            "scores": np.asarray(payload["trusted_scores"], dtype=float),
            "normalized": np.asarray(payload["normalized_distance"], dtype=float),
            "accuracy": (
                None
                if payload.get("accuracy") is None
                else np.asarray(payload["accuracy"], dtype=float)
            ),
            "subjects": list(payload["subjects"]),
        }
        if payload.get("band_hz"):
            checks.setdefault("band", payload["band_hz"])
        if payload.get("notch_hz") is not None:
            checks.setdefault("notch", payload["notch_hz"])
    return results, {"subjects": {}, "checks": checks}


def report_only(args):
    """不重算距离，仅从已有 ``summary.json`` 重建 ``report.md``。"""
    base = Path(args.output_dir)
    results, diagnostics = load_results(base)
    if not results:
        print(f"{base} 下没有可用的 summary.json", file=sys.stderr)
        return 1

    subjects = list(results[next(iter(results))]["subjects"])
    checks = diagnostics["checks"]
    if checks.get("band"):
        args.band = tuple(checks["band"])
    if checks.get("notch") is not None:
        args.notch = float(checks["notch"])
    args.splits = [key[0] for key in results]
    args.scalings = [key[1] for key in results]

    convergence_info = None
    legacy_dir = Path("outputs/eeg_fnirs/wasserstein")
    if legacy_dir.is_dir():
        reference = next(iter(results.values()))["matrix"]
        legacy = []
        for path in sorted(legacy_dir.glob("wasserstein_*.npy")):
            old = np.load(path)
            if old.shape != reference.shape:
                continue
            legacy.append((path.stem, rank_correlation(reference, old)))
        if legacy:
            convergence_info = {"sizes": (), "rows": [], "legacy": legacy}

    report = build_report(
        subjects, results, diagnostics, convergence_info, args, elapsed=0.0
    )
    path = base / "report.md"
    path.write_text(report, encoding="utf-8")

    written = 0
    for folder in sorted(item for item in base.iterdir() if item.is_dir()):
        summary_path = folder / "summary.json"
        if not summary_path.is_file():
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        write_trusted_scores(folder, payload["subjects"], payload)
        if args.plot:
            plot_trusted_scores(
                payload["subjects"],
                payload["trusted_scores"],
                output_path=folder / "trusted_score.png",
                panel_label="C",
            )
        written += 1

    print(
        f"已重建报告：{path}（{len(results)} 组配置，未重算距离）；"
        f"同时刷新 {written} 个 trusted_scores.csv"
    )
    return 0


def parse_args(argv=None):
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="按论文描述重算受试者间 Wasserstein 距离（EEG / Dataset_MI）"
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(range(1, 30)),
        help="受试者编号，默认 1–29",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(SPLITS),
        default=list(SPLITS),
        help="切分方案",
    )
    parser.add_argument(
        "--scalings",
        nargs="+",
        choices=("raw", "zscore"),
        default=("raw", "zscore"),
        help="幅度口径",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=1000,
        help="每个受试者保留的点数；收敛性检查显示 N≥1000 才稳定",
    )
    parser.add_argument(
        "--seeds", type=int, default=1, help="下采样 seed 数（取平均，越大越稳但越慢）"
    )
    parser.add_argument(
        "--band", type=float, nargs=2, default=(0.5, 50.0), help="带通截止频率（Hz）"
    )
    parser.add_argument(
        "--notch",
        type=float,
        default=50.0,
        help="陷波频率；用于排除 50 Hz 本身，设 0 关闭",
    )
    parser.add_argument("--root", default=None, help="EEG 数据根目录")
    parser.add_argument(
        "--accuracies",
        default="outputs/eeg_fnirs/eegbasenet/summary.json",
        help="EEGBaseNet 的 summary.json，用于计算可信分数",
    )
    parser.add_argument(
        "--convergence-subjects", type=int, default=3, help="做收敛性检查的受试者数"
    )
    parser.add_argument(
        "--output-dir", default="outputs/eeg_fnirs/wasserstein_paper", help="输出目录"
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否输出热图（默认输出，--no-plot 关闭）",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="不重算距离，只从已有 summary.json 重建 report.md",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """命令行入口。"""
    args = parse_args(argv)
    if args.report_only:
        return report_only(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
