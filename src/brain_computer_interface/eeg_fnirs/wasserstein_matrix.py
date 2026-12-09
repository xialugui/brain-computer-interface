"""受试者两两之间的 Wasserstein 距离矩阵（论文 Dataset_MI 图 5A 的对应量）。

复现论文 Equation 2 的可操作近似：把每个受试者表示为「每通道一条经验分布」
（所有试次、所有时间点拼接，必要时下采样），两人之间的距离取各通道 1 维
Wasserstein 距离的平均。

Usage
-----
    python src/brain_computer_interface/eeg_fnirs/wasserstein_matrix.py
    python src/brain_computer_interface/eeg_fnirs/wasserstein_matrix.py \
        --subjects 1 2 3 4 5 --max-points 20000
"""

import argparse
import json
from pathlib import Path

import numpy as np
from braindecode.preprocessing import exponential_moving_standardize

from brain_computer_interface.eeg_fnirs.bubble_heatmap import plot_bubble_heatmap
from brain_computer_interface.eeg_fnirs.reproduce_eegbasenet import (
    load_subject,
    wasserstein_distance_matrix,
)


def output_tag(subjects, standardize):
    """输出文件名里的受试者区间与标准化标记，例如 ``1-29_zscore``。"""
    span = f"{subjects[0]}-{subjects[-1]}" if len(subjects) > 1 else str(subjects[0])
    return f"{span}_{standardize}"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="参与计算的受试者编号",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=20000,
        help="每个通道保留的样本数（超过则随机下采样，影响精度与速度）",
    )
    parser.add_argument("--notch", type=float, default=50.0, help="工频陷波，0 关闭")
    parser.add_argument(
        "--standardize",
        choices=("none", "zscore", "ema"),
        default="zscore",
        help=(
            "计算距离前的幅度归一化：zscore 为每通道跨试次/时间点做 z-score，"
            "ema 为 braindecode 的指数滑动标准化（逐试次），none 保留原始 µV 尺度"
        ),
    )
    parser.add_argument(
        "--factor-new",
        type=float,
        default=1e-3,
        help="ema 标准化的 factor_new（仅 --standardize ema 生效）",
    )
    parser.add_argument(
        "--init-block-size",
        type=int,
        default=1000,
        help="ema 标准化的初始块长度（仅 --standardize ema 生效）",
    )
    parser.add_argument(
        "--accuracies",
        type=Path,
        default=None,
        help="可选：EEGBaseNet 结果 summary.json，用于同时给出论文式可信分数",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eeg_fnirs/wasserstein"),
        help="结果保存目录",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否同时输出论文 Figure 3A 风格的泡泡热图（默认输出）",
    )
    return parser.parse_args()


def standardize_trials(X, mode="zscore", factor_new=1e-3, init_block_size=1000):
    """按通道归一化幅度，使 Wasserstein 距离反映分布形状而不是幅值。

    Parameters
    ----------
    X : numpy.ndarray
        形状 ``(n_trials, n_chans, n_times)``，单位 µV。
    mode : {"none", "zscore", "ema"}
        ``zscore`` 用该受试者全部试次与时间点估计每通道均值/标准差；
        ``ema`` 逐试次调用 braindecode 的 ``exponential_moving_standardize``；
        ``none`` 原样返回。
    factor_new, init_block_size : float, int
        ``ema`` 模式的参数，与 braindecode 教程一致（1e-3 与 1000）。

    Returns
    -------
    numpy.ndarray
        归一化后的数组，形状不变。
    """
    if mode == "none":
        return X
    if mode == "zscore":
        mean = X.mean(axis=(0, 2), keepdims=True)
        std = X.std(axis=(0, 2), keepdims=True)
        return (X - mean) / np.maximum(std, 1e-12)
    if mode == "ema":
        return np.stack(
            [
                exponential_moving_standardize(
                    trial,
                    factor_new=factor_new,
                    init_block_size=init_block_size,
                )
                for trial in X
            ]
        ).astype(np.float32)
    raise ValueError(f"unknown standardization mode: {mode}")


def trusted_scores(mean_distance, accuracies, scaling="minmax"):
    """论文式可信分数 ``T_k = Acc_k * (1 - Norm(mean_i W(k, i)))``。

    ``scaling="minmax"`` 与论文一致（最小/最大线性映射）；``"robust"`` 用
    5%–95% 分位数裁剪后再映射，避免单个离群受试者主导刻度。
    """
    if scaling == "robust":
        low, high = np.percentile(mean_distance, [5, 95])
    else:
        low, high = mean_distance.min(), mean_distance.max()
    span = high - low
    normalized = (
        np.clip((mean_distance - low) / span, 0.0, 1.0)
        if span > 0
        else np.zeros_like(mean_distance)
    )
    return accuracies * (1.0 - normalized), normalized


def write_outputs(output_dir, matrix, subjects, max_points, standardize, trusted=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = output_tag(subjects, standardize)

    header = "subject," + ",".join(f"s{subject:02d}" for subject in subjects)
    rows = [header]
    for subject, row in zip(subjects, matrix):
        rows.append(
            f"s{subject:02d}," + ",".join(f"{value:.4f}" for value in row)
        )
    csv_path = output_dir / f"wasserstein_{tag}.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    json_path = output_dir / f"wasserstein_{tag}.json"
    json_path.write_text(
        json.dumps(
            {
                "subjects": subjects,
                "max_points": max_points,
                "standardize": standardize,
                "matrix": matrix.tolist(),
                "trusted": trusted,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# 受试者间 Wasserstein 距离矩阵（subjects {subjects[0]}-{subjects[-1]}）",
        "",
        "距离 = 各通道 1 维 Wasserstein 距离的平均；每通道保留 "
        f"{max_points} 个样本（下采样，随机种子 0）；幅度归一化 = ``{standardize}``。",
        "",
        "| | " + " | ".join(f"s{subject:02d}" for subject in subjects) + " |",
        "| --- | " + " | ".join("---" for _ in subjects) + " |",
    ]
    for subject, row in zip(subjects, matrix):
        lines.append(
            f"| **s{subject:02d}** | "
            + " | ".join(f"{value:.2f}" for value in row)
            + " |"
        )
    if trusted is not None:
        lines += [
            "",
            "| 受试者 | 平均距离 | 准确率 | 可信分数 T |",
            "| --- | --- | --- | --- |",
        ]
        for subject, distance, accuracy, score in zip(
            trusted["subjects"],
            trusted["mean_distance"],
            trusted["accuracy"],
            trusted["scores"],
        ):
            lines.append(
                f"| s{subject:02d} | {distance:.2f} | {accuracy * 100:.2f}% | {score:.4f} |"
            )
    (output_dir / f"wasserstein_{tag}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return csv_path, json_path


def main():
    args = parse_args()
    data = {}
    for subject in args.subjects:
        X, _ = load_subject(subject, notch_hz=args.notch)
        data[subject] = standardize_trials(
            X,
            mode=args.standardize,
            factor_new=args.factor_new,
            init_block_size=args.init_block_size,
        )
        print(
            f"subject {subject:02d}: X={X.shape} "
            f"std={float(np.median(data[subject].std(axis=(0, 2)))):.3f}",
            flush=True,
        )

    matrix, subjects = wasserstein_distance_matrix(data, max_points=args.max_points)

    width = max(len(f"s{subject:02d}") for subject in subjects)
    print(f"\nWasserstein 距离矩阵（standardize={args.standardize}，行/列为受试者）：")
    print(
        " " * (width + 2)
        + "  ".join(f"s{subject:02d}".rjust(6) for subject in subjects)
    )
    for subject, row in zip(subjects, matrix):
        print(
            f"s{subject:02d}".ljust(width + 2)
            + "  ".join(f"{value:6.2f}" for value in row)
        )

    off_diagonal = matrix[~np.eye(len(subjects), dtype=bool)]
    print(
        f"\n非对角元素：均值 {off_diagonal.mean():.2f}，"
        f"最小 {off_diagonal.min():.2f}，最大 {off_diagonal.max():.2f}"
    )
    pairs = [
        (matrix[i, j], subjects[i], subjects[j])
        for i in range(len(subjects))
        for j in range(i + 1, len(subjects))
    ]
    pairs.sort()
    print("最相似（距离最小）：", ", ".join(f"s{a}-s{b}: {d:.2f}" for d, a, b in pairs[:3]))
    print("最不相似（距离最大）：", ", ".join(f"s{a}-s{b}: {d:.2f}" for d, a, b in pairs[-3:]))

    mean_distance = matrix.sum(axis=1) / max(len(subjects) - 1, 1)
    print(
        "\n平均距离最小（最中心）：",
        ", ".join(
            f"s{subjects[index]:02d}={mean_distance[index]:.2f}"
            for index in np.argsort(mean_distance)[:5]
        ),
    )

    trusted = None
    if args.accuracies is not None:
        summary = json.loads(args.accuracies.read_text(encoding="utf-8"))
        accuracies = np.array(
            [
                summary["subjects"][f"{subject:02d}"]["accuracy"]["mean"]
                for subject in subjects
            ]
        )
        scores, normalized = trusted_scores(
            mean_distance, accuracies, scaling="minmax"
        )
        robust, _ = trusted_scores(mean_distance, accuracies, scaling="robust")
        order = np.argsort(-scores)
        print("\n可信分数（min–max 归一化，论文公式）：")
        for rank, index in enumerate(order[:10], start=1):
            print(
                f"  {rank:2d}. s{subjects[index]:02d}  T={scores[index]:.4f}  "
                f"acc={accuracies[index] * 100:.2f}%  平均距离={mean_distance[index]:.2f}"
            )
        robust_order = [
            f"s{subjects[index]:02d}" for index in np.argsort(-robust)[:5]
        ]
        print("可信分数（5–95% 分位裁剪）前 5：", ", ".join(robust_order))
        trusted = {
            "subjects": subjects,
            "mean_distance": mean_distance.tolist(),
            "accuracy": accuracies.tolist(),
            "scores": scores.tolist(),
            "scores_robust": robust.tolist(),
            "normalized_distance": normalized.tolist(),
        }

    csv_path, json_path = write_outputs(
        args.output_dir, matrix, subjects, args.max_points, args.standardize, trusted
    )
    tag = output_tag(subjects, args.standardize)
    np.save(args.output_dir / f"wasserstein_{tag}.npy", matrix)
    print(f"\n已保存：{csv_path}、{json_path}")

    if args.plot:
        png_path = args.output_dir / f"wasserstein_{tag}.png"
        plot_bubble_heatmap(
            matrix, subjects=subjects, output_path=png_path, panel_label="A"
        )
        print(f"热图：{png_path}")


if __name__ == "__main__":
    main()
