"""论文 Figure 3A 风格的受试者间 Wasserstein 距离「泡泡热图」。

每个格子画一个圆点，用两种方式同时编码距离：

* **面积**编码原始距离值（图例给出最大／最小两个灰球对应的数值）；
* **颜色**编码线性归一化到 ``[0, 1]`` 的距离，黄 → 橙 → 红。

这样一张图既能读出相对大小（颜色），也能读出绝对量级（面积），与论文
Figure 3A、3B、5A 的排版一致：横轴标签在上方、纵轴标签在左侧、右侧上半
部分是大小图例、下半部分是 0–1 的颜色条。

Usage
-----
    python src/brain_computer_interface/eeg_fnirs/bubble_heatmap.py \\
        --matrix outputs/eeg_fnirs/wasserstein/wasserstein_1-29_zscore.npy

    # 显式指定受试者编号（npy 不保存编号时用）
    python src/brain_computer_interface/eeg_fnirs/bubble_heatmap.py \\
        --matrix outputs/eeg_fnirs/wasserstein/wasserstein_1-29_none.npy \\
        --subjects 1 2 3 4 5 --output outputs/eeg_fnirs/wasserstein/demo.png
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 只保存文件，避免无 GUI 环境下的 backend 报错

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

#: 论文热图的三段式配色：亮黄 → 橙 → 红
PAPER_CMAP = LinearSegmentedColormap.from_list(
    "paper_distance", ["#F2EC0B", "#FFA51F", "#E5322A"], N=256
)


def load_matrix(path):
    """读取距离矩阵，返回 ``(matrix, subjects)``。

    支持 ``.npy``、``.json``（``wasserstein_matrix.py`` 的输出）与 ``.csv``
    （首行表头，首列为受试者编号）。``subjects`` 在读不到时返回 ``None``。

    Parameters
    ----------
    path : str or pathlib.Path
        距离矩阵文件路径。

    Returns
    -------
    matrix : numpy.ndarray
        形状 ``(n_subjects, n_subjects)`` 的对称矩阵。
    subjects : list[int] or None
        与矩阵行列顺序对应的受试者编号。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到距离矩阵文件：{path}")

    if path.suffix == ".npy":
        return np.load(path).astype(float), None

    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return np.asarray(payload["matrix"], dtype=float), payload.get("subjects")

    if path.suffix == ".csv":
        rows = [
            line.split(",")
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        subjects = [int(row[0].lstrip("s")) for row in rows[1:]]
        matrix = [[float(value) for value in row[1:]] for row in rows[1:]]
        return np.asarray(matrix, dtype=float), subjects

    raise ValueError(f"不支持的文件类型：{path.suffix}（可用 .npy、.json、.csv）")


def _format_value(value):
    """把距离值格式化成图例里的短字符串。"""
    value = float(value)
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    if abs(value) >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _draw_size_legend(axes, low, high, max_marker, min_marker):
    """在 ``axes`` 上画「两个灰球 + 方括号 + 数值」的大小图例。"""
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.set_axis_off()

    center, top, bottom, bracket = 0.26, 0.80, 0.20, 0.46
    for value, y, size in ((high, top, max_marker), (low, bottom, min_marker)):
        axes.scatter(
            [center],
            [y],
            s=size,
            color="0.42",
            edgecolors="0.25",
            linewidths=0.6,
            zorder=3,
        )
        axes.text(
            bracket + 0.14,
            y,
            _format_value(value),
            va="center",
            ha="left",
            fontsize=10.5,
        )
    # 方括号：一条竖线 + 两条指向数字的短横线
    axes.plot([bracket, bracket], [bottom, top], color="0.25", lw=1.0)
    axes.plot([bracket, bracket + 0.08], [top, top], color="0.25", lw=1.0)
    axes.plot([bracket, bracket + 0.08], [bottom, bottom], color="0.25", lw=1.0)


def plot_bubble_heatmap(
    matrix,
    subjects=None,
    output_path=None,
    panel_label=None,
    max_marker=110.0,
    min_marker=7.0,
    figsize=(7.6, 6.6),
    dpi=300,
    cmap=PAPER_CMAP,
):
    """画论文 Figure 3A 风格的泡泡热图。

    Parameters
    ----------
    matrix : array-like
        形状 ``(n, n)`` 的对称距离矩阵，对角线通常为 0。
    subjects : sequence of int, optional
        行列对应的受试者编号，用于生成 ``sub1``、``sub2`` 这样的刻度标签；
        省略时按 ``1..n`` 编号。
    output_path : str or pathlib.Path, optional
        保存路径（``.png``／``.pdf``／``.svg`` 均可）；省略时只返回 figure。
    panel_label : str, optional
        左上角的分图标号，例如 ``"A"``。
    max_marker, min_marker : float
        最大／最小圆点的面积（单位 pt²）。默认值配 ``figsize`` 时，最大点
        直径约占格子边长的 85 %，最小点是可见的小圆点。
    figsize : tuple of float
        画布尺寸（英寸）。
    dpi : int
        保存时的分辨率。
    cmap : matplotlib.colors.Colormap
        颜色映射，默认黄 → 橙 → 红。

    Returns
    -------
    matplotlib.figure.Figure
        生成的 figure；``output_path`` 不为 ``None`` 时已保存并关闭。
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"距离矩阵必须是方阵，当前形状 {matrix.shape}")

    n_subjects = matrix.shape[0]
    if subjects is None:
        subjects = list(range(1, n_subjects + 1))
    subjects = list(subjects)
    if len(subjects) != n_subjects:
        raise ValueError(f"subjects 长度 {len(subjects)} 与矩阵维度 {n_subjects} 不一致")
    labels = [f"sub{subject}" for subject in subjects]

    # 归一化只用非对角元素：对角线是 0，本身就是「最小距离」
    off_diagonal = matrix[~np.eye(n_subjects, dtype=bool)]
    low = float(off_diagonal.min()) if off_diagonal.size else 0.0
    high = float(off_diagonal.max()) if off_diagonal.size else 1.0
    if high <= low:
        high = low + 1.0
    norm = Normalize(vmin=low, vmax=high, clip=True)
    normalized = norm(matrix)
    sizes = min_marker + (max_marker - min_marker) * normalized

    columns, rows = np.meshgrid(np.arange(n_subjects), np.arange(n_subjects))

    figure = plt.figure(figsize=figsize, facecolor="white")
    axes = figure.add_axes([0.125, 0.075, 0.635, 0.745])
    axes.scatter(
        columns.ravel(),
        rows.ravel(),
        s=sizes.ravel(),
        c=normalized.ravel(),
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        linewidths=0.0,
        zorder=3,
    )

    axes.set_xlim(-0.5, n_subjects - 0.5)
    axes.set_ylim(n_subjects - 0.5, -0.5)  # 第 1 个受试者在最上方
    axes.set_xticks(np.arange(n_subjects))
    axes.set_yticks(np.arange(n_subjects))
    axes.set_xticklabels(labels, rotation=90, ha="center", va="bottom", fontsize=8)
    axes.set_yticklabels(labels, fontsize=8)
    axes.xaxis.tick_top()
    axes.tick_params(axis="x", length=0, pad=4)
    axes.tick_params(axis="y", length=0, pad=3)
    axes.set_axisbelow(True)
    axes.grid(True, color="0.88", linewidth=0.4)
    for spine in axes.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("0.2")

    # 右侧下方：0–1 的颜色条
    colorbar_ax = figure.add_axes([0.845, 0.20, 0.028, 0.42])
    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap=cmap), cax=colorbar_ax
    )
    ticks = np.round(np.arange(0.0, 1.0001, 0.1), 2)
    colorbar.ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    colorbar.ax.tick_params(labelsize=9, length=2.5, pad=3)
    colorbar.outline.set_linewidth(0.8)

    # 右侧上方：圆点面积对应的原始距离
    _draw_size_legend(
        figure.add_axes([0.765, 0.70, 0.225, 0.22]), low, high, max_marker, min_marker
    )

    if panel_label:
        figure.text(
            0.015,
            0.965,
            panel_label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=dpi, facecolor="white")
        plt.close(figure)
    return figure


def parse_args(argv=None):
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="画论文 Figure 3A 风格的受试者间 Wasserstein 距离泡泡热图"
    )
    parser.add_argument(
        "--matrix", type=Path, required=True, help="距离矩阵文件（.npy / .json / .csv）"
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=None,
        help="行列对应的受试者编号；省略时用矩阵文件自带的编号，没有编号则按 1..n",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出图片路径，默认与矩阵同目录同名但扩展名为 .png",
    )
    parser.add_argument("--panel-label", default=None, help="左上角分图标号，如 A")
    parser.add_argument("--dpi", type=int, default=300, help="输出分辨率")
    parser.add_argument(
        "--max-marker", type=float, default=110.0, help="最大圆点面积（pt²）"
    )
    parser.add_argument(
        "--min-marker", type=float, default=7.0, help="最小圆点面积（pt²）"
    )
    return parser.parse_args(argv)


def main(argv=None):
    """命令行入口：读矩阵、画图、保存。"""
    args = parse_args(argv)
    try:
        matrix, subjects = load_matrix(args.matrix)
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.subjects is not None:
        subjects = args.subjects
    output_path = args.output or args.matrix.with_suffix(".png")
    try:
        plot_bubble_heatmap(
            matrix,
            subjects=subjects,
            output_path=output_path,
            panel_label=args.panel_label,
            max_marker=args.max_marker,
            min_marker=args.min_marker,
            dpi=args.dpi,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"已保存热图：{output_path}（{len(matrix)} × {len(matrix)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
