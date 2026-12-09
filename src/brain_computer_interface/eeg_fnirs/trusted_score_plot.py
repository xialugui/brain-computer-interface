"""按论文 Figure 5C 的样式画可信分数折线图。

原图特征
--------
* 红色折线 + 空心方形标记；
* 峰值用红色椭圆圈出，旁边标注四位小数；
* 从峰值垂直向下的红色虚线；
* 只保留左、下两条坐标轴边框，刻度朝外；
* 左上角分图标号（``C``），标题给出数据集与模态。

Usage
-----
    # 对目录下每个 split_*/trusted_scores.csv 各画一张
    python src/brain_computer_interface/eeg_fnirs/trusted_score_plot.py \\
        --input outputs/eeg_fnirs/wasserstein_paper_band0.5-40

    # 只画单个 csv
    python src/brain_computer_interface/eeg_fnirs/trusted_score_plot.py \\
        --input outputs/eeg_fnirs/wasserstein_paper_band0.5-40/split_B_raw/trusted_scores.csv
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 只保存文件，避免无 GUI 环境下的 backend 报错

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

#: 曲线、标记与标注使用的红色
CURVE_COLOR = "#D6202A"

#: 贴近论文排版的字体设置
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.linewidth": 1.0,
}

DEFAULT_TITLE = "The optimal source template for Dataset_MI (EEG)"


def load_scores(path):
    """读取 ``trusted_scores.csv``，返回按受试者编号升序排好的 ``(subjects, scores)``。

    ``csv`` 本身是按 T 降序写的，画折线前必须重新按编号排序，否则曲线会乱跳。
    """
    with Path(path).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} 是空文件")
    pairs = sorted(
        (int(row["subject"]), float(row["trusted_score"])) for row in rows
    )
    subjects = np.array([pair[0] for pair in pairs], dtype=int)
    scores = np.array([pair[1] for pair in pairs], dtype=float)
    return subjects, scores


def plot_trusted_scores(
    subjects,
    scores,
    output_path=None,
    panel_label=None,
    title=DEFAULT_TITLE,
    figsize=(7.4, 3.0),
    dpi=300,
    ylim=(0.0, 0.8),
    color=CURVE_COLOR,
):
    """画一张论文 Figure 5C 风格的可信分数折线图。

    Parameters
    ----------
    subjects : sequence of int
        受试者编号。
    scores : sequence of float
        对应的可信分数 ``T_k``。
    output_path : str or pathlib.Path, optional
        保存路径；省略时只返回 figure。
    panel_label : str, optional
        左上角分图标号，例如 ``"C"``。
    title : str
        图内标题。
    figsize : tuple of float
        画布尺寸（英寸）；默认比例接近论文的分图。
    dpi : int
        保存分辨率。
    ylim : tuple of float
        纵轴范围；论文为 ``0–0.8``。
    color : str
        曲线颜色。

    Returns
    -------
    matplotlib.figure.Figure
        生成的 figure。
    """
    subjects = np.asarray(subjects, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if subjects.size != scores.size:
        raise ValueError(
            f"subjects 与 scores 长度不一致：{subjects.size} vs {scores.size}"
        )
    order = np.argsort(subjects)
    subjects, scores = subjects[order], scores[order]

    best = int(np.argmax(scores))
    best_x, best_y = int(subjects[best]), float(scores[best])

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=figsize, facecolor="white")
        axes = figure.add_axes([0.105, 0.19, 0.815, 0.60])

        axes.plot(
            subjects,
            scores,
            color=color,
            linewidth=1.2,
            marker="s",
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.2,
            zorder=3,
        )

        # 峰值向下的红色虚线
        axes.plot(
            [best_x, best_x],
            [ylim[0], best_y],
            linestyle="--",
            linewidth=1.0,
            color=color,
            zorder=1,
        )

        # 圈住峰值的椭圆
        span = max(int(subjects.max()) - int(subjects.min()), 1)
        width = span * 0.06
        height = (ylim[1] - ylim[0]) * 0.10
        axes.add_patch(
            Ellipse(
                (best_x, best_y),
                width=width,
                height=height,
                facecolor="none",
                edgecolor=color,
                linewidth=1.2,
                zorder=4,
            )
        )
        # 峰值数值（放在椭圆左下方，避免压住曲线）
        axes.annotate(
            f"{best_y:.4f}",
            xy=(best_x, best_y),
            xytext=(-13, -12),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=9.5,
            color="black",
        )

        # 横轴留到最后一个编号之后，否则末位受试者的标记会被右边界裁掉
        x_max = int(subjects.max()) + 1
        axes.set_xlim(0, x_max)
        # 纵轴留出椭圆的空间，避免峰值贴顶时被裁
        y_top = ylim[1]
        if best_y + height / 2 > y_top - (ylim[1] - ylim[0]) * 0.03:
            y_top = best_y + height
        axes.set_ylim(ylim[0], y_top)
        axes.set_xticks(np.arange(0, x_max + 1, 5))
        axes.set_yticks(np.round(np.arange(ylim[0], y_top + 1e-9, 0.2), 2))
        axes.set_xlabel("Subject", fontsize=11)
        axes.set_ylabel("Trusted score", fontsize=11)
        axes.tick_params(direction="out", length=4, labelsize=10)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)

        axes.set_title(title, fontsize=10.5, pad=10)
        # 标题右侧单独标出最优受试者编号
        axes.text(
            0.90,
            1.045,
            f"{best_x}",
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=10.5,
        )

        if panel_label:
            figure.text(
                0.012,
                0.94,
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
        description="画论文 Figure 5C 风格的可信分数折线图"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="目录（逐个 split_*/trusted_scores.csv 出图）或单个 csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="目录模式下为输出目录（默认与输入同目录）；csv 模式下为输出文件",
    )
    parser.add_argument("--panel-label", default="C", help="左上角分图标号")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="图内标题")
    parser.add_argument("--dpi", type=int, default=300, help="输出分辨率")
    return parser.parse_args(argv)


def main(argv=None):
    """命令行入口。"""
    args = parse_args(argv)

    if args.input.is_dir():
        targets = sorted(args.input.glob("split_*/trusted_scores.csv"))
        if not targets:
            print(f"{args.input} 下没有 split_*/trusted_scores.csv")
            return 1
        output_dir = args.output or args.input
        for path in targets:
            subjects, scores = load_scores(path)
            output = output_dir / f"trusted_score_{path.parent.name}.png"
            plot_trusted_scores(
                subjects,
                scores,
                output_path=output,
                panel_label=args.panel_label,
                title=args.title,
                dpi=args.dpi,
            )
            print(f"已保存：{output}")
        return 0

    subjects, scores = load_scores(args.input)
    output = args.output or args.input.with_suffix(".png")
    plot_trusted_scores(
        subjects,
        scores,
        output_path=output,
        panel_label=args.panel_label,
        title=args.title,
        dpi=args.dpi,
    )
    print(f"已保存：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
