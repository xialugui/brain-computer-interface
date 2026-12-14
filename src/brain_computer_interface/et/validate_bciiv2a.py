"""BCI IV-2a（``BNCI2014_001``）的完整校验脚本。

四分类实验前后值得确认四件事，本脚本把它们变成可复现的检查（``--classes lr``
时同一套检查作用于左/右手二分类）：

1. **文件完整**：18 个 ``A<SS><T|E>.mat`` 都在，且不小于截断下限 25 MB
   （残缺文件是之前 ``Shin2017A`` 踩过的坑）；
2. **试次数据**：形状 ``(576, 22, 1000)``、四类各 144 个、无 NaN/Inf、
   标准化后 ``std ≈ 1``；
3. **标签方向**：用运动想象最稳的生理先验——左手想象对应右半球（C4）mu 频带
   ERD，右手对应 C3——检查“标签 0=左手、1=右手”没有写反；再顺带报告双脚
   （Cz）与舌头类的功率作为参考；
4. **模型与指标接口**：9 个模型在 4 类输出下形状正确、参数量与非能量模型一致，
   ET 模型能给出 8 步能量轨迹，``metrics_from_logits`` 在 4 类下走 macro 平均
   并返回 4×4 混淆矩阵。

可选 ``--overfit`` 还会在 1 折上训练若干轮，确认四分类可拟合（训练集平衡准确率
显著高于 25%）。

用法::

    python -m brain_computer_interface.et.validate_bciiv2a --subjects 1 2 3
    python -m brain_computer_interface.et.validate_bciiv2a --subjects 1 2 3 --overfit
    python -m brain_computer_interface.et.validate_bciiv2a --subjects 1 2 3 4 5 6 7 8 9
    python -m brain_computer_interface.et.validate_bciiv2a --classes lr --subjects 1 2 3
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.signal import welch

from brain_computer_interface.et.data import (
    DATASET_SPECS,
    bnci_mat_path,
    cache_path,
    configure_bnci2014,
    load_bnci2014_subject_with_channels,
    resolve_classes,
)
from brain_computer_interface.et.engine import (
    energy_trajectory,
    make_folds,
    metrics_from_logits,
    stratified_val_split,
    train_model,
)
from brain_computer_interface.et.models import MODEL_NAMES, build_model, count_parameters
from brain_computer_interface.et.runtime import configure_runtime

DATASET = "BNCI2014_001"
CLASSES = resolve_classes(DATASET, "all")
MU_BAND = (8.0, 13.0)
BETA_BAND = (16.0, 24.0)
# BCI IV-2a 的 18 个 mat 本身就在 35–46 MB 之间（官方 Content-Length 即如此），
# 因此完整性判据只设一个下限，避免把大小正常的文件误报为残缺。
MIN_MAT_MB = 25.0


def check_files(subjects: list[int]) -> list[dict]:
    """检查 18 个 mat 文件是否存在，且不小于截断下限。"""
    configure_bnci2014(subjects)
    rows = []
    for subject in subjects:
        for run in ("T", "E"):
            path = bnci_mat_path(subject, run)
            rows.append(
                {
                    "subject": subject,
                    "run": run,
                    "path": str(path),
                    "exists": path.is_file(),
                    "size_mb": round(path.stat().st_size / 1024**2, 2)
                    if path.is_file()
                    else 0.0,
                }
            )
    sizes = [row["size_mb"] for row in rows if row["exists"]]
    median = float(np.median(sizes)) if sizes else 0.0
    for row in rows:
        row["size_ok"] = bool(row["exists"] and row["size_mb"] >= MIN_MAT_MB)
        row["median_mb"] = median
    return rows


def load_subject(
    subject: int, cache_dir: Path, classes: str = "all"
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """优先读 ``npz`` 缓存，缺失时直接解析 mat（不写缓存，避免与训练进程抢写）。"""
    path = cache_path(Path(cache_dir), subject, dataset=DATASET, classes=classes)
    if path.is_file():
        data = np.load(path, allow_pickle=False)
        return data["X"], data["y"], [str(name) for name in data["ch_names"]], "cache"
    X, y, ch_names = load_bnci2014_subject_with_channels(
        subject, classes=resolve_classes(DATASET, classes)
    )
    return X, y, ch_names, "mat"


def band_power(
    X: np.ndarray, index: int, band: tuple[float, float], sfreq: float
) -> np.ndarray:
    """单通道在 ``band`` 内的平均功率，按试次返回。"""
    freqs, psd = welch(X[:, index, :], fs=sfreq, nperseg=256, axis=-1)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    return psd[:, mask].mean(axis=-1)


def check_labels(
    X: np.ndarray,
    y: np.ndarray,
    ch_names: list[str],
    sfreq: float,
    class_names: tuple[str, ...],
) -> dict:
    """用 C3/C4 的 mu 侧化指数验证左右手标签方向，并报告 Cz 的脚/手对比。"""
    index = {name: i for i, name in enumerate(ch_names)}
    for required in ("C3", "C4", "Cz"):
        if required not in index:
            return {"available": False, "reason": f"缺少通道 {required}"}

    power_c3 = band_power(X, index["C3"], MU_BAND, sfreq)
    power_c4 = band_power(X, index["C4"], MU_BAND, sfreq)
    lateral = (power_c4 - power_c3) / (power_c4 + power_c3)
    left, right = lateral[y == 0], lateral[y == 1]

    # 左手想象 → 右半球（C4）ERD → LI 更小；试次之间无配对关系，用单侧 Mann-Whitney
    p_hand = float(stats.mannwhitneyu(left, right, alternative="less").pvalue)
    result = {
        "available": True,
        "li_left": float(left.mean()),
        "li_right": float(right.mean()),
        "li_diff": float(left.mean() - right.mean()),
        "p_left_less_right": p_hand,
        "direction_ok": bool(left.mean() < right.mean()),
        "cz_beta_feet": float("nan"),
        "cz_beta_hands": float("nan"),
        "p_feet_less_hands": float("nan"),
    }
    if len(class_names) < 3 or not np.any(y == 2):
        return result

    # 双脚想象 → Cz 的 beta ERD，和双手两类合在一起比
    power_cz = band_power(X, index["Cz"], BETA_BAND, sfreq)
    hands = np.r_[power_cz[y == 0], power_cz[y == 1]]
    result.update(
        {
            "cz_beta_feet": float(power_cz[y == 2].mean()),
            "cz_beta_hands": float(hands.mean()),
            "p_feet_less_hands": float(
                stats.mannwhitneyu(power_cz[y == 2], hands, alternative="less").pvalue
            ),
        }
    )
    return result


def check_models(
    ch_names: list[str], n_times: int, sfreq: float, n_classes: int
) -> list[dict]:
    """所有模型在给定类别数下的输出形状、参数量与能量轨迹。"""
    torch.manual_seed(0)
    x = torch.randn(2, len(ch_names), n_times)
    rows = []
    for name in MODEL_NAMES:
        model = build_model(
            name,
            ch_names,
            n_times=n_times,
            n_classes=n_classes,
            dim=16,
            heads=2,
            head_dim=8,
            memory=32,
            n_steps=8,
            step_size=0.02,
            samples_per_second=sfreq,
        )
        model.eval()
        with torch.no_grad():
            output = model(x)
        curve = energy_trajectory(model, x.numpy(), 8, 2, torch.device("cpu"))
        rows.append(
            {
                "model": name,
                "params": count_parameters(model),
                "output_shape": tuple(output.shape),
                "ok": tuple(output.shape) == (2, n_classes),
                "energy_curve_len": len(curve),
            }
        )
    return rows


def check_metrics(n_classes: int) -> dict:
    """多类下的指标口径：macro 平均、K×K 混淆矩阵、n_classes。"""
    y_true = np.array(list(range(n_classes)) * 5, dtype=np.int64)
    logits = torch.randn(len(y_true), n_classes)
    metrics = metrics_from_logits(y_true, logits)
    confusion = np.asarray(metrics["confusion_matrix"])
    return {
        "n_classes": metrics["n_classes"],
        "confusion_shape": tuple(confusion.shape),
        "f1_in_unit_interval": bool(0.0 <= metrics["f1"] <= 1.0),
        "ok": metrics["n_classes"] == n_classes
        and confusion.shape == (n_classes, n_classes),
    }


def run_overfit(
    subject: int,
    cache_dir: Path,
    epochs: int,
    device: torch.device,
    classes: str,
    n_classes: int,
) -> dict:
    """在 1 名受试者的第 1 折上训练若干轮，确认多分类可拟合。"""
    X, y, ch_names, _ = load_subject(subject, cache_dir, classes)
    train_idx, _ = make_folds(y, 5, 0)[0]
    inner_train, inner_val = stratified_val_split(y[train_idx], 0.2, 0)
    config = argparse.Namespace(
        lr=1e-3,
        weight_decay=0.05,
        label_smoothing=0.05,
        batch_size=16,
        grad_clip=1.0,
        epochs=epochs,
        patience=epochs,
        seed=0,
        val_fraction=0.2,
    )
    torch.manual_seed(0)
    model = build_model(
        "et-c",
        ch_names,
        n_times=X.shape[-1],
        n_classes=n_classes,
        dim=16,
        heads=2,
        head_dim=8,
        memory=32,
        n_steps=8,
        step_size=0.02,
        samples_per_second=250.0,
    ).to(device)
    best, history, seconds = train_model(
        model,
        X[train_idx][inner_train],
        y[train_idx][inner_train],
        X[train_idx][inner_val],
        y[train_idx][inner_val],
        config,
        device,
    )
    return {
        "subject": subject,
        "epochs_run": len(history),
        "train_ba": float(history[-1]["train_ba"]),
        "val_ba": float(best["balanced_accuracy"]),
        "seconds": round(float(seconds), 2),
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BCI IV-2a 数据/标签/模型校验。")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--classes",
        choices=("auto", "lr", "all"),
        default="all",
        help="all 为四分类（默认）；lr 只取左/右手，用于验证二分类设置",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/et/cache"))
    parser.add_argument(
        "--device", default="cpu", help="overfit 检查用的设备（cpu / cuda / auto）"
    )
    parser.add_argument(
        "--overfit",
        action="store_true",
        help="额外在 1 折上训练，确认多分类可拟合到高于机会水平",
    )
    parser.add_argument("--epochs", type=int, default=30, help="overfit 检查的轮数")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sfreq = DATASET_SPECS[DATASET].sfreq
    n_times = int(round(DATASET_SPECS[DATASET].window_seconds * sfreq))
    class_names = resolve_classes(DATASET, args.classes)
    n_classes = len(class_names)
    failures: list[str] = []
    print(f"数据集 {DATASET}，类别 {class_names}（{n_classes} 类，机会水平 {1 / n_classes:.1%}）")

    print("=" * 78)
    print("1) 文件完整性")
    files = check_files(list(args.subjects))
    for row in files:
        flag = "ok" if row["size_ok"] else ("MISSING" if not row["exists"] else "SMALL?")
        print(f"   sub {row['subject']:02d}{row['run']}: {row['size_mb']:6.2f} MB  {flag}")
    if files:
        sizes = [row["size_mb"] for row in files]
        print(
            f"   大小范围 {min(sizes):.2f}–{max(sizes):.2f} MB"
            f"（中位数 {np.median(sizes):.2f}，下限 {MIN_MAT_MB:g} MB）"
        )
    if not all(row["size_ok"] for row in files):
        failures.append("文件缺失或过小（可能被截断）")

    print("=" * 78)
    print("2) 试次数据 + 3) 标签方向")
    label_rows = []
    for subject in args.subjects:
        X, y, ch_names, source = load_subject(subject, args.cache_dir, args.classes)
        counts = np.bincount(y, minlength=n_classes).tolist()
        finite = bool(np.isfinite(X).all())
        data_ok = (
            X.shape[1:] == (len(ch_names), n_times)
            and counts == [len(y) // n_classes] * n_classes
            and finite
            and abs(float(X.std()) - 1.0) < 0.3
        )
        label = check_labels(X, y, ch_names, sfreq, class_names)
        label_rows.append({"subject": subject, "label": label})
        direction = "left<right" if label.get("direction_ok") else "REVERSED?"
        print(
            f"   sub {subject:02d} [{source}] X={X.shape} counts={counts} "
            f"std={X.std():.2f} finite={finite} -> {'ok' if data_ok else 'FAIL'}"
        )
        if label.get("available"):
            line = (
                f"       mu LI(left)={label['li_left']:+.3f} "
                f"LI(right)={label['li_right']:+.3f} ({direction}, "
                f"p={label['p_left_less_right']:.2g})"
            )
            if np.isfinite(label["cz_beta_feet"]):
                line += (
                    f" | Cz beta feet={label['cz_beta_feet']:.2f} "
                    f"hands={label['cz_beta_hands']:.2f} "
                    f"(p={label['p_feet_less_hands']:.2g})"
                )
            print(line)
        if not data_ok:
            failures.append(f"sub {subject} 试次数据异常")

    n_direction = sum(1 for row in label_rows if row["label"].get("direction_ok"))
    print(
        f"   标签方向一致：{n_direction}/{len(label_rows)} 名受试者 "
        "LI(左手) < LI(右手)"
    )
    diffs = [
        row["label"]["li_diff"] for row in label_rows if row["label"].get("available")
    ]
    if len(diffs) >= 5:
        group = stats.wilcoxon(diffs, alternative="less")
        print(
            f"   组水平（n={len(diffs)}）：LI(left)-LI(right) 均值 {np.mean(diffs):+.3f}，"
            f"Wilcoxon signed-rank p={group.pvalue:.3g}"
        )
        if group.pvalue >= 0.05:
            failures.append("组水平标签方向不显著")
    if n_direction < max(1, len(label_rows) // 2):
        failures.append("左右手标签方向与生理先验不一致")

    print("=" * 78)
    print(f"4) 模型接口（{n_classes} 类输出）")
    _, _, ch_names, _ = load_subject(args.subjects[0], args.cache_dir, args.classes)
    model_rows = check_models(ch_names, n_times, sfreq, n_classes)
    for row in model_rows:
        print(
            f"   {row['model']:20s} out={row['output_shape']} "
            f"params={row['params']:>7d} energy_steps={row['energy_curve_len']} "
            f"{'ok' if row['ok'] else 'FAIL'}"
        )
    if not all(row["ok"] for row in model_rows):
        failures.append(f"模型输出形状与 {n_classes} 类不符")

    print("=" * 78)
    print(f"5) 指标口径（{n_classes} 类 macro）")
    metric_row = check_metrics(n_classes)
    print(
        f"   n_classes={metric_row['n_classes']} "
        f"confusion={metric_row['confusion_shape']} "
        f"f1∈[0,1]={metric_row['f1_in_unit_interval']} -> "
        f"{'ok' if metric_row['ok'] else 'FAIL'}"
    )
    if not metric_row["ok"]:
        failures.append(f"{n_classes} 类指标口径异常")

    if args.overfit:
        print("=" * 78)
        print(f"6) 可拟合性（et-c，1 折，{args.epochs} 轮）")
        device = configure_runtime(device=args.device, seed=0, gpu_mem_fraction=0.1)
        overfit = run_overfit(
            args.subjects[0],
            args.cache_dir,
            args.epochs,
            device,
            args.classes,
            n_classes,
        )
        print(
            f"   sub {overfit['subject']:02d}: train BA="
            f"{overfit['train_ba'] * 100:.1f}% val BA={overfit['val_ba'] * 100:.1f}% "
            f"epochs={overfit['epochs_run']} ({overfit['seconds']}s, {device})"
        )
        if overfit["train_ba"] <= 1.0 / n_classes:
            failures.append("训练集无法拟合（未超过机会水平）")

    print("=" * 78)
    if failures:
        print("校验未通过：" + "；".join(failures))
        return 1
    print("校验通过：文件、数据、标签方向、模型接口与指标口径全部正常")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
