"""在所有受试者上训练 EEGBaseNet（MOABB ``Shin2017A``），保存指标与权重。

本脚本把 ``reproduction.py``（marimo notebook）里的预处理、滑窗与训练过程
整理成可在命令行批量运行的流程：逐受试者做分层 k 折交叉验证，把每一折的
测试集指标、混淆矩阵、逐试次预测与模型权重落盘，最后汇总成
``summary.json`` / ``summary.csv`` / ``summary.md``。

协议与 ``reproduction.py`` 保持一致：

* 数据：``MOABBDataset("Shin2017A")``，30 个 EEG 通道，200 Hz，10 s 任务窗
  → 每个试次 ``30 × 2000``；
* 预处理：可选工频陷波 → 丢弃 EOG/Stim 通道 → V 转 µV → 0.5–40 Hz 带通
  → 指数滑动标准化；
* 模型：``EEGBaseNet``（F1 = 16，F2 = F1 × D，D = 4）；
* 训练：Adam，lr = 1e-3，交叉熵，batch 16，最多 200 epoch，训练折内再分层
  留出 20% 做验证集并早停（patience = 20）。

Usage
-----
    # 本机已有的全部受试者
    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py

    # 指定受试者与输出目录
    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py \\
        --subjects 1 2 5 --epochs 40 --output-dir outputs/eeg_fnirs/eegbasenet

    # 允许 moabb 下载缺失的受试者（官方源很慢，谨慎使用）
    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py --allow-download
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from braindecode import EEGClassifier
from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import (
    Preprocessor,
    create_windows_from_events,
    exponential_moving_standardize,
    preprocess,
)
from braindecode.util import set_random_seeds
from moabb.datasets.download import get_dataset_path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from skorch.callbacks import EarlyStopping
from skorch.dataset import ValidSplit

from brain_computer_interface.eeg_fnirs.eegbasenet import EEGBaseNet

DATASET_NAME = "Shin2017A"
# Shin2017A 共 29 名受试者，编号 1-29
ALL_SUBJECTS = tuple(range(1, 30))
# 左/右手运动想象的标签编码，与 reproduction.py 的 mapping 一致
MAPPING = {"left_hand": 0, "right_hand": 1}
CLASS_NAMES = ["left_hand", "right_hand"]
# 交叉验证与汇总使用的指标（与 reproduction.py 的 scoring 一致）
METRIC_NAMES = ("accuracy", "precision", "recall", "f1")
# 论文（Chen et al., Adv. Sci. 2025, Figure 5E）公开 MI 数据集上的单模态基准
PAPER_ACCURACY = 75.86


def eeg_root() -> Path:
    """返回 moabb 存放 Shin2017 EEG 数据的根目录（``…/MNE-eegfnirs-data``）。"""
    return Path(get_dataset_path("BBCIFNIRS", None)) / "MNE-eegfnirs-data"


def subject_data_dir(subject: int) -> Path:
    """返回单个受试者 EEG 数据所在目录，与 ``moabb.eeg_data_path`` 一致。"""
    return eeg_root() / "EEG" / f"subject {subject:02d}" / "with occular artifact"


def is_available(subject: int) -> bool:
    """判断受试者的 ``cnt.mat`` / ``mrk.mat`` 是否已经落盘。"""
    directory = subject_data_dir(subject)
    return (directory / "cnt.mat").is_file() and (directory / "mrk.mat").is_file()


def resolve_subjects(requested, allow_download=False):
    """确定本次要跑的受试者列表，缺失者给出警告并跳过。

    Parameters
    ----------
    requested : list[int] | None
        命令行指定的受试者；为 ``None`` 时使用 ``Shin2017A`` 的全部 29 名受试者。
    allow_download : bool
        是否允许 moabb 自动下载缺失的受试者。官方数据源单连接只有约 13 KB/s，
        下载 5 名受试者的一包约需数小时，因此默认关闭。

    Returns
    -------
    subjects : list[int]
        实际可以运行的受试者（按编号升序）。
    skipped : list[int]
        因数据缺失被跳过的受试者。
    """
    candidates = list(ALL_SUBJECTS if requested is None else requested)
    subjects, skipped = [], []
    for subject in candidates:
        if is_available(subject):
            subjects.append(subject)
        elif allow_download:
            subjects.append(subject)
        else:
            skipped.append(subject)
    if skipped:
        print(
            f"[warn] 本地缺少 {len(skipped)} 名受试者的数据，已跳过：{skipped}\n"
            f"       数据目录：{subject_data_dir(skipped[0])}\n"
            f"       如需自动下载请加 --allow-download（官方源较慢）。"
        )
    return subjects, skipped


def load_subject(subject, window_seconds=10.0, notch_hz=50.0):
    """加载并预处理单个受试者，返回 ``(X, y)``。

    ``X`` 形状为 ``(n_trials, n_chans, n_times)``，例如 ``(60, 30, 2000)``，
    单位为 µV；``y`` 中 0 为左手、1 为右手运动想象。

    只关心张量时用这个函数；需要通道名（例如构造头皮地形图）时用
    ``load_subject_with_channels``。
    """
    X, y, _ = load_subject_with_channels(
        subject, window_seconds=window_seconds, notch_hz=notch_hz
    )
    return X, y


def load_subject_with_channels(subject, window_seconds=10.0, notch_hz=50.0):
    """加载并预处理单个受试者，返回 ``(X, y, ch_names)``。

    ``X`` 形状为 ``(n_trials, n_chans, n_times)``，例如 ``(60, 30, 2000)``，
    单位为 µV；``y`` 中 0 为左手、1 为右手运动想象；``ch_names`` 是预处理
    （挑选 EEG 通道）之后剩下的通道名，顺序与 ``X`` 的第二维一致。

    Parameters
    ----------
    subject : int
        受试者编号（1-29）。
    window_seconds : float
        单个试次的窗长（秒），论文协议为 10 s。
    notch_hz : float
        带通之前的工频陷波频率，0 表示不陷波。论文只写了 0.5–50 Hz 带通，
        但 ``Shin2017A`` 受试者 05 的第 1 个 session 被 50 Hz 工频主导
        （峰峰值约 1400 µV），因此默认保留陷波，详见 ``REPRODUCTION.md``。
    """
    dataset = MOABBDataset(
        dataset_name=DATASET_NAME,
        subject_ids=[subject],
        dataset_kwargs={"accept": True},
    )
    sfreq = float(dataset.datasets[0].raw.info["sfreq"])

    preprocessors = []
    if notch_hz:
        # 陷波必须在通道挑选之前，才能压掉 EOG 通道上的工频串扰
        preprocessors.append(
            Preprocessor("notch_filter", freqs=notch_hz, apply_on_array=False)
        )
    preprocessors += [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: np.multiply(data, 1e6)),  # V -> µV
        Preprocessor("filter", l_freq=0.5, h_freq=40),
        Preprocessor(
            exponential_moving_standardize,
            factor_new=1e-3,
            init_block_size=1000,
        ),
    ]
    preprocess(dataset, preprocessors, n_jobs=1)

    window_size_samples = int(window_seconds * sfreq)
    windows = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=window_size_samples,
        window_stride_samples=window_size_samples,
        mapping=MAPPING,
        preload=True,
    )
    X = np.stack([windows[i][0] for i in range(len(windows))]).astype(np.float32)
    y = np.array([windows[i][1] for i in range(len(windows))], dtype=np.int64)
    ch_names = list(dataset.datasets[0].raw.info["ch_names"])
    return X, y, ch_names


def compute_metrics(y_true, y_pred):
    """计算与 ``reproduction.py`` 一致的分类指标，外加平衡准确率与混淆矩阵。"""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "n_test": int(len(y_true)),
    }


def build_classifier(args, n_chans, n_times, device):
    """按 ``reproduction.py`` 的超参数构造 skorch ``EEGClassifier``。"""
    callbacks = []
    if args.val_fraction > 0:
        # 训练折内再分层留出验证集，用于早停并保留最优 epoch 的权重
        train_split = ValidSplit(args.val_fraction, stratified=True)
        if args.patience > 0:
            callbacks = [EarlyStopping(patience=args.patience)]
    else:
        train_split = None

    return EEGClassifier(
        EEGBaseNet,
        module__f1=args.f1,
        module__d=args.d,
        module__n_outputs=len(CLASS_NAMES),
        module__n_chans=n_chans,
        module__n_times=n_times,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=torch.optim.Adam,
        optimizer__lr=args.learning_rate,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        train_split=train_split,
        callbacks=callbacks,
        device=device,
        verbose=0,
    )


def run_fold(subject, fold, train_idx, test_idx, X, y, args, device, fold_path):
    """训练并评估一折，把权重、指标与逐试次预测写入 ``fold_path``。"""
    seed = args.seed + fold
    set_random_seeds(seed=seed, cuda=str(device).startswith("cuda"))
    clf = build_classifier(args, X.shape[1], X.shape[2], device)

    started = time.perf_counter()
    clf.fit(X[train_idx], y[train_idx])
    train_seconds = time.perf_counter() - started

    y_true = y[test_idx]
    y_pred = clf.predict(X[test_idx])
    y_proba = clf.predict_proba(X[test_idx])
    metrics = compute_metrics(y_true, y_pred)

    history = clf.history
    # skorch 1.x 的 History 是 list 子类，to_list() 得到逐 epoch 的指标字典
    epoch_records = history.to_list()
    valid_accuracies = [
        record["valid_acc"] for record in epoch_records if "valid_acc" in record
    ]

    payload = {
        "subject": subject,
        "fold": fold,
        "seed": seed,
        "n_chans": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "class_names": CLASS_NAMES,
        "hyperparameters": {
            "f1": args.f1,
            "d": args.d,
            "n_outputs": len(CLASS_NAMES),
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "val_fraction": args.val_fraction,
            "patience": args.patience,
            "notch_hz": args.notch,
        },
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_proba": y_proba.tolist(),
        "metrics": metrics,
        "epochs_run": int(len(history)),
        "best_valid_accuracy": (
            float(np.max(valid_accuracies)) if len(valid_accuracies) else None
        ),
        "train_seconds": round(train_seconds, 2),
        "model_state_dict": clf.module_.state_dict(),
    }
    torch.save(payload, fold_path)
    return payload


def load_fold(fold_path):
    """读取已保存的折结果（``--resume`` 时复用）。"""
    return torch.load(fold_path, map_location="cpu", weights_only=False)


def write_predictions_csv(path, payloads):
    """把某一受试者所有折的逐试次预测写成 CSV。"""
    lines = ["fold,sample_index,y_true,y_pred,prob_left,prob_right"]
    for payload in payloads:
        for index, truth, pred, proba in zip(
            payload["test_indices"],
            payload["y_true"],
            payload["y_pred"],
            payload["y_proba"],
        ):
            lines.append(
                f"{payload['fold']},{index},{truth},{pred},{proba[0]:.6f},{proba[1]:.6f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_subject(subject, args, device, output_dir):
    """跑完一个受试者的分层 k 折交叉验证，并落盘指标、预测与权重。

    Returns
    -------
    dict
        该受试者的汇总记录（每折指标、均值与标准差、权重文件路径）。
    """
    subject_dir = output_dir / "subjects" / f"subject_{subject:02d}"
    weights_dir = subject_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_subject(
        subject, window_seconds=args.window_seconds, notch_hz=args.notch
    )
    counts = np.bincount(y, minlength=len(CLASS_NAMES))
    print(
        f"[subject {subject:02d}] X={X.shape} y={y.shape} "
        f"classes={dict(zip(CLASS_NAMES, counts.tolist()))}"
    )

    splitter = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    payloads, weight_files = [], []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        fold_path = weights_dir / f"fold_{fold}.pt"
        if args.resume and fold_path.is_file():
            payload = load_fold(fold_path)
            print(f"  fold {fold}/{args.folds}: 复用已有权重 {fold_path.name}")
        else:
            payload = run_fold(
                subject, fold, train_idx, test_idx, X, y, args, device, fold_path
            )
            print(
                f"  fold {fold}/{args.folds}: "
                f"acc={payload['metrics']['accuracy'] * 100:.2f}% "
                f"f1={payload['metrics']['f1'] * 100:.2f}% "
                f"epochs={payload['epochs_run']} "
                f"time={payload['train_seconds']:.1f}s"
            )
        payloads.append(payload)
        weight_files.append(str(fold_path))

    write_predictions_csv(subject_dir / "predictions.csv", payloads)

    metrics = {}
    for name in METRIC_NAMES:
        values = np.array([payload["metrics"][name] for payload in payloads])
        metrics[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "folds": values.tolist(),
        }

    record = {
        "subject": subject,
        "n_trials": int(len(y)),
        "n_chans": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "folds": args.folds,
        "metrics": metrics,
        "balanced_accuracy": float(
            np.mean([payload["metrics"]["balanced_accuracy"] for payload in payloads])
        ),
        "confusion_matrices": [
            payload["metrics"]["confusion_matrix"] for payload in payloads
        ],
        "train_seconds_total": float(
            sum(payload["train_seconds"] for payload in payloads)
        ),
        "weight_files": weight_files,
    }
    (subject_dir / "metrics.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[subject {subject:02d}] "
        + " | ".join(
            f"{name}={metrics[name]['mean'] * 100:.2f}"
            f"±{metrics[name]['std'] * 100:.2f}%"
            for name in METRIC_NAMES
        )
    )
    return record


def build_summary(records, args, subjects, skipped):
    """汇总所有受试者的结果，并给出跨受试者的均值 ± 标准差。"""
    per_subject = {
        f"{record['subject']:02d}": {
            "n_trials": record["n_trials"],
            "accuracy": record["metrics"]["accuracy"],
            "precision": record["metrics"]["precision"],
            "recall": record["metrics"]["recall"],
            "f1": record["metrics"]["f1"],
        }
        for record in records
    }

    overall = {}
    for name in METRIC_NAMES:
        values = np.array([record["metrics"][name]["mean"] for record in records])
        overall[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    return {
        "dataset": DATASET_NAME,
        "subjects": per_subject,
        "overall": overall,
        "paper_accuracy": PAPER_ACCURACY,
        "protocol": {
            "folds": args.folds,
            "epochs": args.epochs,
            "patience": args.patience,
            "val_fraction": args.val_fraction,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "f1": args.f1,
            "d": args.d,
            "seed": args.seed,
            "window_seconds": args.window_seconds,
            "notch_hz": args.notch,
            "device": args.device_resolved,
            "torch_version": torch.__version__,
        },
        "finished_subjects": subjects,
        "skipped_subjects": skipped,
    }


def write_summary(output_dir, summary):
    """把汇总结果写成 summary.json / summary.csv / summary.md。"""
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    header = ["subject", "n_trials"]
    for name in METRIC_NAMES:
        header += [name, f"{name}_std"]
    rows = [",".join(header)]
    for subject, values in summary["subjects"].items():
        cells = [subject, str(values["n_trials"])]
        for name in METRIC_NAMES:
            cells += [
                f"{values[name]['mean'] * 100:.2f}",
                f"{values[name]['std'] * 100:.2f}",
            ]
        rows.append(",".join(cells))
    overall = summary["overall"]
    mean_cells = ["mean", ""]
    for name in METRIC_NAMES:
        mean_cells += [
            f"{overall[name]['mean'] * 100:.2f}",
            f"{overall[name]['std'] * 100:.2f}",
        ]
    rows.append(",".join(mean_cells))
    (output_dir / "summary.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    lines = [
        f"# EEGBaseNet on {summary['dataset']} —— 逐受试者结果",
        "",
        f"- 完成受试者：{len(summary['subjects'])} 名"
        f"（跳过：{summary['skipped_subjects'] or '无'}）",
        f"- 每名受试者 {summary['protocol']['folds']} 折分层交叉验证，"
        "表内为折均值 ± 折标准差（%），最后一行为跨受试者均值 ± 标准差",
        f"- 论文公开数据集单模态基准：{summary['paper_accuracy']:.2f}%",
        "",
        "| subject | accuracy | precision | recall | F1 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for subject, values in summary["subjects"].items():
        lines.append(
            f"| {subject} | "
            + " | ".join(
                f"{values[name]['mean'] * 100:.2f} ± {values[name]['std'] * 100:.2f}"
                for name in METRIC_NAMES
            )
            + " |"
        )
    lines.append(
        "| **mean** | "
        + " | ".join(
            f"**{overall[name]['mean'] * 100:.2f} ± "
            f"{overall[name]['std'] * 100:.2f}**"
            for name in METRIC_NAMES
        )
        + " |"
    )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv=None):
    """命令行参数；默认值与 ``reproduction.py`` 的训练配置一致。"""
    parser = argparse.ArgumentParser(
        description="在所有受试者上训练 EEGBaseNet 并保存指标与权重。"
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=None,
        help="要跑的受试者编号，例如 --subjects 1 2 5；缺省为本机已有的全部受试者",
    )
    parser.add_argument("--folds", type=int, default=5, help="分层交叉验证折数")
    parser.add_argument("--epochs", type=int, default=200, help="每折最大训练轮数")
    parser.add_argument(
        "--patience", type=int, default=20, help="早停耐心值，0 表示不早停"
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="训练折内为早停留出的验证集比例，0 表示不留",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--f1", type=int, default=16, help="Conv1 滤波器个数")
    parser.add_argument("--d", type=int, default=4, help="通道扩展倍数，F2 = F1 * D")
    parser.add_argument("--seed", type=int, default=42, help="交叉验证划分与训练种子")
    parser.add_argument(
        "--window-seconds", type=float, default=10.0, help="单试次窗长（秒）"
    )
    parser.add_argument(
        "--notch",
        type=float,
        default=50.0,
        help="带通前工频陷波频率，0 关闭；关掉后与 reproduction.py 完全一致",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="训练设备，auto 表示有 GPU 就用 GPU",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eeg_fnirs/eegbasenet"),
        help="结果与权重的保存目录",
    )
    parser.add_argument(
        "--resume", action="store_true", help="已存在的折权重直接复用，不重新训练"
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="允许 moabb 自动下载缺失受试者（官方源很慢，默认只跑本地已有数据）",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.device == "auto":
        args.device_resolved = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        args.device_resolved = args.device
    device = args.device_resolved
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    subjects, skipped = resolve_subjects(args.subjects, args.allow_download)
    if not subjects:
        print(
            "没有可运行的受试者：本地缺少 Shin2017A 数据，"
            "请先下载或使用 --allow-download。\n"
            f"期望的数据目录形如 {subject_data_dir(1)}"
        )
        return 1

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "subjects": subjects},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"device={device} | subjects={subjects} | folds={args.folds} "
        f"| epochs={args.epochs} | output={output_dir}"
    )

    records, errors = [], {}
    started = time.perf_counter()
    for subject in subjects:
        try:
            records.append(run_subject(subject, args, device, output_dir))
        except Exception as error:  # 单个受试者失败不应中断整批实验
            errors[subject] = f"{type(error).__name__}: {error}"
            print(f"[subject {subject:02d}] 训练失败，已跳过：{errors[subject]}")

    if not records:
        print("所有受试者都训练失败，未生成汇总。")
        return 1

    summary = build_summary(records, args, subjects, skipped)
    summary["errors"] = errors
    write_summary(output_dir, summary)

    overall = summary["overall"]
    print("\n" + "=" * 68)
    for name in METRIC_NAMES:
        print(
            f"{name:>9}: {overall[name]['mean'] * 100:.2f} "
            f"± {overall[name]['std'] * 100:.2f}%"
        )
    print(f"受试者数: {len(records)}（跳过 {len(skipped)}，失败 {len(errors)}）")
    print(
        f"论文基准: {PAPER_ACCURACY:.2f}% | 总耗时: "
        f"{time.perf_counter() - started:.1f}s"
    )
    print(f"结果目录: {output_dir}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
