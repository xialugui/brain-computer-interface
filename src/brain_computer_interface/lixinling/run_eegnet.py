"""用 EEGNet（braindecode）对 lixinling 静息态 EEG 做 AD vs HC 分类。

与 ADformer/文献常见的防泄漏设置对齐的端到端基线：

1. 读取 ``outputs/lixinling/preprocessed/<组别>-<被试>_resting_eeg.fif``，
   降采样到 ``--sfreq``（默认 100 Hz），逐通道 z-score（默认，
   ``--norm none`` 可关闭），按 ``--window-seconds``（默认 2 s）和
   ``--overlap``（默认 0.5）滑动切窗；
2. 逐被试留一法（``--cv`` 固定为 loo，共 23 折）；每折在训练被试内按被试
   抽 1 名 AD 与 ``val_fraction`` 比例的 HC 作验证集早停（其余训练）；
   同一被试的全部窗只出现在训练侧或测试侧；
3. 模型为 braindecode 的 ``EEGNet``（F1=8、D=2、kernel=64、drop_prob=0.25）；
   损失带折内类别权重与 label smoothing，AdamW + 余弦退火，验证集
   balanced accuracy 早停；
4. 测试折把同一被试各窗的 AD 概率取平均得到被试级预测，计算 ROC-AUC、
   balanced accuracy、灵敏度/特异度、bootstrap 95% CI 与固定预测下的
   标签置换 p 值（epoch 级指标仅作参考）。

结果写到 ``outputs/lixinling/eegnet/summary.json``，每折存于
``outputs/lixinling/eegnet/folds/fold_*.json``，支持 ``--resume`` 与
``--fold-range START END`` 分批运行。

Usage
-----
    python -m brain_computer_interface.lixinling.run_eegnet
    python -m brain_computer_interface.lixinling.run_eegnet --smoke
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import torch
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from brain_computer_interface.et.runtime import (
    configure_runtime,
    describe as describe_device,
)
from brain_computer_interface.lixinling.dataset import list_subjects

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "eegnet"
DEFAULT_SFREQ = 100.0
DEFAULT_WINDOW_SECONDS = 2.0
DEFAULT_OVERLAP = 0.5


@dataclass
class TrainConfig:
    """单折训练超参。"""

    lr: float = 1e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    batch_size: int = 64
    grad_clip: float = 1.0
    epochs: int = 20
    patience: int = 8
    seed: int = 0
    class_weight: bool = True


def _cache_path(
    cache_dir: Path, sfreq: float, window_seconds: float, overlap: float, norm: str
) -> Path:
    """切窗缓存路径（采样率、窗长、重叠与归一化方式写进文件名）。"""
    return Path(cache_dir) / (
        f"epochs_{sfreq:g}Hz_{window_seconds:g}s_ov{overlap:g}_{norm}.npz"
    )


def build_dataset(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    *,
    sfreq: float = DEFAULT_SFREQ,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    overlap: float = DEFAULT_OVERLAP,
    norm: str = "zscore",
) -> dict:
    """读取全部被试、归一化并滑动切窗，返回可缓存成 npz 的 dict。"""
    subjects = list_subjects()
    X_parts, y_parts, group_parts = [], [], []
    subject_ids: list[str] = []
    subject_groups: list[str] = []
    ch_names: list[str] | None = None
    win = int(round(window_seconds * sfreq))
    stride = max(1, int(round(win * (1.0 - overlap))))

    for index, subject in enumerate(subjects):
        fif = Path(preprocessed_dir) / f"{subject.display_name}_resting_eeg.fif"
        if not fif.is_file():
            raise FileNotFoundError(f"缺少预处理文件 {fif}，请先跑 run_qc")
        raw = mne.io.read_raw_fif(fif, preload=True, verbose=False)
        raw.resample(sfreq, verbose=False)
        picks = mne.pick_types(raw.info, eeg=True, exclude=[])
        names = [raw.ch_names[i] for i in picks]
        if ch_names is None:
            ch_names = names
        elif names != ch_names:
            raise ValueError(f"{subject.display_name} 的通道顺序与前面被试不一致")
        data = np.asarray(raw.get_data(picks=picks) * 1e6, dtype=np.float32)  # µV
        del raw
        if norm == "zscore":
            data = (data - data.mean(axis=1, keepdims=True)) / (
                data.std(axis=1, keepdims=True) + 1e-6
            )
        elif norm != "none":
            raise ValueError(f"未知归一化方式 {norm!r}")
        starts = np.arange(0, data.shape[1] - win + 1, stride)
        if starts.size < 1:
            raise ValueError(f"{subject.display_name} 太短，切不出窗")
        epochs = np.stack([data[:, start : start + win] for start in starts])
        X_parts.append(np.ascontiguousarray(epochs, dtype=np.float32))
        y_parts.append(np.full(len(starts), subject.label, dtype=np.int64))
        group_parts.append(np.full(len(starts), index, dtype=np.int64))
        subject_ids.append(subject.subject_id)
        subject_groups.append(subject.group)
        logger.info(
            "{}  {} windows（{} 点 @ {:g} Hz，窗 {:g} s，overlap {:g}）",
            subject.display_name,
            len(starts),
            data.shape[1],
            sfreq,
            window_seconds,
            overlap,
        )
    return {
        "X": np.concatenate(X_parts),
        "y": np.concatenate(y_parts),
        "groups": np.concatenate(group_parts),
        "subject_ids": subject_ids,
        "subject_groups": subject_groups,
        "ch_names": list(ch_names or []),
    }


def load_dataset(
    preprocessed_dir: Path,
    cache_dir: Path,
    *,
    sfreq: float,
    window_seconds: float,
    overlap: float,
    norm: str,
    refresh: bool = False,
) -> dict:
    """读取（必要时生成）切窗缓存。"""
    path = _cache_path(cache_dir, sfreq, window_seconds, overlap, norm)
    if path.is_file() and not refresh:
        logger.info("读取切窗缓存 {}", path)
        with np.load(path, allow_pickle=False) as data:
            return {
                "X": data["X"],
                "y": data["y"],
                "groups": data["groups"],
                "subject_ids": [str(v) for v in data["subject_ids"]],
                "subject_groups": [str(v) for v in data["subject_groups"]],
                "ch_names": [str(v) for v in data["ch_names"]],
            }
    dataset = build_dataset(
        preprocessed_dir,
        sfreq=sfreq,
        window_seconds=window_seconds,
        overlap=overlap,
        norm=norm,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X=dataset["X"],
        y=dataset["y"],
        groups=dataset["groups"],
        subject_ids=np.array(dataset["subject_ids"], dtype="U32"),
        subject_groups=np.array(dataset["subject_groups"], dtype="U2"),
        ch_names=np.array(dataset["ch_names"], dtype="U16"),
    )
    logger.info("切窗缓存已写入 {}", path)
    return dataset


def _pick_validation_subjects(
    train_ids: list[int],
    subject_labels: np.ndarray,
    val_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """在训练折内部按被试抽取验证集（1 名 AD + val_fraction 的 HC）。"""
    if val_fraction <= 0:
        return sorted(int(i) for i in train_ids), []
    ad = [int(i) for i in train_ids if subject_labels[int(i)] == 1]
    hc = [int(i) for i in train_ids if subject_labels[int(i)] == 0]
    val: list[int] = []
    if len(ad) >= 2:
        val.append(int(rng.choice(ad)))
    if len(hc) >= 2:
        n_hc = min(max(1, int(round(val_fraction * len(hc)))), len(hc) - 1)
        val.extend(int(i) for i in rng.choice(hc, size=n_hc, replace=False))
    val_set = set(val)
    fit = [int(i) for i in train_ids if int(i) not in val_set]
    return sorted(fit), sorted(val)

def _build_model(
    n_chans: int,
    n_times: int,
    *,
    f1: int,
    d: int,
    kernel_length: int,
    drop_prob: float,
    window_seconds: float,
    sfreq: float,
):
    """构造 braindecode 的 EEGNet。"""
    from braindecode.models import EEGNet

    return EEGNet(
        n_chans=n_chans,
        n_outputs=2,
        n_times=n_times,
        F1=f1,
        D=d,
        kernel_length=kernel_length,
        drop_prob=drop_prob,
        input_window_seconds=window_seconds,
        sfreq=sfreq,
    )


@torch.no_grad()
def predict_logits(model, X, batch_size: int, device):
    """分批前向，返回 ``(len(X), 2)`` logits（CPU）。"""
    model.eval()
    outputs = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start : start + batch_size]).float().to(device)
        outputs.append(model(batch).cpu())
    return torch.cat(outputs)


def train_fold(model, X_fit, y_fit, X_val, y_val, config: TrainConfig, device):
    """按被试验证集早停训练一个折，返回 ``(best, history, seconds)``。"""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1)
    )
    weight = None
    if config.class_weight:
        counts = np.bincount(y_fit, minlength=2).astype(float)
        weight = torch.tensor(
            len(y_fit) / (2.0 * np.maximum(counts, 1.0)),
            dtype=torch.float32,
            device=device,
        )
    criterion = torch.nn.CrossEntropyLoss(
        weight=weight, label_smoothing=config.label_smoothing
    )
    X_tensor = torch.from_numpy(X_fit).float()
    y_tensor = torch.from_numpy(y_fit).long()
    rng = np.random.default_rng(config.seed)

    best = {"score": -np.inf, "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    history: list[dict] = []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(y_tensor))
        losses = []
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size]
            xb = X_tensor[index].to(device)
            yb = y_tensor[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if config.grad_clip and config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        if len(y_val):
            val_logits = predict_logits(model, X_val, config.batch_size, device)
            score = float(
                balanced_accuracy_score(y_val, val_logits.argmax(dim=1).numpy())
            )
        else:
            score = -float(np.mean(losses)) if losses else -np.inf
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_score": float(score),
            }
        )
        if score > best["score"]:
            best = {
                "score": float(score),
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
        elif config.patience and epoch - best["epoch"] >= config.patience:
            break
    model.load_state_dict(best["state"])
    return best, history, time.perf_counter() - started


def _binary_metrics(y_true, probabilities) -> dict:
    """二分类指标（正类 = AD = 1）。"""
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    pred = (prob >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan"),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(1 - y, 1 - pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def _bootstrap_auc(y_true, probabilities, *, n_boot: int = 1000, seed: int = 0) -> dict:
    """按类别分层的 bootstrap AUC 95% 置信区间。"""
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    pos = np.nonzero(y == 1)[0]
    neg = np.nonzero(y == 0)[0]
    if pos.size == 0 or neg.size == 0:
        return {"auc_ci_low": float("nan"), "auc_ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = np.concatenate(
            [rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        )
        values.append(float(roc_auc_score(y[index], prob[index])))
    low, high = np.percentile(values, [2.5, 97.5])
    return {"auc_ci_low": float(low), "auc_ci_high": float(high), "n_boot": int(n_boot)}


def _permutation_p(
    y_true, probabilities, *, n_permutations: int = 2000, seed: int = 0
) -> float:
    """固定预测下的标签置换 p 值（单侧：AUC >= 观测值的比例）。"""
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    observed = float(roc_auc_score(y, prob))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_permutations):
        if float(roc_auc_score(rng.permutation(y), prob)) >= observed - 1e-12:
            hits += 1
    return float((hits + 1) / (n_permutations + 1))

def _print_result(result: dict) -> None:
    """在终端打印被试级/窗口级指标与逐被试概率。"""
    metrics = result["subject_metrics"]
    print("=" * 72)
    print(f"model=EEGNet  params={result['n_params']}")
    print(
        f"subject-level: AUC={metrics['auc']:.3f} "
        f"(95% CI {metrics['auc_ci_low']:.3f}-{metrics['auc_ci_high']:.3f})  "
        f"balanced acc={metrics['balanced_accuracy']:.3f}  "
        f"sensitivity={metrics['sensitivity']:.3f}  "
        f"specificity={metrics['specificity']:.3f}"
    )
    if "permutation_p" in metrics:
        print(f"permutation p (fixed predictions) = {metrics['permutation_p']:.4f}")
    epoch = result["epoch_metrics"]
    print(
        f"window-level:  AUC={epoch['auc']:.3f}  "
        f"balanced acc={epoch['balanced_accuracy']:.3f} (n={epoch['n']})"
    )
    for record in result["subjects"]:
        print(
            f"  {record['group']:<2} {record['subject_id']:<16} "
            f"p(AD)={record['probability_ad']:.3f}  n_windows={record['n_windows']}"
        )
    print("=" * 72)


def run(args) -> dict:
    """完整运行：切窗、逐被试留一训练、被试级汇总。"""
    device = configure_runtime(
        device=args.device,
        seed=args.seed,
        threads=args.threads,
        gpu_mem_fraction=args.gpu_mem_fraction,
    )
    logger.info("device: {}", describe_device(device))
    dataset = load_dataset(
        args.preprocessed_dir,
        args.out_dir / "cache",
        sfreq=args.sfreq,
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        norm=args.norm,
        refresh=args.refresh,
    )
    X, y, groups = dataset["X"], dataset["y"], dataset["groups"]
    subject_ids = dataset["subject_ids"]
    subject_groups = dataset["subject_groups"]
    subject_labels = np.array(
        [1 if group == "AD" else 0 for group in subject_groups], dtype=int
    )
    n_subjects = len(subject_labels)
    folds = [
        ([j for j in range(n_subjects) if j != i], [i]) for i in range(n_subjects)
    ]
    if args.smoke:
        folds = folds[:2]
    logger.info(
        "windows={} channels={} n_times={} subjects={} (AD={} HC={}) folds={}",
        X.shape[0],
        X.shape[1],
        X.shape[2],
        n_subjects,
        int((subject_labels == 1).sum()),
        int((subject_labels == 0).sum()),
        len(folds),
    )

    fold_dir = Path(args.out_dir) / "folds"
    for fold_index, (train_subjects, test_subjects) in enumerate(folds, start=1):
        if args.fold_range and not (
            args.fold_range[0] <= fold_index <= args.fold_range[1]
        ):
            continue
        fold_path = fold_dir / f"fold_{fold_index:02d}.json"
        if args.resume and fold_path.is_file():
            logger.info(
                "fold {}/{} 复用已有记录 {}", fold_index, n_subjects, fold_path.name
            )
            continue
        rng = np.random.default_rng(args.seed + 1000 * fold_index)
        fit_subjects, val_subjects = _pick_validation_subjects(
            [int(v) for v in train_subjects],
            subject_labels,
            args.val_fraction,
            rng,
        )
        mask_fit = np.isin(groups, fit_subjects)
        mask_val = (
            np.isin(groups, val_subjects)
            if val_subjects
            else np.zeros(len(y), dtype=bool)
        )
        mask_test = np.isin(groups, test_subjects)

        torch.manual_seed(args.seed + fold_index)
        np.random.seed(args.seed + fold_index)
        model = _build_model(
            X.shape[1],
            X.shape[2],
            f1=args.f1,
            d=args.depth_multiplier,
            kernel_length=args.kernel_length,
            drop_prob=args.drop_prob,
            window_seconds=args.window_seconds,
            sfreq=args.sfreq,
        ).to(device)
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        config = TrainConfig(
            lr=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            batch_size=args.batch_size,
            grad_clip=args.grad_clip,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed + fold_index,
            class_weight=not args.no_class_weight,
        )
        best, history, seconds = train_fold(
            model,
            X[mask_fit],
            y[mask_fit],
            X[mask_val],
            y[mask_val],
            config,
            device,
        )
        logits = predict_logits(model, X[mask_test], args.batch_size, device)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        y_test = y[mask_test]
        groups_test = groups[mask_test]
        fold_subjects = []
        for subject_index in sorted(test_subjects):
            mask = groups_test == subject_index
            fold_subjects.append(
                {
                    "subject_index": int(subject_index),
                    "subject_id": subject_ids[subject_index],
                    "group": subject_groups[subject_index],
                    "label": int(subject_labels[subject_index]),
                    "probability_ad": float(probs[mask].mean()),
                    "n_windows": int(mask.sum()),
                }
            )
        fold_record = {
            "fold": fold_index,
            "fit_subjects": [
                f"{subject_groups[i]}-{subject_ids[i]}" for i in fit_subjects
            ],
            "val_subjects": [
                f"{subject_groups[i]}-{subject_ids[i]}" for i in val_subjects
            ],
            "test_subjects": [
                f"{subject_groups[i]}-{subject_ids[i]}" for i in test_subjects
            ],
            "n_train_windows": int(mask_fit.sum()),
            "n_val_windows": int(mask_val.sum()),
            "n_test_windows": int(mask_test.sum()),
            "n_params": n_params,
            "best_epoch": int(best["epoch"]),
            "best_val_score": float(best["score"]),
            "epochs_run": len(history),
            "train_seconds": round(float(seconds), 2),
            "history": history,
            "epoch_metrics": _binary_metrics(y_test, probs),
        }
        payload = {
            "fold": fold_record,
            "subjects": fold_subjects,
            "epoch_y": [int(v) for v in y_test],
            "epoch_prob": [float(v) for v in probs],
        }
        fold_path.parent.mkdir(parents=True, exist_ok=True)
        fold_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "fold {}/{} fit={} val={} test={} best_epoch={} val_ba={:.3f} time={:.1f}s",
            fold_index,
            n_subjects,
            len(fit_subjects),
            len(val_subjects),
            len(test_subjects),
            best["epoch"],
            best["score"],
            seconds,
        )
        del model

    fold_paths = sorted(fold_dir.glob("fold_*.json"))
    fold_records: list[dict] = []
    subject_records: list[dict] = []
    epoch_true: list[np.ndarray] = []
    epoch_prob: list[np.ndarray] = []
    for path in fold_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        fold_records.append(payload["fold"])
        subject_records.extend(payload["subjects"])
        epoch_true.append(np.asarray(payload["epoch_y"], dtype=int))
        epoch_prob.append(np.asarray(payload["epoch_prob"], dtype=float))
    fold_records.sort(key=lambda r: r["fold"])
    subject_records.sort(key=lambda r: r["subject_index"])
    y_subject = [r["label"] for r in subject_records]
    prob_subject = [r["probability_ad"] for r in subject_records]
    subject_metrics = _binary_metrics(y_subject, prob_subject)
    subject_metrics.update(_bootstrap_auc(y_subject, prob_subject, seed=args.seed))
    if args.n_permutations > 0:
        subject_metrics["permutation_p"] = _permutation_p(
            y_subject, prob_subject, n_permutations=args.n_permutations, seed=args.seed
        )
    epoch_metrics = _binary_metrics(
        np.concatenate(epoch_true), np.concatenate(epoch_prob)
    )
    n_params = int(fold_records[-1].get("n_params", 0)) if fold_records else 0
    result = {
        "model": "EEGNet(braindecode)",
        "config": {
            "sfreq_hz": args.sfreq,
            "window_seconds": args.window_seconds,
            "overlap": args.overlap,
            "norm": args.norm,
            "cv": "loo",
            "epochs": args.epochs,
            "patience": args.patience,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "batch_size": args.batch_size,
            "grad_clip": args.grad_clip,
            "val_fraction": args.val_fraction,
            "f1": args.f1,
            "depth_multiplier": args.depth_multiplier,
            "kernel_length": args.kernel_length,
            "drop_prob": args.drop_prob,
            "seed": args.seed,
            "class_weight": not args.no_class_weight,
            "n_windows": int(X.shape[0]),
            "n_channels": int(X.shape[1]),
            "n_times": int(X.shape[2]),
            "n_subjects": int(n_subjects),
        },
        "n_params": n_params,
        "subject_metrics": subject_metrics,
        "epoch_metrics": epoch_metrics,
        "subjects": subject_records,
        "folds": fold_records,
    }
    out_path = Path(args.out_dir) / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("已写入 {}", out_path)
    _print_result(result)
    return result


def parse_args(argv=None) -> argparse.Namespace:
    """命令行参数。"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sfreq", type=float, default=DEFAULT_SFREQ)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--overlap", type=float, default=DEFAULT_OVERLAP)
    parser.add_argument(
        "--norm", choices=("zscore", "none"), default="zscore", help="逐通道 z-score 或不做"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--f1", type=int, default=8, help="EEGNet F1（时域滤波器数）")
    parser.add_argument("--depth-multiplier", type=int, default=2, help="EEGNet D")
    parser.add_argument("--kernel-length", type=int, default=64)
    parser.add_argument("--drop-prob", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-permutations", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.15)
    parser.add_argument(
        "--fold-range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="只运行第 START..END 折（1 起始、含端点），配合 --resume 续跑",
    )
    parser.add_argument("--resume", action="store_true", help="跳过已存在的折记录")
    parser.add_argument("--refresh", action="store_true", help="忽略切窗缓存重新切")
    parser.add_argument("--smoke", action="store_true", help="冒烟：前 2 折、2 轮")
    args = parser.parse_args(argv)
    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.patience = min(args.patience, 2)
        if args.out_dir == DEFAULT_OUT_DIR:
            args.out_dir = DEFAULT_OUT_DIR / "smoke"
    return args


def main(argv=None) -> int:
    """命令行入口。"""
    mne.set_log_level("ERROR")
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())