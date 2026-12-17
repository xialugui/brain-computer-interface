"""用 ET（Energy Transformer）对 lixinling 静息态 EEG 做 AD vs HC 分类。

流程：

1. 读取 ``outputs/lixinling/preprocessed/<组别>-<被试>_resting_eeg.fif``，
   降采样到 ``--sfreq``（默认 100 Hz），按 ``--window-seconds``（默认 4 s）
   切成不重叠窗（epoch）；直接使用预处理后的微伏数据，**不做**指数滑动
   标准化或其他幅值标准化；
2. 默认采用逐被试留一法（leave-one-subject-out）：共 N 折，每折留 1 名
   被试的全部 epoch 作为测试集、其余被试训练；同一被试的 epoch 不会同时
   出现在训练侧和测试侧，避免被试级信息泄漏。``--cv kfold`` 可改用按被试
   的分层 k 折（``StratifiedGroupKFold``）；
3. 每折在训练被试内部按被试再划出验证集（用于早停）：抽 1 名 AD（若剩余
   训练集仍有 AD）和 ``--val-fraction`` 比例的 HC；其余被试用于训练；
4. 模型来自 :func:`brain_computer_interface.et.models.build_model`（默认
   ``et-conformer``，也可选 ``et-a`` / ``et-b`` / ``et-c`` 等 ET 系列）；
   损失带折内类别权重与 label smoothing，AdamW + 余弦退火，按验证集
   balanced accuracy 早停；
5. 测试折上把同一被试各 epoch 的 AD 概率取平均，得到被试级预测，计算
   ROC-AUC、balanced accuracy、灵敏度/特异度与混淆矩阵，并给出 AUC 的
   分层 bootstrap 95% 置信区间与固定预测下的标签置换 p 值；同时记录
   epoch 级指标（仅作参考，同一被试的 epoch 并不独立）。

结果写到 ``outputs/lixinling/et_classify/<model>__summary.json`` 与
``summary.json``（多模型时合并）；每折结果同时落盘在
``<out-dir>/<model>/folds/fold_*.json``，配合 ``--resume`` 可中断续跑。

Usage
-----
    python -m brain_computer_interface.lixinling.run_et_classify
    python -m brain_computer_interface.lixinling.run_et_classify --smoke
    python -m brain_computer_interface.lixinling.run_et_classify --cv kfold --folds 5
    python -m brain_computer_interface.lixinling.run_et_classify --models et-conformer et-c
    python -m brain_computer_interface.lixinling.run_et_classify --fold-range 1 8 --resume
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
from sklearn.model_selection import StratifiedGroupKFold

from brain_computer_interface.et.engine import predict, set_seed
from brain_computer_interface.et.models import (
    MODEL_NAMES,
    build_model,
    count_parameters,
    describe,
)
from brain_computer_interface.et.runtime import (
    configure_runtime,
    describe as describe_device,
)
from brain_computer_interface.lixinling.dataset import list_subjects

DEFAULT_PREPROCESSED_DIR = Path("outputs") / "lixinling" / "preprocessed"
DEFAULT_OUT_DIR = Path("outputs") / "lixinling" / "et_classify"
DEFAULT_SFREQ = 100.0
DEFAULT_WINDOW_SECONDS = 4.0
CLASS_NAMES = ("HC", "AD")


@dataclass
class TrainConfig:
    """单折训练超参（与 ``et.benchmark.TrainConfig`` 同口径）。"""

    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    batch_size: int = 16
    grad_clip: float = 1.0
    epochs: int = 40
    patience: int = 12
    seed: int = 0
    class_weight: bool = True


def _cache_path(
    cache_dir: Path, sfreq: float, window_seconds: float, skip_seconds: float = 0.0
) -> Path:
    """epoch 缓存的路径（采样率、窗长与跳过起始秒数写进文件名）。"""
    suffix = f"_skip{skip_seconds:g}s" if skip_seconds else ""
    return Path(cache_dir) / f"epochs_{sfreq:g}Hz_{window_seconds:g}s{suffix}.npz"


def build_dataset(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    *,
    sfreq: float = DEFAULT_SFREQ,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    skip_seconds: float = 0.0,
) -> dict:
    """把所有被试的静息态数据切窗，返回 dict（可直接缓存成 npz）。

    ``X`` 为 ``(n_epochs, n_chans, n_times)`` 的 float32（预处理后的微伏
    数据，不做标准化），``y`` 为 HC=0 / AD=1，``groups`` 为被试索引；
    其余字段记录被试顺序与通道名。
    """
    subjects = list_subjects()
    X_parts, y_parts, group_parts = [], [], []
    subject_ids: list[str] = []
    subject_groups: list[str] = []
    ch_names: list[str] | None = None
    n_times = int(round(window_seconds * sfreq))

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
        if skip_seconds > 0:
            data = data[:, int(round(skip_seconds * sfreq)) :]
        n_epochs = data.shape[1] // n_times
        if n_epochs < 1:
            raise ValueError(
                f"{subject.display_name} 的信号长度不足以切出 {window_seconds:g} s 的窗"
            )
        epochs = (
            data[:, : n_epochs * n_times]
            .reshape(data.shape[0], n_epochs, n_times)
            .transpose(1, 0, 2)
        )
        X_parts.append(np.ascontiguousarray(epochs, dtype=np.float32))
        y_parts.append(np.full(n_epochs, subject.label, dtype=np.int64))
        group_parts.append(np.full(n_epochs, index, dtype=np.int64))
        subject_ids.append(subject.subject_id)
        subject_groups.append(subject.group)
        logger.info(
            "{}  {} epochs（{} 点 @ {:g} Hz，窗长 {:g} s）",
            subject.display_name,
            n_epochs,
            data.shape[1],
            sfreq,
            window_seconds,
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
    skip_seconds: float = 0.0,
    refresh: bool = False,
) -> dict:
    """读取（必要时生成）切窗缓存。"""
    path = _cache_path(cache_dir, sfreq, window_seconds, skip_seconds)
    if path.is_file() and not refresh:
        logger.info("读取切窗缓存 {}", path)
        with np.load(path, allow_pickle=False) as data:
            return {
                "X": data["X"],
                "y": data["y"],
                "groups": data["groups"],
                "subject_ids": [str(value) for value in data["subject_ids"]],
                "subject_groups": [str(value) for value in data["subject_groups"]],
                "ch_names": [str(value) for value in data["ch_names"]],
            }
    dataset = build_dataset(
        preprocessed_dir,
        sfreq=sfreq,
        window_seconds=window_seconds,
        skip_seconds=skip_seconds,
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
    """在训练折内部按被试抽取验证集，保证训练侧仍有两类。

    抽 1 名 AD（若训练折 AD >= 2）以及 ``val_fraction`` 比例的 HC（至少 1
    名，且不抽空训练集的 HC）；返回 ``(fit_ids, val_ids)``。
    """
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

def _build_model(model_name, args, ch_names, n_times, n_classes=2):
    """按命令行参数构造 ET 系列模型。"""
    return build_model(
        model_name,
        ch_names,
        n_times,
        n_classes,
        dim=args.dim,
        heads=args.heads,
        head_dim=args.head_dim,
        memory=args.memory,
        n_steps=args.n_steps,
        step_size=args.step_size,
        use_value_proj=args.use_value_proj,
        update_mode=args.update_mode,
        prevent_self_attention=not args.allow_self_attention,
        samples_per_second=args.sfreq,
        conformer_dim=args.conformer_dim,
        conformer_filters=args.conformer_filters,
        conformer_filter_length=args.conformer_filter_length,
        conformer_pool_length=args.conformer_pool_length,
        conformer_pool_stride=args.conformer_pool_stride,
        conformer_depth=args.conformer_depth,
        drop_prob=args.drop_prob,
    )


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
            val_logits = predict(model, X_val, config.batch_size, device)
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
    """二分类指标（正类 = AD = 1）：AUC、balanced accuracy、灵敏度、特异度等。"""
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
            [
                rng.choice(pos, pos.size, replace=True),
                rng.choice(neg, neg.size, replace=True),
            ]
        )
        values.append(float(roc_auc_score(y[index], prob[index])))
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "auc_ci_low": float(low),
        "auc_ci_high": float(high),
        "n_boot": int(n_boot),
    }


def _permutation_p(y_true, probabilities, *, n_permutations: int = 2000, seed: int = 0) -> float:
    """固定预测下的标签置换 p 值（单侧：AUC >= 观测值的比例）。

    这是预测层面的显著性近似：不重新训练模型，因此远快于整套交叉验证置换；
    解读时要知道它不包含训练过程本身的方差。
    """
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    observed = float(roc_auc_score(y, prob))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_permutations):
        if float(roc_auc_score(rng.permutation(y), prob)) >= observed - 1e-12:
            hits += 1
    return float((hits + 1) / (n_permutations + 1))

def _fold_assignment(subject_labels, cv, folds, seed):
    """折划分；返回每折的 (train_ids, test_ids) 被试索引。

    ``cv="loo"`` 时逐被试留一：每折测试 1 名被试、其余被试训练；
    ``cv="kfold"`` 时为按被试的分层 k 折（``StratifiedGroupKFold``）。
    """
    n = len(subject_labels)
    if cv == "loo":
        all_ids = np.arange(n)
        return [
            (np.setdiff1d(all_ids, np.array([i])), np.array([i], dtype=int))
            for i in range(n)
        ]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(n), subject_labels, np.arange(n)))


def run(args) -> dict:
    """完整运行：切窗、按被试交叉验证、逐模型训练与汇总。"""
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
        skip_seconds=args.skip_seconds,
        refresh=args.refresh,
    )
    X, y, groups = dataset["X"], dataset["y"], dataset["groups"]
    subject_ids = dataset["subject_ids"]
    subject_groups = dataset["subject_groups"]
    ch_names = dataset["ch_names"]
    subject_labels = np.array(
        [1 if group == "AD" else 0 for group in subject_groups], dtype=int
    )
    n_ad = int((subject_labels == 1).sum())
    n_hc = int((subject_labels == 0).sum())
    if args.cv == "kfold" and args.folds > min(n_ad, n_hc):
        raise ValueError(f"folds={args.folds} 超过少数类人数（AD={n_ad}，HC={n_hc}）")
    folds = _fold_assignment(subject_labels, args.cv, args.folds, args.fold_seed)
    if args.smoke:
        folds = folds[:2]
    logger.info(
        "cv={} epochs={} channels={} n_times={} subjects={} (AD={} HC={}) folds={}",
        args.cv,
        X.shape[0],
        X.shape[1],
        X.shape[2],
        len(subject_labels),
        n_ad,
        n_hc,
        len(folds),
    )

    all_results: list[dict] = []
    for model_name in args.models:
        logger.info("模型 {}：{}", model_name, describe(model_name)["description"])
        set_seed(args.seed)
        fold_records: list[dict] = []
        subject_records: list[dict] = []
        epoch_true: list[np.ndarray] = []
        epoch_prob: list[np.ndarray] = []
        n_params = 0
        fold_dir = Path(args.out_dir) / model_name / "folds"
        for fold_index, (train_subjects, test_subjects) in enumerate(folds, start=1):
            if args.fold_range and not (
                args.fold_range[0] <= fold_index <= args.fold_range[1]
            ):
                continue
            fold_path = fold_dir / f"fold_{fold_index:02d}.json"
            if args.resume and fold_path.is_file():
                payload = json.loads(fold_path.read_text(encoding="utf-8"))
                fold_records.append(payload["fold"])
                subject_records.extend(payload["subjects"])
                epoch_true.append(np.asarray(payload["epoch_y"], dtype=int))
                epoch_prob.append(np.asarray(payload["epoch_prob"], dtype=float))
                n_params = int(payload["fold"].get("n_params", n_params))
                logger.info(
                    "fold {}/{} 复用已有记录 {}",
                    fold_index,
                    len(folds),
                    fold_path.name,
                )
                continue
            train_subjects = [int(i) for i in train_subjects]
            test_subjects = [int(i) for i in test_subjects]
            rng = np.random.default_rng(args.seed + 1000 * fold_index)
            fit_subjects, val_subjects = _pick_validation_subjects(
                train_subjects, subject_labels, args.val_fraction, rng
            )
            mask_fit = np.isin(groups, fit_subjects)
            mask_val = (
                np.isin(groups, val_subjects)
                if val_subjects
                else np.zeros(len(y), dtype=bool)
            )
            mask_test = np.isin(groups, test_subjects)

            set_seed(args.seed + fold_index)
            model = _build_model(model_name, args, ch_names, X.shape[-1]).to(device)
            n_params = int(count_parameters(model))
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
            logits = predict(model, X[mask_test], args.batch_size, device)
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
                        "n_epochs": int(mask.sum()),
                    }
                )
            epoch_true.append(y_test)
            epoch_prob.append(probs)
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
                "n_train_epochs": int(mask_fit.sum()),
                "n_val_epochs": int(mask_val.sum()),
                "n_test_epochs": int(mask_test.sum()),
                "n_params": n_params,
                "best_epoch": int(best["epoch"]),
                "best_val_score": float(best["score"]),
                "epochs_run": len(history),
                "train_seconds": round(float(seconds), 2),
                "history": history,
                "epoch_metrics": _binary_metrics(y_test, probs),
            }
            fold_records.append(fold_record)
            subject_records.extend(fold_subjects)
            payload = {
                "fold": fold_record,
                "subjects": fold_subjects,
                "epoch_y": [int(v) for v in y_test],
                "epoch_prob": [float(v) for v in probs],
            }
            fold_path.parent.mkdir(parents=True, exist_ok=True)
            fold_path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            logger.info(
                "fold {}/{} fit={} val={} test={} best_epoch={} val_ba={:.3f} time={:.1f}s",
                fold_index,
                len(folds),
                len(fit_subjects),
                len(val_subjects),
                len(test_subjects),
                best["epoch"],
                best["score"],
                seconds,
            )
            del model

        # 从 <model>/folds 下全部折记录重拼（支持分批 --fold-range 与 --resume）
        fold_paths = sorted(fold_dir.glob("fold_*.json"))
        if fold_paths:
            fold_records = []
            subject_records = []
            epoch_true = []
            epoch_prob = []
            for path in fold_paths:
                payload = json.loads(path.read_text(encoding="utf-8"))
                fold_records.append(payload["fold"])
                subject_records.extend(payload["subjects"])
                epoch_true.append(np.asarray(payload["epoch_y"], dtype=int))
                epoch_prob.append(np.asarray(payload["epoch_prob"], dtype=float))
            fold_records.sort(key=lambda r: r["fold"])
            n_params = int(fold_records[-1].get("n_params", n_params))

        subject_records.sort(key=lambda r: r["subject_index"])
        y_subject = [r["label"] for r in subject_records]
        prob_subject = [r["probability_ad"] for r in subject_records]
        subject_metrics = _binary_metrics(y_subject, prob_subject)
        subject_metrics.update(_bootstrap_auc(y_subject, prob_subject, seed=args.seed))
        if args.n_permutations > 0:
            subject_metrics["permutation_p"] = _permutation_p(
                y_subject,
                prob_subject,
                n_permutations=args.n_permutations,
                seed=args.seed,
            )
        epoch_metrics = _binary_metrics(
            np.concatenate(epoch_true), np.concatenate(epoch_prob)
        )
        result = {
            "model": model_name,
            **describe(model_name),
            "config": {
                "sfreq_hz": args.sfreq,
                "window_seconds": args.window_seconds,
                "skip_seconds": args.skip_seconds,
                "cv": args.cv,
                "folds": args.folds,
                "fold_seed": args.fold_seed,
                "seed": args.seed,
                "ema_standardize": False,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "patience": args.patience,
                "val_fraction": args.val_fraction,
                "n_steps": args.n_steps,
                "step_size": args.step_size,
                "update_mode": args.update_mode,
                "dim": args.dim,
                "heads": args.heads,
                "head_dim": args.head_dim,
                "memory": args.memory,
                "drop_prob": args.drop_prob,
                "use_value_proj": args.use_value_proj,
                "class_weight": not args.no_class_weight,
                "n_epochs": int(X.shape[0]),
                "n_channels": int(X.shape[1]),
                "n_times": int(X.shape[2]),
                "n_subjects": int(len(subject_labels)),
            },
            "n_params": n_params,
            "subject_metrics": subject_metrics,
            "epoch_metrics": epoch_metrics,
            "subjects": subject_records,
            "folds": fold_records,
        }
        all_results.append(result)
        out_path = Path(args.out_dir) / f"{model_name}__summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("已写入 {}", out_path)
        _print_result(result)

    summary_path = Path(args.out_dir) / "summary.json"
    merged: list[dict] = []
    for path in sorted(Path(args.out_dir).glob("*__summary.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, list):
            merged.extend(payload)
        else:
            merged.append(payload)
    summary_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("汇总已写入 {}（{} 个模型结果）", summary_path, len(merged))
    return {"results": merged}

def _print_result(result: dict) -> None:
    """在终端打印一个模型的被试级/epoch 级指标与逐被试概率。"""
    metrics = result["subject_metrics"]
    print("=" * 72)
    print(f"model={result['model']}  params={result['n_params']}")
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
        f"epoch-level:   AUC={epoch['auc']:.3f}  "
        f"balanced acc={epoch['balanced_accuracy']:.3f} (n={epoch['n']})"
    )
    for record in result["subjects"]:
        print(
            f"  {record['group']:<2} {record['subject_id']:<16} "
            f"p(AD)={record['probability_ad']:.3f}  n_epochs={record['n_epochs']}"
        )
    print("=" * 72)


def parse_args(argv=None) -> argparse.Namespace:
    """命令行参数。"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["et-conformer"],
        choices=list(MODEL_NAMES),
        help="ET 模型名（et.models.MODEL_NAMES 之一），可给多个",
    )
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sfreq", type=float, default=DEFAULT_SFREQ)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument(
        "--skip-seconds",
        type=float,
        default=0.0,
        help="切窗前每名被试丢弃的起始秒数（默认 0）",
    )
    parser.add_argument(
        "--cv",
        choices=("loo", "kfold"),
        default="loo",
        help="折划分：loo 逐被试留一（默认，每名被试各留一次）；kfold 为按被试分层 k 折",
    )
    parser.add_argument("--folds", type=int, default=5, help="仅 --cv kfold 使用")
    parser.add_argument("--fold-seed", type=int, default=0, help="仅 --cv kfold 使用")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--no-class-weight",
        action="store_true",
        help="关闭折内类别权重（默认按 epoch 数反比加权）",
    )
    parser.add_argument("--dim", type=int, default=16, help="ET token 维度 D")
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=8)
    parser.add_argument("--memory", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=8, help="能量下降步数")
    parser.add_argument("--step-size", type=float, default=0.02)
    parser.add_argument(
        "--update-mode",
        choices=("autograd", "analytic"),
        default="autograd",
        help="autograd 为严格 ET；analytic 为解析两路更新（CPU 更快）",
    )
    parser.add_argument("--use-value-proj", action="store_true")
    parser.add_argument("--allow-self-attention", action="store_true")
    parser.add_argument("--conformer-dim", type=int, default=40)
    parser.add_argument("--conformer-filters", type=int, default=40)
    parser.add_argument("--conformer-filter-length", type=int, default=25)
    parser.add_argument("--conformer-pool-length", type=int, default=75)
    parser.add_argument("--conformer-pool-stride", type=int, default=15)
    parser.add_argument("--conformer-depth", type=int, default=2)
    parser.add_argument("--drop-prob", type=float, default=0.5)
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.15)
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=2000,
        help="固定预测下的标签置换次数；0 表示跳过",
    )
    parser.add_argument("--refresh", action="store_true", help="忽略切窗缓存重新切")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="复用 <out-dir>/<model>/folds 下已完成的折记录，跳过对应训练",
    )
    parser.add_argument(
        "--fold-range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="只运行第 START..END 折（1 起始、含端点），用于分批运行；配合 --resume 续跑",
    )
    parser.add_argument("--smoke", action="store_true", help="冒烟：前 2 折、3 轮")
    args = parser.parse_args(argv)
    if args.smoke:
        args.folds = min(args.folds, 2)
        args.epochs = min(args.epochs, 3)
        args.patience = min(args.patience, 3)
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