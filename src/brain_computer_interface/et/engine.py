"""训练/评估引擎：折划分、训练循环、预测、指标、能量轨迹。

从 ``compare_tokenizers.py`` 抽出，供 ``benchmark.py``（29 名受试者 × 模型 zoo）
与旧脚本共用，避免两份训练循环逐渐分叉。

约定：``config`` 是任意带有下列属性的对象（``argparse.Namespace`` 或 dataclass）：

``lr``、``weight_decay``、``label_smoothing``、``batch_size``、``grad_clip``、
``epochs``、``patience``、``seed``、``val_fraction``。
"""

import copy
import time
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from brain_computer_interface.et.models import count_parameters  # noqa: F401  (re-export)


def set_seed(seed: int) -> None:
    """固定 torch 与 numpy 的随机性。"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_folds(
    y: np.ndarray, folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """分层 k 折划分；顺序固定，保证所有模型共用同一份划分。"""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def stratified_val_split(
    y_train: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """在训练折内部再分层切出验证集，用于早停。"""
    if val_fraction <= 0:
        return np.arange(len(y_train)), np.arange(0)
    index = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        index, test_size=val_fraction, stratify=y_train, random_state=seed
    )
    return train_idx, val_idx


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    X: np.ndarray,
    batch_size: int,
    device: torch.device,
    n_steps: Optional[int] = None,
) -> torch.Tensor:
    """分批前向，返回形状 ``(len(X), n_classes)`` 的 logits（CPU）。"""
    model.eval()
    outputs = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start : start + batch_size]).float().to(device)
        outputs.append(model(batch, n_steps=n_steps).cpu())
    return torch.cat(outputs)


def metrics_from_logits(y_true: np.ndarray, logits: torch.Tensor) -> dict:
    """把 logits 转成分类指标（与 ``eeg_fnirs`` 脚本同口径）。

    二分类用 ``average="binary"``，多分类（如 BCI IV-2a 的 4 类）自动切成
    ``average="macro"``，否则 sklearn 会直接报错。
    """
    y_pred = logits.argmax(dim=1).numpy()
    labels = sorted(np.unique(y_true).tolist())
    average = "binary" if len(labels) <= 2 else "macro"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, average=average, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n_test": int(len(y_true)),
        "n_classes": int(len(labels)),
    }


def train_model(
    model: torch.nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config,
    device: torch.device,
) -> tuple[dict, list[dict], float]:
    """训练一个折的模型。

    Returns
    -------
    best : dict
        ``{"balanced_accuracy", "epoch", "state"}``，验证集最优的那一轮。
    history : list[dict]
        逐轮的 ``train_loss`` / ``train_ba`` / ``val_ba``，用于画学习曲线。
    seconds : float
        训练耗时。
    """
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1)
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    X_tensor = torch.from_numpy(X_train).float()
    y_tensor = torch.from_numpy(y_train).long()
    rng = np.random.default_rng(config.seed)

    best = {
        "balanced_accuracy": -1.0,
        "epoch": 0,
        "state": copy.deepcopy(model.state_dict()),
    }
    history: list[dict] = []
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(X_tensor))
        losses = []
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size]
            if len(index) == 0:
                continue
            xb = X_tensor[index].to(device)
            yb = y_tensor[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if getattr(config, "grad_clip", 0) and config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        train_logits = predict(model, X_train, config.batch_size, device)
        train_ba = balanced_accuracy_score(
            y_train, train_logits.argmax(dim=1).numpy()
        )
        if len(y_val):
            logits = predict(model, X_val, config.batch_size, device)
            current = balanced_accuracy_score(y_val, logits.argmax(dim=1).numpy())
        else:
            current = 0.0

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "train_ba": float(train_ba),
                "val_ba": float(current),
            }
        )

        if current > best["balanced_accuracy"]:
            best = {
                "balanced_accuracy": float(current),
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
        elif config.patience and epoch - best["epoch"] >= config.patience:
            break

    model.load_state_dict(best["state"])
    return best, history, time.perf_counter() - started


@torch.no_grad()
def energy_trajectory(
    model: torch.nn.Module,
    X: np.ndarray,
    n_steps: int,
    batch_size: int,
    device: torch.device,
) -> list[float]:
    """返回测试集上逐步能量的平均值曲线（长度 ``n_steps``）。"""
    model.eval()
    total = None
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start : start + batch_size]).float().to(device)
        _, history = model(batch, n_steps=n_steps, return_energy=True)
        current = history.cpu()
        total = current if total is None else total + current
    if total is None or total.numel() == 0:
        return []
    return (total / max(len(X), 1)).tolist()

