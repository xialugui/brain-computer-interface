"""官方 EEGConformer 在 BCI IV-2a 上的被试内复现（session T → session E）。

对齐 ``et/original/eegconformer4bci2a.py`` 的配方：

* 数据：session T 的 288 个试次训练，session E 的 288 个试次测试；
* 预处理：4–40 Hz 逐试次 Chebyshev II + 2–6 s 窗 + 训练集全局标准化；
* 模型：EEGConformer（卷积 patch 前端 + 6 层 Transformer + flatten 头，789,572 参数）；
* 优化：Adam(lr=2e-4, betas=(0.5, 0.999))，batch 72，2000 epoch，无调度器/权重衰减/裁剪；
* 增广：S&R（每类 18 个样本、8 段 × 125 点随机重组，拼到每个 batch 后面）；
* 评估：每个 epoch 在 session E 上算准确率，报告最好值与 2000 epoch 的平均值。

注意：官方用测试集挑最好 epoch，因此 ``best_test_accuracy`` 偏乐观；记录里同时保存
``average_test_accuracy`` 与 ``last_test_accuracy`` 作为下界。

用法::

    # 冒烟（受试者 1、10 epoch）
    python -m brain_computer_interface.et.original.reproduce --smoke --device cuda

    # 全量（9 名受试者，2000 epoch）
    python -m brain_computer_interface.et.original.reproduce \
        --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 --device cuda --resume --report
"""

import argparse
import json
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from braindecode.models import EEGConformer
from torch.utils.data import DataLoader, TensorDataset

from brain_computer_interface.et.data import configure_bnci2014, dataset_spec
from brain_computer_interface.et.original.bci2a import CLASS_NAMES, load_subject
from brain_computer_interface.et.runtime import configure_runtime
from brain_computer_interface.et.runtime import describe as describe_device

DATASET = "BNCI2014_001"
MODEL = "eeg-conformer-official"
DEFAULT_OUTPUT = Path("outputs/et/original_bci2a")
SMOKE_OUTPUT = Path("outputs/et/original_bci2a_smoke")

#: ``--resume`` 判定用的协议字段：任何一项变化都会让旧记录失效。
SIGNATURE_KEYS = (
    "epochs",
    "batch_size",
    "lr",
    "beta1",
    "beta2",
    "augment",
    "window_start_seconds",
    "window_seconds",
    "l_freq",
    "h_freq",
    "filter_mode",
    "standardize",
    "seed",
    "backend",
    "n_steps",
    "step_size",
    "grad_clip",
    "weight_decay",
    "label_smoothing",
    "scheduler",
    "et_heads",
    "et_head_dim",
    "et_memory",
    "use_value_proj",
    "update_mode",
    "head_hidden",
    "head_hidden2",
    "transformer_depth",
    "fusion",
    "learnable_step",
    "et_warmup_epochs",
    "freeze_backbone_after_warmup",
    "class_memory",
    "class_memory_size",
    "class_memory_lambda",
    "class_memory_tau",
    "class_memory_aux_weight",
    "class_memory_warmup",
)


@dataclass(frozen=True)
class TrainConfig:
    """官方训练配方（与 ``eegconformer4bci2a.py`` 的 ``ExP.__init__`` 一致）。"""

    epochs: int = 2000
    batch_size: int = 72
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    augment: bool = True
    eval_every: int = 1
    log_every: int = 100
    seed: int = 0
    grad_clip: float = 0.0
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    scheduler: str = "none"
    class_memory_aux_weight: float = 0.0
    class_memory_warmup: int = 0


def set_seed(seed: int) -> None:
    """固定 ``random`` / ``numpy`` / ``torch`` 的随机性（官方三者都设了种子）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(
    n_chans: int = 22,
    n_times: int = 1000,
    n_classes: int = 4,
    backend: str = "braid",
    n_steps: int = 8,
    step_size: float = 0.02,
    et_heads: int = 5,
    et_head_dim: int = 8,
    et_memory: int = 160,
    use_value_proj: bool = False,
    update_mode: str = "autograd",
    head_hidden: Optional[int] = None,
    head_hidden2: Optional[int] = None,
    transformer_depth: int = 1,
    fusion: str = "serial",
    learnable_step: bool = False,
    class_memory: str = "none",
    class_memory_size: int = 1,
    class_memory_lambda: float = 0.1,
    class_memory_tau: float = 1.0,
) -> torch.nn.Module:
    """构造 EEGConformer 或 ET-Conformer。

    Parameters
    ----------
    backend : str
        * ``"braid"``：braindecode 的官方移植（SDPA，缩放 ``1/sqrt(head_dim)``，
          本仓库 EEGConformer 主结果使用的版本）；
        * ``"official"``：:mod:`...original.model` 的逐层复刻（缩放
          ``1/sqrt(emb_size)``，与 ``eegconformer4bci2a.py`` 一致）；
        * ``"et-conformer-flat"``：同卷积前端 + ET 能量动力学 + flatten 头
          （与 EEGConformer 的读出完全同形，只替换 Transformer 编码器）；
        * ``"et-conformer"``：同上，但读出为均值池化（参数量约 50k）。
    n_steps : int
        ET 的能量下降步数（仅 ET 后端使用）。
    step_size : float
        ET 的下降步长（仅 ET 后端使用）。
    """
    if backend == "et-conformer-hybrid":
        from brain_computer_interface.et.original.model import HybridETConformer

        return HybridETConformer(
            n_chans=n_chans,
            n_times=n_times,
            n_classes=n_classes,
            depth=transformer_depth,
            num_heads=10,
            n_steps=n_steps,
            step_size=step_size,
            et_heads=et_heads,
            et_head_dim=et_head_dim,
            et_memory=et_memory,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
            drop_prob=0.5,
            fusion=fusion,
            learnable_step=learnable_step,
            class_memory=class_memory,
            class_memory_size=class_memory_size,
            class_memory_lambda=class_memory_lambda,
            class_memory_tau=class_memory_tau,
        )
    if backend in ("et-conformer", "et-conformer-flat"):
        from brain_computer_interface.et.config import ETConfig
        from brain_computer_interface.et.conformer import (
            ConformerPatchTokenizer,
            ETConformerFlat,
        )

        stem = ConformerPatchTokenizer(
            n_chans=n_chans,
            n_times=n_times,
            n_filters=40,
            filter_length=25,
            pool_length=75,
            pool_stride=15,
            drop_prob=0.5,
            dim=40,
        )
        config = ETConfig(D=40, H=et_heads, Y=et_head_dim, M=et_memory)
        return ETConformerFlat(
            stem,
            config=config,
            n_classes=n_classes,
            n_steps=n_steps,
            step_size=step_size,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
            head="flatten" if backend == "et-conformer-flat" else "mean",
            drop_prob=0.5,
            head_hidden=head_hidden,
            head_hidden2=head_hidden2,
            learnable_step=learnable_step,
            class_memory=class_memory,
            class_memory_size=class_memory_size,
            class_memory_lambda=class_memory_lambda,
            class_memory_tau=class_memory_tau,
        )
    if backend == "official":
        from brain_computer_interface.et.original.model import OfficialConformer

        return OfficialConformer(
            n_chans=n_chans,
            n_times=n_times,
            n_classes=n_classes,
            emb_size=40,
            depth=6,
            num_heads=10,
        )
    if backend != "braid":
        raise ValueError(
            f"未知 backend={backend!r}，可选 braid/official/"
            "et-conformer-flat/et-conformer/et-conformer-hybrid"
        )
    return EEGConformer(
        n_outputs=n_classes,
        n_chans=n_chans,
        n_times=n_times,
        n_filters_time=40,
        filter_time_length=25,
        pool_time_length=75,
        pool_time_stride=15,
        drop_prob=0.5,
        num_layers=6,
        num_heads=10,
        att_drop_prob=0.5,
    )




def count_parameters(model: torch.nn.Module) -> int:
    """可训练参数总数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def segmentation_reconstruction(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 72,
    n_classes: int = 4,
    n_segments: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """官方 S&R 增广：同类试次按 125 点片段随机重组。

    与官方 ``ExP.interaug`` 逐行对齐：每个类别生成 ``batch_size // n_classes``
    个样本，每个样本的 ``n_segments`` 段分别从同类试次里随机抽一条、取对应段拼接。
    官方的随机数来自全局 ``np.random``，因此默认沿用它。

    Parameters
    ----------
    X : numpy.ndarray
        ``(n_trials, n_chans, n_times)``，已标准化。
    y : numpy.ndarray
        ``(n_trials,)``，取值 ``0..n_classes-1``。
    batch_size : int
        每个 batch 的总样本数，官方 72。
    n_classes : int
        类别数，BCI IV-2a 为 4。
    n_segments : int
        时间轴切段数，官方 8（1000 / 8 = 125 点）。
    rng : numpy.random.Generator | None
        随机源；``None`` 时用全局 ``np.random``（与官方一致）。

    Returns
    -------
    tuple
        ``(aug_X, aug_y)``，形状分别为 ``(batch_size, n_chans, n_times)`` 与
        ``(batch_size,)``，已打乱。
    """
    rng = np.random if rng is None else rng
    per_class = batch_size // n_classes
    n_times = X.shape[-1]
    seg = n_times // n_segments
    if seg * n_segments != n_times:
        raise ValueError(f"n_times={n_times} 不能被 n_segments={n_segments} 整除")

    aug_X: list[np.ndarray] = []
    aug_y: list[np.ndarray] = []
    for cls in range(n_classes):
        index = np.flatnonzero(y == cls)
        if index.size == 0:
            raise ValueError(f"类别 {cls} 没有训练样本，无法做 S&R 增广")
        pool = X[index]
        block = np.zeros((per_class, *X.shape[1:]), dtype=np.float32)
        for row in range(per_class):
            for seg_idx in range(n_segments):
                # 官方在每段循环里重新抽 8 个索引后取第 seg_idx 个
                picked = rng.randint(0, pool.shape[0], n_segments)
                start = seg_idx * seg
                block[row, :, start : start + seg] = pool[
                    picked[seg_idx], :, start : start + seg
                ]
        aug_X.append(block)
        aug_y.append(np.full(per_class, cls, dtype=np.int64))

    aug_X = np.concatenate(aug_X, axis=0)
    aug_y = np.concatenate(aug_y, axis=0)
    order = rng.permutation(len(aug_X))
    return aug_X[order], aug_y[order]


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """分批前向，返回 ``(accuracy, y_pred)``。"""
    model.eval()
    predictions = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start : start + batch_size]).float().to(device)
        predictions.append(model(batch).argmax(dim=1).cpu())
    y_pred = torch.cat(predictions).numpy()
    return float((y_pred == y).mean()), y_pred


def signature(args: argparse.Namespace) -> dict:
    """协议指纹：``--resume`` 时用它判断旧记录是否仍然有效。

    旧版本记录没有 ``backend`` 字段，这里按 ``"braid"`` 补上，避免历史结果被误判
    为失效而重跑。
    """
    sig = {
        key: getattr(args, key) for key in SIGNATURE_KEYS if key != "backend"
    }
    sig["backend"] = getattr(args, "backend", "braid")
    return sig


def record_path(output_dir: Path, subject: int, seed: int) -> Path:
    """单被试记录的路径。"""
    return Path(output_dir) / "records" / f"sub{subject:02d}__seed{seed}.json"


def _init_class_memory(model, X, y, device, batch_size):
    """用训练集的类均值初始化类条件 Hopfield 记忆。"""
    memory = getattr(model, "class_memory", None)
    if memory is None:
        return
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).float().to(device)
            chunks.append(model.encode(xb).cpu())
    tokens = torch.cat(chunks)
    memory.class_mean_init(tokens, torch.from_numpy(y).long())
    print("class memory initialized from class means", flush=True)


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    frac: float,
    seed: int,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从 session T 内按类别分层切出验证集，返回 train/val 四元组。

    每个类别取 ``round(n_c * frac)`` 个样本做验证（至少 1 个、至多 ``n_c-1`` 个），
    训练集只保留其余样本。验证集仅用于选 epoch，session E 不参与选择。
    """
    rng = np.random.default_rng(seed)
    train_idx: list[np.ndarray] = []
    val_idx: list[np.ndarray] = []
    for cls in range(n_classes):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * frac))
        n_val = max(1, min(n_val, len(idx) - 1))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    train = np.concatenate(train_idx)
    val = np.concatenate(val_idx)
    rng.shuffle(train)
    rng.shuffle(val)
    return X[train], y[train], X[val], y[val]


def train_subject(subject: int, args: argparse.Namespace, device: torch.device) -> dict:
    """训练并评估一名受试者，返回可直接落盘的记录。"""
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta1=args.beta1,
        beta2=args.beta2,
        augment=args.augment,
        eval_every=max(1, args.eval_every),
        log_every=max(1, args.log_every),
        seed=args.seed,
        grad_clip=float(getattr(args, "grad_clip", 0.0)),
        weight_decay=float(getattr(args, "weight_decay", 0.0)),
        label_smoothing=float(getattr(args, "label_smoothing", 0.0)),
        scheduler=getattr(args, "scheduler", "none"),
        class_memory_aux_weight=float(
            getattr(args, "class_memory_aux_weight", 0.0)
        ),
        class_memory_warmup=int(getattr(args, "class_memory_warmup", 0)),
    )
    set_seed(config.seed)

    X_train, y_train, X_test, y_test, meta = load_subject(
        subject,
        window_start_seconds=args.window_start_seconds,
        window_seconds=args.window_seconds,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        filter_mode=args.filter_mode,
        standardize=args.standardize,
    )
    n_classes = len(CLASS_NAMES)
    inner_val_frac = float(getattr(args, "inner_val_frac", 0.0))
    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None
    if inner_val_frac > 0.0:
        X_train, y_train, X_val, y_val = stratified_split(
            X_train, y_train, inner_val_frac, config.seed, n_classes
        )
        print(
            f"[subject {subject:02d}] inner val: train={X_train.shape} "
            f"val={X_val.shape}（从 session T 分层切出 {inner_val_frac:.0%}）",
            flush=True,
        )
    print(
        f"[subject {subject:02d}] train={X_train.shape} test={X_test.shape} "
        f"mean={meta['mean']} std={meta['std']} device={device}",
        flush=True,
    )

    model = build_model(
        X_train.shape[1],
        X_train.shape[2],
        n_classes,
        backend=getattr(args, "backend", "braid"),
        n_steps=int(getattr(args, "n_steps", 8)),
        step_size=float(getattr(args, "step_size", 0.02)),
        et_heads=int(getattr(args, "et_heads", 5)),
        et_head_dim=int(getattr(args, "et_head_dim", 8)),
        et_memory=int(getattr(args, "et_memory", 160)),
        use_value_proj=bool(getattr(args, "use_value_proj", False)),
        update_mode=getattr(args, "update_mode", "autograd"),
        head_hidden=int(getattr(args, "head_hidden", 0)) or None,
        head_hidden2=int(getattr(args, "head_hidden2", 0)) or None,
        transformer_depth=int(getattr(args, "transformer_depth", 1)),
        fusion=getattr(args, "fusion", "serial"),
        learnable_step=bool(getattr(args, "learnable_step", False)),
        class_memory=getattr(args, "class_memory", "none"),
        class_memory_size=int(getattr(args, "class_memory_size", 1)),
        class_memory_lambda=float(getattr(args, "class_memory_lambda", 0.1)),
        class_memory_tau=float(getattr(args, "class_memory_tau", 1.0)),
    ).to(device)
    n_params = count_parameters(model)
    et_warmup = int(getattr(args, "et_warmup_epochs", 0))
    freeze_after = bool(getattr(args, "freeze_backbone_after_warmup", False))
    if et_warmup > 0 and hasattr(model, "set_et_enabled"):
        model.set_et_enabled(False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(config.epochs, 1)
        )
        if config.scheduler == "cosine"
        else None
    )
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=config.label_smoothing
    )

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )

    history: list[dict] = []
    best_acc = -1.0
    best_epoch = 0
    best_pred: Optional[np.ndarray] = None
    best_val_acc = -1.0
    best_val_epoch = 0
    best_val_pred: Optional[np.ndarray] = None
    test_at_best_val = float("nan")
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        if (
            config.class_memory_warmup > 0
            and epoch == config.class_memory_warmup
        ):
            _init_class_memory(
                model, X_train, y_train, device, config.batch_size
            )
        if et_warmup > 0 and epoch == et_warmup + 1:
            if hasattr(model, "set_et_enabled"):
                model.set_et_enabled(True)
            if freeze_after:
                for module in (
                    getattr(model, "tokenizer", None),
                    getattr(model, "transformer", None),
                ):
                    if module is not None:
                        for param in module.parameters():
                            param.requires_grad = False
                if hasattr(model, "pos_embed"):
                    model.pos_embed.requires_grad = False
            print(
                f"[subject {subject:02d}] epoch {epoch}: 解冻 ET"
                f"（freeze_backbone={freeze_after}）",
                flush=True,
            )
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if config.augment:
                aug_x, aug_y = segmentation_reconstruction(
                    X_train, y_train, config.batch_size, n_classes
                )
                xb = torch.cat([xb, torch.from_numpy(aug_x).to(device)], dim=0)
                yb = torch.cat([yb, torch.from_numpy(aug_y).to(device)], dim=0)
            optimizer.zero_grad(set_to_none=True)
            if (
                config.class_memory_aux_weight > 0
                and hasattr(model, "forward_with_aux")
            ):
                logits, aux_logits = model.forward_with_aux(xb)
                loss = criterion(logits, yb) + (
                    config.class_memory_aux_weight * criterion(aux_logits, yb)
                )
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.grad_clip
                )
            optimizer.step()
            losses.append(float(loss.detach()))

        if scheduler is not None:
            scheduler.step()

        entry = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
        }
        evaluate_now = epoch % config.eval_every == 0 or epoch == config.epochs
        if evaluate_now:
            test_acc, y_pred = evaluate(
                model, X_test, y_test, config.batch_size, device
            )
            train_acc, _ = evaluate(
                model, X_train, y_train, config.batch_size, device
            )
            entry["train_accuracy"] = train_acc
            entry["test_accuracy"] = test_acc
            val_acc = None
            if X_val is not None:
                val_acc, val_pred = evaluate(
                    model, X_val, y_val, config.batch_size, device
                )
                entry["val_accuracy"] = val_acc
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_val_epoch = epoch
                    best_val_pred = val_pred
                    test_at_best_val = test_acc
            improved = test_acc > best_acc
            if improved:
                best_acc = test_acc
                best_epoch = epoch
                best_pred = y_pred
            if epoch % config.log_every == 0 or improved or epoch == config.epochs:
                marker = " *best" if improved else ""
                val_text = (
                    f" val {val_acc * 100:5.2f}%" if val_acc is not None else ""
                )
                print(
                    f"[subject {subject:02d}] epoch {epoch:4d} "
                    f"loss {entry['train_loss']:.4f} "
                    f"train {train_acc * 100:5.2f}% test {test_acc * 100:5.2f}%"
                    f"{val_text}{marker}",
                    flush=True,
                )
        history.append(entry)

    # ``eval_every`` 大于 epoch 数时兜底：至少评估一次
    if best_pred is None:
        best_acc, best_pred = evaluate(
            model, X_test, y_test, config.batch_size, device
        )
        best_epoch = config.epochs
        history.append(
            {
                "epoch": config.epochs,
                "train_loss": float("nan"),
                "test_accuracy": best_acc,
            }
        )

    if X_val is not None and best_val_epoch == 0:
        best_val_acc, best_val_pred = evaluate(
            model, X_val, y_val, config.batch_size, device
        )
        test_at_best_val, _ = evaluate(
            model, X_test, y_test, config.batch_size, device
        )
        best_val_epoch = config.epochs

    test_scores = [
        item["test_accuracy"] for item in history if "test_accuracy" in item
    ]
    backend = getattr(args, "backend", "braid")
    if backend == "braid":
        model_name, description = MODEL, (
            "braindecode EEGConformer (6 layers, 10 heads), official recipe"
        )
    elif backend == "official":
        model_name, description = MODEL, (
            "layer-wise replica of eegconformer4bci2a.py (6 layers, 10 heads)"
        )
    elif backend == "et-conformer-hybrid":
        model_name = backend
        description = (
            "conv patch stem + "
            f"{int(getattr(args, 'transformer_depth', 1))} transformer layer(s) + "
            f"ET dynamics (T={int(getattr(args, 'n_steps', 8))}) + official head"
        )
    else:
        model_name = backend
        head = "flatten" if backend.endswith("flat") else "mean"
        description = (
            "conv patch stem + ET dynamics + "
            f"{head} head (T={int(getattr(args, 'n_steps', 8))})"
        )
    record = {
        "dataset": DATASET,
        "protocol": "official_holdout_T_to_E",
        "model": model_name,
        "backend": backend,
        "n_steps": int(getattr(args, "n_steps", 8)),
        "step_size": float(getattr(args, "step_size", 0.02)),
        "grad_clip": float(getattr(args, "grad_clip", 0.0)),
        "class_memory": getattr(args, "class_memory", "none"),
        "class_memory_size": int(getattr(args, "class_memory_size", 1)),
        "class_memory_aux_weight": float(
            getattr(args, "class_memory_aux_weight", 0.0)
        ),
        "class_memory_warmup": int(getattr(args, "class_memory_warmup", 0)),
        "class_memory_tau": float(getattr(args, "class_memory_tau", 1.0)),
        "weight_decay": float(getattr(args, "weight_decay", 0.0)),
        "label_smoothing": float(getattr(args, "label_smoothing", 0.0)),
        "scheduler": getattr(args, "scheduler", "none"),
        "et_heads": int(getattr(args, "et_heads", 5)),
        "et_head_dim": int(getattr(args, "et_head_dim", 8)),
        "et_memory": int(getattr(args, "et_memory", 160)),
        "use_value_proj": bool(getattr(args, "use_value_proj", False)),
        "update_mode": getattr(args, "update_mode", "autograd"),
        "head_hidden": int(getattr(args, "head_hidden", 0)),
        "head_hidden2": int(getattr(args, "head_hidden2", 0)),
        "transformer_depth": int(getattr(args, "transformer_depth", 1)),
        "fusion": getattr(args, "fusion", "serial"),
        "learnable_step": bool(getattr(args, "learnable_step", False)),
        "et_warmup_epochs": int(getattr(args, "et_warmup_epochs", 0)),
        "freeze_backbone_after_warmup": bool(
            getattr(args, "freeze_backbone_after_warmup", False)
        ),
        "description": description,
        "subject": int(subject),
        "seed": int(config.seed),
        "signature": signature(args),
        "n_classes": n_classes,
        "class_names": list(CLASS_NAMES),
        "n_params": int(n_params),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_times": int(X_train.shape[-1]),
        "samples_per_second": float(meta["sfreq"]),
        "window_start_seconds": float(args.window_start_seconds),
        "window_seconds": float(args.window_seconds),
        "bandpass_hz": [float(args.l_freq), float(args.h_freq)],
        "filter_mode": args.filter_mode,
        "standardize": bool(args.standardize),
        "standardization": {"mean": meta["mean"], "std": meta["std"]},
        "augment": bool(config.augment),
        "epochs": int(config.epochs),
        "batch_size": int(config.batch_size),
        "lr": float(config.lr),
        "betas": [float(config.beta1), float(config.beta2)],
        "best_epoch": int(best_epoch),
        "best_test_accuracy": float(best_acc),
        "inner_val_frac": float(inner_val_frac),
        "n_val": int(len(y_val)) if y_val is not None else 0,
        "best_val_epoch": int(best_val_epoch),
        "best_val_accuracy": float(best_val_acc) if best_val_acc >= 0 else None,
        "test_at_best_val_accuracy": float(test_at_best_val)
        if not np.isnan(test_at_best_val)
        else None,
        "y_pred_val_best": best_val_pred.tolist()
        if best_val_pred is not None
        else None,
        "average_test_accuracy": float(np.mean(test_scores))
        if test_scores
        else float("nan"),
        "last_test_accuracy": float(test_scores[-1])
        if test_scores
        else float("nan"),
        "train_seconds": round(float(time.perf_counter() - started), 3),
        "device": str(device),
        "y_true": y_test.tolist(),
        "y_pred_best": best_pred.tolist(),
        "history": history,
    }
    if device.type == "cuda":
        record["peak_gpu_memory_mb"] = round(
            torch.cuda.max_memory_allocated(device) / 1024**2, 1
        )
    step_param = getattr(model, "step_size", None)
    if not isinstance(step_param, torch.nn.Parameter):
        step_param = getattr(getattr(model, "et", None), "step_size", None)
    if isinstance(step_param, torch.nn.Parameter):
        record["learned_step_size"] = float(step_param.detach())
    if getattr(model, "class_lambda", None) is not None:
        record["learned_class_lambda"] = float(model.class_lambda.detach())
    if getattr(model, "class_memory", None) is not None:
        record["class_memory_norms"] = model.class_memory.norms().tolist()
        record["class_memory_similarity"] = (
            model.class_memory.similarity().tolist()
        )
    if getattr(model, "et_gate", None) is not None:
        record["et_gate"] = float(model.et_gate.detach())
    return record


def prepare_device(args: argparse.Namespace) -> torch.device:
    """解析设备；CUDA 下按官方脚本打开 cudnn 确定性。

    不使用 ``use_deterministic_algorithms``：官方只设了
    ``cudnn.deterministic=True, benchmark=False``，全局确定性会让 attention
    反向触发大量告警且更慢。
    """
    device = configure_runtime(
        device=args.device,
        seed=args.seed,
        threads=args.threads,
        gpu_mem_fraction=args.gpu_mem_fraction,
    )
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
    return device


def _run_subject_task(payload: tuple[int, argparse.Namespace]) -> dict:
    """``ProcessPoolExecutor`` 的任务包装（CUDA 必须用 spawn）。"""
    subject, args = payload
    return train_subject(subject, args, prepare_device(args))


def parse_args(argv=None) -> argparse.Namespace:
    """命令行参数：默认值即官方配方。"""
    parser = argparse.ArgumentParser(
        description="官方 EEGConformer 在 BCI IV-2a 上的被试内复现（T→E hold-out）。"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument(
        "--backend",
        choices=(
            "braid",
            "official",
            "et-conformer-flat",
            "et-conformer",
            "et-conformer-hybrid",
        ),
        default="braid",
        help=(
            "braid/official：EEGConformer；et-conformer-flat：同前端 + ET + flatten 头；"
            "et-conformer：同前端 + ET + 均值读出"
        ),
    )
    parser.add_argument(
        "--n-steps", type=int, default=8, help="ET 能量下降步数（仅 ET 后端）"
    )
    parser.add_argument(
        "--step-size", type=float, default=0.02, help="ET 下降步长（仅 ET 后端）"
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=0.0,
        help="梯度裁剪范数；官方脚本为 0（不裁剪），ET 可设 1.0",
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--scheduler",
        choices=("none", "cosine"),
        default="none",
        help="官方脚本无调度器；ET 可试 cosine",
    )
    parser.add_argument("--et-heads", type=int, default=5, help="ET 注意力头数 H")
    parser.add_argument("--et-head-dim", type=int, default=8, help="ET 每头维度 Y")
    parser.add_argument("--et-memory", type=int, default=160, help="ET Hopfield 记忆行数 M（A4 历史默认 160；重扫推荐 80）")
    parser.add_argument(
        "--use-value-proj", action="store_true", help="ET 注意力加 value 投影"
    )
    parser.add_argument(
        "--update-mode",
        choices=("autograd", "analytic"),
        default="autograd",
        help="ET 更新方式：autograd 为严格能量梯度，analytic 为解析两路更新",
    )
    parser.add_argument(
        "--head-hidden",
        type=int,
        default=0,
        help="ET flatten 头的第一隐藏层；0 表示沿用旧版 dim（40），256 与 EEGConformer 对齐",
    )
    parser.add_argument(
        "--head-hidden2",
        type=int,
        default=0,
        help="ET flatten 头的第二隐藏层；0 表示单层，32 与 EEGConformer 对齐",
    )
    parser.add_argument(
        "--transformer-depth",
        type=int,
        default=1,
        help="hybrid 后端里 ET 之前的普通 Transformer 层数（0 等于纯 ET）",
    )
    parser.add_argument(
        "--fusion",
        choices=("serial", "parallel"),
        default="serial",
        help="hybrid 里 ET 与 Transformer 的融合方式：串联或并联（门控初值 0）",
    )
    parser.add_argument(
        "--learnable-step",
        action="store_true",
        help="把 ET 的 step_size 设为可学习参数（每个模型自适应）",
    )
    parser.add_argument(
        "--class-memory",
        choices=("none", "readout"),
        default="none",
        help="类条件 Hopfield 记忆：none 或 readout（每类一组原型，加到 logits）",
    )
    parser.add_argument(
        "--class-memory-size", type=int, default=1, help="每个类别的模式数 M_c"
    )
    parser.add_argument(
        "--class-memory-lambda", type=float, default=0.1, help="原型项的初始权重 λ"
    )
    parser.add_argument(
        "--class-memory-tau", type=float, default=1.0, help="辅助 CE 的温度 τ"
    )
    parser.add_argument(
        "--class-memory-aux-weight",
        type=float,
        default=0.0,
        help="类记忆辅助 CE 的权重 β（建议 0.5）",
    )
    parser.add_argument(
        "--class-memory-warmup",
        type=int,
        default=0,
        help="第 W 个 epoch 用训练集类均值初始化记忆（0 表示不初始化）",
    )
    parser.add_argument(
        "--et-warmup-epochs",
        type=int,
        default=0,
        help="课程式：先训练若干 epoch 的纯 Transformer，再启用 ET",
    )
    parser.add_argument(
        "--freeze-backbone-after-warmup",
        action="store_true",
        help="课程式：启用 ET 后冻结卷积前端与 Transformer，只训 ET 与读出",
    )
    parser.add_argument("--batch-size", type=int, default=72)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="S&R 增广（官方默认开启）",
    )
    parser.add_argument("--window-start-seconds", type=float, default=2.0)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--l-freq", type=float, default=4.0)
    parser.add_argument("--h-freq", type=float, default=40.0)
    parser.add_argument(
        "--filter-mode",
        choices=("epoch", "continuous"),
        default="epoch",
        help="epoch：逐试次 filtfilt（官方）；continuous：先滤连续信号再切窗",
    )
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="训练集全局 mean/std 标准化（官方默认开启）",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument(
        "--inner-val-frac",
        type=float,
        default=0.0,
        help=(
            "从 session T 内按类别分层切出的验证集比例（0 表示不做）；"
            ">0 时用验证集选 epoch，并记录 test_at_best_val_accuracy（无测试集泄漏）"
        ),
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.15)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1, help="并行进程数（按受试者切分）")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="冒烟：仅受试者 1、最多 10 epoch、输出到 original_bci2a_smoke",
    )
    return parser.parse_args(argv)


def _print_summary(records: list[dict]) -> None:
    """打印逐被试与聚合结果（best / average / last 三种口径）。"""
    best = np.array([record["best_test_accuracy"] for record in records])
    average = np.array([record["average_test_accuracy"] for record in records])
    last = np.array([record["last_test_accuracy"] for record in records])
    ddof = 1 if best.size > 1 else 0
    print("\n" + "=" * 72)
    for record in records:
        print(
            f"sub{record['subject']:02d}: "
            f"best {record['best_test_accuracy'] * 100:6.2f}% "
            f"(epoch {record['best_epoch']:4d})  "
            f"avg {record['average_test_accuracy'] * 100:6.2f}%  "
            f"last {record['last_test_accuracy'] * 100:6.2f}%  "
            f"{record['train_seconds']:6.0f}s"
        )
    print("-" * 72)
    print(
        f"best    : {best.mean() * 100:6.2f} ± {best.std(ddof=ddof) * 100:5.2f}% "
        f"(n={best.size}，官方 78.66% 的口径)"
    )
    print(
        f"average : {average.mean() * 100:6.2f} ± {average.std(ddof=ddof) * 100:5.2f}%"
    )
    print(
        f"last    : {last.mean() * 100:6.2f} ± {last.std(ddof=ddof) * 100:5.2f}%"
    )
    print("=" * 72)


def main(argv=None) -> int:
    """入口：逐被试训练 → 落盘 → 汇总 → 可选报告。"""
    args = parse_args(argv)
    spec = dataset_spec(DATASET)
    subjects = list(args.subjects) if args.subjects else list(spec.subjects)
    if args.smoke and args.subjects is None:
        subjects = [spec.subjects[0]]
    if args.smoke:
        args.epochs = min(args.epochs, 10)
    args.subjects = subjects
    if args.output_dir is None:
        args.output_dir = SMOKE_OUTPUT if args.smoke else DEFAULT_OUTPUT
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    configure_bnci2014(args.subjects)

    print(f"dataset: {DATASET}（BCI IV-2a，session T 训练 / session E 测试）")
    print(
        f"protocol: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
        f"betas=({args.beta1}, {args.beta2}) augment={args.augment}"
    )
    print(
        f"preprocess: window=[{args.window_start_seconds}, "
        f"{args.window_start_seconds + args.window_seconds}) s, "
        f"bandpass={args.l_freq}-{args.h_freq} Hz, filter={args.filter_mode}, "
        f"standardize={args.standardize}"
    )
    print(f"subjects: {args.subjects} | jobs={args.jobs} | seed={args.seed}")

    sig = signature(args)
    records: dict[int, dict] = {}
    pending: list[int] = []
    for subject in args.subjects:
        path = record_path(output_dir, subject, args.seed)
        if args.resume and path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            old_signature = dict(old.get("signature") or {})
            old_signature.setdefault("backend", "braid")
            old_signature.setdefault("n_steps", 8)
            old_signature.setdefault("step_size", 0.02)
            old_signature.setdefault("grad_clip", 0.0)
            old_signature.setdefault("weight_decay", 0.0)
            old_signature.setdefault("label_smoothing", 0.0)
            old_signature.setdefault("scheduler", "none")
            old_signature.setdefault("et_heads", 5)
            old_signature.setdefault("et_head_dim", 8)
            old_signature.setdefault("et_memory", 160)
            old_signature.setdefault("use_value_proj", False)
            old_signature.setdefault("update_mode", "autograd")
            old_signature.setdefault("head_hidden", 0)
            old_signature.setdefault("head_hidden2", 0)
            old_signature.setdefault("transformer_depth", 1)
            old_signature.setdefault("fusion", "serial")
            old_signature.setdefault("learnable_step", False)
            old_signature.setdefault("et_warmup_epochs", 0)
            old_signature.setdefault("freeze_backbone_after_warmup", False)
            old_signature.setdefault("class_memory", "none")
            old_signature.setdefault("class_memory_size", 1)
            old_signature.setdefault("class_memory_lambda", 0.1)
            old_signature.setdefault("class_memory_tau", 1.0)
            old_signature.setdefault("class_memory_aux_weight", 0.0)
            old_signature.setdefault("class_memory_warmup", 0)
            if old_signature == sig:
                records[subject] = old
                print(
                    f"[subject {subject:02d}] 复用 {path.name}"
                    f"（best={old['best_test_accuracy'] * 100:.2f}%）",
                    flush=True,
                )
                continue
            print(f"[subject {subject:02d}] 协议指纹不一致，重跑", flush=True)
        pending.append(subject)

    if pending and args.jobs > 1:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(args.jobs, len(pending)), mp_context=context
        ) as pool:
            futures = {
                pool.submit(_run_subject_task, (subject, args)): subject
                for subject in pending
            }
            for future in as_completed(futures):
                record = future.result()
                records[record["subject"]] = record
                path = record_path(output_dir, record["subject"], args.seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(record, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"[subject {record['subject']:02d}] done: "
                    f"best={record['best_test_accuracy'] * 100:.2f}% "
                    f"(epoch {record['best_epoch']}), "
                    f"{record['train_seconds']:.0f}s",
                    flush=True,
                )
    elif pending:
        device = prepare_device(args)
        print(f"device: {describe_device(device)}", flush=True)
        for subject in pending:
            record = train_subject(subject, args, device)
            records[subject] = record
            path = record_path(output_dir, subject, args.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(record, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"[subject {subject:02d}] done: "
                f"best={record['best_test_accuracy'] * 100:.2f}% "
                f"(epoch {record['best_epoch']}), "
                f"{record['train_seconds']:.0f}s",
                flush=True,
            )

    ordered = [records[subject] for subject in sorted(records)]
    if not ordered:
        raise SystemExit("没有任何记录")
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    _print_summary(ordered)
    print(f"output: {output_dir}")
    if args.report:
        from brain_computer_interface.et.original.report import build_report

        build_report(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
