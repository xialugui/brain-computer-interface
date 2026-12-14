"""被试内 5 折 × 模型 zoo 的基准实验（GPU/CPU 通用）。

与 ``compare_tokenizers.py`` 的区别：

* 受试者固定为数据集自带的全部受试者（被试内评估，不做跨被试迁移）；
* 模型来自 :mod:`brain_computer_interface.et.models` 的注册表；
* 每一折、每个模型都单独落盘（``records/`` 下），支持 ``--resume`` 断点续跑；
* 记录逐试次预测、训练曲线与能量轨迹，供 ``report.py`` 出表与出图。

支持两个数据集（``--dataset``）：

* ``Shin2017A``：29 名受试者 × 60 试次、30 通道、10 s 窗（左/右手）；
* ``BNCI2014_001``：BCI Competition IV-2a，9 名受试者 × 576 试次、22 通道、
  4 s 窗；``--classes lr`` 只取左/右手，``--classes all`` 用 4 类。

用法::

    # 冒烟：1 名受试者、2 折、全部模型
    python -m brain_computer_interface.et.benchmark --subjects 1 2 --folds 2 \\
        --epochs 3 --output-dir outputs/et/bench_smoke

    # 正式：Shin2017A 全部 29 名受试者
    python -m brain_computer_interface.et.benchmark --device auto --jobs 2

    # 正式：BCI IV-2a，左/右手二分类
    python -m brain_computer_interface.et.benchmark --dataset BNCI2014_001 \\
        --classes lr --device auto --jobs 2 --report
"""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from brain_computer_interface.et.data import (
    DATASET_NAME,
    DATASET_NAMES,
    configure_bnci2014,
    configure_shin2017,
    dataset_spec,
    load_subject_cached,
    resolve_classes,
)
from brain_computer_interface.et.engine import (
    energy_trajectory,
    make_folds,
    metrics_from_logits,
    predict,
    set_seed,
    stratified_val_split,
    train_model,
)
from brain_computer_interface.et.models import (
    MODEL_NAMES,
    build_model,
    count_parameters,
    describe,
)
from brain_computer_interface.et.runtime import configure_runtime
from brain_computer_interface.et.runtime import describe as describe_device

ALL_SUBJECTS = tuple(range(1, 30))


@dataclass
class TrainConfig:
    """训练超参（与 ``engine.train_model`` 的属性约定一致）。"""

    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    batch_size: int = 16
    grad_clip: float = 1.0
    epochs: int = 60
    patience: int = 15
    seed: int = 0
    val_fraction: float = 0.2


def record_path(
    output_dir: Path,
    model: str,
    subject: int,
    fold: int,
    seed: int,
    n_steps: int,
    dataset: str = DATASET_NAME,
) -> Path:
    """单折记录的路径。``n_steps`` 写进文件名，便于同一模型的步数扫描共存。

    非默认数据集额外加 ``<dataset>__`` 前缀，避免与 ``Shin2017A`` 的记录混在一起。
    """
    prefix = "" if dataset == DATASET_NAME else f"{dataset}__"
    return (
        Path(output_dir)
        / "records"
        / f"{prefix}{model}__sub{subject:02d}__fold{fold}__seed{seed}__T{n_steps}.json"
    )


def run_fold(
    subject: int,
    fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    ch_names: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict]:
    """训练并评估一个折的“模型 × 步数”组合，返回记录列表。"""
    records = []
    n_classes = int(len(np.unique(y)))
    X_train_all, y_train_all = X[train_idx], y[train_idx]
    inner_train, inner_val = stratified_val_split(
        y_train_all, args.val_fraction, args.seed
    )
    X_tr, y_tr = X_train_all[inner_train], y_train_all[inner_train]
    X_va, y_va = X_train_all[inner_val], y_train_all[inner_val]
    X_te, y_te = X[test_idx], y[test_idx]

    config = TrainConfig(
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )

    for model_name in args.models:
        for n_steps in args.n_steps:
            path = record_path(
                Path(args.output_dir),
                model_name,
                subject,
                fold,
                args.seed,
                n_steps,
                dataset=args.dataset,
            )
            if args.resume and path.is_file():
                records.append(json.loads(path.read_text(encoding="utf-8")))
                continue

            set_seed(args.seed)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model = build_model(
                model_name,
                ch_names,
                n_times=X.shape[-1],
                n_classes=n_classes,
                dim=args.dim,
                heads=args.heads,
                head_dim=args.head_dim,
                memory=args.memory,
                n_steps=n_steps,
                step_size=args.step_size,
                use_value_proj=args.use_value_proj,
                update_mode=args.update_mode,
                prevent_self_attention=not args.allow_self_attention,
                samples_per_second=args.samples_per_second,
                conformer_depth=args.conformer_depth,
                drop_prob=args.drop_prob,
            ).to(device)

            best, history, seconds = train_model(
                model, X_tr, y_tr, X_va, y_va, config, device
            )
            logits = predict(model, X_te, args.batch_size, device)
            metrics = metrics_from_logits(y_te, logits)
            energies = (
                energy_trajectory(model, X_te, n_steps, args.batch_size, device)
                if n_steps > 0
                else []
            )

            record = {
                "dataset": args.dataset,
                "model": model_name,
                **describe(model_name),
                "subject": int(subject),
                "fold": int(fold),
                "seed": int(args.seed),
                "fold_seed": int(args.fold_seed),
                "n_steps": int(n_steps),
                "n_classes": int(n_classes),
                "class_names": list(args.class_names),
                "n_params": int(count_parameters(model)),
                "n_train": int(len(y_tr)),
                "n_val": int(len(y_va)),
                "n_test": int(len(y_te)),
                "n_times": int(X.shape[-1]),
                "samples_per_second": float(args.samples_per_second),
                "best_epoch": int(best["epoch"]),
                "best_val_balanced_accuracy": float(best["balanced_accuracy"]),
                "epochs_run": int(len(history)),
                "train_seconds": round(float(seconds), 3),
                "device": str(device),
                "metrics": metrics,
                "y_true": y_te.tolist(),
                "y_pred": logits.argmax(dim=1).tolist(),
                "energy_curve": energies,
                "history": history,
            }
            if device.type == "cuda":
                record["peak_gpu_memory_mb"] = round(
                    torch.cuda.max_memory_allocated(device) / 1024**2, 1
                )

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            records.append(record)
    return records


def run_subject(subject: int, args: argparse.Namespace) -> list[dict]:
    """跑完一名受试者的全部折与模型。"""
    device = configure_runtime(
        device=args.device,
        seed=args.seed,
        threads=args.threads,
        gpu_mem_fraction=args.gpu_mem_fraction,
    )
    if args.dataset == DATASET_NAME:
        configure_shin2017()
    else:
        configure_bnci2014([subject])
    X, y, ch_names = load_subject_cached(
        subject,
        Path(args.cache_dir),
        window_seconds=args.window_seconds,
        notch_hz=args.notch,
        dataset=args.dataset,
        classes=args.classes,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
    )
    folds = make_folds(y, args.folds, args.fold_seed)
    print(
        f"[subject {subject:02d}] dataset={args.dataset} X={X.shape} "
        f"chans={len(ch_names)} classes={args.class_names} "
        f"folds={len(folds)} device={device}",
        flush=True,
    )

    records = []
    for fold, (train_idx, test_idx) in enumerate(folds, start=1):
        fold_records = run_fold(
            subject, fold, train_idx, test_idx, X, y, ch_names, args, device
        )
        records.extend(fold_records)
        summary = " | ".join(
            f"{record['model']}/T{record['n_steps']}="
            f"{record['metrics']['balanced_accuracy'] * 100:.1f}"
            for record in fold_records
        )
        print(f"  fold {fold}: {summary}", flush=True)
    return records


def _run_subject_task(payload: tuple[int, argparse.Namespace]) -> list[dict]:
    """``ProcessPoolExecutor`` 的任务包装。"""
    subject, args = payload
    return run_subject(subject, args)


def parse_args(argv=None) -> argparse.Namespace:
    """命令行参数。"""
    parser = argparse.ArgumentParser(
        description="29 名受试者 × 被试内 5 折 × 模型 zoo 的基准实验。"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "linear-probe",
            "et-b",
            "et-c",
            "et-a",
            "conformer",
            "conformer-light",
            "et-conformer",
            "et-conformer-flat",
            "attn-conformer",
        ],
        choices=list(MODEL_NAMES),
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        nargs="+",
        default=[8],
        help="能量下降步数；非能量模型会忽略该值（但会写进记录名）",
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_NAMES),
        default=DATASET_NAME,
        help=f"数据集：{' / '.join(DATASET_NAMES)}",
    )
    parser.add_argument(
        "--classes",
        choices=("auto", "lr", "all"),
        default="auto",
        help="auto/lr 只用左/右手；all 用数据集原生全部类别（BCI IV-2a 为 4 类）",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dim", type=int, default=16, help="ET token 维度 D")
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=8)
    parser.add_argument("--memory", type=int, default=32)
    parser.add_argument("--step-size", type=float, default=0.02)
    parser.add_argument(
        "--update-mode",
        choices=("autograd", "analytic"),
        default="autograd",
        help="autograd 为严格 ET；analytic 走解析两路更新（更快）",
    )
    parser.add_argument("--use-value-proj", action="store_true")
    parser.add_argument("--allow-self-attention", action="store_true")
    parser.add_argument("--conformer-depth", type=int, default=2)
    parser.add_argument("--drop-prob", type=float, default=0.5)
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=None,
        help="单试次窗长；缺省按数据集（Shin2017A 10 s、BCI IV-2a 4 s）",
    )
    parser.add_argument("--notch", type=float, default=50.0)
    parser.add_argument(
        "--l-freq",
        type=float,
        default=None,
        help="BCI IV-2a 的带通下截止（缺省 8 Hz）；Shin2017A 固定 0.5–40 Hz",
    )
    parser.add_argument(
        "--h-freq",
        type=float,
        default=None,
        help="BCI IV-2a 的带通上截止（缺省 30 Hz）；Shin2017A 固定 0.5–40 Hz",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="允许 moabb 下载缺失的 BCI IV-2a 文件（默认只校验本地文件）",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("outputs/et/cache")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="缺省 outputs/et/benchmark（Shin2017A）或 outputs/et/benchmark_bciiv2a",
    )
    parser.add_argument(
        "--device", default="auto", help="auto / cpu / cuda / cuda:0"
    )
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.15)
    parser.add_argument("--threads", type=int, default=None, help="CPU 线程数（cuda 下忽略）")
    parser.add_argument("--jobs", type=int, default=1, help="并行进程数（按受试者切分）")
    parser.add_argument("--resume", action="store_true", help="跳过已存在的折记录")
    parser.add_argument("--report", action="store_true", help="结束后直接生成报告")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="冒烟模式：2 名受试者、2 折、3 轮",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    spec = dataset_spec(args.dataset)
    if args.smoke:
        args.subjects = args.subjects or [spec.subjects[0]]
        args.folds = min(args.folds, 2)
        args.epochs = min(args.epochs, 3)
    args.subjects = args.subjects or list(spec.subjects)

    # 数据集相关的派生量：都写进 config.json，worker 进程直接复用
    args.window_seconds = (
        spec.window_seconds if args.window_seconds is None else args.window_seconds
    )
    args.samples_per_second = float(spec.sfreq)
    args.class_names = list(resolve_classes(args.dataset, args.classes))
    if args.dataset != DATASET_NAME and (
        args.l_freq is not None or args.h_freq is not None
    ):
        args.l_freq = 8.0 if args.l_freq is None else args.l_freq
        args.h_freq = 30.0 if args.h_freq is None else args.h_freq
    if args.dataset == DATASET_NAME and args.classes == "all":
        raise SystemExit("Shin2017A 只有左/右手两类，不能使用 --classes all")

    if args.dataset == DATASET_NAME:
        configure_shin2017()
    else:
        configure_bnci2014(args.subjects, allow_download=args.allow_download)

    if args.output_dir is None:
        if args.dataset == DATASET_NAME:
            args.output_dir = Path("outputs/et/benchmark")
        else:
            # 4 类与 2 类记录同名，默认目录也要区分，避免 --resume 串台
            suffix = "_4cls" if args.classes == "all" else ""
            args.output_dir = Path(
                f"outputs/et/benchmark_{args.dataset.lower()}{suffix}"
            )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    device = configure_runtime(
        device=args.device,
        seed=args.seed,
        threads=args.threads,
        gpu_mem_fraction=args.gpu_mem_fraction,
    )
    print(f"device: {describe_device(device)}")
    print(f"dataset: {spec.name}（{spec.note}），类别 {args.class_names}")
    print(
        f"models: {', '.join(args.models)} | n_steps={args.n_steps} | "
        f"subjects={len(args.subjects)} | folds={args.folds} | "
        f"window={args.window_seconds:g}s @ {args.samples_per_second:g} Hz"
    )

    started = time.perf_counter()
    tasks = [(subject, args) for subject in args.subjects]
    if args.jobs > 1:
        # CUDA 不能在 fork 出来的子进程里重新初始化，必须用 spawn
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
            chunks = list(pool.map(_run_subject_task, tasks))
        records = [record for chunk in chunks for record in chunk]
    else:
        records = []
        for subject, subject_args in tasks:
            records.extend(run_subject(subject, subject_args))

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n" + "=" * 72)
    by_model: dict[tuple[str, int], list[float]] = {}
    for record in records:
        by_model.setdefault((record["model"], record["n_steps"]), []).append(
            record["metrics"]["balanced_accuracy"]
        )
    for (model, n_steps), values in sorted(by_model.items()):
        array = np.array(values)
        print(
            f"{model:>18}/T{n_steps:<2}: balanced acc "
            f"{array.mean() * 100:5.2f} ± {array.std() * 100:4.2f}% (n={array.size})"
        )
    print(f"elapsed {time.perf_counter() - started:.1f}s, output {output_dir}")
    print("=" * 72)

    if args.report:
        from brain_computer_interface.et.report import build_report

        build_report(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


