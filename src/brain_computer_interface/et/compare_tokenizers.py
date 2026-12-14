"""三种 EEG tokenization 在 Shin2017A 上的小规模对比实验。

目的：在**完全相同的预处理、损失、优化器、训练预算**下，只改变“token 代表
什么”，判断哪种 token geometry 适合运动想象，并据此决定 ET 的主线方向。

三种方案（详见 ``et/tokenizer.py``）：

* ``a``：每个 (通道, 1 s 时间块) 一个 token（30 × 10 = 300 个）；
* ``b``：每个通道一个 token（30 个，时间维被压掉）；
* ``c``：通道插值成 8×8 头皮地形图后按 4×4 patch 切 token（40 个）。

``--n-steps 0`` 表示不做能量下降（等价于“嵌入 + CLS + 线性读出”的 null 基线），
用于区分收益来自能量动力学还是来自 tokenization 本身。

用法::

    # 冒烟：1 名受试者、2 折、2 轮
    python -m brain_computer_interface.et.compare_tokenizers --smoke

    # 正式：3 名受试者、5 折、2 个种子、T ∈ {0, 8}
    python -m brain_computer_interface.et.compare_tokenizers \\
        --subjects 1 2 3 --folds 5 --seeds 0 1 --n-steps 0 8 --jobs 3
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

from brain_computer_interface.et.config import ETConfig
from brain_computer_interface.et.data import DATASET_NAME, configure_shin2017, load_subject_cached
from brain_computer_interface.et.model import EEGEnergyTransformer
from brain_computer_interface.et.tokenizer import build_tokenizer

SCHEMES = ("a", "b", "c")
SCHEME_NAMES = {
    "a": "通道×时间块",
    "b": "纯通道",
    "c": "头皮地形图",
}


def set_seed(seed: int) -> None:
    """固定 torch 与 numpy 的随机性。"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_folds(y: np.ndarray, folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """分层 k 折划分；折顺序固定，保证三方案与所有种子共用同一份划分。"""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def stratified_val_split(
    y_train: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """在训练折内部再分层切出验证集，用于早停。"""
    from sklearn.model_selection import train_test_split

    if val_fraction <= 0:
        return np.arange(len(y_train)), np.arange(0)
    index = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        index, test_size=val_fraction, stratify=y_train, random_state=seed
    )
    return train_idx, val_idx


def build_model(
    scheme: str,
    ch_names: Sequence[str],
    n_times: int,
    n_classes: int,
    dim: int,
    n_steps: int,
    step_size: float,
    heads: int,
    head_dim: int,
    memory: int,
    prevent_self_attention: bool,
    use_value_proj: bool,
) -> EEGEnergyTransformer:
    """按方案名构造 tokenizer 与 ET 分类模型。"""
    tokenizer = build_tokenizer(scheme, ch_names, n_times=n_times, dim=dim)
    config = ETConfig(
        D=dim,
        H=heads,
        Y=head_dim,
        M=memory,
        prevent_self_attention=prevent_self_attention,
    )
    return EEGEnergyTransformer(
        tokenizer,
        config=config,
        n_classes=n_classes,
        n_steps=n_steps,
        step_size=step_size,
        use_value_proj=use_value_proj,
    )


@torch.no_grad()
def predict(
    model: EEGEnergyTransformer,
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
    """把 logits 转成与 ``train_all_subjects.compute_metrics`` 同口径的指标。"""
    from sklearn.metrics import precision_score, recall_score

    y_pred = logits.argmax(dim=1).numpy()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "n_test": int(len(y_true)),
    }


def train_model(
    model: EEGEnergyTransformer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, list[float], float]:
    """训练一个折的模型，返回 ``(最优验证信息, 逐轮验证 BA, 训练秒数)``。"""
    import copy

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    X_tensor = torch.from_numpy(X_train).float()
    y_tensor = torch.from_numpy(y_train).long()
    rng = np.random.default_rng(args.seed)

    best = {"balanced_accuracy": -1.0, "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    history: list[float] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(X_tensor))
        for start in range(0, len(order), args.batch_size):
            index = order[start : start + args.batch_size]
            xb = X_tensor[index].to(device)
            yb = y_tensor[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        scheduler.step()

        if len(y_val):
            logits = predict(model, X_val, args.batch_size, device)
            current = balanced_accuracy_score(y_val, logits.argmax(dim=1).numpy())
        else:
            current = 0.0
        history.append(float(current))
        if current > best["balanced_accuracy"]:
            best = {
                "balanced_accuracy": float(current),
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
        elif args.patience and epoch - best["epoch"] >= args.patience:
            break

    model.load_state_dict(best["state"])
    return best, history, time.perf_counter() - started


@torch.no_grad()
def energy_trajectory(
    model: EEGEnergyTransformer,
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
    """在一折上跑完「方案 × 能量步数」的全部组合，返回逐条记录。"""
    records = []
    n_classes = int(len(np.unique(y)))
    X_train_all, y_train_all = X[train_idx], y[train_idx]
    inner_train, inner_val = stratified_val_split(
        y_train_all, args.val_fraction, args.seed
    )
    X_tr, y_tr = X_train_all[inner_train], y_train_all[inner_train]
    X_va, y_va = X_train_all[inner_val], y_train_all[inner_val]
    X_te, y_te = X[test_idx], y[test_idx]

    for scheme in args.schemes:
        for n_steps in args.n_steps:
            set_seed(args.seed)
            model = build_model(
                scheme=scheme,
                ch_names=ch_names,
                n_times=X.shape[-1],
                n_classes=n_classes,
                dim=args.dim,
                n_steps=n_steps,
                step_size=args.step_size,
                heads=args.heads,
                head_dim=args.head_dim,
                memory=args.memory,
                prevent_self_attention=not args.allow_self_attention,
                use_value_proj=args.use_value_proj,
            ).to(device)

            best, history, seconds = train_model(
                model, X_tr, y_tr, X_va, y_va, args, device
            )
            logits = predict(model, X_te, args.batch_size, device)
            metrics = metrics_from_logits(y_te, logits)

            extrapolated = {}
            for steps in args.eval_steps:
                if steps == n_steps:
                    continue
                extra_logits = predict(
                    model, X_te, args.batch_size, device, n_steps=steps
                )
                extrapolated[str(steps)] = metrics_from_logits(y_te, extra_logits)

            energies = (
                energy_trajectory(model, X_te, n_steps, args.batch_size, device)
                if n_steps > 0
                else []
            )
            records.append(
                {
                    "dataset": DATASET_NAME,
                    "subject": subject,
                    "fold": fold,
                    "fold_seed": args.fold_seed,
                    "seed": args.seed,
                    "scheme": scheme,
                    "scheme_name": SCHEME_NAMES[scheme],
                    "n_steps": n_steps,
                    "n_tokens": int(model.tokenizer.num_tokens),
                    "n_params": int(model.num_parameters()),
                    "n_train": int(len(y_tr)),
                    "n_val": int(len(y_va)),
                    "n_test": int(len(y_te)),
                    "best_val_balanced_accuracy": best["balanced_accuracy"],
                    "best_epoch": best["epoch"],
                    "epochs_run": len(history),
                    "train_seconds": round(seconds, 2),
                    "metrics": metrics,
                    "extrapolated": extrapolated,
                    "energy_curve": energies,
                }
            )
    return records


def run_subject(subject: int, args: argparse.Namespace) -> list[dict]:
    """跑完一名受试者的全部折与种子。"""
    torch.set_num_threads(args.threads)
    configure_shin2017()
    X, y, ch_names = load_subject_cached(
        subject,
        Path(args.cache_dir),
        window_seconds=args.window_seconds,
        notch_hz=args.notch,
    )
    device = torch.device("cpu")
    folds = make_folds(y, args.folds, args.fold_seed)
    print(
        f"[subject {subject:02d}] X={X.shape} y={y.shape} "
        f"channels={len(ch_names)} folds={len(folds)}",
        flush=True,
    )

    records = []
    for seed in args.seeds:
        fold_args = argparse.Namespace(**vars(args))
        fold_args.seed = seed
        for fold, (train_idx, test_idx) in enumerate(folds, start=1):
            fold_records = run_fold(
                subject, fold, train_idx, test_idx, X, y, ch_names, fold_args, device
            )
            records.extend(fold_records)
            summary = " | ".join(
                f"{record['scheme']}/T{record['n_steps']}="
                f"{record['metrics']['balanced_accuracy'] * 100:.1f}"
                for record in fold_records
            )
            print(f"  seed {seed} fold {fold}: {summary}", flush=True)
    return records


def _run_subject_task(payload: tuple[int, argparse.Namespace]) -> list[dict]:
    """``ProcessPoolExecutor`` 的任务包装（便于 pickle）。"""
    subject, args = payload
    return run_subject(subject, args)


def aggregate(records: list[dict], args: argparse.Namespace) -> dict:
    """把逐折记录聚合成“方案 × 能量步数”的均值、标准差与配对检验。"""
    from scipy.stats import wilcoxon

    results: dict = {}
    paired: dict = {}
    for record in records:
        key = (record["scheme"], record["n_steps"])
        paired.setdefault((record["subject"], record["fold"], record["seed"]), {})[
            key
        ] = record["metrics"]["balanced_accuracy"]

    for scheme in args.schemes:
        for n_steps in args.n_steps:
            items = [
                r for r in records if r["scheme"] == scheme and r["n_steps"] == n_steps
            ]
            if not items:
                continue
            ba = np.array([i["metrics"]["balanced_accuracy"] for i in items])
            acc = np.array([i["metrics"]["accuracy"] for i in items])
            f1 = np.array([i["metrics"]["f1"] for i in items])
            per_subject = {}
            for subject in sorted({i["subject"] for i in items}):
                values = np.array(
                    [
                        i["metrics"]["balanced_accuracy"]
                        for i in items
                        if i["subject"] == subject
                    ]
                )
                per_subject[f"{subject:02d}"] = {
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "n_folds": int(values.size),
                }
            curves = [np.array(i["energy_curve"]) for i in items if i["energy_curve"]]
            curve_mean = (
                np.mean(np.stack(curves), axis=0).tolist() if curves else []
            )
            results[f"{scheme}_T{n_steps}"] = {
                "scheme": scheme,
                "scheme_name": SCHEME_NAMES[scheme],
                "n_steps": n_steps,
                "n_tokens": items[0]["n_tokens"],
                "n_params": items[0]["n_params"],
                "balanced_accuracy": {
                    "mean": float(ba.mean()),
                    "std": float(ba.std()),
                    "min": float(ba.min()),
                    "max": float(ba.max()),
                    "n_runs": int(ba.size),
                },
                "accuracy": {"mean": float(acc.mean()), "std": float(acc.std())},
                "f1": {"mean": float(f1.mean()), "std": float(f1.std())},
                "train_seconds_mean": float(
                    np.mean([i["train_seconds"] for i in items])
                ),
                "best_epoch_mean": float(np.mean([i["best_epoch"] for i in items])),
                "per_subject": per_subject,
                "energy_curve_mean": curve_mean,
            }

    comparisons: dict = {}
    for n_steps in args.n_steps:
        for i, first in enumerate(args.schemes):
            for second in args.schemes[i + 1 :]:
                xs, ys, pairs = [], [], 0
                for values in paired.values():
                    a = values.get((first, n_steps))
                    b = values.get((second, n_steps))
                    if a is None or b is None:
                        continue
                    xs.append(a)
                    ys.append(b)
                    pairs += 1
                if pairs < 5:
                    continue
                try:
                    stat, p_value = wilcoxon(xs, ys)
                except ValueError:
                    stat, p_value = float("nan"), float("nan")
                comparisons[f"T{n_steps}:{first}_vs_{second}"] = {
                    "scheme_a": first,
                    "scheme_b": second,
                    "n_steps": n_steps,
                    "n_pairs": pairs,
                    "mean_diff": float(np.mean(np.array(ys) - np.array(xs))),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(p_value),
                }

    return {
        "dataset": DATASET_NAME,
        "protocol": {
            "subjects": args.subjects,
            "folds": args.folds,
            "fold_seed": args.fold_seed,
            "seeds": args.seeds,
            "n_steps": args.n_steps,
            "eval_steps": args.eval_steps,
            "epochs": args.epochs,
            "patience": args.patience,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "batch_size": args.batch_size,
            "dim": args.dim,
            "heads": args.heads,
            "head_dim": args.head_dim,
            "memory": args.memory,
            "step_size": args.step_size,
            "prevent_self_attention": not args.allow_self_attention,
            "use_value_proj": args.use_value_proj,
            "window_seconds": args.window_seconds,
            "notch_hz": args.notch,
            "torch_version": torch.__version__,
        },
        "results": results,
        "pairwise": comparisons,
    }


def write_summary(output_dir: Path, summary: dict) -> None:
    """写出 ``summary.json`` 与 ``summary.md``（表格口径与 eeg_fnirs 一致）。"""
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    protocol = summary["protocol"]
    lines = [
        "# ET tokenization 对比 —— Shin2017A（左/右手运动想象）",
        "",
        f"- 受试者：{protocol['subjects']}",
        f"- 折数 {protocol['folds']}（fold_seed={protocol['fold_seed']}），"
        f"随机种子 {protocol['seeds']}",
        f"- 能量下降步数 {protocol['n_steps']}，额外外推步数 {protocol['eval_steps']}",
        "- 表中为平衡准确率的折均值 ± 折标准差（%）",
        "",
        "| 方案 | T | token 数 | 参数量 | 平衡准确率 | 准确率 | F1 | 平均训练秒 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, item in summary["results"].items():
        ba = item["balanced_accuracy"]
        lines.append(
            f"| {item['scheme']}（{item['scheme_name']}） | {item['n_steps']} | "
            f"{item['n_tokens']} | {item['n_params']} | "
            f"{ba['mean'] * 100:.2f} ± {ba['std'] * 100:.2f} | "
            f"{item['accuracy']['mean'] * 100:.2f} | "
            f"{item['f1']['mean'] * 100:.2f} | "
            f"{item['train_seconds_mean']:.1f} |"
        )

    lines += ["", "## 逐受试者平衡准确率（%）", ""]
    subjects = sorted(
        {name for item in summary["results"].values() for name in item["per_subject"]}
    )
    lines.append("| 方案/T | " + " | ".join(subjects) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in subjects) + " |")
    for key, item in summary["results"].items():
        cells = [
            f"{item['per_subject'][name]['mean'] * 100:.1f}"
            if name in item["per_subject"]
            else "-"
            for name in subjects
        ]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")

    if summary["pairwise"]:
        lines += [
            "",
            "## 配对检验（Wilcoxon signed-rank，按 subject × fold × seed 配对）",
            "",
            "| 比较 | 配对数 | 均值差 (b - a) | p 值 |",
            "| --- | --- | --- | --- |",
        ]
        for key, item in summary["pairwise"].items():
            lines.append(
                f"| {key} | {item['n_pairs']} | "
                f"{item['mean_diff'] * 100:+.2f} pp | {item['p_value']:.4g} |"
            )

    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv=None) -> argparse.Namespace:
    """命令行参数；默认值即第一阶段的小规模对比设置。"""
    parser = argparse.ArgumentParser(
        description="三种 EEG tokenization 在 Shin2017A 上的 ET 对比实验。"
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=None,
        help="受试者编号；缺省为试点集合 1 2 3 5 8 12",
    )
    parser.add_argument(
        "--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES)
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        nargs="+",
        default=[0, 8],
        help="训练使用的能量下降步数；0 表示不做下降（null 基线）",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        nargs="*",
        default=[],
        help="训练后额外评估的步数，用于观察“测试时多算几步”的效果",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=0, help="折划分的随机种子")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="训练种子")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--memory", type=int, default=128)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument(
        "--allow-self-attention",
        action="store_true",
        help="允许注意力能量包含自项（默认排除，与教程一致）",
    )
    parser.add_argument(
        "--use-value-proj",
        action="store_true",
        help="启用 ET-lite：注意力使用独立的 value 投影",
    )
    parser.add_argument("--window-seconds", type=float, default=10.0)
    parser.add_argument("--notch", type=float, default=50.0)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/et/tokenization_compare/cache"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/et/tokenization_compare"),
    )
    parser.add_argument("--jobs", type=int, default=1, help="并行进程数（按受试者切分）")
    parser.add_argument("--threads", type=int, default=1, help="每个进程的 torch 线程数")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="冒烟模式：1 名受试者、2 折、1 个种子、2 轮；未显式给出的参数会被覆盖",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.smoke:
        args.subjects = args.subjects or [1]
        args.folds = min(args.folds, 2)
        args.epochs = min(args.epochs, 2)
        args.seeds = args.seeds[:1]
        args.n_steps = args.n_steps or [0, 2]
        args.eval_steps = []

    args.subjects = args.subjects or [1, 2, 3, 5, 8, 12]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "folds.json").write_text(
        json.dumps(
            {
                "fold_seed": args.fold_seed,
                "folds": args.folds,
                "subjects": args.subjects,
                "schemes": args.schemes,
                "n_steps": args.n_steps,
                "seeds": args.seeds,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    started = time.perf_counter()
    tasks = [(subject, args) for subject in args.subjects]
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            chunks = list(pool.map(_run_subject_task, tasks))
        records = [record for chunk in chunks for record in chunk]
    else:
        records = []
        for subject in args.subjects:
            records.extend(run_subject(subject, args))

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = aggregate(records, args)
    write_summary(output_dir, summary)

    print("\n" + "=" * 72)
    for key, item in summary["results"].items():
        ba = item["balanced_accuracy"]
        print(
            f"{key:>6}: 平衡准确率 {ba['mean'] * 100:5.2f} ± {ba['std'] * 100:4.2f}%"
            f"（token 数 {item['n_tokens']}，参数量 {item['n_params']}，"
            f"训练 {item['train_seconds_mean']:.1f}s/折）"
        )
    for key, item in summary["pairwise"].items():
        print(
            f"配对检验 {key}: 均值差 {item['mean_diff'] * 100:+.2f} pp，"
            f"p={item['p_value']:.4g}（n={item['n_pairs']}）"
        )
    print(f"总耗时 {time.perf_counter() - started:.1f}s，结果目录 {output_dir}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
