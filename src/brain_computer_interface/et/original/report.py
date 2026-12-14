"""从逐被试记录生成表格、学习曲线与 ``REPORT.md``。

输入是 :mod:`brain_computer_interface.et.original.reproduce` 的输出目录
（``records/*.json``，可选 ``results.jsonl``）。统计单位是 **受试者**，
聚合的是每名受试者的 best / average / last 准确率。

官方脚本用测试集挑最好 epoch，因此 ``best`` 与论文的 78.66% 是同一口径；
``average`` 与 ``last`` 是不参与模型选择的下界，报告会同时给出。
"""

import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHANCE = 0.25
PAPER_ACCURACY = 78.66
N_BOOTSTRAP = 5000
RNG = np.random.default_rng(0)


def load_records(output_dir: Path) -> list[dict]:
    """读取 ``records/*.json``，按 ``(subject, seed)`` 去重。"""
    output_dir = Path(output_dir)
    merged: dict[tuple[int, int], dict] = {}
    for path in sorted((output_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        merged[(int(record["subject"]), int(record.get("seed", 0)))] = record

    jsonl = output_dir / "results.jsonl"
    if jsonl.is_file():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            merged.setdefault(
                (int(record["subject"]), int(record.get("seed", 0))), record
            )
    if not merged:
        raise SystemExit(f"no records found under {output_dir}")
    return [merged[key] for key in sorted(merged)]


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    """均值的 percentile bootstrap 95% CI（少于 2 个样本时退化）。"""
    if values.size < 2:
        return float(values.mean()), float(values.mean())
    samples = RNG.choice(
        values, size=(N_BOOTSTRAP, values.size), replace=True
    ).mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def _rolling(values: np.ndarray, window: int) -> np.ndarray:
    """简单滑动平均；``window <= 1`` 时原样返回。"""
    window = max(1, min(window, len(values)))
    if window == 1:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curves(output_dir: Path, records: list[dict]) -> Path:
    """绘制每名受试者的 train/test 准确率曲线。"""
    figures = Path(output_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    n = len(records)
    ncols = 3 if n > 4 else (2 if n > 1 else 1)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), squeeze=False
    )
    for axis in axes.ravel()[n:]:
        axis.axis("off")

    for axis, record in zip(axes.ravel(), records):
        history = record["history"]
        epochs = np.array([item["epoch"] for item in history])
        test = np.array(
            [item.get("test_accuracy", np.nan) for item in history], dtype=float
        )
        train = np.array(
            [item.get("train_accuracy", np.nan) for item in history], dtype=float
        )
        mask = np.isfinite(test)
        axis.plot(
            epochs[mask],
            test[mask] * 100,
            color="#1f77b4",
            linewidth=0.6,
            alpha=0.35,
            label="test (per epoch)",
        )
        if mask.sum() > 1:
            window = max(1, len(epochs[mask]) // 50)
            smooth = _rolling(test[mask] * 100, window)
            axis.plot(
                epochs[mask][window - 1 :],
                smooth,
                color="#1f77b4",
                linewidth=1.6,
                label=f"test (rolling {window})",
            )
        train_mask = np.isfinite(train)
        if train_mask.any():
            axis.plot(
                epochs[train_mask],
                train[train_mask] * 100,
                color="#7f7f7f",
                linewidth=1.0,
                linestyle="--",
                label="train",
            )
        axis.scatter(
            [record["best_epoch"]],
            [record["best_test_accuracy"] * 100],
            color="#d62728",
            zorder=5,
            label="best",
        )
        axis.axhline(CHANCE * 100, color="black", linewidth=0.6, linestyle=":")
        axis.set_title(
            f"sub{record['subject']:02d}: "
            f"best {record['best_test_accuracy'] * 100:.2f}% @ {record['best_epoch']}"
        )
        axis.set_xlabel("epoch")
        axis.set_ylabel("accuracy (%)")
        axis.grid(alpha=0.25)

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = figures / "learning_curves.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def build_report(output_dir: Path) -> Path:
    """生成 ``tables/per_subject.csv`` 与 ``REPORT.md``。"""
    output_dir = Path(output_dir)
    records = load_records(output_dir)
    figure_path = plot_learning_curves(output_dir, records)

    best = np.array([record["best_test_accuracy"] for record in records])
    average = np.array([record["average_test_accuracy"] for record in records])
    last = np.array([record["last_test_accuracy"] for record in records])
    ddof = 1 if best.size > 1 else 0
    ci_low, ci_high = bootstrap_ci(best)

    tables = output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    csv_lines = [
        "subject,best_epoch,best_accuracy,average_accuracy,last_accuracy,"
        "train_seconds,peak_gpu_memory_mb"
    ]
    for record in records:
        csv_lines.append(
            f"{record['subject']},{record['best_epoch']},"
            f"{record['best_test_accuracy']:.6f},"
            f"{record['average_test_accuracy']:.6f},"
            f"{record['last_test_accuracy']:.6f},"
            f"{record['train_seconds']:.3f},"
            f"{record.get('peak_gpu_memory_mb', '')}"
        )
    (tables / "per_subject.csv").write_text("\n".join(csv_lines) + "\n", "utf-8")

    first = records[0]
    lines = [
        f"# {first.get('model', 'EEGConformer')} on BNCI2014_001 "
        "(official within-subject protocol)",
        "",
        "## Protocol",
        "",
        "* Dataset: `BNCI2014_001` (BCI Competition IV-2a, 4 classes: left hand /",
        "  right hand / feet / tongue), chance level = 25.0%.",
        "* Split: session T (288 trials) for training, session E (288 trials) for",
        "  testing, separately for every subject (cross-session hold-out, no",
        "  cross-subject transfer).",
        f"* Preprocessing: [{first['window_start_seconds']:g}, "
        f"{first['window_start_seconds'] + first['window_seconds']:g}) s windows "
        f"at {first['samples_per_second']:g} Hz, "
        f"{first['bandpass_hz'][0]:g}-{first['bandpass_hz'][1]:g} Hz Chebyshev II",
        "  (order 6, 60 dB) per-trial zero-phase filtering, global standardization",
        "  with the training mean/std.",
        "* Model: conv patch front-end + backend-specific sequence module + head;",
        f"  {first['n_params']:,} parameters; backend =",
        f"  `{first.get('backend', 'braid')}`.",
        "* Backend notes: `braid` = braindecode EEGConformer (6 transformer layers);",
        "  `official` = layer-wise replica with the original attention scaling;",
        "  `et-conformer-flat` / `et-conformer` = ET dynamics with flatten / mean",
        "  readout; `et-conformer-hybrid` = transformer layer(s) + ET refinement.",
        f"* ET settings (only used by ET backends): T = {first.get('n_steps', 8)},",
        f"  step size = {first.get('step_size', 0.02)}, H =",
        f"  {first.get('et_heads', 5)}, Y = {first.get('et_head_dim', 8)}, M =",
        f"  {first.get('et_memory', 160)}, value-proj =",
        f"  {first.get('use_value_proj', False)}, update =",
        f"  {first.get('update_mode', 'autograd')}, head hidden =",
        f"  {first.get('head_hidden', 0)}/{first.get('head_hidden2', 0)}, grad clip =",
        f"  {first.get('grad_clip', 0.0)}.",
        f"* Fusion / curriculum: fusion = {first.get('fusion', 'serial')},",
        f"  learnable step = {first.get('learnable_step', False)},",
        f"  ET warmup = {first.get('et_warmup_epochs', 0)} epochs,",
        f"  freeze backbone after warmup =",
        f"  {first.get('freeze_backbone_after_warmup', False)}.",
        f"* Class memory: {first.get('class_memory', 'none')} "
        f"(M_c = {first.get('class_memory_size', 1)}, "
        f"lambda = {first.get('learned_class_lambda', first.get('class_memory_lambda', 0.1))}, "
        f"tau = {first.get('class_memory_tau', 1.0)}, "
        f"aux = {first.get('class_memory_aux_weight', 0.0)}, "
        f"warmup = {first.get('class_memory_warmup', 0)}).",
        f"* Optimizer extras: weight decay = {first.get('weight_decay', 0.0)},",
        f"  label smoothing = {first.get('label_smoothing', 0.0)}, scheduler =",
        f"  {first.get('scheduler', 'none')}.",
        f"* Training: Adam (lr {first['lr']:g}, betas {tuple(first['betas'])}), "
        f"batch {first['batch_size']}, {first['epochs']} epochs, CrossEntropyLoss,",
        f"  S&R augmentation = {first['augment']}.",
        "* Evaluation: test accuracy is computed every epoch. `best` picks the epoch",
        "  with the highest session-E accuracy (same as the official script, i.e. the",
        "  test set takes part in model selection); `average` is the mean over all",
        "  evaluated epochs; `last` is the final epoch.",
        f"* Seed: {first.get('seed', 0)}. Device: `{first.get('device', 'unknown')}`.",
        "",
        "## Per-subject accuracy (%)",
        "",
        "| subject | best | best epoch | average | last | train seconds |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        lines.append(
            f"| {record['subject']:02d} | "
            f"{record['best_test_accuracy'] * 100:.2f} | "
            f"{record['best_epoch']} | "
            f"{record['average_test_accuracy'] * 100:.2f} | "
            f"{record['last_test_accuracy'] * 100:.2f} | "
            f"{record['train_seconds']:.0f} |"
        )
    lines += [
        f"| **mean ± std** | "
        f"**{best.mean() * 100:.2f} ± {best.std(ddof=ddof) * 100:.2f}** | | "
        f"**{average.mean() * 100:.2f} ± {average.std(ddof=ddof) * 100:.2f}** | "
        f"**{last.mean() * 100:.2f} ± {last.std(ddof=ddof) * 100:.2f}** | |",
        "",
        "## Aggregate",
        "",
        f"* Subjects: {best.size}.",
        f"* Best (official metric): {best.mean() * 100:.2f} ± "
        f"{best.std(ddof=ddof) * 100:.2f}% "
        f"(95% CI {ci_low * 100:.2f}-{ci_high * 100:.2f}%).",
        f"* Average over epochs: {average.mean() * 100:.2f} ± "
        f"{average.std(ddof=ddof) * 100:.2f}%.",
        f"* Last epoch: {last.mean() * 100:.2f} ± "
        f"{last.std(ddof=ddof) * 100:.2f}%.",
        f"* Paper reference: {PAPER_ACCURACY:.2f}% (BCI IV-2a hold-out, "
        "`eeyhsong/EEG-Conformer`), gap = "
        f"{(best.mean() * 100 - PAPER_ACCURACY):+.2f} pp.",
        "",
        "## Figures",
        "",
        f"![learning curves]({figure_path.relative_to(output_dir)})",
        "",
        "Red dots mark each subject's best epoch; the dashed grey curve is training",
        "accuracy and the dotted line is the 25% chance level.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "# full run (9 subjects, 2000 epochs, cross-session hold-out)",
        "python -m brain_computer_interface.et.original.reproduce \\",
        "    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 --device cuda --resume --report",
        "",
        "# rebuild this report from existing records",
        "python -m brain_computer_interface.et.original.report "
        f"--input {output_dir}",
        "```",
        "",
    ]
    path = output_dir / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def parse_args(argv=None):
    """``python -m ...original.report --input <dir>`` 的入口参数。"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Build tables, figures and REPORT.md for the official reproduction."
    )
    parser.add_argument("--input", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """重建报告（不重新训练）。"""
    args = parse_args(argv)
    path = build_report(args.input)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
