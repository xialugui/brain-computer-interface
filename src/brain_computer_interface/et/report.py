"""Generate per-subject tables, aggregate statistics, figures and ``REPORT.md``.

Input is the output directory of :mod:`brain_computer_interface.et.benchmark`
(``results.jsonl`` plus ``records/*.json``). The statistical unit is the
**subject** (within-subject 5-fold mean balanced accuracy), so all paired tests
and confidence intervals are computed across subjects, not across folds.

Outputs (all English, as requested):

* ``tables/per_subject_balanced_accuracy.{csv,md}``
* ``tables/aggregate.{csv,md}``
* ``tables/statistics.{csv,md}``
* ``tables/confusion_matrices.{csv,md}``
* ``figures/fig01_paired_dot.png`` … ``fig07_learning_curves.png``
* ``REPORT.md``
"""

import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scipy import stats  # noqa: E402

CHANCE = 0.5
N_BOOTSTRAP = 5000
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- io
def load_records(output_dir: Path) -> list[dict]:
    """Load all fold records and de-duplicate them.

    ``records/*.json`` is the source of truth (one file per fold/model), which makes
    interrupted or split runs safe. ``results.jsonl`` is merged in when present but
    never overrides a per-fold record with the same identity, so several processes
    can write into the same directory without losing data.
    """
    output_dir = Path(output_dir)

    def identity(record: dict) -> tuple:
        return (
            record["model"],
            record["subject"],
            record["fold"],
            record["seed"],
            record["n_steps"],
        )

    merged: dict[tuple, dict] = {}
    for path in sorted((output_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        merged[identity(record)] = record

    jsonl = output_dir / "results.jsonl"
    if jsonl.is_file():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            merged.setdefault(identity(record), record)

    return list(merged.values())


def label(record: dict) -> str:
    """Model label used in tables/figures.

    Energy models include the number of descent steps (``et-c/T8``); models that
    ignore ``n_steps`` (``conformer``, ``linear-probe``, ...) use the bare name so
    the report does not suggest a meaningless "T8" for them.
    """
    if record.get("has_energy_steps", True):
        return f"{record['model']}/T{record['n_steps']}"
    return record["model"]


def subject_level(records: Iterable[dict]) -> dict[str, dict[int, dict]]:
    """Collapse folds into one value per (model, subject).

    Returns
    -------
    dict
        ``{label: {subject: {"ba": mean, "acc": mean, "f1": mean, "seconds": mean,
        "n_params": int, "folds": int}}}``.
    """
    grouped: dict[str, dict[int, list[dict]]] = {}
    for record in records:
        grouped.setdefault(label(record), {}).setdefault(record["subject"], []).append(
            record
        )
    result: dict[str, dict[int, dict]] = {}
    for model_label, per_subject in grouped.items():
        result[model_label] = {}
        for subject, items in per_subject.items():
            result[model_label][subject] = {
                "ba": float(np.mean([i["metrics"]["balanced_accuracy"] for i in items])),
                "acc": float(np.mean([i["metrics"]["accuracy"] for i in items])),
                "f1": float(np.mean([i["metrics"]["f1"] for i in items])),
                "seconds": float(np.mean([i["train_seconds"] for i in items])),
                "n_params": int(items[0]["n_params"]),
                "folds": len(items),
                "n_test": float(np.mean([i["metrics"]["n_test"] for i in items])),
                # 多分类（BCI IV-2a 的 4 类）时机会水平不是 50%，从记录里取
                "n_classes": int(
                    items[0].get("n_classes")
                    or len(items[0]["metrics"]["confusion_matrix"])
                ),
            }
    return result


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOTSTRAP) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean."""
    if values.size < 2:
        return float(values.mean()), float(values.mean())
    samples = RNG.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni correction, returns adjusted p-values in the input order."""
    if not p_values:
        return {}
    keys = list(p_values)
    ordered = sorted(keys, key=lambda k: p_values[k])
    m = len(ordered)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(ordered):
        value = min(1.0, (m - rank) * p_values[key])
        running = max(running, value)
        adjusted[key] = running
    return {key: adjusted[key] for key in keys}


# ---------------------------------------------------------------------- tables
def aggregate_table(subjects: dict[str, dict[int, dict]]) -> list[dict]:
    """Per-model summary with bootstrap CI, win counts and a test vs chance."""
    rows = []
    p_values = {}
    for model_label, per_subject in subjects.items():
        values = np.array([item["ba"] for item in per_subject.values()])
        if values.size == 0:
            continue
        low, high = bootstrap_ci(values)
        first = next(iter(per_subject.values()))
        # 机会水平：二分类 0.5，4 类 0.25
        chance = 1.0 / max(int(first.get("n_classes", 2)), 2)
        p_value = float("nan")
        if values.size >= 5 and np.any(values != chance):
            try:
                p_value = float(
                    stats.wilcoxon(values - chance, alternative="two-sided").pvalue
                )
            except ValueError:
                p_value = float("nan")
        p_values[model_label] = p_value
        rows.append(
            {
                "model": model_label,
                "params": int(first["n_params"]),
                "subjects": int(values.size),
                "folds_per_subject": int(first["folds"]),
                "chance": chance,
                "mean_ba": float(values.mean()),
                "std_ba": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "median_ba": float(np.median(values)),
                "ci95_low": low,
                "ci95_high": high,
                "min_ba": float(values.min()),
                "max_ba": float(values.max()),
                "mean_accuracy": float(
                    np.mean([item["acc"] for item in per_subject.values()])
                ),
                "mean_f1": float(np.mean([item["f1"] for item in per_subject.values()])),
                "seconds_per_fold": float(
                    np.mean([item["seconds"] for item in per_subject.values()])
                ),
                "n_test": float(np.mean([item["n_test"] for item in per_subject.values()])),
                "p_vs_chance": p_value,
            }
        )
    adjusted = holm({k: v for k, v in p_values.items() if np.isfinite(v)})
    for row in rows:
        row["p_vs_chance_holm"] = adjusted.get(row["model"], float("nan"))

    labels = [row["model"] for row in rows]
    if labels:
        common = set.intersection(*[set(subjects[m]) for m in labels])
        for row in rows:
            row["wins"] = 0.0
            row["n_common_subjects"] = len(common)
        for subject in common:
            scores = {m: subjects[m][subject]["ba"] for m in labels}
            best_value = max(scores.values())
            winners = [
                m for m, value in scores.items() if abs(value - best_value) < 1e-12
            ]
            for row in rows:
                if row["model"] in winners:
                    row["wins"] += 1.0 / len(winners)
    return rows


def pairwise_statistics(subjects: dict[str, dict[int, dict]]) -> list[dict]:
    """Paired Wilcoxon signed-rank between every pair of models, Holm corrected."""
    labels = [m for m in subjects if subjects[m]]
    rows, p_values = [], {}
    for i, first in enumerate(labels):
        for second in labels[i + 1 :]:
            common = sorted(set(subjects[first]) & set(subjects[second]))
            if len(common) < 5:
                continue
            a = np.array([subjects[first][s]["ba"] for s in common])
            b = np.array([subjects[second][s]["ba"] for s in common])
            diff = b - a
            if np.allclose(diff, 0):
                p_value, statistic = 1.0, 0.0
            else:
                test = stats.wilcoxon(a, b)
                p_value, statistic = float(test.pvalue), float(test.statistic)
            low, high = bootstrap_ci(diff)
            std = diff.std(ddof=1)
            key = f"{first} vs {second}"
            p_values[key] = p_value
            rows.append(
                {
                    "comparison": key,
                    "n_subjects": len(common),
                    "mean_diff": float(diff.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "cohens_dz": float(diff.mean() / std) if std > 0 else 0.0,
                    "wilcoxon_stat": statistic,
                    "p_value": p_value,
                }
            )
    adjusted = holm(p_values)
    for row in rows:
        row["p_value_holm"] = adjusted.get(row["comparison"], float("nan"))
    return rows


def friedman_test(subjects: dict[str, dict[int, dict]]) -> dict:
    """Friedman test across all models on the common subject set."""
    labels = [m for m in subjects if subjects[m]]
    if len(labels) < 3:
        return {}
    common = sorted(set.intersection(*[set(subjects[m]) for m in labels]))
    if len(common) < 5:
        return {}
    samples = [np.array([subjects[m][s]["ba"] for s in common]) for m in labels]
    statistic, p_value = stats.friedmanchisquare(*samples)
    return {
        "models": labels,
        "n_subjects": len(common),
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def confusion_table(records: Iterable[dict]) -> list[dict]:
    """Aggregate confusion matrices over all folds for each model.

    Works for both binary (2x2) and multi-class (BCI IV-2a 4-class, 4x4) runs:
    the matrix is padded to the largest class count seen for that model and
    serialised as ``"a b; c d"`` so it stays readable in a markdown table.
    """
    records = list(records)
    labels = sorted({label(record) for record in records})
    rows = []
    for model_label in labels:
        matrices = [
            np.asarray(record["metrics"]["confusion_matrix"], dtype=int)
            for record in records
            if label(record) == model_label
        ]
        if not matrices:
            continue
        k = max(matrix.shape[0] for matrix in matrices)
        matrix = np.zeros((k, k), dtype=int)
        for item in matrices:
            matrix[: item.shape[0], : item.shape[1]] += item
        total = matrix.sum()
        rows.append(
            {
                "model": model_label,
                "n_classes": int(k),
                "n_trials": int(total),
                "accuracy": float(np.trace(matrix) / total) if total else float("nan"),
                "matrix": "; ".join(" ".join(str(int(v)) for v in row) for row in matrix),
            }
        )
    return rows


# ------------------------------------------------------------------ formatting
def _md_table(headers: list[str], rows: list[list]) -> str:
    """Minimal markdown table (non-string cells are coerced with ``str``)."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _write_csv(path: Path, headers: list[str], rows: list[list]) -> None:
    lines = [",".join(headers)]
    for row in rows:
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.6g}")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(
    output_dir: Path,
    subjects: dict[str, dict[int, dict]],
    aggregate: list[dict],
    pairwise: list[dict],
    confusions: list[dict],
    friedman: dict,
) -> dict[str, str]:
    """Write per-subject / aggregate / statistics / confusion tables (csv + md)."""
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    markdown: dict[str, str] = {}

    labels = [row["model"] for row in aggregate]
    subject_ids = sorted(set.intersection(*[set(subjects[m]) for m in labels])) if labels else []

    headers = ["subject"] + labels
    rows = [
        [f"{s:02d}"] + [f"{subjects[m][s]['ba'] * 100:.2f}" for m in labels]
        for s in subject_ids
    ]
    _write_csv(tables_dir / "per_subject_balanced_accuracy.csv", headers, rows)
    markdown["per_subject"] = _md_table(headers, rows)
    (tables_dir / "per_subject_balanced_accuracy.md").write_text(
        markdown["per_subject"] + "\n", encoding="utf-8"
    )

    agg_headers = [
        "model",
        "params",
        "subjects",
        "mean_ba_pct",
        "std_ba_pct",
        "median_ba_pct",
        "ci95_low_pct",
        "ci95_high_pct",
        "min_ba_pct",
        "max_ba_pct",
        "mean_acc_pct",
        "mean_f1_pct",
        "seconds_per_fold",
        "wins",
        "p_vs_chance",
        "p_vs_chance_holm",
    ]
    agg_rows = [
        [
            row["model"],
            row["params"],
            row["subjects"],
            f"{row['mean_ba'] * 100:.2f}",
            f"{row['std_ba'] * 100:.2f}",
            f"{row['median_ba'] * 100:.2f}",
            f"{row['ci95_low'] * 100:.2f}",
            f"{row['ci95_high'] * 100:.2f}",
            f"{row['min_ba'] * 100:.2f}",
            f"{row['max_ba'] * 100:.2f}",
            f"{row['mean_accuracy'] * 100:.2f}",
            f"{row['mean_f1'] * 100:.2f}",
            f"{row['seconds_per_fold']:.2f}",
            f"{row.get('wins', 0):.1f}",
            f"{row['p_vs_chance']:.4g}",
            f"{row['p_vs_chance_holm']:.4g}",
        ]
        for row in aggregate
    ]
    _write_csv(tables_dir / "aggregate.csv", agg_headers, agg_rows)
    markdown["aggregate"] = _md_table(agg_headers, agg_rows)
    (tables_dir / "aggregate.md").write_text(
        markdown["aggregate"] + "\n", encoding="utf-8"
    )

    stat_headers = [
        "comparison",
        "n_subjects",
        "mean_diff_pp",
        "ci95_low_pp",
        "ci95_high_pp",
        "cohens_dz",
        "wilcoxon_stat",
        "p_value",
        "p_value_holm",
    ]
    stat_rows = [
        [
            row["comparison"],
            row["n_subjects"],
            f"{row['mean_diff'] * 100:+.2f}",
            f"{row['ci95_low'] * 100:+.2f}",
            f"{row['ci95_high'] * 100:+.2f}",
            f"{row['cohens_dz']:+.3f}",
            f"{row['wilcoxon_stat']:.1f}",
            f"{row['p_value']:.4g}",
            f"{row['p_value_holm']:.4g}",
        ]
        for row in pairwise
    ]
    _write_csv(tables_dir / "statistics.csv", stat_headers, stat_rows)
    markdown["statistics"] = _md_table(stat_headers, stat_rows) if stat_rows else ""
    (tables_dir / "statistics.md").write_text(
        markdown["statistics"] + "\n", encoding="utf-8"
    )

    conf_headers = [
        "model",
        "n_classes",
        "n_trials",
        "accuracy_pct",
        "matrix_rows_true_cols_pred",
    ]
    conf_rows = [
        [
            row["model"],
            row["n_classes"],
            row["n_trials"],
            f"{row['accuracy'] * 100:.2f}",
            row["matrix"],
        ]
        for row in confusions
    ]
    _write_csv(tables_dir / "confusion_matrices.csv", conf_headers, conf_rows)
    markdown["confusions"] = _md_table(conf_headers, conf_rows)
    (tables_dir / "confusion_matrices.md").write_text(
        markdown["confusions"] + "\n", encoding="utf-8"
    )

    if friedman:
        markdown["friedman"] = (
            f"Friedman test over {friedman['n_subjects']} subjects and "
            f"{len(friedman['models'])} models: chi2 = {friedman['statistic']:.2f}, "
            f"p = {friedman['p_value']:.4g}."
        )
    return markdown


# --------------------------------------------------------------------- figures
def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def make_figures(
    output_dir: Path,
    subjects: dict[str, dict[int, dict]],
    aggregate: list[dict],
    records: list[dict],
) -> dict[str, str]:
    """Draw the per-subject figures and the cost/accuracy scatter."""
    figures_dir = Path(output_dir) / "figures"
    labels = [row["model"] for row in aggregate]
    if not labels:
        return {}
    chance_pct = 100.0 * float(aggregate[0].get("chance", CHANCE))
    subject_ids = sorted(set.intersection(*[set(subjects[m]) for m in labels]))
    values = np.array(
        [[subjects[m][s]["ba"] * 100 for m in labels] for s in subject_ids]
    )
    xs = np.arange(len(labels))
    paths: dict[str, str] = {}

    # fig01 paired dot plot
    fig, ax = plt.subplots(figsize=(max(6.0, 1.0 * len(labels) + 2), 4.6))
    for row in values:
        ax.plot(xs, row, color="0.75", lw=0.8, marker="o", ms=3, zorder=1)
    ax.axhline(
        chance_pct, ls="--", c="crimson", lw=1, label=f"chance ({chance_pct:g}%)"
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Per-subject accuracy (within-subject mean)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    paths["paired_dot"] = _save(fig, figures_dir / "fig01_paired_dot.png")

    # fig02 heatmap
    fig, ax = plt.subplots(
        figsize=(max(5.0, 0.8 * len(labels) + 2), 0.22 * len(subject_ids) + 1.5)
    )
    image = ax.imshow(values, aspect="auto", cmap="viridis", vmin=30, vmax=80)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(subject_ids)))
    ax.set_yticklabels([f"{s:02d}" for s in subject_ids], fontsize=7)
    ax.set_ylabel("subject")
    ax.set_title("Balanced accuracy (%) per subject")
    fig.colorbar(image, ax=ax, shrink=0.8, label="%")
    paths["heatmap"] = _save(fig, figures_dir / "fig02_heatmap.png")

    # fig03 box + jitter
    fig, ax = plt.subplots(figsize=(max(6.0, 1.0 * len(labels) + 2), 4.2))
    ax.boxplot(
        [values[:, i] for i in range(len(labels))],
        tick_labels=labels,
        showfliers=False,
        widths=0.6,
    )
    rng = np.random.default_rng(0)
    for i in range(len(labels)):
        ax.scatter(
            rng.normal(i + 1, 0.05, size=len(subject_ids)),
            values[:, i],
            s=10,
            alpha=0.6,
            color="tab:blue",
            zorder=3,
        )
    ax.axhline(chance_pct, ls="--", c="crimson", lw=1)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Distribution across subjects")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    paths["box"] = _save(fig, figures_dir / "fig03_box_jitter.png")

    # fig04 cost vs accuracy
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for row in aggregate:
        ax.errorbar(
            row["params"],
            row["mean_ba"] * 100,
            yerr=row["std_ba"] * 100,
            fmt="o",
            ms=6,
            capsize=3,
        )
        ax.annotate(
            row["model"],
            (row["params"], row["mean_ba"] * 100),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (log scale)")
    ax.set_ylabel("mean balanced accuracy (%)")
    ax.axhline(chance_pct, ls="--", c="crimson", lw=1)
    ax.set_title("Accuracy vs model size")
    ax.grid(alpha=0.3)
    paths["cost"] = _save(fig, figures_dir / "fig04_cost_vs_accuracy.png")
    return paths


def make_dynamics_figures(output_dir: Path, records: list[dict]) -> dict[str, str]:
    """Draw energy-descent curves and learning curves (models that report them)."""
    figures_dir = Path(output_dir) / "figures"
    paths: dict[str, str] = {}

    energy: dict[str, list[np.ndarray]] = {}
    for record in records:
        curve = record.get("energy_curve") or []
        if curve:
            energy.setdefault(label(record), []).append(np.asarray(curve, dtype=float))
    if energy:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        for model_label, series in energy.items():
            length = min(len(item) for item in series)
            stacked = np.stack([item[:length] for item in series])
            steps = np.arange(1, length + 1)
            mean, std = stacked.mean(axis=0), stacked.std(axis=0)
            ax.plot(steps, mean, label=model_label)
            ax.fill_between(steps, mean - std, mean + std, alpha=0.15)
        ax.set_xlabel("energy descent step")
        ax.set_ylabel("mean energy on test folds")
        ax.set_title("Energy during inference")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        paths["energy"] = _save(fig, figures_dir / "fig06_energy_curves.png")

    learning: dict[str, list[list[dict]]] = {}
    for record in records:
        history = record.get("history") or []
        if history:
            learning.setdefault(label(record), []).append(history)
    if learning:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), sharey=True)
        for model_label in list(learning)[:4]:
            series = learning[model_label]
            length = min(len(item) for item in series)
            train = np.array(
                [[step["train_ba"] * 100 for step in item[:length]] for item in series]
            )
            val = np.array(
                [[step["val_ba"] * 100 for step in item[:length]] for item in series]
            )
            epochs = np.arange(1, length + 1)
            for ax, data, name in (
                (axes[0], train, "train"),
                (axes[1], val, "validation"),
            ):
                median = np.median(data, axis=0)
                q1, q3 = np.percentile(data, [25, 75], axis=0)
                ax.plot(epochs, median, label=model_label)
                ax.fill_between(epochs, q1, q3, alpha=0.12)
                ax.set_title(f"{name} balanced accuracy")
                ax.set_xlabel("epoch")
                ax.grid(alpha=0.3)
        axes[0].set_ylabel("%")
        axes[1].legend(fontsize=7)
        paths["learning"] = _save(fig, figures_dir / "fig07_learning_curves.png")
    return paths


# ---------------------------------------------------------------------- report
def build_report(
    output_dir: Path,
    title: Optional[str] = None,
) -> Path:
    """Build tables, figures and ``REPORT.md`` for one benchmark directory."""
    output_dir = Path(output_dir)
    records = load_records(output_dir)
    if not records:
        raise SystemExit(f"no records found under {output_dir}")
    dataset = records[0].get("dataset", "unknown")
    if title is None:
        title = f"Energy Transformer vs EEGConformer on {dataset} (within-subject)"

    subjects = subject_level(records)
    aggregate = aggregate_table(subjects)
    pairwise = pairwise_statistics(subjects)
    friedman = friedman_test(subjects)
    confusions = confusion_table(records)

    markdown = write_tables(
        output_dir, subjects, aggregate, pairwise, confusions, friedman
    )
    figures = make_figures(output_dir, subjects, aggregate, records)
    figures.update(make_dynamics_figures(output_dir, records))

    config_path = output_dir / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )

    best = max(aggregate, key=lambda row: row["mean_ba"])
    smallest = min(aggregate, key=lambda row: row["params"])
    largest = max(aggregate, key=lambda row: row["params"])
    significant = [row for row in pairwise if row.get("p_value_holm", 1.0) < 0.05]
    device = records[0].get("device", "unknown")
    labels = [row["model"] for row in aggregate]
    common_subjects = (
        set.intersection(*[set(subjects[label]) for label in labels]) if labels else set()
    )
    subjects_used = len(common_subjects)
    folds = best["folds_per_subject"]
    n_classes = int(records[0].get("n_classes", 2))
    class_names = records[0].get("class_names") or []
    classes_text = (
        " vs ".join(class_names) if class_names else f"{n_classes}-class motor imagery"
    )
    if records[0].get("n_times") and records[0].get("samples_per_second"):
        window_text = (
            f"{records[0]['n_times'] / records[0]['samples_per_second']:.0f} s windows "
            f"at {records[0]['samples_per_second']:g} Hz"
        )
    else:
        window_text = "fixed-length windows"
    chance_text = f"{100.0 / max(n_classes, 2):.1f}%"
    n_test = float(best.get("n_test") or 0.0)
    granularity = 100.0 / n_test if n_test else float("nan")

    try:
        from brain_computer_interface.et.data import DATASET_SPECS

        total_subjects = len(DATASET_SPECS[dataset].subjects)
    except Exception:  # pragma: no cover - 仅为报告可读性兜底
        total_subjects = 29
    max_coverage = max(row["subjects"] for row in aggregate)
    coverage = (
        f"{subjects_used}/{total_subjects} subjects have all {len(aggregate)} models "
        f"(the largest single-model coverage is {max_coverage} subject"
        f"{'' if max_coverage == 1 else 's'}; pairwise tests use each pair's own "
        "common subject set)"
    )

    lines = [
        f"# {title}",
        "",
        "## Protocol",
        "",
        f"* Dataset: `{dataset}` ({classes_text}, {window_text}); "
        f"chance level = {chance_text}.",
        f"* Subjects: {max_coverage} analysed "
        "(within-subject evaluation, no cross-subject transfer).",
        f"* Coverage: {coverage} (partial runs are possible; ``--resume`` fills the gaps).",
        f"* Split: stratified {folds}-fold inside each subject "
        f"(fold seed {config.get('fold_seed', 0)}), about {n_test:.0f} test trials per "
        "fold, plus a stratified 20% inner validation split for early stopping.",
        f"* Training: AdamW (lr {config.get('lr', 1e-3)}, weight decay "
        f"{config.get('weight_decay', 0.05)}), label smoothing "
        f"{config.get('label_smoothing', 0.05)}, batch {config.get('batch_size', 16)}, "
        f"max {config.get('epochs', 60)} epochs, patience {config.get('patience', 15)}, "
        f"grad clip {config.get('grad_clip', 1.0)}.",
        f"* Model zoo: {', '.join(row['model'] for row in aggregate)}.",
        f"* Device: `{device}`.",
        "* Statistical unit: the subject (mean of its folds). Pairwise tests are "
        "Wilcoxon signed-rank with Holm correction; CIs are percentile bootstrap "
        "(5000 resamples over subjects).",
        "",
        "## Aggregate results (balanced accuracy, %)",
        "",
        markdown.get("aggregate", ""),
        "",
    ]
    if markdown.get("friedman"):
        lines += [markdown["friedman"], ""]

    lines += [
        "## Per-subject balanced accuracy (%)",
        "",
        markdown.get("per_subject", ""),
        "",
        "## Pairwise statistics (b - a, percentage points)",
        "",
        markdown.get("statistics", ""),
        "",
        "## Aggregated confusion matrices",
        "",
        markdown.get("confusions", ""),
        "",
        "## Figures",
        "",
    ]
    captions = {
        "paired_dot": "Per-subject balanced accuracy; each grey line is one subject across models.",
        "heatmap": "Balanced accuracy heat map (subjects x models).",
        "box": "Distribution over subjects (box = IQR, dots = subjects).",
        "cost": "Mean balanced accuracy vs trainable parameters.",
        "energy": "Mean energy per descent step on test folds (ET models only).",
        "learning": "Median train/validation balanced accuracy per epoch (IQR shaded).",
    }
    for key, path in figures.items():
        relative = Path(path).relative_to(output_dir)
        lines += [
            f"### {key}",
            "",
            f"![{key}]({relative})",
            "",
            captions.get(key, ""),
            "",
        ]
    return _write_report(
        output_dir,
        lines,
        best,
        smallest,
        largest,
        significant,
        pairwise,
        granularity=granularity,
        n_test=n_test,
        dataset=dataset,
    )


def _write_report(
    output_dir: Path,
    lines: list[str],
    best: dict,
    smallest: dict,
    largest: dict,
    significant: list[dict],
    pairwise: list[dict],
    granularity: float = float("nan"),
    n_test: float = 0.0,
    dataset: str = "Shin2017A",
) -> Path:
    """Append the auto-generated discussion + reproduce section, then write the file."""
    granularity_text = (
        f"With about {n_test:.0f} test trials per fold, a single fold's balanced "
        f"accuracy can only take multiples of {granularity:.1f} pp; only the "
        "subject-level aggregate should be interpreted."
        if n_test
        else "Only the subject-level aggregate should be interpreted."
    )
    lines += [
        "## Discussion",
        "",
        f"* Best mean balanced accuracy: **{best['model']}** = "
        f"{best['mean_ba'] * 100:.2f} ± {best['std_ba'] * 100:.2f}% "
        f"(95% CI {best['ci95_low'] * 100:.2f}-{best['ci95_high'] * 100:.2f}%), "
        f"winning on {best.get('wins', 0):.1f}/{best.get('n_common_subjects', best['subjects'])}"
        f" subjects (ties split); Holm-corrected p vs chance = {best['p_vs_chance_holm']:.4g}.",
        f"* Smallest model: {smallest['model']} ({smallest['params']} parameters, "
        f"{smallest['mean_ba'] * 100:.2f}%); largest: {largest['model']} "
        f"({largest['params']} parameters, {largest['mean_ba'] * 100:.2f}%).",
        f"* Significant pairwise differences after Holm correction: {len(significant)} "
        f"out of {len(pairwise)} comparisons.",
        f"* {granularity_text}",
        "* Capacity-sample ratio is the main confound: EEGConformer has ~1.5 M parameters "
        "for a few dozen to a few hundred training trials, while the ET variants use "
        "2-20 k; read the accuracy-vs-parameters panel together with this ratio.",
        "* For energy models the energy curve is reported as a diagnostic: a decreasing "
        "curve shows the dynamics is well behaved, but it does not by itself imply a "
        "higher accuracy.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "# 1) verify the GPU build (expects torch 2.6.0+cu124 on the CUDA 12.4 driver)",
        "python -m brain_computer_interface.et.gpu_check",
        "",
        "# 2) full benchmark (all subjects, 5 folds, all models) + report",
        "python -m brain_computer_interface.et.benchmark --device auto --jobs 2 "
        "--epochs 60 --report",
        "",
    ]
    if dataset != "Shin2017A":
        lines += [
            f"# same protocol on {dataset}",
            f"python -m brain_computer_interface.et.benchmark --dataset {dataset} "
            "--classes lr --device auto --jobs 2 --report",
            "",
        ]
    lines += [
        "# 3) rebuild the report from existing records",
        f"python -m brain_computer_interface.et.report --input {output_dir}",
        "```",
        "",
    ]
    path = Path(output_dir) / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report written: {path}")
    return path


def parse_args(argv=None):
    """CLI: rebuild the report for an existing benchmark directory."""
    import argparse

    parser = argparse.ArgumentParser(description="Build tables, figures and REPORT.md.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/et/benchmark"),
        help="benchmark output dir",
    )
    parser.add_argument("--title", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    build_report(Path(args.input), title=args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






