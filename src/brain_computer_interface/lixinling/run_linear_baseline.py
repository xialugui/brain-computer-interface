"""多域手工特征 + 线性分类器的留一法基线（AD vs HC）。

读取 ``outputs/lixinling/cohort_stats.json``（``run_cohort_stats.py`` 的输出，
每名被试一行）中的 EEG 特征，做逐被试留一（leave-one-subject-out）的
L2 逻辑回归（``class_weight="balanced"``），报告被试级 AUC、balanced
accuracy、灵敏度/特异度、bootstrap 95% CI 与固定预测下的置换 p 值。

特征集：

* ``all_stats``：cohort_stats 里全部 EEG 特征（全脑/后部 ROI 5 频带相对
  功率、各脑区 θ/α 与 1/f 指数、IAF、PE、DFA）；
* ``prior5``：文献先验的 5 个指标（后部 theta、后部 alpha 相对功率、
  后部 θ/α、IAF、1/f 指数）。

Usage
-----
    python -m brain_computer_interface.lixinling.run_linear_baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_STATS = Path("outputs") / "lixinling" / "cohort_stats.json"
DEFAULT_OUT = Path("outputs") / "lixinling" / "linear_baseline" / "summary.json"
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
REGIONS = ("frontal", "central", "temporal", "posterior")
FEATURE_SETS = ("all_stats", "prior5")
C_GRID = (0.01, 0.1, 1.0, 10.0)


def _feature_vector(row: dict, key: str) -> list[float]:
    """从一条 cohort_stats 记录里取指定特征集。"""
    if key == "all_stats":
        values = []
        for band in BANDS:
            values.append(row["rel_all"][band])
            values.append(row["rel_post"][band])
        values += [
            row["theta_alpha_post"],
            row["iaf_hz"],
            row["iaf_prominence"],
            row["aperiodic_exponent_mean"],
            row["permutation_entropy_mean"],
            row["dfa_exponent_mean"],
        ]
        values += [row["theta_alpha_region"][region] for region in REGIONS]
        values += [row["aperiodic_exponent_region"][region] for region in REGIONS]
        return [float(value) for value in values]
    if key == "prior5":
        return [
            float(row["rel_post"]["theta"]),
            float(row["rel_post"]["alpha"]),
            float(row["theta_alpha_post"]),
            float(row["iaf_hz"]),
            float(row["aperiodic_exponent_mean"]),
        ]
    raise ValueError(f"未知特征集 {key!r}")


def binary_metrics(y_true, probabilities) -> dict:
    """二分类指标（正类 = AD = 1）。"""
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    pred = (prob >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, prob)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(1 - y, 1 - pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def bootstrap_auc(y_true, probabilities, n_boot: int = 1000, seed: int = 0) -> dict:
    """按类别分层的 bootstrap AUC 95% 置信区间。"""
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    pos = np.nonzero(y == 1)[0]
    neg = np.nonzero(y == 0)[0]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = np.concatenate(
            [rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        )
        values.append(float(roc_auc_score(y[index], prob[index])))
    low, high = np.percentile(values, [2.5, 97.5])
    return {"auc_ci_low": float(low), "auc_ci_high": float(high), "n_boot": int(n_boot)}


def permutation_p(y_true, probabilities, n_permutations: int = 2000, seed: int = 0) -> float:
    """固定预测下的标签置换 p 值（单侧：AUC >= 观测值的比例）。"""
    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probabilities, dtype=float)
    observed = float(roc_auc_score(y, prob))
    rng = np.random.default_rng(seed)
    hits = sum(
        float(roc_auc_score(rng.permutation(y), prob)) >= observed - 1e-12
        for _ in range(n_permutations)
    )
    return float((hits + 1) / (n_permutations + 1))


def loso_probabilities(
    records: list[dict], feature_set: str, c_value: float, *, normalize: bool = True
) -> np.ndarray:
    """逐被试留一：返回每名被试被留出时的 AD 概率。"""
    labels = np.array([record["label"] for record in records], dtype=int)
    features = np.array(
        [_feature_vector(record, feature_set) for record in records], dtype=float
    )
    probabilities = np.zeros(len(records), dtype=float)
    for index in range(len(records)):
        train = np.ones(len(records), dtype=bool)
        train[index] = False
        steps = [StandardScaler()] if normalize else []
        classifier = LogisticRegression(
            C=c_value, class_weight="balanced", max_iter=5000, solver="lbfgs"
        )
        model = make_pipeline(*steps, classifier) if steps else classifier
        model.fit(features[train], labels[train])
        probabilities[index] = float(model.predict_proba(features[[index]])[0, 1])
    return probabilities


def run(stats_path: Path, out_path: Path, n_permutations: int = 2000) -> list[dict]:
    """对所有（特征集 × C）组合跑 LOSO 并写出 JSON。"""
    records = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    labels = np.array([record["label"] for record in records], dtype=int)
    results: list[dict] = []
    for feature_set in FEATURE_SETS:
        for c_value in C_GRID:
            probabilities = loso_probabilities(records, feature_set, c_value)
            metrics = binary_metrics(labels, probabilities)
            metrics.update(bootstrap_auc(labels, probabilities, seed=0))
            if n_permutations > 0:
                metrics["permutation_p"] = permutation_p(
                    labels, probabilities, n_permutations=n_permutations, seed=0
                )
            results.append(
                {
                    "feature_set": feature_set,
                    "n_features": len(_feature_vector(records[0], feature_set)),
                    "classifier": "LogisticRegression(L2, balanced)",
                    "C": float(c_value),
                    "normalize": True,
                    "metrics": metrics,
                    "subjects": [
                        {
                            "display_name": record["display_name"],
                            "group": record["group"],
                            "label": int(record["label"]),
                            "probability_ad": float(prob),
                        }
                        for record, prob in zip(records, probabilities)
                    ],
                }
            )
            print(
                f"{feature_set:<10} C={c_value:<5g} "
                f"AUC={metrics['auc']:.3f} "
                f"(95% CI {metrics['auc_ci_low']:.3f}-{metrics['auc_ci_high']:.3f})  "
                f"balanced acc={metrics['balanced_accuracy']:.3f}  "
                f"sens={metrics['sensitivity']:.3f}  spec={metrics['specificity']:.3f}  "
                f"p_perm={metrics.get('permutation_p', float('nan')):.3f}"
            )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out_path} ({len(results)} configurations)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-permutations", type=int, default=2000)
    args = parser.parse_args()
    run(args.stats, args.out, n_permutations=args.n_permutations)


if __name__ == "__main__":
    main()