"""汇总 M=80 与 A4 的逐被试记录，输出 CSV 与 JSON。

用法：

    python -m brain_computer_interface.et.summarize_m80 \
        --a4-dir outputs/et/original_bci2a_et_retry \
        --m80-dir outputs/et/m_sweep/M80_sub{01..09}_1200 \
        --cap 1200

``--m80-dir`` 支持 glob；脚本按记录里的 ``subject`` 聚合，输出
``per_subject.csv`` 与 ``summary.json`` 到 ``--output-dir``。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


def best_upto(record: dict, cap: int | None) -> float:
    values = [
        item["test_accuracy"]
        for item in record["history"]
        if item.get("test_accuracy") is not None
        and (cap is None or item["epoch"] <= cap)
    ]
    return max(values) if values else float("nan")


def load_records(pattern: str) -> dict[int, dict]:
    records: dict[int, dict] = {}
    for path in sorted(glob.glob(pattern)):
        record = json.load(open(path))
        records[int(record["subject"])] = record
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--a4-dir", type=Path, default=Path("outputs/et/original_bci2a_et_retry")
    )
    parser.add_argument(
        "--m80-dir",
        default="outputs/et/m_sweep/M80_sub*/records/sub*__seed0.json",
    )
    parser.add_argument("--cap", type=int, default=1200)
    parser.add_argument(
        "--metric",
        choices=("best_test", "val_selected"),
        default="best_test",
        help=(
            "best_test 为传统 best-on-test；val_selected 使用 "
            "test_at_best_val_accuracy（session T 内验证集选 epoch，无测试集泄漏）"
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/et/m_sweep")
    )
    args = parser.parse_args()

    a4 = load_records(str(args.a4_dir / "records" / "sub*__seed0.json"))
    m80 = load_records(args.m80_dir)
    if not m80:
        raise SystemExit(f"没有找到记录：{args.m80_dir}")

    rows = []
    for subject in sorted(m80):
        a4_record = a4[subject]
        m80_record = m80[subject]
        a4_best = best_upto(a4_record, args.cap) * 100
        if args.metric == "val_selected":
            m80_best = m80_record["test_at_best_val_accuracy"] * 100
            best_epoch = m80_record["best_val_epoch"]
            leaky_best = m80_record["best_test_accuracy"] * 100
        else:
            m80_best = m80_record["best_test_accuracy"] * 100
            best_epoch = m80_record["best_epoch"]
            leaky_best = None
        rows.append(
            {
                "subject": subject,
                "a4_best": a4_best,
                "a4_full": a4_record["best_test_accuracy"] * 100,
                "m80_best": m80_best,
                "leaky_best": leaky_best,
                "delta": m80_best - a4_best,
                "alpha": m80_record.get("learned_step_size"),
                "best_epoch": best_epoch,
            }
        )

    a4_values = np.array([row["a4_best"] for row in rows])
    m80_values = np.array([row["m80_best"] for row in rows])
    deltas = np.array([row["delta"] for row in rows])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_subject.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_subjects": len(rows),
        "cap_epochs": args.cap,
        "metric": args.metric,
        "a4_mean": float(a4_values.mean()),
        "a4_std": float(a4_values.std(ddof=1)),
        "m80_mean": float(m80_values.mean()),
        "m80_std": float(m80_values.std(ddof=1)),
        "delta_mean": float(deltas.mean()),
        "delta_min": float(deltas.min()),
        "delta_max": float(deltas.max()),
        "wins": int((deltas > 0).sum()),
        "records": rows,
    }
    json_path = args.output_dir / "summary.json"
    json.dump(summary, open(json_path, "w"), indent=2, ensure_ascii=False)

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(
        f"A4@{args.cap} {a4_values.mean():.2f} ± {a4_values.std(ddof=1):.2f} | "
        f"M=80 {m80_values.mean():.2f} ± {m80_values.std(ddof=1):.2f} | "
        f"Δ {deltas.mean():+.2f}（{int((deltas > 0).sum())}/{len(rows)}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
