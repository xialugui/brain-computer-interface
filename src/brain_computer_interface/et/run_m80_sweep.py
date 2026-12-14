"""运行 M=80 的 ET-Conformer 复现扫描。

用法示例（9 人、2000 epoch、seed 0、6 并发）：

    python -m brain_computer_interface.et.run_m80_sweep \
        --subjects 1-9 --epochs 2000 --seeds 0 --jobs 6 \
        --output-root outputs/et/m_sweep/M80_2000

脚本只是 ``et.original.reproduce`` 的批处理包装，单被试命令与论文附录一致；
每个 run 的输出目录含 ``config.json`` 与 ``records/subXX__seedY.json``。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = [
    "-m",
    "brain_computer_interface.et.original.reproduce",
    "--jobs",
    "1",
    "--backend",
    "et-conformer-flat",
    "--n-steps",
    "8",
    "--step-size",
    "0.02",
    "--learnable-step",
    "--et-heads",
    "4",
    "--et-head-dim",
    "10",
    "--lr",
    "2e-4",
    "--grad-clip",
    "0.5",
    "--weight-decay",
    "0.01",
    "--label-smoothing",
    "0.05",
    "--scheduler",
    "cosine",
    "--update-mode",
    "analytic",
    "--head-hidden",
    "256",
    "--head-hidden2",
    "32",
]


def parse_subjects(text: str) -> list[int]:
    """解析 ``1-9`` 或 ``1,3,5``。"""
    subjects: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            subjects.extend(range(int(start), int(end) + 1))
        else:
            subjects.append(int(part))
    return sorted(set(subjects))


def record_path(root: Path, subject: int, seed: int) -> Path:
    return (
        root
        / f"sub{subject:02d}_seed{seed}"
        / "records"
        / f"sub{subject:02d}__seed{seed}.json"
    )


def build_command(args: argparse.Namespace, subject: int, seed: int) -> list[str]:
    output_dir = args.output_root / f"sub{subject:02d}_seed{seed}"
    return [sys.executable] + BASE + [
        "--et-memory",
        str(args.memory),
        "--epochs",
        str(args.epochs),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--subjects",
        str(subject),
        "--output-dir",
        str(output_dir),
    ] + (
        ["--inner-val-frac", str(args.inner_val_frac)]
        if args.inner_val_frac > 0
        else []
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default="1-9", help="被试列表，如 1-9 或 1,3,5")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--seeds", default="0", help="seed 列表，如 0 或 0,1,2")
    parser.add_argument("--memory", type=int, default=80, help="ET 记忆槽数 M")
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/et/m_sweep/M80_2000")
    )
    parser.add_argument("--jobs", type=int, default=3, help="并发进程数")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--skip-existing", action="store_true", help="已有记录时跳过该 run"
    )
    parser.add_argument(
        "--inner-val-frac",
        type=float,
        default=0.0,
        help="从 session T 分层切出的验证集比例（0 表示不做；>0 时无泄漏早停）",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="只打印命令，不执行"
    )
    args = parser.parse_args()

    subjects = parse_subjects(args.subjects)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "logs").mkdir(exist_ok=True)

    pending: list[tuple[str, list[str]]] = []
    for subject in subjects:
        for seed in seeds:
            name = f"sub{subject:02d}_seed{seed}"
            if args.skip_existing and record_path(
                args.output_root, subject, seed
            ).exists():
                print(f"skip {name}（记录已存在）", flush=True)
                continue
            pending.append((name, build_command(args, subject, seed)))

    if args.dry_run:
        for name, command in pending:
            print(name, " ".join(command), sep="\n  ", end="\n\n")
        return 0

    running: list[tuple[str, subprocess.Popen, object]] = []
    while pending or running:
        while pending and len(running) < args.jobs:
            name, command = pending.pop(0)
            log_path = args.output_root / "logs" / f"{name}.log"
            log = open(log_path, "w")
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
            running.append((name, process, log))
            print(f"start {name} -> {log_path}", flush=True)
        name, process, log = running.pop(0)
        process.wait()
        log.close()
        print(f"done {name} exit={process.returncode}", flush=True)

    print("all runs finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
