"""检查本机 GPU 是否可用于训练，并给出真实的吞吐与数值一致性。

本仓库的 venv 原本安装的是 ``torch 2.14.1+cu130``，而机器驱动只支持 CUDA 12.4
（``Driver 550.54.14``），因此 ``torch.cuda.is_available()`` 为 ``False``。把 torch
换成 ``2.6.0+cu124`` 之后，需要用这个脚本确认三件事：

1. 运行时真的能看到 GPU（CUDA/cuDNN 版本、设备名、显存）；
2. **数值一致**：同一权重、同一输入，CPU 与 CUDA 的 logits 差异应远小于 1e-3；
3. **真实吞吐**：每 trial 的前向+反向毫秒数，用于估算 29 名受试者 × 5 折的预算。

用法::

    python -m brain_computer_interface.et.gpu_check
    python -m brain_computer_interface.et.gpu_check --steps 20 --batch-size 16
"""

import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import torch
from torch import nn


def query_nvidia_smi() -> dict:
    """通过 ``nvidia-smi`` 读取驱动与显存信息（拿不到时返回空字典）。"""
    if shutil.which("nvidia-smi") is None:
        return {}
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return {}
    parts = [part.strip() for part in output.split(",")]
    if len(parts) < 5:
        return {}
    name, driver, total, used, util = parts[:5]
    return {
        "name": name,
        "driver_version": driver,
        "memory_total_mib": total,
        "memory_used_mib": used,
        "utilization": util,
    }


def describe_environment() -> dict:
    """汇总 torch / CUDA / cuDNN / 驱动信息。"""
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "nvidia_smi": query_nvidia_smi(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["device_capability"] = f"{props.major}.{props.minor}"
        info["device_memory_gib"] = round(props.total_memory / 1024**3, 1)
    return info


def build_probe_model(
    n_chans: int = 30, n_times: int = 2000, n_outputs: int = 2
) -> nn.Module:
    """构造用于测速与一致性检查的小模型。

    优先用 braindecode 的 ``EEGConformer``（与后续基准实验同源）；若当前 torch
    版本下 braindecode 无法导入，则退回等价的轻量卷积网络，保证脚本可用。
    """
    try:
        from braindecode.models import EEGConformer

        return EEGConformer(n_outputs=n_outputs, n_chans=n_chans, n_times=n_times)
    except Exception as error:  # pragma: no cover - 仅在依赖不兼容时触发
        print(
            f"[warn] 无法构造 EEGConformer（{type(error).__name__}: {error}），"
            "改用轻量卷积网络"
        )
        return nn.Sequential(
            nn.Conv1d(n_chans, 40, kernel_size=25, stride=5),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Flatten(),
            nn.Linear(40 * 64, n_outputs),
        )


def parity_check(model: nn.Module, x: torch.Tensor, tolerance: float = 1e-3) -> dict:
    """同一权重下比较 CPU 与 CUDA 的前向输出。"""
    model = model.eval()
    with torch.no_grad():
        logits_cpu = model(x.cpu()).clone()
    model = model.cuda()
    with torch.no_grad():
        logits_gpu = model(x.cuda()).cpu().clone()
    diff = (logits_cpu - logits_gpu).abs()
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "logits_scale": float(logits_cpu.abs().mean()),
        "tolerance": tolerance,
        "consistent": bool(diff.max() <= tolerance),
    }


def time_training(
    model: nn.Module,
    x: torch.Tensor,
    steps: int,
    device: str,
    warmup: int = 2,
) -> dict:
    """在指定设备上跑 ``steps`` 个 fwd+bwd+step，返回每 trial 毫秒。"""
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    batch = x.to(device)
    labels = torch.randint(0, 2, (batch.shape[0],), device=device)

    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        criterion(model(batch), labels).backward()
        optimizer.step()

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        criterion(model(batch), labels).backward()
        optimizer.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    seconds_per_step = elapsed / max(steps, 1)
    return {
        "batch_size": int(batch.shape[0]),
        "steps": int(steps),
        "seconds_per_step": round(seconds_per_step, 5),
        "ms_per_trial": round(seconds_per_step / batch.shape[0] * 1000, 2),
    }


def parse_args(argv=None) -> argparse.Namespace:
    """命令行参数。"""
    parser = argparse.ArgumentParser(description="GPU 可用性、数值一致性与吞吐检查。")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-times", type=int, default=2000)
    parser.add_argument("--n-chans", type=int, default=30)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--cpu-steps", type=int, default=3, help="CPU 计时步数，0 表示跳过")
    parser.add_argument(
        "--gpu-mem-fraction",
        type=float,
        default=0.15,
        help="单进程显存占比上限（共享卡上避免与其它任务互相拖垮）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/et/gpu_check.json"),
        help="结果 JSON 路径",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """打印环境信息，做 CPU/GPU 一致性检查与吞吐测速。"""
    args = parse_args(argv)
    torch.manual_seed(0)
    results = {"environment": describe_environment()}
    env = results["environment"]

    print(f"torch             : {env['torch']}")
    print(f"torch.version.cuda: {env['torch_cuda']}")
    print(f"cudnn             : {env['cudnn']}")
    print(f"cuda available    : {env['cuda_available']}")
    if env["nvidia_smi"]:
        smi = env["nvidia_smi"]
        print(
            f"nvidia-smi        : {smi['name']} | driver {smi['driver_version']} | "
            f"mem {smi['memory_used_mib']}/{smi['memory_total_mib']} MiB | "
            f"util {smi['utilization']}"
        )

    if not torch.cuda.is_available():
        print("[fatal] CUDA 不可用：当前 torch 与驱动不匹配，GPU 训练无法启用。")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 2

    props = torch.cuda.get_device_properties(0)
    print(
        f"device            : {props.name}"
        f"（capability {props.major}.{props.minor}，"
        f"{props.total_memory / 1024**3:.1f} GiB）"
    )
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    print(f"mem fraction cap  : {args.gpu_mem_fraction * 100:.0f}%")

    model = build_probe_model(args.n_chans, args.n_times)
    results["n_params"] = int(sum(p.numel() for p in model.parameters()))
    x = torch.randn(args.batch_size, args.n_chans, args.n_times)
    print(f"probe model       : {type(model).__name__}，参数量 {results['n_params']}")

    results["parity"] = parity_check(model, x)
    parity = results["parity"]
    print(
        f"parity (cpu/gpu)  : max|diff| = {parity['max_abs_diff']:.3e} "
        f"(logit scale {parity['logits_scale']:.3f}) -> "
        f"{'OK' if parity['consistent'] else 'FAIL'}"
    )

    results["gpu_timing"] = time_training(model, x, args.steps, "cuda")
    print(
        f"gpu throughput    : {results['gpu_timing']['ms_per_trial']} ms/trial "
        f"(batch {args.batch_size}, {args.steps} steps)"
    )

    if args.cpu_steps > 0:
        results["cpu_timing"] = time_training(model, x, args.cpu_steps, "cpu")
        speedup = results["cpu_timing"]["ms_per_trial"] / max(
            results["gpu_timing"]["ms_per_trial"], 1e-9
        )
        results["speedup"] = round(speedup, 2)
        print(
            f"cpu throughput    : {results['cpu_timing']['ms_per_trial']} ms/trial "
            f"-> speedup {speedup:.1f}x"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved             : {args.output}")
    return 0 if parity["consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

