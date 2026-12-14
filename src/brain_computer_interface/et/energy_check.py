"""ET 的自检脚本：能量是否单调下降、解析梯度与自动微分是否一致。

对应教程的 “Let’s check that the energy both monotonically decreases and is
bounded from below.” 一段，用 PyTorch 复现；同时额外对比
``attn_update + hn_update`` 与 ``-dE/dxhat``，确保两条推理路径实现正确。

用法::

    python -m brain_computer_interface.et.energy_check
    python -m brain_computer_interface.et.energy_check --n-steps 2000 --step-size 0.5
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from brain_computer_interface.et.config import ETConfig
from brain_computer_interface.et.energy import EnergyTransformer
from brain_computer_interface.et.layernorm import EnergyLayerNorm


def energy_recall(
    energy_fn,
    lnorm: EnergyLayerNorm,
    x_init: torch.Tensor,
    n_steps: int,
    step_size: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """沿 ``E(layernorm(x))`` 的负梯度做 ``n_steps`` 步下降。

    与教程的 ``energy_recall`` 相同：梯度对 ``x`` 求，归一化在能量内部完成，
    因此链式法则自动把 LayerNorm 的雅可比算进去。
    """
    x = x_init.clone()
    history = []
    for _ in range(n_steps):
        x.requires_grad_(True)
        energy = energy_fn(lnorm(x))
        (grad,) = torch.autograd.grad(energy, x)
        x = (x - step_size * grad).detach()
        history.append(float(energy.detach()))
    return x, torch.tensor(history)


def check_analytic_gradients(
    et: EnergyTransformer, xhat: torch.Tensor, rtol: float = 1e-4
) -> dict:
    """核对 ``-(attn_update + hn_update)`` 是否等于 ``-dE/dxhat``。"""
    probe = xhat.detach().clone().requires_grad_(True)
    energy = et.energy(probe)
    (autograd_update,) = torch.autograd.grad(energy, probe)
    analytic = et.attn_update(probe.detach()) + et.hn_update(probe.detach())
    diff = (autograd_update + analytic).detach()
    scale = autograd_update.detach().norm().clamp_min(1e-8)
    return {
        "max_abs_diff": float(diff.abs().max()),
        "relative_error": float(diff.norm() / scale),
        "consistent": bool(torch.allclose(autograd_update, -analytic, rtol=rtol, atol=1e-5)),
    }


def monotonic_report(history: torch.Tensor, rel_tol: float = 1e-5) -> dict:
    """统计能量序列的单调性与下降幅度。

    Parameters
    ----------
    history : torch.Tensor
        逐步能量。
    rel_tol : float
        相对容差：一步的能量回升小于 ``rel_tol * |E_0|`` 时视为数值噪声。

    Returns
    -------
    dict
        包含严格单调性、近似单调性、最大回升量与回升步数。
    """
    values = history.numpy()
    diffs = np.diff(values)
    tolerance = rel_tol * max(abs(float(values[0])), 1.0)
    increases = diffs > tolerance
    return {
        "n_steps": int(values.size),
        "energy_first": float(values[0]),
        "energy_last": float(values[-1]),
        "energy_min": float(values.min()),
        "decrease_ratio": float((diffs <= tolerance).mean()) if diffs.size else 1.0,
        "max_increase": float(diffs.max()) if diffs.size else 0.0,
        "max_increase_relative": (
            float(diffs.max() / max(abs(float(values[0])), 1.0)) if diffs.size else 0.0
        ),
        "tolerance": float(tolerance),
        "increased_steps": int(increases.sum()),
        "monotonic": bool(increases.sum() == 0),
    }


def save_curve(history: torch.Tensor, path: Path) -> None:
    """把能量下降曲线画成 PNG（无显示器环境下用 Agg 后端）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
    ax.plot(history.numpy(), lw=1.0)
    ax.set_xlabel("gradient descent step")
    ax.set_ylabel("energy")
    ax.set_title("Energy Transformer energy descent")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ET 能量下降与梯度一致性自检。")
    parser.add_argument("--n-tokens", type=int, default=64, help="随机 token 数 N")
    parser.add_argument("--dim", type=int, default=64, help="token 维度 D")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--memory", type=int, default=128, help="Hopfield 记忆行数 M")
    parser.add_argument(
        "--n-steps",
        type=int,
        default=1000,
        help="梯度下降步数；论文/教程用 12 步推理、3000 步做收敛演示",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.005,
        help="下降步长 alpha；过大时 Euler 离散化会过冲（能量短时回升）",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/et/energy_check"),
        help="曲线图片的保存目录",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    config = ETConfig(
        D=args.dim, H=args.heads, Y=args.head_dim, M=args.memory
    )
    et = EnergyTransformer(config)
    lnorm = EnergyLayerNorm(config.D, use_bias=False)

    x_init = torch.randn(args.n_tokens, config.D)
    _, history = energy_recall(et.energy, lnorm, x_init, args.n_steps, args.step_size)
    report = monotonic_report(history)

    grad_check = check_analytic_gradients(et, torch.randn(8, config.D))
    curve_path = args.output_dir / "energy_descent.png"
    save_curve(history, curve_path)

    print(f"配置: {config}")
    print(f"初始能量: {report['energy_first']:.4f}")
    print(f"末态能量: {report['energy_last']:.4f}（最小值 {report['energy_min']:.4f}）")
    print(
        f"下降步占比: {report['decrease_ratio'] * 100:.2f}%，"
        f"能量回升步数: {report['increased_steps']}"
    )
    print(
        f"最大回升量: {report['max_increase']:.3e}"
        f"（占初值 {report['max_increase_relative'] * 100:.2f}%，"
        f"容差 {report['tolerance']:.3e}）"
    )
    print(f"是否单调下降（容差内）: {report['monotonic']}")
    print(
        f"解析梯度 vs 自动微分: 相对误差 {grad_check['relative_error']:.3e}，"
        f"一致={grad_check['consistent']}"
    )
    print(f"曲线已保存: {curve_path}")
    return 0 if grad_check["consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
