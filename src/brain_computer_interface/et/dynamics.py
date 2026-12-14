"""能量下降的公共实现：ET 核心 + LayerNorm + ``T`` 步更新。

``EEGEnergyTransformer``（CLS / 均值读出）与 Conformer 家族（flatten 读出）共用
这段逻辑，避免出现两份几乎相同的更新循环。

两条更新路径：

* 严格 ET：``autograd.grad(energy(layernorm(x)), x)``，与教程逐个公式对应；
* 解析式（ET-lite 或 ``update_mode="analytic"``）：
  ``attn_update + hn_update``，不建二阶图，CPU 上约快 2×，但忽略 LayerNorm 的
  雅可比（相当于常规 Transformer 的 pre-LN 写法）。
"""

from typing import Optional

import torch
from torch import nn

from brain_computer_interface.et.config import ETConfig, eeg_et_config
from brain_computer_interface.et.energy import EnergyTransformer
from brain_computer_interface.et.layernorm import EnergyLayerNorm


class EnergyDynamics(nn.Module):
    """把 token 集合沿能量负梯度更新 ``n_steps`` 步。

    Parameters
    ----------
    config : ETConfig | None
        能量模块配置；缺省用 ``eeg_et_config``。
    n_steps : int
        默认步数，等价于传统 Transformer 的层数。
    step_size : float
        步长 ``alpha``。
    use_value_proj : bool
        是否启用独立 value 投影（ET-lite，走解析更新）。
    update_mode : str
        ``"autograd"``（严格，默认）或 ``"analytic"``（解析两路更新，忽略 LN 雅可比）。
    """

    def __init__(
        self,
        config: Optional[ETConfig] = None,
        n_steps: int = 8,
        step_size: float = 0.1,
        use_value_proj: bool = False,
        update_mode: str = "autograd",
        learnable_step: bool = False,
    ):
        super().__init__()
        if update_mode not in ("autograd", "analytic"):
            raise ValueError(f"未知的 update_mode={update_mode!r}")
        self.config = config or eeg_et_config
        self.et = EnergyTransformer(self.config, use_value_proj=use_value_proj)
        self.lnorm = EnergyLayerNorm(self.config.D)
        self.n_steps = n_steps
        self.step_size = (
            nn.Parameter(torch.tensor(float(step_size)))
            if learnable_step
            else float(step_size)
        )
        self.update_mode = "analytic" if use_value_proj else update_mode

    def _gradient_step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """严格 ET 的一步：返回 ``(更新后的 token, 该步能量)``。"""
        grad_enabled = torch.is_grad_enabled()
        xin = x if grad_enabled else x.detach().requires_grad_(True)
        with torch.enable_grad():
            energy = self.et.energy(self.lnorm(xin))
            (grad,) = torch.autograd.grad(energy, xin, create_graph=grad_enabled)
        return xin - self.step_size * grad, energy.detach()

    def _analytic_step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """解析更新的一步（ET 的两路 attention 梯度 + 记忆项梯度）。"""
        xhat = self.lnorm(x)
        update = self.et.attn_update(xhat) + self.et.hn_update(xhat)
        energy = self.et.energy(xhat)
        return x - self.step_size * update, energy.detach()

    def energy_steps(
        self, tokens: torch.Tensor, n_steps: Optional[int] = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """执行 ``n_steps`` 步能量下降，返回 ``(tokens, 每步能量列表)``。"""
        steps = self.n_steps if n_steps is None else n_steps
        step_fn = (
            self._analytic_step
            if self.update_mode == "analytic"
            else self._gradient_step
        )
        energies: list[torch.Tensor] = []
        for _ in range(steps):
            tokens, energy = step_fn(tokens)
            energies.append(energy)
        return tokens, energies
