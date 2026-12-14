"""ET 专用的 LayerNorm：可学习缩放系数被限制为标量。

教程里的 ``EnergyLayerNorm`` 要求激活函数是某个凸拉格朗日函数的导数，因此
``gamma`` 必须是标量而不是长度为 ``D`` 的向量。``lagrangian`` 给出该归一化
对应的“能量”，``forward`` 则给出它的导数（即标准 LayerNorm）。

数学上，令 ``mu = mean(x)``、``s = sqrt(var(x) + eps)``，则

.. math::

    \\mathcal{L}(x) = D \\gamma s + \\langle \\delta, x \\rangle, \\qquad
    \\nabla_x \\mathcal{L}(x) = \\gamma \\frac{x - \\mu}{s} + \\delta

第二项只在 ``use_bias = True`` 时出现。
"""

import torch
from torch import nn


class EnergyLayerNorm(nn.Module):
    """标量 ``gamma`` 的 LayerNorm，同时提供对应的拉格朗日量。

    Parameters
    ----------
    dim : int
        token 维度 ``D``。
    use_bias : bool
        是否额外学习逐 token 的偏置 ``delta``。
    eps : float
        数值稳定项，与 ``nn.LayerNorm`` 一致。
    """

    def __init__(self, dim: int, use_bias: bool = False, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.use_bias = use_bias
        self.eps = eps
        # 标量 gamma：这是“激活是凸函数梯度”的前提
        self.gamma = nn.Parameter(torch.ones(()))
        if use_bias:
            self.delta = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("delta", None)

    def lagrangian(self, x: torch.Tensor) -> torch.Tensor:
        """返回归一化对应的拉格朗日量，形状为 ``(...,)``。"""
        xmeaned = x - x.mean(dim=-1, keepdim=True)
        t1 = self.dim * self.gamma * torch.sqrt(
            (xmeaned**2).mean(dim=-1) + self.eps
        )
        if self.delta is None:
            return t1
        return t1 + (self.delta * x).sum(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对最后一维做归一化，形状与输入相同。"""
        xmeaned = x - x.mean(dim=-1, keepdim=True)
        out = self.gamma * xmeaned / torch.sqrt(
            (xmeaned**2).mean(dim=-1, keepdim=True) + self.eps
        )
        if self.delta is not None:
            out = out + self.delta
        return out
