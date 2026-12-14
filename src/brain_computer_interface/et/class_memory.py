"""类条件 Hopfield 记忆：每个类别一组可学习模式。

共享 ET 的记忆是类无关的（``Xi`` 形状 ``(M, D)``）。本模块把它扩展为
``(C, M_c, D)``，并提供两种使用方式：

* **读出（readout，推荐先试）**：在 ET 精炼后的 token 上计算每个类别的
  Hopfield 匹配分数，作为分类 logits 的原型先验；
* **能量（energy，后续）**：把类条件记忆放进 ET 能量，用软类别分配加权。

分数定义（与 ET 的 ``E_HN`` 一致，``F(z)=1/2 ReLU(z)^2``）：

.. math::

    s_c(X) = \\frac{1}{N}\\sum_{b=1}^{N}
        \\max_{\\mu=1..M_c} F\\big(\\langle \\xi_{c,\\mu}, \\hat{x}_b\\rangle\\big)

即“每个 token 在类别 c 的记忆中取最匹配的模式，再对 token 平均”。
"""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ClassMemory(nn.Module):
    """每个类别一组 Hopfield 模式。

    Parameters
    ----------
    n_classes : int
        类别数（BCI IV-2a 为 4）。
    n_memories : int
        每个类别的模式数 ``M_c``；1 表示单原型。
    dim : int
        token 维度 ``D``。
    """

    def __init__(self, n_classes: int = 4, n_memories: int = 1, dim: int = 40):
        super().__init__()
        self.n_classes = n_classes
        self.n_memories = n_memories
        self.dim = dim
        self.Xi = nn.Parameter(torch.empty(n_classes, n_memories, dim))
        nn.init.normal_(self.Xi, std=dim**-0.5)

    def scores(self, tokens: Tensor) -> Tensor:
        """返回每个类别的匹配分数，形状 ``(B, n_classes)``。

        ``tokens`` 形状 ``(B, N, D)``。对每个 token 在每个类别内取最匹配模式，
        再对 token 求平均；``F`` 与 ET 的记忆能量保持一致。
        """
        # (B, C, N, M)
        projection = torch.einsum("bnd,cmd->bcnm", tokens, self.Xi)
        matched = 0.5 * torch.relu(projection).pow(2).max(dim=-1).values
        return matched.mean(dim=-1)

    def forward(self, tokens: Tensor) -> Tensor:
        """``scores`` 的别名，便于把 ``ClassMemory`` 当普通模块调用。"""
        return self.scores(tokens)

    @torch.no_grad()
    def class_mean_init(self, tokens: Tensor, labels: Tensor) -> None:
        """用训练集的类均值初始化第 0 个模式，其余模式加小噪声。

        ``tokens`` 形状 ``(B, N, D)``，``labels`` 形状 ``(B,)``；只应使用
        session T 的训练数据。输入可以在 CPU 上（调用方为省显存常常如此），
        这里统一搬到记忆所在的设备。
        """
        device = self.Xi.device
        tokens = tokens.to(device)
        labels = labels.to(device)
        means = torch.stack(
            [
                tokens[labels == cls].mean(dim=(0, 1))
                for cls in range(self.n_classes)
            ]
        )
        self.Xi.data[:, 0, :] = means
        if self.n_memories > 1:
            noise = 0.01 * torch.randn_like(self.Xi.data[:, 1:, :])
            self.Xi.data[:, 1:, :] = means[:, None, :] + noise

    @torch.no_grad()
    def similarity(self) -> Tensor:
        """类别原型的余弦相似度矩阵 ``(C, C)``，用于检查是否坍缩。"""
        prototypes = F.normalize(self.Xi.data[:, 0, :], dim=-1)
        return prototypes @ prototypes.t()

    @torch.no_grad()
    def norms(self) -> Tensor:
        """每个模式的范数 ``(C, M_c)``。"""
        return self.Xi.data.norm(dim=-1)

    def extra_repr(self) -> str:
        return (
            f"n_classes={self.n_classes}, n_memories={self.n_memories}, "
            f"dim={self.dim}"
        )


def build_class_memory(
    mode: str = "none",
    n_classes: int = 4,
    n_memories: int = 1,
    dim: int = 40,
) -> Optional[ClassMemory]:
    """按模式构造类记忆；``none`` 返回 ``None``。"""
    if mode in (None, "none"):
        return None
    if mode != "readout":
        raise ValueError(f"未知 class_memory={mode!r}，当前支持 none/readout")
    return ClassMemory(n_classes=n_classes, n_memories=n_memories, dim=dim)
