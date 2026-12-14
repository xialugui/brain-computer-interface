"""Energy Transformer（ET）的能量函数与更新算子。

公式与索引命名对应教程
https://tutorial.amemory.net/tutorial/energy_transformer.html 的第 2.1–2.3 节，
以及论文 Hoover et al., "Energy Transformer", NeurIPS 2023（arXiv:2302.07253）。

记号：``xhat`` 是已做过 LayerNorm 的 token，形状 ``(B, N, D)``；``H`` 为头数，
``Y`` 为头维度，``M`` 为 Hopfield 记忆 ``Xi`` 的行数，``beta`` 为逆温度。

.. math::

    E_{\\text{ATT}} = -\\frac{1}{\\beta} \\sum_h \\sum_C
        \\log \\sum_{B \\neq C} \\exp(\\beta A_{hBC}),
    \\qquad A_{hBC} = \\sum_\\alpha K_{h\\alpha B} Q_{h\\alpha C}

    E_{\\text{HN}} = -\\sum_{B,\\mu} F\\left(\\sum_j \\xi_{\\mu j} \\hat{x}_{Bj}\\right),
    \\qquad F(\\cdot) = \\tfrac{1}{2}\\mathrm{ReLU}(\\cdot)^2

对注意力项求导得到的是 softmax（记忆的“检索”），对记忆项求导得到的是一个
权重共享的两层 MLP，这正是 ET 把 Transformer 写成能量下降的关键。

与教程的实现差异：教程把梯度交给 JAX 自动微分；这里既保留“整体 autograd”的
严格路径（``energy``，由 ``EEGEnergyTransformer`` 调用），也给出两项梯度的
解析式（``attn_update`` / ``hn_update``），后者用于 ET-lite 变体与数值自检。
"""

from typing import Optional

import torch
from torch import nn

from brain_computer_interface.et.config import ETConfig


class EnergyTransformer(nn.Module):
    """只含 ``Wq``、``Wk``（以及可选 ``Wv``）和 ``Xi`` 三个矩阵的能量模块。

    Parameters
    ----------
    config : ETConfig
        维度与逆温度配置。
    use_value_proj : bool
        是否额外引入独立的 value 投影 ``Wv``。严格 ET 里 value 必须是 query/key
        的函数（对能量求导会丢掉独立 value 的自由度），打开后即为“ET-lite”：
        注意力更新不再等于某个能量函数的梯度，但与严格版共享其它所有结构；
        ``Wv`` 默认初始化为 ``Wk`` 的副本，因此初始时二者完全等价。
    """

    def __init__(self, config: ETConfig, use_value_proj: bool = False):
        super().__init__()
        self.config = config
        self.use_value_proj = use_value_proj

        self.Wq = nn.Parameter(torch.empty(config.H, config.D, config.Y))
        self.Wk = nn.Parameter(torch.empty(config.H, config.D, config.Y))
        self.Xi = nn.Parameter(torch.empty(config.M, config.D))
        if use_value_proj:
            self.Wv = nn.Parameter(torch.empty(config.H, config.D, config.Y))
        else:
            self.register_parameter("Wv", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """按教程的缩放初始化：``W ~ N(0, 1/sqrt(Y))``、``Xi ~ N(0, 1/sqrt(D))``。"""
        with torch.no_grad():
            nn.init.normal_(self.Wq, std=self.config.Y**-0.5)
            nn.init.normal_(self.Wk, std=self.config.Y**-0.5)
            nn.init.normal_(self.Xi, std=self.config.D**-0.5)
            if self.Wv is not None:
                self.Wv.copy_(self.Wk)

    # ------------------------------------------------------------------ 能量
    @staticmethod
    def _ensure_batched(xhat: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """把 ``(N, D)`` 的单个 token 集合提升成 ``(1, N, D)``，并记录形状。"""
        if xhat.dim() == 2:
            return xhat.unsqueeze(0), True
        if xhat.dim() != 3:
            raise ValueError(f"xhat 应为 (N, D) 或 (B, N, D)，收到 {tuple(xhat.shape)}")
        return xhat, False

    def attn_scores(self, xhat: torch.Tensor) -> torch.Tensor:
        """返回未乘 ``beta`` 的注意力分数 ``A``，形状 ``(B, H, N_query, N_key)``。

        索引约定与教程一致：``A[b, h, q, k] = sum_alpha Q_{h alpha q} K_{h alpha k}``，
        因此 ``logsumexp`` 施加在最后一维（key）上、外侧对 query 求和。

        若 ``prevent_self_attention``，对角线（``q = k``，即 ``B = C``）被置为
        ``-inf``，等价于教程里 logsumexp 的 ``b = 1 - I`` 掩码。
        """
        xhat, _ = self._ensure_batched(xhat)
        Q = torch.einsum("bnd,hdy->bnhy", xhat, self.Wq)
        K = torch.einsum("bnd,hdy->bnhy", xhat, self.Wk)
        scores = torch.einsum("bqhy,bkhy->bhqk", Q, K)
        if self.config.prevent_self_attention:
            n = scores.shape[-1]
            eye = torch.eye(n, dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(eye, float("-inf"))
        return scores

    def attn_energy(
        self, xhat: torch.Tensor, beta: Optional[float] = None
    ) -> torch.Tensor:
        """注意力能量 ``E_ATT``（标量）。"""
        beta = self.config.get_beta() if beta is None else beta
        scores = self.attn_scores(xhat)
        return -torch.logsumexp(beta * scores, dim=-1).sum() / beta

    def hn_energy(self, xhat: torch.Tensor) -> torch.Tensor:
        """Hopfield 记忆能量 ``E_HN``（标量，整流二次型）。"""
        xhat, _ = self._ensure_batched(xhat)
        hidden = torch.einsum("bnd,md->bnm", xhat, self.Xi)
        return -0.5 * torch.relu(hidden).pow(2).sum()

    def energy(self, xhat: torch.Tensor, beta: Optional[float] = None) -> torch.Tensor:
        """总能量，即注意力能量与记忆能量之和。"""
        return self.attn_energy(xhat, beta=beta) + self.hn_energy(xhat)

    # ------------------------------------------------------- 两项能量的负梯度
    def attn_update(
        self,
        xhat: torch.Tensor,
        beta: Optional[float] = None,
        use_value: Optional[bool] = None,
    ) -> torch.Tensor:
        """注意力项负梯度的解析式，形状同 ``xhat``。

        注意力分数里 ``K`` 与 ``Q`` 都是 ``xhat`` 的线性函数，因此负梯度由两部分
        组成（这正是教程说“value 必须是 query 与 key 的函数”的原因）：

        .. math::

            -\\frac{\\partial E_{ATT}}{\\partial \\hat{x}_{Ci}} =
                \\sum_h \\sum_\\alpha W^Q_{h\\alpha i}\\sum_B p_{hBC} K_{h\\alpha B}
                + \\sum_h \\sum_\\alpha W^K_{h\\alpha i}\\sum_{C'} p_{hC'C} Q_{h\\alpha C'}

        第一项是“按行 softmax 混合 key”，第二项是“按列 softmax 混合 query”。
        ``use_value`` 为真时，第一项里的 key 换成独立的 ``Wv`` 投影（ET-lite）；
        ``Wv`` 初始化为 ``Wk``，因此初始时 ET-lite 与严格 ET 完全等价。
        """
        use_value = self.use_value_proj if use_value is None else use_value
        if use_value and self.Wv is None:
            raise ValueError("use_value=True 需要 use_value_proj=True 的实例")
        beta = self.config.get_beta() if beta is None else beta
        xhat, was_2d = self._ensure_batched(xhat)
        probs = torch.softmax(beta * self.attn_scores(xhat), dim=-1)
        K = torch.einsum("bnd,hdy->bnhy", xhat, self.Wk)
        Q = torch.einsum("bnd,hdy->bnhy", xhat, self.Wq)
        values = torch.einsum("bnd,hdy->bnhy", xhat, self.Wv) if use_value else K
        # 第一项：对每个 query，按 key 上的 softmax 混合 value，再用 Wq 映射回 D
        from_query = torch.einsum("bhqk,bkhy->bqhy", probs, values)
        # 第二项：对每个 key，按来自各 query 的权重混合 query，再用 Wk 映射回 D
        from_key = torch.einsum("bhqk,bqhy->bkhy", probs, Q)
        update = torch.einsum("bqhy,hdy->bqd", from_query, self.Wq) + torch.einsum(
            "bkhy,hdy->bkd", from_key, self.Wk
        )
        return update.squeeze(0) if was_2d else update

    def hn_update(self, xhat: torch.Tensor) -> torch.Tensor:
        """记忆项负梯度的解析式（即权重共享的两层 MLP），形状同 ``xhat``。"""
        xhat, was_2d = self._ensure_batched(xhat)
        hidden = torch.einsum("bnd,md->bnm", xhat, self.Xi)
        update = torch.einsum("bnm,md->bnd", torch.relu(hidden), self.Xi)
        return update.squeeze(0) if was_2d else update

    # ------------------------------------------------------------------ 诊断
    @torch.no_grad()
    def stored_patterns(self) -> torch.Tensor:
        """返回 Hopfield 记忆 ``Xi``，形状 ``(M, D)``，可用于可视化。"""
        return self.Xi.detach().clone()

    def num_parameters(self) -> int:
        """只统计能量模块自身的可训练参数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        cfg = self.config
        source = "显式指定" if cfg.beta is not None else "默认 1/sqrt(Y)"
        return (
            f"D={cfg.D}, H={cfg.H}, Y={cfg.Y}, M={cfg.M}, "
            f"beta={cfg.get_beta():.4f}（{source}）, "
            f"value_proj={self.use_value_proj}"
        )


