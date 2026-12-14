"""在 EEG 试次上做分类的 Energy Transformer。

前向过程与教程一致：token 嵌入 → 拼接可学习 ``CLS`` → 加位置编码 → 重复
``n_steps`` 次“沿能量负梯度下降” → 取 ``CLS`` 的最终表示做线性分类。

两条推理路径：

* **严格 ET**（``use_value_proj=False``）：每一步的更新由
  ``autograd.grad(energy(layernorm(x)), x)`` 给出，与教程逐个公式对应，
  能量单调性可以直接检验；
* **ET-lite**（``use_value_proj=True``）：用解析式
  ``attn_update(use_value=True) + hn_update``，注意力拥有独立的 value 投影，
  不再对应某个能量函数，用来分离“能量结构不行”与“缺 value 矩阵不行”。
"""

from typing import Optional

import torch
from torch import nn

from brain_computer_interface.et.config import ETConfig
from brain_computer_interface.et.dynamics import EnergyDynamics
from brain_computer_interface.et.tokenizer import BaseTokenizer


class EEGEnergyTransformer(EnergyDynamics):
    """带 ``CLS`` 或均值读出的 EEG Energy Transformer。

    Parameters
    ----------
    tokenizer : BaseTokenizer
        把 ``(B, C, T)`` 变成 ``(B, N, D)`` 的 token 集合。
    config : ETConfig | None
        能量模块配置；缺省用 ``eeg_et_config``（``D=64, H=4, Y=16, M=128``）。
    n_classes : int
        分类类别数。
    n_steps : int
        默认的能量下降步数（等价于传统 Transformer 的层数），``0`` 表示不做
        能量下降，只剩嵌入 + 线性读出，用作 null 基线。
    step_size : float
        下降步长 ``alpha``，教程里图像任务取 ``0.1``。
    use_value_proj : bool
        是否启用 ET-lite（独立 value 投影）。
    update_mode : str
        ``"autograd"``（严格 ET）或 ``"analytic"``（解析两路更新，CPU 更快）。
    readout : str
        ``"cls"``（默认）或 ``"mean"``（对非 CLS 的 token 做均值池化）。
    """

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        config: Optional[ETConfig] = None,
        n_classes: int = 2,
        n_steps: int = 8,
        step_size: float = 0.1,
        use_value_proj: bool = False,
        update_mode: str = "autograd",
        readout: str = "cls",
    ):
        super().__init__(
            config=config,
            n_steps=n_steps,
            step_size=step_size,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
        )
        if tokenizer.dim != self.config.D:
            raise ValueError(
                f"tokenizer.dim={tokenizer.dim} 与 config.D={self.config.D} 不一致"
            )
        self.tokenizer = tokenizer
        self.readout = readout
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.config.D))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, tokenizer.num_tokens + 1, self.config.D)
        )
        self.head = nn.Linear(self.config.D, n_classes)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def embed_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` → ``(B, N + 1, D)``，已拼接 ``CLS`` 与位置编码。"""
        tokens = self.tokenizer(x)
        batch = tokens.shape[0]
        cls = self.cls_token.expand(batch, -1, -1)
        return torch.cat([cls, tokens], dim=1) + self.pos_embed

    def forward(
        self,
        x: torch.Tensor,
        n_steps: Optional[int] = None,
        return_energy: bool = False,
    ):
        """前向传播。

        Parameters
        ----------
        x : torch.Tensor
            形状 ``(B, n_chans, n_times)`` 的标准化 EEG 试次。
        n_steps : int | None
            覆盖默认能量下降步数；``0`` 表示跳过下降。
        return_energy : bool
            是否同时返回每一步的能量序列。

        Returns
        -------
        logits : torch.Tensor
            形状 ``(B, n_classes)``。
        energies : torch.Tensor
            形状 ``(n_steps,)`` 的逐步能量，仅当 ``return_energy=True``。

        Notes
        -----
        ``n_steps = 0`` 时没有注意力参与，``CLS`` token 拿不到任何输入信息
        （它只是一个可学习常数），若仍用它读出，分类器会退化成常数预测。
        因此零步路径改用 **token 的均值池化** 读出：它等价于“tokenization 加
        线性分类器”，正好是隔离“能量动力学收益”的 null 基线。
        ``readout="mean"`` 时同理（用于容量对照）。
        """
        tokens = self.embed_tokens(x)
        steps = self.n_steps if n_steps is None else n_steps
        tokens, energies = self.energy_steps(tokens, steps)
        if steps == 0 or self.readout == "mean":
            pooled = self.lnorm(tokens)[:, 1:].mean(dim=1)
            logits = self.head(pooled)
        else:
            logits = self.head(self.lnorm(tokens)[:, 0])
        if return_energy:
            history = (
                torch.stack(energies) if energies else torch.zeros(0, device=x.device)
            )
            return logits, history
        return logits

    def num_parameters(self) -> int:
        """返回可训练参数总数，用于核对各模型的参数量是否同量级。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

