"""EEGConformer 风格的结构：卷积 patch 前端 + 能量/注意力核心。

EEGConformer（Song et al., 2022）由三段组成：

1. **卷积 patch 前端**：时域卷积（学习滤波器组）→ 空间卷积（压掉通道维）→
   BatchNorm → ELU → 时间平均池化 → 1×1 投影，把 ``(B, C, T)`` 变成
   ``(B, S, D)`` 的 token 序列（``S = 127``、``D = 40``，本仓库的 10 s / 200 Hz 输入）；
2. **小 Transformer 编码器**：若干层 多头自注意力 + FFN；
3. **flatten + MLP 分类头**。

本模块把第 2 段换成两种“能量化”写法：

* :class:`ETConformerFlat`：1 个 ET 块 × ``T`` 步梯度下降（即 ET 的递归动力学）；
* :class:`AttnConformer`：保留多层编码器结构，但把多头自注意力换成 ET 的
  两路能量注意力（``EnergyTransformer.attn_update``）。

两者与卷积前端组合后，可以与 braindecode 的 ``EEGConformer`` 原版做“同前端、
换核心”的对照。
"""

from typing import Optional

import torch
from torch import nn
from einops.layers.torch import Rearrange

from brain_computer_interface.et.class_memory import build_class_memory
from brain_computer_interface.et.config import ETConfig
from brain_computer_interface.et.dynamics import EnergyDynamics
from brain_computer_interface.et.energy import EnergyTransformer
from brain_computer_interface.et.layernorm import EnergyLayerNorm
from brain_computer_interface.et.tokenizer import BaseTokenizer


class ConformerPatchTokenizer(BaseTokenizer):
    """复刻 EEGConformer 的卷积 patch 前端。

    Parameters
    ----------
    n_chans, n_times : int
        输入形状 ``(B, n_chans, n_times)``。
    n_filters : int
        时域滤波器个数，同时也是 EEGConformer 的 embedding 维度。
    filter_length : int
        时域卷积核长度（论文里 25 对应 4 s @ 250 Hz）。
    pool_length, pool_stride : int
        时间平均池化的窗口与步长，决定 token 数。
    drop_prob : float
        池化后的 dropout 概率。
    dim : int | None
        1×1 投影后的 token 维度，缺省等于 ``n_filters``。
    """

    def __init__(
        self,
        n_chans: int = 30,
        n_times: int = 2000,
        n_filters: int = 40,
        filter_length: int = 25,
        pool_length: int = 75,
        pool_stride: int = 15,
        drop_prob: float = 0.5,
        dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim or n_filters
        self.stem = nn.Sequential(
            nn.Conv2d(1, n_filters, (1, filter_length)),
            nn.Conv2d(n_filters, n_filters, (n_chans, 1)),
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool_length), stride=(1, pool_stride)),
            nn.Dropout(drop_prob),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(n_filters, self.dim, (1, 1)),
            Rearrange("b d 1 seq -> b seq d"),
        )
        length = n_times - filter_length + 1
        self.num_tokens = (length - pool_length) // pool_stride + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` → ``(B, num_tokens, dim)``。"""
        return self.projection(self.stem(x.unsqueeze(1)))


class FlattenHead(nn.Module):
    """EEGConformer 的分类头：flatten → Linear → ELU → Dropout → Linear。

    默认只有一个隐藏层（``hidden`` 缺省等于 ``dim``）；给 ``hidden2`` 时使用
    EEGConformer 原版的两级隐藏层 ``256 → 32``，用于与 Transformer 版做同读出
    的对照。
    """

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        n_classes: int = 2,
        hidden: Optional[int] = None,
        hidden2: Optional[int] = None,
        drop_prob: float = 0.5,
        drop_prob2: float = 0.3,
    ):
        super().__init__()
        hidden = hidden or dim
        layers = [
            nn.Flatten(),
            nn.Linear(num_tokens * dim, hidden),
            nn.ELU(),
            nn.Dropout(drop_prob),
        ]
        if hidden2:
            layers += [
                nn.Linear(hidden, hidden2),
                nn.ELU(),
                nn.Dropout(drop_prob2),
            ]
            hidden = hidden2
        layers.append(nn.Linear(hidden, n_classes))
        self.fc = nn.Sequential(*layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc(tokens)


class MeanHead(nn.Module):
    """均值池化读出：``(B, N, D)`` → ``(B, n_classes)``，参数量只有 ``D * n_classes``。"""

    def __init__(self, dim: int, n_classes: int = 2):
        super().__init__()
        self.norm = EnergyLayerNorm(dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(tokens).mean(dim=1))


class ETConformerFlat(EnergyDynamics):
    """卷积 patch 前端 + ET 能量动力学（``T`` 步下降）+ 可选读出。

    Parameters
    ----------
    tokenizer : ConformerPatchTokenizer
        卷积 patch 前端。
    config : ETConfig
        能量模块配置，``config.D`` 必须等于 ``tokenizer.dim``。
    n_classes : int
        类别数。
    n_steps : int
        能量下降步数（等价于层数）。
    step_size : float
        下降步长。
    use_value_proj / update_mode
        见 :class:`EnergyDynamics`。
    head : str
        ``"flatten"``（EEGConformer 原版分类头）或 ``"mean"``（小容量对照）。
    drop_prob : float
        读出层的 dropout。
    """

    def __init__(
        self,
        tokenizer: ConformerPatchTokenizer,
        config: ETConfig,
        n_classes: int = 2,
        n_steps: int = 8,
        step_size: float = 0.1,
        use_value_proj: bool = False,
        update_mode: str = "autograd",
        head: str = "flatten",
        drop_prob: float = 0.5,
        head_hidden: Optional[int] = None,
        head_hidden2: Optional[int] = None,
        learnable_step: bool = False,
        class_memory: str = "none",
        class_memory_size: int = 1,
        class_memory_lambda: float = 0.1,
        class_memory_tau: float = 1.0,
    ):
        super().__init__(
            config=config,
            n_steps=n_steps,
            step_size=step_size,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
            learnable_step=learnable_step,
        )
        if tokenizer.dim != config.D:
            raise ValueError(
                f"tokenizer.dim={tokenizer.dim} 与 config.D={config.D} 不一致"
            )
        if head not in ("flatten", "mean"):
            raise ValueError(f"未知的 head={head!r}")
        self.tokenizer = tokenizer
        self.head_kind = head
        self.pos_embed = nn.Parameter(torch.zeros(1, tokenizer.num_tokens, config.D))
        nn.init.normal_(self.pos_embed, std=0.02)
        if head == "flatten":
            self.head = FlattenHead(
                tokenizer.num_tokens,
                config.D,
                n_classes,
                hidden=head_hidden,
                hidden2=head_hidden2,
                drop_prob=drop_prob,
            )
        else:
            self.head = MeanHead(config.D, n_classes)
        self.class_memory = build_class_memory(
            class_memory,
            n_classes=n_classes,
            n_memories=class_memory_size,
            dim=config.D,
        )
        self.class_lambda = (
            nn.Parameter(torch.tensor(float(class_memory_lambda)))
            if self.class_memory is not None
            else None
        )
        self.class_tau = float(class_memory_tau)

    def encode(self, x: torch.Tensor, n_steps: Optional[int] = None) -> torch.Tensor:
        """返回 ET 下降后的 token，形状 ``(B, N, D)``。"""
        tokens = self.tokenizer(x) + self.pos_embed
        steps = self.n_steps if n_steps is None else n_steps
        tokens, _ = self.energy_steps(tokens, steps)
        return tokens

    def _logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """读出；启用类记忆时加上 ``lambda * s_c`` 原型项。"""
        logits = self.head(tokens)
        if self.class_memory is not None:
            logits = logits + self.class_lambda * self.class_memory.scores(tokens)
        return logits

    def forward(
        self,
        x: torch.Tensor,
        n_steps: Optional[int] = None,
        return_energy: bool = False,
    ):
        """``(B, C, T)`` → ``(B, n_classes)``；可选返回逐步能量。"""
        tokens = self.tokenizer(x) + self.pos_embed
        steps = self.n_steps if n_steps is None else n_steps
        tokens, energies = self.energy_steps(tokens, steps)
        logits = self._logits(tokens)
        if return_energy:
            history = (
                torch.stack(energies) if energies else torch.zeros(0, device=x.device)
            )
            return logits, history
        return logits

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 ``(logits, class_scores / tau)``，供类记忆的辅助 CE 使用。"""
        tokens = self.encode(x)
        logits = self._logits(tokens)
        if self.class_memory is None:
            return logits, logits
        aux = self.class_memory.scores(tokens) / max(self.class_tau, 1e-3)
        return logits, aux

    def num_parameters(self) -> int:
        """可训练参数总数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EnergyAttention(nn.Module):
    """把 ET 的“两路能量注意力”包成可插入编码器的子层。

    注意：``attn_update`` 的尺度是能量梯度量级（可达数十），直接加残差会让训练
    发散，因此乘一个 ``scale``，它在语义上就是能量下降的步长。
    """

    def __init__(self, config: ETConfig, scale: float = 0.1, use_value_proj: bool = False):
        super().__init__()
        self.et = EnergyTransformer(config, use_value_proj=use_value_proj)
        self.scale = scale

    def forward(self, xhat: torch.Tensor) -> torch.Tensor:
        return self.scale * self.et.attn_update(xhat)


class ConformerEncoderBlock(nn.Module):
    """pre-LN 编码器块：能量注意力 + FFN，各带残差与 dropout。"""

    def __init__(
        self,
        config: ETConfig,
        attn_scale: float = 0.1,
        expansion: int = 4,
        drop_prob: float = 0.5,
        use_value_proj: bool = False,
    ):
        super().__init__()
        self.norm1 = EnergyLayerNorm(config.D)
        self.attn = EnergyAttention(config, scale=attn_scale, use_value_proj=use_value_proj)
        self.drop1 = nn.Dropout(drop_prob)
        self.norm2 = EnergyLayerNorm(config.D)
        self.ffn = nn.Sequential(
            nn.Linear(config.D, config.D * expansion),
            nn.GELU(),
            nn.Dropout(drop_prob),
            nn.Linear(config.D * expansion, config.D),
        )
        self.drop2 = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        return x + self.drop2(self.ffn(self.norm2(x)))


class AttnConformer(nn.Module):
    """卷积 patch 前端 + ``depth`` 层能量注意力编码器 + 读出。

    “换注意力”的对照：与 EEGConformer 结构一致（pre-LN、FFN、残差、dropout），
    只把多头自注意力换成 ET 的两路能量注意力。

    Parameters
    ----------
    tokenizer : ConformerPatchTokenizer
        卷积 patch 前端。
    config : ETConfig
        能量模块配置。
    n_classes : int
        类别数。
    depth : int
        编码器层数。
    attn_scale : float
        注意力更新的缩放（语义上是能量步长）。
    head : str
        ``"flatten"`` 或 ``"mean"``。
    """

    def __init__(
        self,
        tokenizer: ConformerPatchTokenizer,
        config: ETConfig,
        n_classes: int = 2,
        depth: int = 2,
        attn_scale: float = 0.1,
        drop_prob: float = 0.5,
        head: str = "flatten",
        use_value_proj: bool = False,
    ):
        super().__init__()
        if tokenizer.dim != config.D:
            raise ValueError(
                f"tokenizer.dim={tokenizer.dim} 与 config.D={config.D} 不一致"
            )
        if head not in ("flatten", "mean"):
            raise ValueError(f"未知的 head={head!r}")
        self.tokenizer = tokenizer
        self.pos_embed = nn.Parameter(torch.zeros(1, tokenizer.num_tokens, config.D))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [
                ConformerEncoderBlock(
                    config,
                    attn_scale=attn_scale,
                    drop_prob=drop_prob,
                    use_value_proj=use_value_proj,
                )
                for _ in range(depth)
            ]
        )
        if head == "flatten":
            self.head = FlattenHead(
                tokenizer.num_tokens, config.D, n_classes, drop_prob=drop_prob
            )
        else:
            self.head = MeanHead(config.D, n_classes)

    def forward(
        self,
        x: torch.Tensor,
        n_steps: Optional[int] = None,
        return_energy: bool = False,
    ):
        """``(B, C, T)`` → ``(B, n_classes)``（``n_steps`` 仅用于接口兼容）。"""
        tokens = self.tokenizer(x) + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens)
        logits = self.head(tokens)
        if return_energy:
            return logits, torch.zeros(0, device=x.device)
        return logits

    def num_parameters(self) -> int:
        """可训练参数总数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BraindecodeConformer(nn.Module):
    """``braindecode.models.EEGConformer`` 的适配层。

    原版 ``forward`` 只接受 ``x``，而本仓库的训练引擎会传 ``n_steps`` /
    ``return_energy``；这里统一掉接口，同时暴露 ``num_parameters``。
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        x: torch.Tensor,
        n_steps: Optional[int] = None,
        return_energy: bool = False,
    ):
        logits = self.model(x)
        if return_energy:
            return logits, torch.zeros(0, device=x.device)
        return logits

    def num_parameters(self) -> int:
        """可训练参数总数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


