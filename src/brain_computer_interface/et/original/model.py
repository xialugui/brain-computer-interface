"""EEGConformer 的逐层复刻（注意力缩放与官方脚本一致）。

braindecode 的 ``EEGConformer`` 与官方 ``conformer.py`` 结构一致，唯一的行为差异在
注意力：braindecode 用 ``F.scaled_dot_product_attention``（缩放 ``1/sqrt(head_dim)``，
本配置下 head_dim=4 → 1/2），官方脚本用 ``1/sqrt(emb_size)``（1/sqrt(40) ≈ 0.158）。
本模块按官方写法实现，作为 ``--backend official`` 的对照；卷积前端、4× FFN、pre-LN、
flatten 头与官方逐层相同。

官方 ``ClassificationHead`` 里还有一个未被 ``forward`` 使用的均值池化分支
（``clshead``），这里不实现，因此参数量比官方略少约 244 个，前向完全等价。
"""

import torch
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor, nn

from brain_computer_interface.et.class_memory import build_class_memory
from brain_computer_interface.et.config import ETConfig
from brain_computer_interface.et.conformer import ConformerPatchTokenizer
from brain_computer_interface.et.dynamics import EnergyDynamics


class PatchEmbedding(nn.Module):
    """卷积 patch 前端：时域卷积 → 空间卷积 → BN/ELU → 池化 → 1×1 投影。"""

    def __init__(self, n_chans: int = 22, emb_size: int = 40):
        super().__init__()
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e 1 s -> b s e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        """``(B, 1, C, T)`` → ``(B, n_tokens, emb_size)``。"""
        return self.projection(self.shallownet(x))


class MultiHeadAttention(nn.Module):
    """官方写法：``softmax(QK^T / sqrt(emb_size))``。"""

    def __init__(self, emb_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor) -> Tensor:
        queries = rearrange(
            self.queries(x), "b n (h d) -> b h n d", h=self.num_heads
        )
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        scaling = self.emb_size ** 0.5
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class ResidualAdd(nn.Module):
    """残差连接：``x + fn(x)``。"""

    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fn(x)


class FeedForwardBlock(nn.Sequential):
    """两层 FFN，隐藏维为 ``expansion * emb_size``（官方 4×）。"""

    def __init__(self, emb_size: int, expansion: int = 4, drop_p: float = 0.5):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    """pre-LN 编码器块：LayerNorm → 注意力 → Dropout → 残差，FFN 同理。"""

    def __init__(
        self,
        emb_size: int,
        num_heads: int = 10,
        drop_p: float = 0.5,
        forward_expansion: int = 4,
    ):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=drop_p),
                    nn.Dropout(drop_p),
                )
            ),
        )


class ClassificationHead(nn.Sequential):
    """官方 flatten 头：``2440 → 256 → 32 → n_classes``。"""

    def __init__(self, num_tokens: int, emb_size: int, n_classes: int = 4):
        super().__init__(
            nn.Flatten(),
            nn.Linear(num_tokens * emb_size, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )


class OfficialConformer(nn.Module):
    """官方 EEGConformer：卷积前端 + 6 层 Transformer + flatten 头。"""

    def __init__(
        self,
        n_chans: int = 22,
        n_times: int = 1000,
        n_classes: int = 4,
        emb_size: int = 40,
        depth: int = 6,
        num_heads: int = 10,
    ):
        super().__init__()
        self.patch_embedding = PatchEmbedding(n_chans=n_chans, emb_size=emb_size)
        # 与官方 ``s((Pos+500):(Pos+1499),:)`` 相同：976 → (976-75)/15+1 = 61
        num_tokens = (n_times - 25 + 1 - 75) // 15 + 1
        self.num_tokens = num_tokens
        self.transformer = nn.Sequential(
            *[
                TransformerEncoderBlock(emb_size, num_heads=num_heads, drop_p=0.5)
                for _ in range(depth)
            ]
        )
        self.head = ClassificationHead(num_tokens, emb_size, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, C, T)`` → ``(B, n_classes)``。"""
        tokens = self.patch_embedding(x.unsqueeze(1))
        tokens = self.transformer(tokens)
        return self.head(tokens)

    def num_parameters(self) -> int:
        """可训练参数总数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class _ETRefiner(EnergyDynamics):
    """把 ``T`` 步能量下降包装成可插入的 token 精炼层。"""

    def forward(self, tokens: Tensor) -> Tensor:
        out, _ = self.energy_steps(tokens, self.n_steps)
        return out


class HybridETConformer(nn.Module):
    """卷积前端 + ``depth`` 层标准 Transformer + ``T`` 步 ET 精炼 + 原版读出。

    这是 ET-Conformer 的混合变体：普通自注意力先把 token 变得可分，ET 的能量
    动力学在其上做 ``T`` 步精炼；``depth=0`` 时退化为纯 ET。除 ``depth`` 层
    Transformer 外，数据/增广/训练配方与官方 EEGConformer 完全一致。
    """

    def __init__(
        self,
        n_chans: int = 22,
        n_times: int = 1000,
        n_classes: int = 4,
        emb_size: int = 40,
        depth: int = 1,
        num_heads: int = 10,
        n_steps: int = 8,
        step_size: float = 0.02,
        et_heads: int = 5,
        et_head_dim: int = 8,
        et_memory: int = 160,
        use_value_proj: bool = False,
        update_mode: str = "analytic",
        drop_prob: float = 0.5,
        fusion: str = "serial",
        learnable_step: bool = False,
        class_memory: str = "none",
        class_memory_size: int = 1,
        class_memory_lambda: float = 0.1,
        class_memory_tau: float = 1.0,
    ):
        super().__init__()
        if fusion not in ("serial", "parallel"):
            raise ValueError(f"未知 fusion={fusion!r}，可选 serial/parallel")
        self.fusion = fusion
        self.et_enabled = True
        self.tokenizer = ConformerPatchTokenizer(
            n_chans=n_chans,
            n_times=n_times,
            n_filters=emb_size,
            filter_length=25,
            pool_length=75,
            pool_stride=15,
            drop_prob=drop_prob,
            dim=emb_size,
        )
        num_tokens = self.tokenizer.num_tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, emb_size))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.transformer = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    emb_size, num_heads=num_heads, drop_p=0.5
                )
                for _ in range(depth)
            ]
        )
        config = ETConfig(D=emb_size, H=et_heads, Y=et_head_dim, M=et_memory)
        self.et = _ETRefiner(
            config=config,
            n_steps=n_steps,
            step_size=step_size,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
            learnable_step=learnable_step,
        )
        self.head = ClassificationHead(num_tokens, emb_size, n_classes)
        self.class_memory = build_class_memory(
            class_memory,
            n_classes=n_classes,
            n_memories=class_memory_size,
            dim=emb_size,
        )
        self.class_lambda = (
            nn.Parameter(torch.tensor(float(class_memory_lambda)))
            if self.class_memory is not None
            else None
        )
        self.class_tau = float(class_memory_tau)
        self.et_gate = (
            nn.Parameter(torch.zeros(1)) if fusion == "parallel" else None
        )

    def set_et_enabled(self, enabled: bool) -> None:
        """课程式训练用：在前若干 epoch 关闭 ET（等价于纯 Transformer）。"""
        self.et_enabled = bool(enabled)

    def encode(self, x: Tensor) -> Tensor:
        """返回 ET/融合后的 token，形状 ``(B, N, D)``。"""
        tokens = self.tokenizer(x) + self.pos_embed
        hidden = self.transformer(tokens)
        if not self.et_enabled:
            return hidden
        if self.fusion == "parallel":
            return hidden + self.et_gate * self.et(hidden)
        return self.et(hidden)

    def _logits(self, tokens: Tensor) -> Tensor:
        """读出；启用类记忆时加上 ``lambda * s_c`` 原型项。"""
        logits = self.head(tokens)
        if self.class_memory is not None:
            logits = logits + self.class_lambda * self.class_memory.scores(tokens)
        return logits

    def forward(self, x: Tensor) -> Tensor:
        """``(B, C, T)`` → ``(B, n_classes)``。"""
        return self._logits(self.encode(x))

    def forward_with_aux(self, x: Tensor) -> tuple[Tensor, Tensor]:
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
