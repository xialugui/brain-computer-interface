"""模型注册表：把 ET 的三种 tokenization 与 Conformer 系列统一到同一接口。

所有模型都满足训练引擎的约定：

* ``forward(x, n_steps=None, return_energy=False)``，``x`` 形状 ``(B, C, T)``；
* 返回 ``logits``，或在 ``return_energy=True`` 时返回 ``(logits, energy_curve)``；
* ``num_parameters()`` 返回可训练参数数。

命名与用途：

========================  ==========================================  ==================
name                      结构                                        用途
========================  ==========================================  ==================
``linear-probe``          头皮地形图 token + 均值池化线性层              null 基线
``et-b``                  纯通道 token + ET                           上一阶段方案
``et-c``                  头皮地形图 token + CLS + ET                  上一阶段方案
``et-a``                  通道×时间块 token + CLS + ET                 细粒度对照
``et-c-pool``             同 ``et-c``，但均值池化读出                    读出对照
``conformer``             braindecode ``EEGConformer`` 原版            外部强基线
``conformer-light``       同上的轻量版（2 层、更大池化步长）             容量对照
``et-conformer``          卷积 patch 前端 + ET 动力学 + 均值读出         主推
``et-conformer-flat``     同上 + EEGConformer 的 flatten 头            读出容量对照
``attn-conformer``        卷积 patch 前端 + 能量注意力编码器 + flatten   注意力形式对照
========================  ==========================================  ==================
"""

from dataclasses import dataclass
from typing import Sequence

from torch import nn

from brain_computer_interface.et.config import ETConfig
from brain_computer_interface.et.conformer import (
    AttnConformer,
    BraindecodeConformer,
    ConformerPatchTokenizer,
    ETConformerFlat,
)
from brain_computer_interface.et.model import EEGEnergyTransformer
from brain_computer_interface.et.tokenizer import build_tokenizer


@dataclass(frozen=True)
class ModelSpec:
    """模型的静态元信息，用于报告表格与日志。"""

    name: str
    family: str
    description: str
    has_energy_steps: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "linear-probe": ModelSpec(
        "linear-probe", "baseline", "topographic tokens + mean-pool linear head", False
    ),
    "et-b": ModelSpec("et-b", "et", "channel tokens + ET (CLS readout)", True),
    "et-c": ModelSpec("et-c", "et", "topographic patch tokens + ET (CLS readout)", True),
    "et-a": ModelSpec("et-a", "et", "channel x 1s tokens + ET (CLS readout)", True),
    "et-c-pool": ModelSpec(
        "et-c-pool", "et", "topographic patch tokens + ET (mean readout)", True
    ),
    "conformer": ModelSpec(
        "conformer", "conformer", "braindecode EEGConformer (6 layers, 10 heads)", False
    ),
    "conformer-light": ModelSpec(
        "conformer-light", "conformer", "EEGConformer with 2 layers, stride 25", False
    ),
    "et-conformer": ModelSpec(
        "et-conformer", "hybrid", "conv patch stem + ET dynamics + mean head", True
    ),
    "et-conformer-flat": ModelSpec(
        "et-conformer-flat",
        "hybrid",
        "conv patch stem + ET dynamics + flatten head",
        True,
    ),
    "attn-conformer": ModelSpec(
        "attn-conformer",
        "hybrid",
        "conv patch stem + energy-attention encoder + flatten head",
        False,
    ),
}

MODEL_NAMES = tuple(MODEL_SPECS)


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(
    name: str,
    ch_names: Sequence[str],
    n_times: int,
    n_classes: int = 2,
    *,
    dim: int = 16,
    heads: int = 2,
    head_dim: int = 8,
    memory: int = 32,
    n_steps: int = 8,
    step_size: float = 0.1,
    use_value_proj: bool = False,
    update_mode: str = "autograd",
    prevent_self_attention: bool = True,
    samples_per_second: float = 200.0,
    conformer_dim: int = 40,
    conformer_filters: int = 40,
    conformer_filter_length: int = 25,
    conformer_pool_length: int = 75,
    conformer_pool_stride: int = 15,
    conformer_depth: int = 2,
    drop_prob: float = 0.5,
    conformer_layers: int = 6,
    conformer_heads: int = 10,
) -> nn.Module:
    """按名称构造模型。

    Parameters
    ----------
    name : str
        ``MODEL_NAMES`` 之一。
    ch_names : Sequence[str]
        通道名，用于构造 tokenizer（地形图需要电极坐标）。
    n_times : int
        时间长度（``Shin2017A`` 为 2000，``BNCI2014_001`` 为 1000）。
    n_classes : int
        类别数。
    dim, heads, head_dim, memory
        ET tokenization 系列的维度配置（``D/H/Y/M``）。
    n_steps, step_size, use_value_proj, update_mode
        能量下降的配置。
    samples_per_second : float
        采样率，决定方案 A/C 里“1 s 块”的采样点数（``Shin2017A`` 200、
        ``BNCI2014_001`` 250），因此 token 数随采样率自适应。
    conformer_* / drop_prob
        Conformer 系列的卷积前端、层数与 dropout 配置。
    """
    if name not in MODEL_SPECS:
        raise ValueError(f"未知模型 {name!r}，可选：{', '.join(MODEL_NAMES)}")

    ch_names = list(ch_names)
    n_chans = len(ch_names)
    block_samples = int(round(samples_per_second))

    if name == "linear-probe":
        tokenizer = build_tokenizer(
            "c",
            ch_names,
            n_times=n_times,
            dim=dim,
            block_samples=block_samples,
            frame_samples=block_samples,
        )
        return EEGEnergyTransformer(
            tokenizer,
            config=ETConfig(
                D=dim,
                H=heads,
                Y=head_dim,
                M=memory,
                prevent_self_attention=prevent_self_attention,
            ),
            n_classes=n_classes,
            n_steps=0,
            step_size=step_size,
            update_mode=update_mode,
            readout="mean",
        )

    if name in ("et-a", "et-b", "et-c", "et-c-pool"):
        scheme = {"et-a": "a", "et-b": "b", "et-c": "c", "et-c-pool": "c"}[name]
        tokenizer = build_tokenizer(
            scheme,
            ch_names,
            n_times=n_times,
            dim=dim,
            block_samples=block_samples,
            frame_samples=block_samples,
        )
        return EEGEnergyTransformer(
            tokenizer,
            config=ETConfig(
                D=dim,
                H=heads,
                Y=head_dim,
                M=memory,
                prevent_self_attention=prevent_self_attention,
            ),
            n_classes=n_classes,
            n_steps=n_steps,
            step_size=step_size,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
            readout="mean" if name == "et-c-pool" else "cls",
        )

    if name in ("conformer", "conformer-light"):
        from braindecode.models import EEGConformer

        light = name == "conformer-light"
        model = EEGConformer(
            n_outputs=n_classes,
            n_chans=n_chans,
            n_times=n_times,
            n_filters_time=conformer_filters,
            filter_time_length=conformer_filter_length,
            pool_time_length=conformer_pool_length,
            pool_time_stride=(
                max(conformer_pool_stride, 25) if light else conformer_pool_stride
            ),
            drop_prob=drop_prob,
            num_layers=2 if light else conformer_layers,
            num_heads=conformer_heads,
            att_drop_prob=drop_prob,
        )
        return BraindecodeConformer(model)

    # 以下三个模型共用卷积 patch 前端
    stem = ConformerPatchTokenizer(
        n_chans=n_chans,
        n_times=n_times,
        n_filters=conformer_filters,
        filter_length=conformer_filter_length,
        pool_length=conformer_pool_length,
        pool_stride=conformer_pool_stride,
        drop_prob=drop_prob,
        dim=conformer_dim,
    )
    config = ETConfig(
        D=conformer_dim,
        H=5,
        Y=max(conformer_dim // 5, 1),
        M=conformer_dim * 4,
        prevent_self_attention=prevent_self_attention,
    )

    if name in ("et-conformer", "et-conformer-flat"):
        return ETConformerFlat(
            stem,
            config=config,
            n_classes=n_classes,
            n_steps=n_steps,
            step_size=step_size,
            use_value_proj=use_value_proj,
            update_mode=update_mode,
            head="mean" if name == "et-conformer" else "flatten",
            drop_prob=drop_prob,
        )

    return AttnConformer(
        stem,
        config=config,
        n_classes=n_classes,
        depth=conformer_depth,
        attn_scale=step_size,
        drop_prob=drop_prob,
        head="flatten",
        use_value_proj=use_value_proj,
    )


def describe(name: str) -> dict:
    """返回给报告用的元信息字典。"""
    spec = MODEL_SPECS[name]
    return {
        "name": spec.name,
        "family": spec.family,
        "description": spec.description,
        "has_energy_steps": spec.has_energy_steps,
    }

