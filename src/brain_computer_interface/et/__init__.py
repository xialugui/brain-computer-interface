"""Energy Transformer（ET）在 EEG 运动想象分类上的探索。

模块划分：

* :mod:`config`：``ETConfig``，能量模块的维度与逆温度；
* :mod:`layernorm`：``EnergyLayerNorm``，标量 ``gamma`` 的 LayerNorm；
* :mod:`energy`：``EnergyTransformer``，注意力能量 + Hopfield 记忆能量及其负梯度；
* :mod:`dynamics`：``EnergyDynamics``，``T`` 步能量下降的公共实现；
* :mod:`tokenizer`：三种 EEG tokenization（通道×时间块 / 纯通道 / 头皮地形图）；
* :mod:`conformer`：EEGConformer 风格的卷积 patch 前端与能量注意力编码器；
* :mod:`model`：``EEGEnergyTransformer``，嵌入 + ``CLS`` + 能量下降 + 线性读出；
* :mod:`models`：模型注册表（``linear-probe`` / ``et-*`` / ``conformer*``）；
* :mod:`data`：``Shin2017A`` / ``BNCI2014_001`` 的本地定位与试次缓存；
* :mod:`validate_bciiv2a`：BCI IV-2a 的文件完整性、标签方向、模型接口与 4 类指标校验；
* :mod:`runtime`：设备解析（GPU/CPU）、种子、显存上限、确定性；
* :mod:`engine`：折划分、训练循环、预测、指标、能量轨迹；
* :mod:`energy_check`：能量单调下降与解析梯度的自检脚本；
* :mod:`gpu_check`：GPU 可用性、CPU/GPU 数值一致性与吞吐自检；
* :mod:`compare_tokenizers`：第一阶段的三方案对比实验；
* :mod:`benchmark`：29 名受试者 × 被试内 5 折 × 模型 zoo 的基准实验；
* :mod:`original`：按 EEGConformer 官方脚本口径复现 BCI IV-2a（session T → E hold-out）；
* :mod:`report`：从记录生成表格、图表与 ``REPORT.md``。

参考：教程 https://tutorial.amemory.net/tutorial/energy_transformer.html 与论文
Hoover et al., "Energy Transformer", NeurIPS 2023（arXiv:2302.07253）。
"""

from brain_computer_interface.et.config import ETConfig, eeg_et_config
from brain_computer_interface.et.energy import EnergyTransformer
from brain_computer_interface.et.layernorm import EnergyLayerNorm
from brain_computer_interface.et.model import EEGEnergyTransformer
from brain_computer_interface.et.tokenizer import (
    BaseTokenizer,
    ChannelTimeTokenizer,
    ChannelTokenizer,
    TopoMapTokenizer,
    build_tokenizer,
)

__all__ = [
    "ETConfig",
    "eeg_et_config",
    "EnergyTransformer",
    "EnergyLayerNorm",
    "EEGEnergyTransformer",
    "BaseTokenizer",
    "ChannelTimeTokenizer",
    "ChannelTokenizer",
    "TopoMapTokenizer",
    "build_tokenizer",
]

