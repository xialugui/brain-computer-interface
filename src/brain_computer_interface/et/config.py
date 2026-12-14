"""Energy Transformer（ET）的超参数配置。

对应教程 https://tutorial.amemory.net/tutorial/energy_transformer.html 的
``ETConfig``，以及论文 Hoover et al., "Energy Transformer",
NeurIPS 2023（arXiv:2302.07253）。

与教程的唯一区别是用 PyTorch 的 ``dataclass`` 代替 equinox 的模块，字段名与
默认值保持一致，方便对照阅读。
"""

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class ETConfig:
    """ET 核心（注意力能量 + Hopfield 记忆能量）的维度与温度。

    Parameters
    ----------
    D : int
        token 维度，即 ``xhat`` 的最后一维。
    H : int
        注意力头数。
    Y : int
        每个头的维度（教程里的 ``head_dim``）。
    M : int
        Hopfield 记忆矩阵 ``Xi`` 的行数，即“存储的模式数”。
    beta : float | None
        注意力能量的逆温度。缺省用 ``1 / sqrt(Y)``，与论文一致。
    prevent_self_attention : bool
        是否在注意力能量里排除 ``B = C`` 的自项（教程默认排除）。
    """

    D: int = 64
    H: int = 4
    Y: int = 16
    M: int = 128
    beta: Optional[float] = None
    prevent_self_attention: bool = True

    def get_beta(self) -> float:
        """返回实际使用的逆温度 ``beta``。"""
        return self.beta if self.beta is not None else float(self.Y) ** -0.5

    def as_dict(self) -> dict:
        """把配置导出成可写入 JSON 的字典。"""
        return asdict(self)


# 三个预置规模，对应教程里的 small/medium/full；EEG 上默认用 ``eeg_et_config``。
small_et_config = ETConfig(D=12, H=2, Y=6, M=24)
medium_et_config = ETConfig(D=128, H=4, Y=32, M=256)
full_et_config = ETConfig(D=768, H=12, Y=64, M=3072)
# EEG 运动想象的默认配置：参数量约 1.6 万，适合每被试几十次试次的规模。
eeg_et_config = ETConfig(D=64, H=4, Y=16, M=128)
