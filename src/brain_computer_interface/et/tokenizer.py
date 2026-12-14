"""EEG 的三种 tokenization：把 ``(B, C, T)`` 的试次变成 ET 的 token 集合。

三种方案共用同一个 ET 核心，区别只在“token 代表什么”：

* ``ChannelTimeTokenizer``（方案 A）：每个 (通道, 1 s 时间块) 一个 token，
  token 数最多，时间与空间结构都保留；
* ``ChannelTokenizer``（方案 B）：每个通道一个 token（时间维被压掉），最接近
  论文里图分类的设定；
* ``TopoMapTokenizer``（方案 C）：先把通道插值成头皮地形图，再按图像 patch
  切 token，最接近教程的 image-ET，``Xi`` 可以直接画回头皮。
"""

from typing import Iterable, Sequence

import numpy as np
import torch
from einops import rearrange
from torch import nn

DEFAULT_GRID = 8
DEFAULT_SIGMA = 0.35


def topographic_projection(
    ch_names: Sequence[str], grid: int = DEFAULT_GRID, sigma: float = DEFAULT_SIGMA
) -> np.ndarray:
    """用反距离（高斯核）权重把通道插值到 ``grid × grid`` 的头皮网格。

    Parameters
    ----------
    ch_names : Sequence[str]
        电极名，需能在 MNE 的 ``standard_1005`` 蒙版里查到。
    grid : int
        网格边长，``8`` 表示 8×8 = 64 个像素。
    sigma : float
        高斯核宽度，坐标归一化到 ``[-1, 1]`` 之后的无量纲量。

    Returns
    -------
    numpy.ndarray
        形状 ``(grid * grid, len(ch_names))``，每列和为 1，可直接右乘 ``(C, T)``。
    """
    import warnings

    from loguru import logger
    from mne.channels import make_standard_montage

    with warnings.catch_warnings():
        # MNE 1.14 起推荐 colin27_1005，这里保持与 moabb 读取数据时用的蒙版一致
        warnings.simplefilter("ignore", FutureWarning)
        montage = make_standard_montage("standard_1005")
    ch_pos = montage.get_positions()["ch_pos"]

    xy = []
    for name in ch_names:
        if name not in ch_pos:
            logger.warning(f"标准蒙版里找不到电极 {name}，该通道在地形图中权重置零")
            xy.append([np.nan, np.nan])
        else:
            xy.append([ch_pos[name][0], ch_pos[name][1]])
    xy = np.asarray(xy, dtype=float)

    finite = np.isfinite(xy).all(axis=1)
    if not finite.all():
        xy[~finite] = np.nanmean(xy[finite], axis=0)
    xy = xy - xy.mean(axis=0)
    scale = np.abs(xy).max()
    xy = xy / (scale if scale > 0 else 1.0)

    ticks = np.linspace(-1.0, 1.0, grid)
    gx, gy = np.meshgrid(ticks, ticks)
    pixels = np.stack([gx.ravel(), gy.ravel()], axis=1)

    weights = np.empty((grid * grid, len(ch_names)), dtype=np.float64)
    for i, pixel in enumerate(pixels):
        d2 = ((xy - pixel) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2.0 * sigma**2))
        total = w.sum()
        weights[i] = w / total if total > 0 else 1.0 / len(ch_names)
    return weights.astype(np.float32)


class BaseTokenizer(nn.Module):
    """tokenizer 的公共接口：``forward((B, C, T)) -> (B, N, D)``。"""

    num_tokens: int
    dim: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - 接口
        raise NotImplementedError

    def extra_repr(self) -> str:
        return f"num_tokens={self.num_tokens}, dim={self.dim}"


class ChannelTimeTokenizer(BaseTokenizer):
    """方案 A：每个 (通道, 时间块) 一个 token，共 ``C × (T / block)`` 个。

    Parameters
    ----------
    n_chans, n_times : int
        输入形状 ``(B, n_chans, n_times)``。
    block_samples : int
        时间块长度（采样点）。默认 200 点，即 200 Hz 下的 1 s。
    dim : int
        输出的 token 维度 ``D``。
    """

    def __init__(
        self,
        n_chans: int = 30,
        n_times: int = 2000,
        block_samples: int = 200,
        dim: int = 64,
    ):
        super().__init__()
        if n_times % block_samples:
            raise ValueError(
                f"n_times={n_times} 不能被 block_samples={block_samples} 整除"
            )
        self.block_samples = block_samples
        self.n_blocks = n_times // block_samples
        self.dim = dim
        self.num_tokens = n_chans * self.n_blocks
        # 所有 token 共享同一个线性投影，参数量与通道数无关
        self.embed = nn.Linear(block_samples, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = rearrange(x, "b c (nb t) -> b (c nb) t", t=self.block_samples)
        return self.embed(blocks)


class ChannelTokenizer(BaseTokenizer):
    """方案 B：每个通道一个 token，共 ``C`` 个。

    先用逐通道（depthwise）卷积压缩时间维，再全局平均池化，最后投影到 ``D``。
    这条路径不引入通道间混合，通道之间的关系完全交给 ET 的注意力能量。

    Parameters
    ----------
    n_chans, n_times : int
        输入形状 ``(B, n_chans, n_times)``。
    dim : int
        输出的 token 维度 ``D``。
    kernel, stride, pool : int
        时间维压缩的卷积核、步长与平均池化窗口。
    """

    def __init__(
        self,
        n_chans: int = 30,
        n_times: int = 2000,
        dim: int = 64,
        kernel: int = 25,
        stride: int = 10,
        pool: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.num_tokens = n_chans
        self.depthwise = nn.Conv1d(
            n_chans, n_chans, kernel_size=kernel, stride=stride, groups=n_chans
        )
        self.pool = nn.AvgPool1d(pool)
        steps = (n_times - kernel) // stride + 1
        n_feat = max(steps // pool, 1)
        self.embed = nn.Linear(n_feat, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.pool(torch.relu(self.depthwise(x)))  # (B, C, F)
        return self.embed(hidden)


class TopoMapTokenizer(BaseTokenizer):
    """方案 C：通道插值成头皮地形图，再按 2D patch 切 token。

    每个 1 s 帧给出两张地形图（帧内均值与帧内标准差，后者携带 ERD/ERS 的
    能量信息），按 ``patch × patch`` 切块后拼接成 token。``Xi`` 因此可以解码
    回“头皮上的一块模式”，可解释性最好。

    Parameters
    ----------
    ch_names : Sequence[str]
        电极名，用于查 MNE ``standard_1005`` 坐标。
    n_times : int
        输入时间长度（采样点）。
    dim : int
        输出的 token 维度 ``D``。
    grid, patch : int
        头皮网格边长与 patch 边长，必须满足 ``grid % patch == 0``。
    frame_samples : int
        一帧包含的采样点数，默认 200 点（200 Hz 下的 1 s）。
    sigma : float
        通道→像素的高斯插值宽度。
    """

    def __init__(
        self,
        ch_names: Sequence[str],
        n_times: int = 2000,
        dim: int = 64,
        grid: int = DEFAULT_GRID,
        patch: int = 4,
        frame_samples: int = 200,
        sigma: float = DEFAULT_SIGMA,
    ):
        super().__init__()
        if grid % patch:
            raise ValueError(f"grid={grid} 必须能被 patch={patch} 整除")
        if n_times % frame_samples:
            raise ValueError(
                f"n_times={n_times} 不能被 frame_samples={frame_samples} 整除"
            )
        self.grid = grid
        self.patch = patch
        self.frame_samples = frame_samples
        self.n_frames = n_times // frame_samples
        self.patches_per_frame = (grid // patch) ** 2
        self.num_tokens = self.n_frames * self.patches_per_frame
        self.dim = dim
        self.register_buffer(
            "topo",
            torch.from_numpy(topographic_projection(ch_names, grid=grid, sigma=sigma)),
        )
        # 每个 patch 输入「均值地形图 + 标准差地形图」共 2 * patch^2 个值
        self.embed = nn.Linear(2 * patch * patch, dim)

    def _patchify(self, maps: torch.Tensor) -> torch.Tensor:
        """``(B, F, C)`` 的通道帧 → ``(B, F * P, patch * patch)`` 的 patch 特征。"""
        pixels = rearrange(
            maps @ self.topo.T, "b f (gh gw) -> b f gh gw", gh=self.grid
        )
        return rearrange(
            pixels,
            "b f (ph p) (pw q) -> b (f ph pw) (p q)",
            p=self.patch,
            q=self.patch,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = rearrange(x, "b c (f t) -> b f c t", t=self.frame_samples)
        features = torch.cat(
            [self._patchify(frames.mean(dim=-1)), self._patchify(frames.std(dim=-1))],
            dim=-1,
        )
        return self.embed(features)


def build_tokenizer(
    scheme: str,
    ch_names: Iterable[str],
    n_times: int = 2000,
    dim: int = 64,
    block_samples: int = 200,
    grid: int = DEFAULT_GRID,
    patch: int = 4,
    frame_samples: int = 200,
) -> BaseTokenizer:
    """按方案名 ``"a"`` / ``"b"`` / ``"c"`` 构造对应的 tokenizer。"""
    scheme = scheme.lower()
    ch_names = list(ch_names)
    n_chans = len(ch_names)
    if scheme == "a":
        return ChannelTimeTokenizer(
            n_chans=n_chans,
            n_times=n_times,
            block_samples=block_samples,
            dim=dim,
        )
    if scheme == "b":
        return ChannelTokenizer(n_chans=n_chans, n_times=n_times, dim=dim)
    if scheme == "c":
        return TopoMapTokenizer(
            ch_names=ch_names,
            n_times=n_times,
            dim=dim,
            grid=grid,
            patch=patch,
            frame_samples=frame_samples,
        )
    raise ValueError(f"未知的方案名 {scheme!r}，应为 'a'、'b' 或 'c'")

