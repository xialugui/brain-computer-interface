import torch
from torch import nn


class _SeparableConv1d(nn.Module):
    """深度可分离一维卷积：逐通道卷积（depthwise）加 1x1 逐点卷积（pointwise）。

    对应表中 Conv3 的「SeprateConv1D」（原表拼写如此，即 separable conv）。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int = 0,
    ):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class EEGBaseNet(nn.Module):
    """EEGBase Net：用于 EEG 分类的轻量一维卷积网络。

    结构对应原始表格（输入 30*2000，即 30 通道 × 2000 采样点）：

    ==========  ====================  =====================  ===========  ============
    层          操作                   卷积核 / 池化窗口       激活          输出
    ==========  ====================  =====================  ===========  ============
    Conv1       Conv1D + BatchNorm     F1 * 63，padding 31     Sigmoid       F1 * 2000
    Conv2       Conv1D + BatchNorm     F2 * 30                 Sigmoid       F2 * 1971
    Pooling1    AvgPooling             4                       —             F2 * 492
    Conv3       可分离 Conv1D + BN       F2 * 15，padding 7      Sigmoid       F2 * 492
    Pooling2    AvgPooling             2                       —             F2 * 246
    Flatten     —                      —                       —             F2 * 246
    Classifier  Linear                 F2 * 246 -> n_classes   —             n_classes
    ==========  ====================  =====================  ===========  ============

    其中 ``F1`` 由参数 ``f1`` 指定，``F2 = F1 * d``。

    Parameters
    ----------
    f1 : int
        第一个卷积层的滤波器个数。
    d : int
        通道扩展倍数，``f2 = f1 * d``。
    n_classes : int
        分类类别数，对应表中最终的 2。
    in_channels : int
        输入通道数，对应表中 30。
    input_window_samples : int
        输入时间长度，对应表中 2000；改变它时全连接层的输入维度会自动重算。
    """

    def __init__(
        self,
        f1: int = 16,
        d: int = 4,
        n_classes: int = 2,
        in_channels: int = 30,
        input_window_samples: int = 2000,
    ):
        super().__init__()
        self.f2 = f1 * d

        # Conv1：卷积核 63、padding 31，时间长度保持不变（2000 -> 2000）
        self.conv1 = nn.Conv1d(in_channels, f1, kernel_size=63, padding=31)
        self.batch_norm1 = nn.BatchNorm1d(num_features=f1)

        # Conv2：无 padding，时间长度减少 kernel_size - 1（2000 -> 1971）
        self.conv2 = nn.Conv1d(f1, self.f2, kernel_size=30)
        self.batch_norm2 = nn.BatchNorm1d(self.f2)

        # Pooling1：窗口 4，步长等于窗口长度，向下取整（1971 -> 492）
        self.pooling1 = nn.AvgPool1d(kernel_size=4)

        # Conv3：可分离卷积，卷积核 15、padding 7，时间长度保持不变（492 -> 492）
        self.conv3 = _SeparableConv1d(self.f2, self.f2, kernel_size=15, padding=7)
        self.batch_norm3 = nn.BatchNorm1d(self.f2)

        # Pooling2：窗口 2，步长等于窗口长度（492 -> 246）
        self.pooling2 = nn.AvgPool1d(kernel_size=2)

        self.activation = nn.Sigmoid()

        n_features = self.f2 * self._features_length(input_window_samples)
        self.classifier = nn.Linear(n_features, n_classes)

    @staticmethod
    def _features_length(n_times: int) -> int:
        """按卷积与池化的输出公式推算 Flatten 之后的时间维度长度。"""
        n_times = n_times + 2 * 31 - 63 + 1  # Conv1，等价于长度不变
        n_times = n_times - 30 + 1  # Conv2
        n_times = (n_times - 4) // 4 + 1  # Pooling1
        n_times = n_times + 2 * 7 - 15 + 1  # Conv3，等价于长度不变
        n_times = (n_times - 2) // 2 + 1  # Pooling2
        return n_times

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """特征提取器（Conv1–Conv3 + BatchNorm + 两个池化）。

        返回形状 ``(batch, f2, n_times)`` 的卷积特征图，供分类头使用；
        迁移学习时可在此基础上做分布对齐（Deep CORAL / DCCA）。

        Parameters
        ----------
        x : torch.Tensor
            形状为 ``(batch, in_channels, n_times)`` 的输入。

        Returns
        -------
        torch.Tensor
            形状为 ``(batch, f2, n_times)`` 的特征图。
        """
        x = self.activation(self.batch_norm1(self.conv1(x)))
        x = self.activation(self.batch_norm2(self.conv2(x)))
        x = self.pooling1(x)
        x = self.activation(self.batch_norm3(self.conv3(x)))
        return self.pooling2(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Parameters
        ----------
        x : torch.Tensor
            形状为 ``(batch, in_channels, n_times)``，例如 ``(batch, 30, 2000)``。

        Returns
        -------
        torch.Tensor
            形状为 ``(batch, n_classes)`` 的分类输出。
        """
        x = torch.flatten(self.features(x), start_dim=1)
        return self.classifier(x)
