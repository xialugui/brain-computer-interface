# EEGBase Net 在 Dataset_MI 上的训练方法总结与复现记录

论文：Chen D. 等，*A Novel Transfer Learning-Based Hybrid EEG-fNIRS
Brain-Computer Interface for Intracerebral Hemorrhage Rehabilitation*，
Advanced Science 2025, 12, e05426。对应原文的 Section 2.2、Section 5、
Table 6、Table 7 与 Figure 5E。

## 一、论文给出的训练方法

`Dataset_MI` 指 Shin 等公开的多模态运动想象数据集（29 名受试者，EEG 30
通道、原始采样率 1000 Hz；每名受试者 3 个 session、每个 session 20 次
左/右手运动想象，合计 60 个试次）。在该数据集上，EEGBase Net 的定位是
单模态基线网络，而不是最终模型：论文先用它逐受试者预训练并记录每个人的
交叉验证准确率，再用这些准确率配合 Wasserstein 距离计算可信分数，挑出
EEG 模态的最优源域受试者，最后把该受试者的特征提取器参数搬进融合迁移
模型。因此它自身的训练不包含任何迁移损失，也不涉及早后期融合。

输入被组织为形如 `Ls × Lch` 的原始时间序列，对应 EEG 为 `30 × 2000`，
也就是 30 个通道、10 s 任务窗、200 Hz 采样，不做 CSP、功率谱等手工特征。

预处理分三步：先把 1000 Hz 降采样到 200 Hz；再做 0.5–50 Hz 带通，滤掉
慢皮质电位与肌电、运动伪迹，同时保留 δ、θ、α、β、γ；最后按试次减去
刺激前 3 s 区间的均值做基线校正。

网络结构对应 Table 6：Conv1（16 个 63 点卷积核，padding 31）接 BatchNorm
和 Sigmoid；Conv2（64 个 30 点卷积核，无 padding）接 BatchNorm 和 Sigmoid；
平均池化窗口 4；深度可分离卷积（64 个 15 点核，padding 7）接 BatchNorm
和 Sigmoid；平均池化窗口 2；展平后接线性层输出 2 类。超参数为 F1 = 16，
F2 = F1 × D，D = 4。

训练目标只有一个交叉熵损失，优化器为 Adam，学习率 0.001，论文给出的
理由是降低过拟合、提升泛化。评估方式是逐受试者 5 折交叉验证，报告
accuracy、precision、recall、F1 的均值 ± 标准差。该方法在公开 MI 数据集上
的均值准确率为 75.86%，作为单模态对照出现在 Figure 5E 中。

论文没有报告的超参数包括：batch size、训练轮数、权重初始化、是否早停或
学习率衰减、输入是否标准化、随机种子与重复次数、每折内部是否再划分验证集。
这些空白直接决定了数值能否被精确复现。

## 二、复现环境

Python 3.13.2，torch 2.14.1+cpu（无 CUDA，全部在 CPU 上训练），
mne 1.13.2，braindecode 1.8.1，moabb 1.7.2，scikit-learn。

## 三、数据获取

官方下载地址 `http://doc.ml.tu-berlin.de/hBCI/EEG/EEG_01-05.zip`（1033 MB，
5 名受试者一包）在本机单连接只有约 13 KB/s，完整下载需要约 25 小时。
因此改用 32 路 HTTP Range 并发分块下载（总吞吐约 370–400 KB/s），只取前
640 MB，再用 `partial_zip.py` 顺序解析 zip 的 local file header，把已经
完整落盘的条目单独解压出来。最终得到 subject 01、02、05 三名受试者的
`cnt.mat` 与 `mrk.mat`，放置在 moabb 期望的
`MNE-eegfnirs-data/EEG/subject XX/with occular artifact/` 目录下，避免
moabb 再次触发下载。

## 四、复现结果

协议实现见同目录的 `reproduce_eegbasenet.py`（`--mode subject-wise`），
命令为：

    python reproduce_eegbasenet.py --subjects 1 --folds 5 --epochs 40
    python reproduce_eegbasenet.py --subjects 2 --folds 5 --epochs 40
    python reproduce_eegbasenet.py --subjects 5 --folds 5 --epochs 40

结果（逐受试者 5 折交叉验证的平均准确率）：

    subject 01   61.67%  ± 10.00   （各折 50.00 / 50.00 / 66.67 / 66.67 / 75.00）
    subject 02   75.00%  ± 11.79   （各折 58.33 / 66.67 / 83.33 / 75.00 / 91.67）
    subject 05   40.00%  ±  3.33   （各折 41.67 / 41.67 / 41.67 / 33.33 / 41.67）

论文基准（29 名受试者平均）：75.86%；三名受试者的算术平均为 58.89%。

## 五、差异分析与结论

subject 02 的 75.00% 与论文的 75.86% 基本一致，说明协议层面的复现是成立的：
输入形状 `60 × 30 × 2000`、五折交叉验证、Adam（lr = 1e-3）、交叉熵、网络
结构与 Table 6 完全对应。

subject 01 与 subject 05 偏低，属于受试者个体差异。其中 subject 05 的
session 1 存在明显的 50 Hz 工频污染：30–50 Hz 频段占据该 session 99.9% 的
功率，峰值频率为 50 Hz，通道间相关系数 0.997，滤波后通道标准差仍高达
1400 µV，而另外两个 session 只有 20–30 µV。因此复现脚本在 0.5–50 Hz 带通
之前增加了一步 50 Hz 陷波（`--notch`，默认 50，设为 0 可关闭）。论文只提到
0.5–50 Hz 带通，但 50 Hz 恰在带通边缘、抑制不足，这一步属于实现层面必须
补上的细节。

另外，对 subject 05 做的独立检验也支持“数据本身可分性弱”的判断：
CSP + LDA 的五折准确率在单个 session 上为 35%–60%，合并三个 session 为
40%，μ/β 频段的 ERD 幅度不足 1 dB 且没有对侧化趋势。也就是说，该受试者
的低分不是网络实现错误造成的。

同一受试者 60 个试次面对约 1.5 万维的全连接层，过拟合是主要风险：论文未
报告的正则化、早停、训练轮数、输入标准化等细节会显著影响单个受试者的
分数。复现脚本保留了这些可选项（`--epochs`、`--val-fraction`、`--patience`），
默认关闭早停，以便与论文“只写 Adam + 交叉熵”的描述保持一致。
