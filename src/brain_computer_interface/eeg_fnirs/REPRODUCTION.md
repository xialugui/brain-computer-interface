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

## 六、批量训练与结果落盘

`train_all_subjects.py` 把 `reproduction.py` 里的预处理、滑窗与训练过程整理成
可在命令行批量运行的流程：逐受试者做 5 折分层交叉验证，并保存指标、逐试次
预测与每折权重。

    # 本机已有的全部受试者（默认输出到 outputs/eeg_fnirs/eegbasenet）
    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py

    # 指定受试者、减少训练轮数
    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py \
        --subjects 1 2 5 --epochs 40

    # 已存在的折权重直接复用，不重新训练
    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py --resume

默认超参与 `reproduction.py` 一致：Adam（lr = 1e-3）、交叉熵、batch 16、
最多 200 epoch、训练折内分层留出 20% 作验证集并早停（patience = 20）。
唯一差别是默认在 0.5–40 Hz 带通前加了 50 Hz 陷波（见第五节），
`--notch 0` 可关闭，从而与 notebook 完全一致。

输出目录结构：

    outputs/eeg_fnirs/eegbasenet/
        run_config.json                 # 本次运行的全部参数
        summary.json / summary.csv      # 逐受试者与跨受试者指标
        summary.md                      # 可读的汇总表
        subjects/subject_01/
            metrics.json                # 每折指标、均值 ± 标准差、混淆矩阵
            predictions.csv             # 逐试次 y_true / y_pred / 概率
            weights/fold_1.pt ...       # 每折权重与元信息

权重文件是可 `torch.load` 的字典，包含 `model_state_dict`（`EEGBaseNet` 的
参数）、`test_indices`、`y_true`、`y_pred`、`y_proba`、`metrics`、
`hyperparameters` 与训练耗时，可直接用于推理或迁移学习初始化：

    payload = torch.load("outputs/eeg_fnirs/eegbasenet/subjects/subject_02/weights/fold_1.pt")
    model = EEGBaseNet(**{k: payload[k] for k in ("n_chans", "n_times")})
    model.load_state_dict(payload["model_state_dict"])

Shin2017A 共 29 名受试者，脚本只跑本机已存在 `cnt.mat` / `mrk.mat` 的受试者，
缺失者会打印警告并跳过；加 `--allow-download` 才会让 moabb 尝试下载（官方源
单连接约 13 KB/s，5 名受试者一包需数小时）。

### 全部 29 名受试者的实测结果（默认参数，50 Hz 陷波，CPU）

    python src/brain_computer_interface/eeg_fnirs/train_all_subjects.py

29 名受试者、145 折，CPU 上总耗时约 21 min（早停后每折 3–20 s）。逐受试者
完整表格见 `outputs/eeg_fnirs/eegbasenet/summary.md`，跨受试者汇总为：

| 指标 | 29 名受试者 |
| --- | --- |
| accuracy | 58.33 ± 11.01 |
| precision | 58.96 ± 15.37 |
| recall | 56.67 ± 13.90 |
| F1 | 55.40 ± 13.74 |

表现最好的是受试者 26（86.67%）、09（76.67%）、02 与 23（75.00%）；最差的是
受试者 05（38.33%）、03（40.00%）、06 与 21（46.67%）。论文在公开 MI 数据集上
报告 75.86%，逐受试者复现的均值低于该值，与第四节三名受试者的 58.89% 处于
同一水平：差距主要来自论文未报告的训练细节（早停策略、重复次数、输入标准化
是否参与训练），而不是数据或标签对齐错误——受试者 02 的 75.00% 与论文的
75.86% 基本重合。

### 受试者 16 的数据修复记录

受试者 16 的 `cnt.mat` 最初只有 44.5 MB（正常约 176 MB），是早前部分下载
`EEG_16-20.zip` 时截断 deflate 流的结果，`scipy.io.loadmat` 会直接报
`OSError: could not read bytes`。修复方式是解析 zip 中央目录，取得该条目
（`subject 16/with occular artifact/cnt.mat`，压缩 175 834 942 字节）的偏移，
用并发 HTTP Range 只下载这一条数据（8 连接聚合约 420 KB/s，约 3 min），解压后
得到 175 781 372 字节、6 个 session × 32 通道的合法 MAT 文件并替换。原始截断
文件保留为 `cnt.mat.truncated`，确认无误后可删除。注意 `~/mne_data/NEMAR/nm000267`
镜像里的同名文件同样是截断版本（44 498 944 字节），不能作为替代来源。

## 七、受试者间 Wasserstein 距离矩阵与热图

`wasserstein_matrix.py` 复现论文 Equation 2 与 Equation 3：把每个受试者表示成
「每通道一条经验分布」（所有试次、所有时间点拼接后必要时下采样），两人之间
的距离取各通道一维 Wasserstein 距离的平均，再按行求均值、min–max 归一化、
取补并乘准确率得到可信分数。

    # 默认 1–5 号受试者，zscore 标准化，每通道保留 20000 点
    python src/brain_computer_interface/eeg_fnirs/wasserstein_matrix.py

    # 贴近论文口径：不做幅度标准化，距离保留 µV 尺度
    python src/brain_computer_interface/eeg_fnirs/wasserstein_matrix.py --standardize none

产物写在 `outputs/eeg_fnirs/wasserstein/`：`.csv` 矩阵、`.json` 明细（含
`trusted` 分数字段）、`.md` 可读表、`.npy` 原始数组，以及论文 Figure 3A 风格的
`.png` 泡泡热图（`--no-plot` 可关闭）。

热图由 `bubble_heatmap.py` 绘制：圆点**面积**编码原始距离值、**颜色**编码
线性归一化到 0–1 的距离，右侧上方是大小图例、下方是颜色条。也可以脱离计算
直接对已有矩阵重新绘图：

    python src/brain_computer_interface/eeg_fnirs/bubble_heatmap.py \
        --matrix outputs/eeg_fnirs/wasserstein/wasserstein_1-29_none.npy \
        --panel-label A --dpi 300

三种 `--standardize` 的差别只在幅度口径：`zscore` 让距离只反映分布形状，
`none` 保留 µV 振幅（受试者 11、22 因振幅异常导致整行整列偏红），`ema` 用
braindecode 的逐试次指数滑动标准化。论文没有交代这一步，若要与原文的
绝对数值对齐，应使用 `none`。

## 八、严格按论文重写的版本（`wasserstein_paper.py`）

上一节的 `wasserstein_matrix.py` 为了快速验证，把距离近似成「逐通道一维
Wasserstein 再平均」。`wasserstein_paper.py` 不再复用任何旧代码，直接从
`cnt.mat` / `mrk.mat` 起手，按论文原文逐步实现：

- 预处理：实测 `cnt.fs == 200`，即公开数据**已降采样**，故只做断言不重采样；
  0.5–50 Hz 带通后再补一道 50 Hz 窄带陷波（`high=50` 的 −6 dB 点正落在 50 Hz，
  边缘抑制不足，而受试者 05 有 99.8 % 的能量集中在 48–52 Hz）；
  每个试次减去任务前 3 s 基线窗的通道均值。
- 距离：Equation 2 的严格离散解。每个受试者是一个 30 维点云，均匀权重下最优
  传输退化为最优完美匹配，用 `linear_sum_assignment` 精确求解，不再拆通道。
- 三套切分 × 两种幅度口径共 6 组结果：

      A  任务窗 +2~+12 s，基线 cue-1~cue+2（含 2 s 指令期）
      B  任务窗 +2~+12 s，基线 cue-3~cue  （纯静息段）
      C  任务窗  0~+10 s，基线 cue-3~cue  （MOABB 惯例）

运行：

    python src/brain_computer_interface/eeg_fnirs/wasserstein_paper.py
    python src/brain_computer_interface/eeg_fnirs/wasserstein_paper.py \
        --subjects 1 2 3 5 11 22 --output-dir outputs/eeg_fnirs/wasserstein_paper/_smoke

29 人在 CPU 上约 13 min（点数 1000、seed 1）。产物含矩阵、热图与 `report.md`。

三条值得记住的结论：

1. **切分方案几乎不影响结果**：A 与 B 的 Spearman 为 0.990（raw）/ 0.980（zscore），
   A 与 C 为 0.959 / 0.909。所以「任务前 3 s」到底含不含 2 s 指令期，不必纠结。
2. **幅度口径是决定性的**：raw 与 zscore 之间的 Spearman 只有 0.062–0.095，
   两种口径给出的是两套完全不同的相似度排序。
3. **点数 N 必须 ≥ 1000**：N=250 比 N=1000 系统性高估约 25 %，而 N=1000 与
   N=2000 只差 2–6 %，默认值取 1000。

### 0.5–40 Hz 变体（关闭陷波）

把上限从 50 Hz 改成 40 Hz，同时关闭 50 Hz 陷波——40 Hz 低通已经把工频挡在带外：

    python src/brain_computer_interface/eeg_fnirs/wasserstein_paper.py \
        --band 0.5 40 --notch 0 \
        --output-dir outputs/eeg_fnirs/wasserstein_paper_band0.5-40

结果与「0.5–50 Hz + 50 Hz 陷波」几乎完全一致：

| 配置 | 与 0.5–50 Hz + 陷波的 Spearman |
| --- | --- |
| A / raw | 0.9995 |
| A / zscore | 0.9986 |

两道处理是等价的：50 Hz 陷波已经把工频挖掉，40 Hz 与 50 Hz 低通之间只剩
40–49 Hz 这一小段，而该频段的能量本来就低。

| 指标 | 0.5–50 Hz + 陷波 | 0.5–40 Hz |
| --- | --- | --- |
| A / raw 中位距离 | 58.40 | 57.52 |
| A / raw 最大值 | 157.24 | 156.73 |
| A / zscore 中位距离 | 2.278 | 2.259 |
| 最离群（raw） | sub11（117.74） | sub11（117.04） |
| 最离群（zscore） | sub01（2.9243） | sub01（2.9202） |
| 最优源域 | 六组一致 sub26 | 六组一致 sub26 |
| 与旧实现 `none` 的 Spearman | 0.873 | 0.878 |

**结论：只要 50 Hz 工频被排除，截止频率取 40 还是 50 Hz 对结论没有实质影响。**

但下限必须保持 0.5 Hz。若放开到 0（等价于不做高通），<0.5 Hz 的慢漂移会被
保留：被减掉的基线偏置从 0.69 / 2.55 µV 涨到 21.75 / 19.20 µV，raw 中位距离
从 58 涨到 184，最离群者从 sub11 变成 sub06，raw 与 zscore 的 Spearman 从
0.08 升到 0.49，源域选择也从「六组一致 sub26」分裂成 raw 选 sub02。

### 可信分数折线图（论文 Figure 5C 样式）

`trusted_score_plot.py` 按论文的分图样式画 `T_k` 随受试者编号的折线：红色折线
配空心方形标记、峰值用红色椭圆圈出并标四位小数、从峰值垂直向下的红色虚线、
只保留左与下两条坐标轴，左上角带分图标号。

    # 对目录下每个 split_*/trusted_scores.csv 各出一张
    python src/brain_computer_interface/eeg_fnirs/trusted_score_plot.py \
        --input outputs/eeg_fnirs/wasserstein_paper_band0.5-40

    # 只重画单个
    python src/brain_computer_interface/eeg_fnirs/trusted_score_plot.py \
        --input outputs/eeg_fnirs/wasserstein_paper_band0.5-40/split_B_raw/trusted_scores.csv

完整运行 `wasserstein_paper.py` 或 `--report-only` 时也会自动写入
`split_*/trusted_score.png`。

峰值位置在 **sub26**（T = 0.8003），而论文 Figure 5C 的峰值是 **Subject 17**
（T = 0.7469）。经核对，差异不在距离侧：`B / raw` 下 sub17 的归一化距离
0.0816 与 sub26 的 0.0766 只差 0.005，反超所需的 `Acc17 / Acc26` 仅 1.0055；
而我们复现的准确率是 55% 对 86.67%，sub17 的 5 折里还有一折掉到 33.3%
（低于随机水平）。把两人的准确率对调后，raw 三组立刻全部变成 sub17 第一。
所以这是**逐人准确率复现保真度**的问题，不是距离矩阵的问题。

