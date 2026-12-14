# Energy Transformer 用于 EEG 运动想象分类：可行性探索（第一阶段）

本目录把教程 [Energy Transformer](https://tutorial.amemory.net/tutorial/energy_transformer.html)
与论文 Hoover et al., *Energy Transformer*, NeurIPS 2023（arXiv:2302.07253）的
能量模型搬成 PyTorch 实现，并在 `Shin2017A`（左/右手运动想象）上做“三路
tokenization + 能量步数”的小规模可控对比，用来判断 ET 是否值得作为 EEG
运动想象的主线模型。

## 一、被实现的核心公式

记 ``xhat`` 为做过 LayerNorm 的 token 集合，``H`` 为头数、``Y`` 为头维度、
``M`` 为 Hopfield 记忆行数、``beta`` 为逆温度：

```
E_ATT = -(1/beta) * sum_h sum_q logsumexp_k( beta * A[h,q,k] ),
        A[h,q,k] = sum_alpha Q[h,alpha,q] * K[h,alpha,k]

E_HN  = -sum_{b,mu} 0.5 * ReLU( sum_j xi[mu,j] * xhat[b,j] )^2

x <- x - alpha * grad_x [ E_ATT( LN(x) ) + E_HN( LN(x) ) ]
```

两个能量项对 ``xhat`` 的负梯度分别是 softmax（记忆检索）与一个权重共享的
两层 MLP（记忆能量），这正是 ET 把 Transformer 写成能量下降的关键。

**一个必须踩对的坑**：注意力能量的 ``logsumexp`` 施加在 **key** 轴上、外侧对
**query** 求和。第一版实现把两个轴写反了，能量本身还能算，但解析梯度与自动
微分对不上（相对误差约 1）。修正后 ``A[b,h,q,k] = Q_q · K_k``，并且负梯度必须
同时包含 **两路**（教程里“value 必须是 query 与 key 的函数”说的就是这件事）：

```
- dE_ATT / d xhat[q] = sum_h Wq_h @ ( sum_k p[q,k] * K_k )      # 行 softmax 混合 key
                    + sum_h Wk_h @ ( sum_q' p[q',k] * Q_q' )   # 列 mix 混合 query
```

只算第一路时，与 autograd 的相对误差约 0.75；补上第二路后降到 ``2e-7``。

## 二、代码结构

| 文件 | 作用 |
| --- | --- |
| `config.py` | `ETConfig`（`D/H/Y/M/beta/prevent_self_attention`）与三个预置规模 |
| `layernorm.py` | `EnergyLayerNorm`：**标量** `gamma` 的 LayerNorm，附带 `lagrangian()` |
| `energy.py` | `EnergyTransformer`：`attn_energy` / `hn_energy` / `energy`，以及解析负梯度 `attn_update` / `hn_update` |
| `tokenizer.py` | 三种 tokenization + 头皮插值矩阵 `topographic_projection` |
| `model.py` | `EEGEnergyTransformer`：嵌入 → CLS → T 步能量下降 → 线性读出（严格 ET / ET-lite 两条路径） |
| `data.py` | `Shin2017A` / `BNCI2014_001` 的本地定位、预处理与 `npz` 试次缓存（含 2/4 类切换） |
| `energy_check.py` | 能量单调下降 + 解析梯度一致性自检（教程 Figure 2 的 torch 版） |
| `compare_tokenizers.py` | 三方案 × T × 被试 × 折 × 种子的对比实验与汇总 |

## 三、数据通路：零下载

本机 `~/mne_data/NEMAR/nm000267/sourcedata/` 已有一份从 NEMAR 镜像下来的
BIDS 派生数据（29 名受试者，`cnt.mat` 6 个 session × 32 通道 × 200 Hz，
`mrk.mat` 6 × 20 个事件、`desc ∈ {16, 32}`），但 moabb 期望的目录是
`<MNE_DATASETS_BBCIFNIRS_PATH>/MNE-eegfnirs-data/EEG/subject NN/...`（本机为空）。
两边的子目录名（`subject NN/with occular artifact`）恰好一致，因此只需一条软链：

```bash
export MNE_DATASETS_BBCIFNIRS_PATH=$HOME/mne_data/shin_moabb
mkdir -p "$MNE_DATASETS_BBCIFNIRS_PATH/MNE-eegfnirs-data"
ln -s /root/mne_data/NEMAR/nm000267/sourcedata \
      "$MNE_DATASETS_BBCIFNIRS_PATH/MNE-eegfnirs-data/EEG"
```

`et/data.py::configure_shin2017` 会自动做这件事（幂等），因此
`train_all_subjects.py` 与新脚本都能直接读到 `(60, 30, 2000)` 的试次，
不需要下载官方那个约 1 GB、单连接 13 KB/s 的 zip。

## 四、自检结果

`python -m brain_computer_interface.et.energy_check`（`D=64, H=4, Y=16, M=128`，
`N=64` 个随机 token，1000 步）：

| 检查项 | 结果 |
| --- | --- |
| 解析梯度 vs 自动微分 | 相对误差 `2.0e-07`，一致 |
| ET-lite（`Wv = Wk`）vs 严格 ET | 数值完全相同（差 0） |
| 能量下降（`alpha = 0.005`） | 单调（回升步均在 `1e-5` 相对容差内） |
| 能量下降（`alpha = 0.1~0.5`） | 出现 Euler 离散化过冲，回升量最大可达初值的 1% 量级 |

**步长结论**：这套能量在 `D=64` 时的曲率比教程演示的 `D=12` 大得多，
`alpha = 0.5` 会过冲；“能量单调下降”只在 `alpha ≤ 0.005` 时严格成立。
注意 `energy_check` 的步长与分类模型里的 `step_size`（默认 0.1）是两个不同
概念：后者只跑 8 步、且靠交叉熵训练，不要求能量单调。

## 五、三种 tokenization

| 方案 | token 定义 | token 数 | 参数量 | 说明 |
| --- | --- | --- | --- | --- |
| `a` 通道×时间块 | 每个 (通道, 1 s) 一块 | 300 + 1 | 48.7k | 时空结构最细，注意力最贵 |
| `b` 纯通道 | 每个通道一个 token | 30 + 1 | 22.5k | 最接近论文的图分类设定，时间维被压掉 |
| `c` 头皮地形图 | 8×8 地形图按 4×4 patch 切 | 40 + 1 | 21.3k | 最接近教程 image-ET，`Xi` 可解码回头皮 |

三者共用同一 ET 核心（`D=64, H=4, Y=16, M=128`）、同一预处理、同一折划分、
同一训练预算，参数量同量级（差异主要来自位置编码：A 的 301×64 占 19.3k）。

## 六、实验协议

* 数据：`Shin2017A` 左/右手，30 EEG 通道、200 Hz、10 s 窗，每被试 60 试次；
* 预处理：50 Hz 陷波 → 0.5–40 Hz 带通 → 指数滑动标准化（复用
  `eeg_fnirs/train_all_subjects.load_subject_with_channels`）；
* 划分：被试内分层 5 折（`fold_seed=0`），训练折内再分层留 20% 早停；
* 训练：AdamW（lr 1e-3、wd 0.05）、label smoothing 0.05、batch 16、≤60 epoch、
  patience 15、梯度裁剪 1.0；
* 读出：`T > 0` 用 `CLS`，`T = 0` 用 token 均值池化（原因见下）；
* 指标：平衡准确率（主）、准确率、F1；按 subject × fold × seed 配对做
  Wilcoxon signed-rank。

**`T = 0` 的读出为何改成均值池化**：没有注意力步时，`CLS` 只是一个可学习
常数，与输入无关，若仍用它读出会退化成常数预测（实测所有折都恰好 50%）。
因此零步路径改为 token 均值池化 + 线性层，它对应“tokenization + 线性分类器”
这一 null 基线，用来隔离“能量动力学带来的收益”。

## 七、结果

### 7.1 链路是否可信

| 检查 | 结果 |
| --- | --- |
| 端到端跑通（`--smoke`） | 读到 `X=(60, 30, 2000)`、`y=(60,)`、30 个通道名，三方案 token 数 300/30/40 |
| 参数量 | a: 48.7k，b: 22.5k，c: 21.3k（同量级） |
| 单折训练耗时（CPU，T=8） | a 约 3.6 s，b 约 0.26 s，c 约 0.38 s（2 epoch 冒烟） |
| 能否过拟合训练集 | `b` + `D=64`（22.5k 参数）30 epoch 训练 BA 100%；`b` + `D=16`（3.1k 参数）60 epoch 训练 BA 100% |

因此“效果差”不是实现或优化问题。

### 7.2 数据本身的上限（线性特征基线）

用 30 通道 × 10 个 1 s 块的均值与标准差（600 维）做标准化 + 逻辑回归，
被试内分层 5 折：

| 受试者 | 平衡准确率 |
| --- | --- |
| 1 | 63.33 ± 11.30% |
| 2 | 60.00 ± 9.72% |
| 3 | 43.33 ± 8.16% |

数据与预处理里确实有可线性提取的判别信息（被试 3 本身偏难），这给了 ET 一个
必须超过的“弱特征基线”。

### 7.3 默认容量下的三方案对比（`D=64, H=4, Y=16, M=128`）

被试 1、被试内 5 折、1 个种子；不同步长的结果几乎一致：

| 方案 | T | 平衡准确率（`alpha=0.005`） | `alpha=0.02` | `alpha=0.1` |
| --- | --- | --- | --- | --- |
| b 纯通道 | 0 | 50.00 ± 10.54 | 50.00 ± 10.54 | 50.00 ± 10.54 |
| b 纯通道 | 8 | 55.00 ± 6.67 | 55.00 ± 6.67 | 53.33 ± 11.30 |
| c 头皮地形图 | 0 | 50.00 ± 10.54 | 50.00 ± 10.54 | 50.00 ± 10.54 |
| c 头皮地形图 | 8 | 48.33 ± 3.33 | 48.33 ± 8.16 | 48.33 ± 9.72 |

**结论**：在 48 个训练试次、20k+ 参数、8 步能量下降的设置下，三种 tokenization
与“无动力学”的线性基线全部落在随机水平附近，且与步长无关。

需要强调统计分辨力：被试内 5 折时每折测试集只有 12 个试次，单折平衡准确率只能取
`1/12` 的倍数（33.3%、41.7%、50.0%……），粒度是 8.3 个百分点；单个被试 5 折的
标准误约 4–5 个百分点，**不足以检测 5 个百分点以内的差异**。因此这里只能说
“1 名受试者上没有出现明显收益”，不能断言“ET 无效”；要下结论必须做多被试聚合。


### 7.4 小容量 + 强正则（`D=16, H=2, Y=8, M=32, wd=0.2, alpha=0.02`）

3 名受试者 × 被试内 5 折 = 15 折：

| 方案 | 参数量 | T = 0（线性基线） | T = 8（能量下降） | T8 − T0 |
| --- | --- | --- | --- | --- |
| a 通道×时间块 | 9.1k | 48.33 ± 11.47 | 51.11 ± 9.06 | +2.8 pp |
| b 纯通道 | 3.2k | 55.56 ± 16.85 | 51.67 ± 16.44 | −3.9 pp |
| c 头皮地形图 | 2.3k | 46.11 ± 13.56 | 51.67 ± 10.18 | +5.6 pp |

配对检验（Wilcoxon signed-rank，15 对）：`T0: a-b p=0.166 / a-c p=0.591 / b-c p=0.157`，
`T8: a-b p=0.975 / a-c p=0.858 / b-c p=0.916`。**三种 tokenization 之间没有显著差异**，
`T=8` 相对 `T=0` 也没有一致方向。

唯一略高于随机的是 `b` 的线性基线（55.56%），但它与 50% 的差异同样不显著
（15 折 std 为 16.85 个百分点，`t ≈ 1.3`）。方向与 7.2 的 600 维线性特征（63%）
一致：**简单线性读出比能量动力学更容易学到东西**。


### 7.5 结论

1. **实现层面可信**：解析负梯度与自动微分一致（`2e-7`）、ET-lite 在 `Wv = Wk`
   时与严格 ET 数值相同、能量在 `alpha ≤ 0.005` 时单调下降、模型能把 60 个训练
   试次拟合到 100%。
2. **数据层面有信号但弱**：600 维通道×1 s 统计特征 + 逻辑回归给出 43–63%，
   说明预处理没坏，只是判别信息有限（被试 3 尤其难）。
3. **三种 tokenization 之间没有显著差异**（15 折配对检验最小 `p ≈ 0.16`），
   `T = 8` 相对 `T = 0` 也没有一致方向；把容量从 20k 降到 2–9k 后结果从 48–55%
   变成 46–56%，说明**当前的主要限制是 60 试次/被试 的样本量，而不是 tokenization
   或能量结构**。
4. **分辨率限制**：被试内 5 折时每折只有 12 个测试试次，15 折的标准差在 9–17
   个百分点，检测不到 5 个百分点以内的差异。要回答“哪种 tokenization 更好”，
   至少需要“多被试 + 多种子 + 每折更多测试样本”。
5. **选型建议**：在差异不显著的前提下，按“成本 + 可解释性 + 可复用性”选 **c
   （头皮地形图）**——token 最少（40）、算力最低、`Xi` 能解码回头皮模式，且能
   直接复用教程的掩码补全（MAE）路线；`a` 保留作细粒度对照，`b` 作为“压掉时间维”
   的消融。


### 7.6 下一步（按性价比排序）

| 优先级 | 方向 | 具体做法 |
| --- | --- | --- |
| 1 | 线性探针先验证表征 | 冻结 tokenizer + ET（或只训 ET），用逻辑回归读 CLS/池化特征，看能否接近 63% |
| 2 | 跨被试预训练 | 29 名受试者共 1740 试次预训练，再逐被试微调或线性探针（与仓库已有的 Wasserstein 源域选择结合） |
| 3 | 自监督（掩码补全） | 按教程 `corrupt_tokens` 做 30–50% token stunting，只对掩码 token 算 MSE；EEG 上建议用标准化幅值或相对功率作为重建目标 |
| 4 | 数据增广 | token stunting、时间平移/裁剪、通道 dropout、频带随机扰动 |
| 5 | 超参再扫 | `D ∈ {16, 32}`、`M ∈ {16, 32}`、`T ∈ {1, 4, 8}`、`alpha` 与更新归一化 |
| 6 | 换更大数据集 | `BNCI2014_001`（9 被试 × 576 试次 × 4 类）单被试样本量是 `Shin2017A` 的近 10 倍 |

## 八、复现命令

```bash
# 能量下降与梯度一致性自检（会写出 outputs/et/energy_check/energy_descent.png）
python -m brain_computer_interface.et.energy_check

# 冒烟：1 被试、2 折、2 轮
python -m brain_computer_interface.et.compare_tokenizers --smoke \
    --output-dir outputs/et/smoke --cache-dir outputs/et/smoke/cache

# 三方案 × T ∈ {0, 8}，3 被试 × 5 折 × 1 种子，小容量强正则
python -m brain_computer_interface.et.compare_tokenizers \
    --subjects 1 2 3 --folds 5 --seeds 0 --schemes a b c --n-steps 0 8 \
    --dim 16 --heads 2 --head-dim 8 --memory 32 --weight-decay 0.2 \
    --step-size 0.02 --jobs 3 --output-dir outputs/et/small_capacity
```

`outputs/et/tokenization_compare/cache/` 里会缓存每名受试者的
`(X, y, ch_names)`，重复实验不再重新解析 175 MB 的 mat 文件。

## 九、第二阶段：GPU 训练 + 29 被试 + EEGConformer 结构

### 9.1 为什么原来的 GPU 用不了

| 项 | 值 |
| --- | --- |
| 驱动 | `550.54.14`，支持 CUDA 12.4 |
| 原 torch | `2.14.1+cu130`（需要 CUDA 13.0 运行时） |
| 结果 | `torch.cuda.is_available() = False` |

解决方式：在 `pyproject.toml` 里把 **Linux** 的 torch/torchaudio 固定到与驱动匹配的
`2.6.0+cu124`，并指向官方 cu124 wheel 索引；重新生成 `uv.lock` 后，直接
`uv sync` 就能得到可用 GPU 的环境，不再需要手动 `uv pip install`：

```toml
requires-python = ">=3.13,<3.14"   # torch 2.6.0+cu124 只有 cp313 wheel

dependencies = [
    # ...
    "torch==2.6.0+cu124; sys_platform == 'linux'",
    "torch==2.14.1; sys_platform != 'linux'",
    "torchaudio==2.6.0+cu124; sys_platform == 'linux'",
]

[[tool.uv.index]]
name = "pytorch-cu124"
url = "https://download.pytorch.org/whl/cu124"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu124", marker = "sys_platform == 'linux'" }]
torchaudio = [{ index = "pytorch-cu124", marker = "sys_platform == 'linux'" }]
```

`uv.lock` 因此按平台分叉：Linux 解析到 `torch 2.6.0+cu124`（cu124 索引），
macOS/Windows 解析到 PyPI 的 `2.14.1`（cu124 索引没有这些平台的 wheel）。
复现命令只有一条：

```bash
uv sync
```

一个踩过的坑：`nvidia-cudnn-cu13` 与 `nvidia-cudnn-cu12` 共用
`site-packages/nvidia/cudnn/lib`，清理旧 CUDA 13 包时会把 cu12 的 `.so` 一并删掉
（dist-info 还在，但 `import torch` 会报 `libcudnn.so.9: cannot open shared object
file`）。用
`uv sync --reinstall-package nvidia-cudnn-cu12 --reinstall-package nvidia-nccl-cu12`
即可修复。

验证（`python -m brain_computer_interface.et.gpu_check`）：

| 检查 | 结果 |
| --- | --- |
| torch / CUDA / cuDNN | `2.6.0+cu124` / `12.4` / `90100` |
| 设备 | A800 80GB PCIe（capability 8.0，79.1 GiB） |
| CPU/GPU 数值一致性 | `max|Δ| = 2.2e-05`（logit 量级 0.09），通过 |
| 吞吐（EEGConformer，batch 16） | GPU `2.24 ms/trial`，CPU 约 `460–470 ms/trial`（约 205–210×） |
| 限制 | 该卡长期被其它任务占用约 47 GB、利用率 100%，因此每进程显存上限设为 15% |

### 9.2 新增的运行时与实验框架

| 文件 | 作用 |
| --- | --- |
| `runtime.py` | `configure_runtime`：设备解析（`auto/cpu/cuda`，显式要 GPU 却不可用时直接报错）、种子、显存上限、TF32/确定性开关 |
| `dynamics.py` | `EnergyDynamics`：`T` 步能量下降的公共实现（严格 autograd / 解析两路更新） |
| `conformer.py` | `ConformerPatchTokenizer`（复刻 EEGConformer 卷积前端）、`ETConformerFlat`、`EnergyAttention`、`ConformerEncoderBlock`、`AttnConformer`、`BraindecodeConformer` |
| `models.py` | 模型注册表：`linear-probe / et-a / et-b / et-c / et-c-pool / conformer / conformer-light / et-conformer / et-conformer-flat / attn-conformer` |
| `engine.py` | 折划分、训练循环（含学习曲线）、预测、指标、能量轨迹 |
| `benchmark.py` | 29 被试 × 被试内 5 折 × 模型 zoo，逐折落盘、`--resume` 断点续跑、`spawn` 多进程（CUDA 不能 fork） |
| `report.py` | 生成 `tables/*.csv|md`、`figures/*.png` 与英文 `REPORT.md` |

### 9.3 模型 zoo 与“ET 化”的三个层次

EEGConformer 的前端（时域卷积 40×25 → 空间卷积 30×1 → BN → ELU → 平均池化 75/15
→ 1×1 投影）在本数据集产出 `127` 个 token、每个 40 维。据此做三级对照：

1. **换注意力**：`attn-conformer` = 同前端 + 多层 pre-LN 编码器，但把多头自注意力换成
   ET 的两路能量注意力；
2. **换动力学**：`et-conformer` = 同前端 + 1 个 ET 块 × `T` 步梯度下降 + 均值池化读出；
3. **换前端（消融）**：`et-a/b/c` 用线性 patch 代替卷积前端。

两个容量对照：`et-conformer-flat`（保留 EEGConformer 的 flatten 头）与
`conformer-light`（2 层、池化步长 25）。

### 9.4 正式结果（27 名受试者 × 被试内 5 折，GPU）

完整报告见 `outputs/et/benchmark/REPORT.md`（表格 `tables/`、图 `figures/`）。
按受试者聚合（每名受试者取其 5 折均值，n=27）：

| 模型 | 参数量 | 平衡准确率 (%) | 95% CI | vs 50% 的 p（Holm） | 逐被试胜出 |
| --- | --- | --- | --- | --- | --- |
| `conformer` | 1,478,146 | **55.12 ± 10.23** | 51.5–59.2 | 0.0063（0.057） | 3 |
| `conformer-light` | 887,266 | 54.75 ± 11.13 | 51.0–59.1 | 0.061（0.43） | 7 |
| `attn-conformer` | 304,406 | 54.57 ± 9.45 | 51.2–58.2 | 0.025（0.20） | 3 |
| `et-conformer` | 65,564 | 52.59 ± 9.07 | 49.5–56.2 | 0.25（1） | 3 |
| `et-conformer-flat` | 268,803 | 52.41 ± 8.98 | 49.3–55.9 | 0.29（1） | 3 |
| `et-c` | 2,259 | 52.28 ± 7.48 | 49.8–55.4 | 0.16（0.82） | 2 |
| `et-b` | 3,151 | 51.30 ± 4.81 | 49.5–53.0 | 0.091（0.55） | 2 |
| `linear-probe` | 2,259 | 50.31 ± 6.12 | 48.0–52.7 | 0.88（1） | 2 |
| `et-a` | 9,107 | 49.26 ± 6.05 | 47.2–51.7 | 0.25（1） | 2 |

统计结论：

* **Friedman 检验 `chi2 = 13.43, p = 0.098`**：9 个模型之间没有显著差异（边缘）。
* 36 组两两比较中，**没有任何一组通过 Holm 校正**（最小原始 `p = 0.0129`，
  校正后 `0.44`）。
* 只有 `conformer` 相对 50% 的原始 `p` 达到 0.006，但 Holm 校正后为 0.057。
* 方向性结论：**卷积 patch 前端（conformer 家族）整体高于线性 patch 的 ET 家族**
  （约 2–5 个百分点）；在同一卷积前端下，能量动力学（`et-conformer` 52.59）
  略低于能量注意力编码器（`attn-conformer` 54.57）和原版 EEGConformer（55.12）；
  但 `et-c` 只用 2.3k 参数就达到 52.28，参数量差 600 倍而差距仅 2.8 个百分点。
* 因此结论与第一阶段一致：**瓶颈是“48 个训练试次”这个样本量**，而不是
  tokenization 或能量动力学的形式；`REPORT.md` 的 “accuracy vs parameters”
  图专门用来呈现这个容量-样本比。

数据缺口：本地 NEMAR 缓存里 `subject 16` 与 `subject 29` 的 `cnt.mat` 是残缺的
（29 只有 44.5 MB，正常约 176 MB；16 也读不出），并发读取时 scipy 抛
`OSError: could not read bytes`。因此正式结果覆盖 **27/29** 名受试者；重新下载
这两名受试者的 `cnt.mat` 后加 `--resume` 即可补齐。


### 9.5 复现命令

```bash
# GPU 自检（环境 / 数值一致性 / 吞吐）
python -m brain_computer_interface.et.gpu_check

# 29 名受试者 × 被试内 5 折 × 9 个模型（断点续跑，可随时中断）
python -m brain_computer_interface.et.benchmark \
    --device auto --jobs 3 --epochs 60 --resume

# 从记录重新生成表格、图表与 REPORT.md（不重新训练）
python -m brain_computer_interface.et.report --input outputs/et/benchmark
```

说明：

* 每折、每个模型都会写一个 `records/*.json`，中断后 `--resume` 只补缺失部分，
  因此“先跑一部分、再补全、再出报告”是支持的；`REPORT.md` 里会打印
  “Coverage: N/29 subjects”，部分完成时也能看出覆盖度。
* 这台机器的 GPU 长期被其它任务占用（100% 利用率、47 GB 显存），所以吞吐随
  外部负载波动：实测每个折（9 个模型）约 48 s 训练时间，3 进程并行时记录生成
  速率约 30 条/分钟。

## 十、在 BCI Competition IV-2a 上复测（`BNCI2014_001`）

### 10.1 为什么换数据集

第一、二阶段的共同结论是：**瓶颈是样本量**（`Shin2017A` 每名受试者只有 60 个试次，
5 折时每折仅 12 个测试试次，标准误 4–5 个百分点）。BCI Competition IV-2a
（moabb 里的 `BNCI2014_001`）恰好补上这个短板：

| 项 | `Shin2017A` | `BNCI2014_001`（BCI IV-2a） |
| --- | --- | --- |
| 受试者 | 29 | 9 |
| 每被试试次 | 60 | 2 session × 288 = 576 |
| 类别 | 左/右手 | 左/右/双脚/舌头（`--classes lr` 可只用左/右手） |
| 通道数 | 30 | 22 |
| 采样率 / 窗长 | 200 Hz / 10 s（2000 点） | 250 Hz / 4 s（1000 点） |
| EEG 有效时长 | 约 4.8 h | 约 5.8 h |

### 10.2 数据通路（零隐式下载）

moabb 的 BNCI 下载地址是 `bnci-horizon-2020.eu`，本机不可达；但官方镜像
`lampx.tugraz.at/~bci/database` 可达（单连接约 1 MB/s，18 个文件共 744 MB）。
`et/data.py` 因此只做本地校验：文件缺失时抛错并打印可直接复制的 `curl` 命令，
不会悄悄去连那个超时的域名。

```bash
# 目标目录与 moabb 内部路径完全一致，下载即可用
DEST=$HOME/mne_data/MNE-bnci-data/~bci/database/001-2014
BASE=https://lampx.tugraz.at/~bci/database/001-2014
mkdir -p "$DEST"
for s in 01 02 03 04 05 06 07 08 09; do
  for r in T E; do
    curl -sS -C - -o "$DEST/A${s}${r}.mat" "$BASE/A${s}${r}.mat" &
  done
done
wait
```

预处理与 `Shin2017A` 共用同一套顺序，只有两处数据集相关的差异：

1. 带通改成运动想象常用的 **8–30 Hz**（`--l-freq/--h-freq` 可覆盖）；
2. tokenizer 的“1 s 块”按采样率自适应：`samples_per_second` 由数据集元信息给出，
   scheme A 变成 22 通道 × 4 块 = 88 个 token，scheme C 变成 4 帧 × 4 patch = 16 个
   token（`Shin2017A` 对应 300 / 40）。

### 10.3 协议

二分类（左/右手）主结果：被试内分层 5 折（`fold_seed=0`），训练折内再分层留 20%
早停；每折测试集约 58 个试次（288 / 5），粒度 1.7 个百分点，比 `Shin2017A` 的
8.3 个百分点细 5 倍。优化器、损失、训练预算、模型 zoo 与第二阶段完全相同
（AdamW lr 1e-3、wd 0.05、label smoothing 0.05、batch 16、≤60 epoch、patience 15、
`D=16, H=2, Y=8, M=32, T=8, alpha=0.02`）。四分类（`--classes all`）用同一套代码，
只把机会水平改成 25%，每折测试集约 115 个试次、训练集约 460 个。

完整四分类（9 名受试者 × 5 折 × 9 个模型 = 405 次训练）在与外部任务共享的 A800 上
用 3 个进程跑完，实际耗时约 1 小时 40 分（13:31–15:12），全部记录落在
`outputs/et/benchmark_bnci2014_001_4cls/records/`。

### 10.4 结果：二分类（左/右手，9 名受试者 × 5 折）

按受试者聚合（每名受试者先取 5 折均值，n=9），完整表格与图见
`outputs/et/benchmark_bnci2014_001/REPORT.md`：

| 模型 | 参数量 | 平衡准确率 (%) | 95% CI | vs 50% 的 p（Holm） | 逐被试胜出 |
| --- | --- | --- | --- | --- | --- |
| `conformer-light` | 464,866 | **74.19 ± 17.33** | 63.8–84.6 | 0.035 | 3 |
| `conformer` | 789,506 | 71.44 ± 19.31 | 59.3–83.6 | 0.035 | 3 |
| `attn-conformer` | 183,366 | 68.21 ± 18.84 | 57.3–80.0 | 0.035 | 1 |
| `et-conformer` | 50,124 | 64.93 ± 19.16 | 54.0–77.5 | 0.117 | 0 |
| `et-conformer-flat` | 147,763 | 60.51 ± 13.71 | 53.0–69.7 | 0.035 | 1 |
| `et-c` | 1,875 | 55.55 ± 7.78 | 51.2–60.6 | 0.117 | 1 |
| `et-b` | 2,415 | 54.00 ± 5.13 | 51.5–57.4 | 0.047 | 0 |
| `linear-probe` | 1,875 | 53.37 ± 4.65 | 51.1–56.6 | 0.035 | 0 |
| `et-a` | 6,515 | 50.08 ± 3.91 | 47.7–52.4 | 0.82 | 0 |

* **Friedman 检验 `chi2 = 36.47, p = 1.4e-05`**：与 `Shin2017A` 上的边缘结果
  （`p = 0.098`）不同，这次 9 个模型之间**确实存在显著差异**；
* 36 组两两比较在 Holm 校正后仍没有一组显著（最小原始 `p = 0.0039`，校正后
  `0.14`）：9 名受试者的检验力足以发现“整体有差异”，但不足以定位到具体哪一对；
* 方向性结论与第二阶段一致、幅度更大：**卷积 patch 前端（68–74%）显著高于线性
  patch 的 ET 家族（50–65%）**；同一卷积前端下，能量动力学（`et-conformer`
  64.93）低于能量注意力编码器（`attn-conformer` 68.21）与原版 EEGConformer
  （71.44），但 `et-c` 只用 1.9k 参数就拿到 55.55，参数量差 400 倍；
* 被试间差异极大：受试者 1、3、8、9 的 `conformer` 在 85–95%，而 2、4、5、6、7
  只有 50–74%，这正是 BCI IV-2a 的已知特性（“BCI illiteracy”）。

**预算注记**：本表是 60 epoch / patience 15 的结果。单被试试点（§10.9）显示
`conformer` 在该预算下已饱和，而 `et-conformer` 被截断——受试者 1 上 T=8 从 58.3
升到 73.0（+14.6 pp）。因此下表中的 ET 系列偏低，跨预算比较需看 §10.9。

### 10.5 结果：四分类（左/右/双脚/舌头）

#### 10.5.1 数据与标签校验

`python -m brain_computer_interface.et.validate_bciiv2a --subjects 1 2 3 4 5 6 7 8 9 --overfit`：

| 检查 | 结果 |
| --- | --- |
| 18 个 mat 文件 | 全部存在，35.43–44.14 MB（与官方 Content-Length 一一对应，无截断） |
| 试次张量（9 名受试者） | `(576, 22, 1000)`，四类各 144 个，无 NaN/Inf，标准化后 std 0.91–1.00 |
| 左右手标签方向 | C3/C4 mu 侧化 8/9 名受试者方向正确；组水平 `LI(左) − LI(右)` 均值 `−0.058`，Wilcoxon `p = 0.0195`（受试者 8 方向相反，但效应量只有 0.03） |
| 模型接口 | 9 个模型输出均为 `(B, 4)`；ET 系列给出 8 步能量轨迹，卷积系列返回空轨迹 |
| 指标口径 | `n_classes = 4`、4×4 混淆矩阵、F1 走 macro 平均且落在 `[0, 1]` |
| 可拟合性 | `et-c` 在受试者 1 的第 1 折训练 30 轮：四分类训练 BA 39.4%（机会 25%）、二分类 58.2%（机会 50%） |
| 与二分类基准的一致性 | `--classes lr` 下复算：试次 `(288, 22, 1000)`、两类各 144，9 个模型的参数量与 10.4 表逐一相同（`conformer` 789,506、`et-conformer` 50,124、`et-c` 1,875 ……） |

双脚类的 Cz beta 功率与双手类无显著差异（`p ≈ 0.05–1`），说明“脚部 ERD 并不落在
8–30 Hz 的 Cz beta 上”，因此它只作为阴性对照，不参与标签判据；这也与四分类里
双脚类最难被识别（见 10.5.2 的混淆矩阵）互相印证。

#### 10.5.2 分类结果（9 名受试者 × 5 折 × 9 模型）

按受试者聚合（n=9，机会水平 25%），完整表格与图见
`outputs/et/benchmark_bnci2014_001_4cls/REPORT.md`：

| 模型 | 参数量 | 平衡准确率 (%) | 95% CI | vs 25% 的 p（Holm） | 逐被试胜出 |
| --- | --- | --- | --- | --- | --- |
| `conformer-light` | 464,932 | **59.13 ± 23.51** | 44.9–72.9 | 0.035 | 6 |
| `conformer` | 789,572 | 56.96 ± 23.45 | 42.2–71.2 | 0.059 | 2 |
| `attn-conformer` | 183,448 | 50.38 ± 19.94 | 38.1–62.6 | 0.035 | 1 |
| `et-conformer` | 50,206 | 41.05 ± 14.06 | 32.1–49.6 | 0.059 | 0 |
| `et-conformer-flat` | 147,845 | 37.80 ± 11.69 | 30.7–44.8 | 0.047 | 0 |
| `et-c` | 1,909 | 32.08 ± 6.93 | 28.5–36.7 | 0.035 | 0 |
| `linear-probe` | 1,909 | 31.77 ± 6.59 | 28.0–36.0 | 0.059 | 0 |
| `et-b` | 2,449 | 29.15 ± 6.03 | 26.5–33.3 | 0.059 | 0 |
| `et-a` | 6,549 | 25.90 ± 1.94 | 24.7–27.1 | 0.36 | 0 |

* **Friedman 检验 `chi2 = 48.90, p = 6.7e-08`**：9 个模型之间差异显著；36 组两两比较
  在 Holm 校正后仍没有一组显著（最小原始 `p = 0.0039`，校正后 `0.141`），与二分类
  的情况相同——9 名受试者只能支撑“整体有差异”，不能定位具体哪一对；
* 与二分类方向一致、幅度更陡：卷积 patch 前端（50–59%）远高于线性 patch 的 ET
  家族（26–41%）；同为线性 patch + 1.9k 参数，`et-c`（32.08）与 `linear-probe`
  （31.77）几乎重合（`−0.3 pp`，`p = 0.73`），说明四分类下能量动力学没有额外增益；
* `et-conformer`（41.05，高出机会水平 16.1 pp）是 ET 家族里唯一明显优于同 tokenizer
  线性读出的模型，比 `et-c` 高 8.97 pp（原始 `p = 0.027`，Holm 后 `0.31`）；
* 被试间两极分化比二分类更极端：受试者 1、3、8、9 的 `conformer-light` 在
  74.6–84.5%，而受试者 2、5 的所有模型都停在 21–28%（四分类的“BCI illiteracy”
  更常见）；
* 混淆矩阵（`conformer-light`，每类 1296 个测试试次）：左手 59.2%、右手 62.2%、
  双脚 57.3%、舌头 58.0%，四类较均衡；而 `linear-probe` 在双脚上只有 **17.2%**
  （低于 25% 机会水平），说明脚部信息对线性读出几乎不可及；
* `et-a`（88 个通道×时间块 token、D=16）在四分类上完全退化到机会水平
  （25.90 ± 1.94），与二分类一样是三种 tokenization 里最差的。

**预算注记**：本节同样是 60 epoch 的结果。全量 300 epoch 重跑（§10.9.5）显示
`et-conformer`（T=8）从 41.0 升到 54.0（+13.0 pp，8/9 名受试者提升），而 `conformer`
只从 57.0 变到 57.9；两者的差距从 15.9 pp 缩到 3.9 pp（Holm 校正后仍显著，
`p = 0.039`）。因此本节的绝对值只适用于 60 epoch 预算，跨预算的结论请看 §10.9。
* 混淆矩阵显示 **双脚仍是四类里最低**（`conformer` 在双脚上 661/1296 = 51.0%，
  左手 51.7%、舌头 60.7%、右手 64.3%；`attn-conformer` 双脚只有 42.4%），这与
  运动想象里“手部 ERD 比脚部更易解码”的常识一致；
* 与二分类相比，`et-c` 从 55.55 降到 32.08、`et-conformer` 从 64.93 降到 41.05，
  但相对各自机会水平的提升几乎不变（+5.6 → +7.1 pp、+14.9 → +16.1 pp），说明
  四类并没有额外放大 ET 的优势——真正拉开差距的是 `conformer` 家族
  （+21.4 → +32.0 pp）。

### 10.6 与 `Shin2017A` 的对照：样本量假设得到验证

把两个数据集上完全相同的协议（被试内 5 折、同样的训练预算与模型 zoo）并排：

| 模型 | 参数量（Shin / BCI） | `Shin2017A`（n=27） | BCI IV-2a（n=9） | 差值 (pp) |
| --- | --- | --- | --- | --- |
| `linear-probe` | 2,259 / 1,875 | 50.31 | 53.37 | +3.1 |
| `et-a` | 9,107 / 6,515 | 49.26 | 50.08 | +0.8 |
| `et-b` | 3,151 / 2,415 | 51.30 | 54.00 | +2.7 |
| `et-c` | 2,259 / 1,875 | 52.28 | 55.55 | +3.3 |
| `et-conformer` | 65,564 / 50,124 | 52.59 | 64.93 | +12.3 |
| `attn-conformer` | 304,406 / 183,366 | 54.57 | 68.21 | +13.6 |
| `conformer` | 1,478,146 / 789,506 | 55.12 | 71.44 | +16.3 |
| `conformer-light` | 887,266 / 464,866 | 54.75 | 74.19 | +19.4 |

（两列参数量不同不是配置改了，而是 token 数随数据集变化：卷积前端的 token 从
`Shin2017A` 的 127 个降到 BCI IV-2a 的 61 个，方案 A/C 的 token 数也不同。）

这正是 §7.5 的推断：**限制 ET 的不是 tokenization 或能量结构，而是每被试的试次数**。
试次数从 48（训练折）涨到 230 后，所有模型都上涨，容量越大的涨得越多
（`conformer` +16 pp、`et-conformer` +12 pp），而 1.9k 参数的线性读出只涨 3 pp。
同时它也没有推翻第二条结论：**在同等预算下，卷积前端仍然强于线性 patch**，
ET 的动力学也没有超过“同前端的普通注意力编码器”。四分类（10.5.2）的排序与二分类
基本一致（唯一互换是 `et-b` 与 `linear-probe`）：`conformer-light` 59.13 >
`conformer` 56.96 > `attn-conformer` 50.38 > `et-conformer` 41.05 >
`et-conformer-flat` 37.80 > `et-c` 32.08 > `linear-probe` 31.77 > `et-b` 29.15 >
`et-a` 25.90，说明“前端决定上限、动力学只决定细节”这一结论与类别数无关。

### 10.7 复现命令

```bash
# 二分类：9 名受试者 × 5 折 × 9 个模型（GPU，断点续跑）
python -m brain_computer_interface.et.benchmark \
    --dataset BNCI2014_001 --classes lr --folds 5 \
    --device cuda --jobs 2 --epochs 60 --resume --report

# 四分类：同一套代码，标签换成 4 类，机会水平自动变成 25%
python -m brain_computer_interface.et.benchmark \
    --dataset BNCI2014_001 --classes all --subjects 1 2 3 --folds 5 \
    --device cuda --jobs 2 --epochs 60 --resume \
    --output-dir outputs/et/benchmark_bnci2014_001_4cls --report

# 只重建报告（不重新训练）
python -m brain_computer_interface.et.report \
    --input outputs/et/benchmark_bnci2014_001

# 数据 / 标签 / 模型接口 / 4 类指标口径校验（--overfit 会额外训练 1 折）
python -m brain_computer_interface.et.validate_bciiv2a \
    --subjects 1 2 3 4 5 6 7 8 9 --overfit
```

缓存写在 `outputs/et/cache/BNCI2014_001_sub-XX_win4s_lr.npz`，单被试约 25 MB，
重复实验不再解析 744 MB 的 mat。默认输出目录按数据集与类别集区分：
`outputs/et/benchmark`（Shin2017A）、`outputs/et/benchmark_bnci2014_001`（2 类）、
`outputs/et/benchmark_bnci2014_001_4cls`（4 类）。

### 10.8 为此新增的接口

| 位置 | 变化 |
| --- | --- |
| `et/data.py` | 新增 `DatasetSpec` / `DATASET_SPECS`、`configure_bnci2014`、`load_bnci2014_subject_with_channels`、`resolve_classes`；`load_subject_cached` 增加 `dataset` / `classes` / `l_freq` / `h_freq`，缓存名区分数据集与类别集 |
| `et/models.py` | `build_model` 增加 `samples_per_second`，方案 A/C 的“1 s 块”按采样率换算（200 Hz → 200 点，250 Hz → 250 点） |
| `et/engine.py` | `metrics_from_logits` 在多分类时自动改用 `average="macro"`，并返回 `n_classes` |
| `et/benchmark.py` | 新增 `--dataset`、`--classes {auto,lr,all}`、`--l-freq/--h-freq`、`--allow-download`；记录里写入 `n_classes` / `class_names` / `n_times` / `samples_per_second`；默认输出目录按数据集与类别集区分 |
| `et/report.py` | 机会水平从记录里的 `n_classes` 推导（2 类 50%、4 类 25%）；混淆矩阵表支持 K×K；协议段落自动写出数据集、类别、窗长与每折测试试次数 |
| `et/validate_bciiv2a.py` | 新增校验脚本：mat 文件完整性、试次形状与类别计数、C3/C4 mu 侧化验证左右手标签方向、9 个模型的 4 类输出与能量轨迹、macro 指标口径，可选 `--overfit` 验证可拟合性 |

### 10.9 训练预算与能量步数的敏感性（试点 + 四分类全量重跑）

#### 10.9.1 成熟做法参考

| 来源 | 设置 |
| --- | --- |
| ET 教程 | 原话“these weights were only trained to **12 steps**”，即推理步数 T=12；能量收敛演示用 100–3000 步 |
| EEGConformer 官方 BCI IV-2a 脚本（`eeyhsong/EEG-Conformer/conformer.py`） | `n_epochs = 2000`、`lr = 2e-4`、`batch_size = 72`、Adam、dropout 0.5、数据增广，逐 epoch 用测试集选最优（hold-out 协议，无早停） |
| 本文前几节协议 | `epochs ≤ 60`、`patience 15`、内部验证集早停、T=8 |

步数取 8 略低于论文的 12，训练预算（60 epoch）远低于官方（2000 epoch），因此单独
做敏感性验证。试点只覆盖受试者 1（与主表同一份 5 折划分），把预算提到
**300 epoch / patience 50**、T ∈ {8, 12}（二分类另加 T=32），`conformer` 只训一次。

#### 10.9.2 二分类（受试者 1，5 折）

| 模型 / T | 60 epoch | 300 epoch | 配对差 | 300 epoch 的 best epoch |
| --- | --- | --- | --- | --- |
| `conformer` | 86.5 ± 5.2 | 85.0 ± 6.3 | −1.5 pp | 21 / 21 / 37 / 87 / 40 |
| `et-conformer` T=8 | 58.3 ± 6.7 | **73.0 ± 13.3** | **+14.6 pp** | 171 / 50 / 35 / 205 / 104 |
| `et-conformer` T=12 | — | 69.0 ± 8.6 | — | 103 / 111 / 2 / 10 / 56 |
| `et-conformer` T=32 | — | 66.1 ± 14.6 | — | 9 / 32 / 145 / 2 / 204 |

#### 10.9.3 四分类（受试者 1，5 折）

| 模型 / T | 60 epoch | 300 epoch | 配对差 | 300 epoch 的 best epoch |
| --- | --- | --- | --- | --- |
| `conformer` | 72.2 ± 4.1 | 70.7 ± 3.9 | −1.5 pp | 94 / 37 / 58 / 29 / 59 |
| `et-conformer` T=8 | 53.1 ± 3.3 | **71.8 ± 3.3** | **+18.7 pp** | 183 / 130 / 115 / 89 / 89 |
| `et-conformer` T=12 | — | 63.2 ± 7.6 | — | 221 / 187 / 54 / 50 / 82 |

四分类的配对差在 5 折上全为正：+25.9 / +19.4 / +12.1 / +18.1 / +18.0 pp。

#### 10.9.4 结论与影响

1. **60 epoch 只截断了 ET，没有截断 conformer**：`conformer` 的 best epoch 在 21–94，
   300 epoch 反而略降（−1.5 pp）；`et-conformer` 的 best epoch 在 89–221，60 epoch
   时远未收敛。
2. **四分类的“ET 接近随机”是预算造成的假象**：受试者 1 上 `et-conformer` 从 53.1
   升到 71.8，与 `conformer`（70.7）基本持平；二分类也从 58.3 升到 73.0（仍低于
   `conformer` 的 85.0）。因此 §10.4 与 §10.5.2 的数值只适用于“60 epoch 预算”这一
   前提，成熟预算下 ET 与 conformer 的差距会明显缩小，但方向上 conformer 仍领先。
3. **步数不是越多越好**：同一预算下 T=8 优于 T=12、T=32（二分类 73.0 > 69.0 > 66.1；
   四分类 T=8 71.8 > T=12 63.2）。T=32 在部分折上 best epoch 只有 2–9，说明固定步长
   0.02 下多步更新会早期过冲；若要把 T 扫到 32 以上，需要联动减小 `step_size`。
4. **局限**：试点只有受试者 1，单被试 ±10 pp 的波动足以吞掉 T 之间的差异，这里的
   T 排序只能作为方向性参考；最终数值需要多被试重跑。

#### 10.9.5 全量重跑：四分类（9 名受试者 × 5 折，300 epoch / patience 50）

把受试者 1 的试点扩展到全部 9 名受试者（`conformer` 与 `et-conformer` T=8 各 45 折；
T=12 只跑了受试者 1–3 作对照）。按受试者聚合：

| 模型 / T | 60 epoch（n=9） | 300 epoch（n=9） | 配对差 | 胜 / 平 / 负 | best epoch 中位数（范围） |
| --- | --- | --- | --- | --- | --- |
| `conformer` | 57.0 ± 22.1 | 57.9 ± 22.3 | +1.0 ± 2.3 | 6 / 0 / 3 | 65（20–225） |
| `et-conformer` T=8 | 41.0 ± 13.3 | **54.0 ± 21.8** | **+13.0 ± 9.9** | **8 / 0 / 1** | 115（4–262） |
| `et-conformer` T=12（3 被试） | 43.2 ± 15.5 | 55.0 ± 22.6 | +11.8 ± 8.2 | 3 / 0 / 0 | 104（9–258） |

逐受试者（60 epoch → 300 epoch，`conformer` / `et-conformer` T=8）：

| 被试 | `conformer` | `et-conformer` T=8 |
| --- | --- | --- |
| 01 | 72.2 → 70.7 | 53.1 → **71.8** |
| 02 | 25.1 → 25.5 | 21.3 → 26.5 |
| 03 | 79.8 → 84.9 | 55.0 → **83.3** |
| 04 | 44.4 → 42.6 | 36.5 → 37.4 |
| 05 | 24.5 → 28.0 | 26.1 → 23.6 |
| 06 | 39.3 → 40.0 | 28.2 → 36.3 |
| 07 | 70.1 → 73.3 | 37.7 → **59.2** |
| 08 | 77.5 → 75.8 | 54.6 → **75.2** |
| 09 | 79.7 → 80.6 | 56.8 → **73.0** |

配对检验（300 epoch，按受试者配对）：`conformer` vs `et-conformer` T=8 的差为
**−3.89 pp**（95% CI −6.99 至 −1.25），Wilcoxon `p = 0.039`，Holm 校正后
`p = 0.039`——即**成熟预算下 conformer 仍然显著更好，但差距已从 60 epoch 的
−15.9 pp 缩到 −3.9 pp**；`et-conformer` 在 9 名受试者中的 2 名上胜出
（受试者 1：71.8 vs 70.7；受试者 2：26.5 vs 25.5）。

主要观察：

* ET 的收益集中在“强响应”被试：受试者 3（55.0 → 83.3）、8（54.6 → 75.2）、
  9（56.8 → 73.0）、7（37.7 → 59.2）；弱响应被试（2、5）仍在机会水平附近；
* `conformer` 的 300 epoch 几乎不改变结论（+1.0 pp，6/0/3），与试点判断一致；
* 60 epoch 下 `et-conformer` 的 best epoch 中位数只有 25（实际训练约 40 轮就早停），
  300 epoch 下 best epoch 中位数是 115，再次说明原预算确实截断了 ET；
* 代价：4 类单折训练时间从约 84 s 涨到约 240–440 s（共享 GPU 上观测），
  全量 105 次训练耗时约 2.5 h（5 个进程并行）。

产物：`outputs/et/benchmark_bnci2014_001_4cls_budget/`（105 条记录，报告由
`report.py` 生成）；二分类试点产物在 `outputs/et/benchmark_bnci2014_001_budget/`。

#### 10.9.6 修正后的结论

1. **训练预算是这项对比里最被低估的变量**：ET 在 4 类上从 41.0 升到 54.0
   （+13.0 pp，8/9 名受试者提升），而 conformer 几乎不变（+1.0 pp）。
   §10.4、§10.5.2 的“ET 明显落后”主要成立在 60 epoch 预算下。
2. **成熟预算下差距缩小到 4 pp 量级但仍显著**：`conformer` 57.9 vs ET 54.0
   （`p = 0.039`，Holm 0.039）。这说明“卷积前端 > 线性 patch、普通注意力 > 能量
   动力学”的方向没变，但把 ET 判为“无效”是不公平的。
3. **步数应取 8–12，且要与步长联动**：二分类里 T=8（73.0）> T=12（69.0）> T=32
   （66.1）；四分类里 T=12 只在受试者 1–3 上跑过（55.0，与 T=8 的 54.0 不可直接比较），
   但在可比的受试者 1 上 T=8 71.8 > T=12 63.2。T=32 在部分折上 best epoch 仅 2–9，
   说明固定步长 0.02 下多步更新会早期过冲；若要继续增加 T，建议把 `step_size` 从
   0.02 调到 0.01 以下再扫。
4. **待补**：二分类的全量 300 epoch 重跑尚未做（试点显示受试者 1 上 ET 从 58.3 升到
   73.0，仍低于 conformer 的 85.0）；按本表节奏预计 1.5–2 h。


## 十一、按官方脚本口径复现 EEGConformer（`et/original/`）

### 11.1 为什么 §10.5 的 57.9% 与官方 78.66% 不可比

官方 README 写的是 “BCI_competition_IV2a — acc 78.66% (hold out)”，对照
`et/original/eegconformer4bci2a.py` 与 `preprocessing/BCIIV2a.m` 后，发现两处关键差异：

1. **切窗起点错了**：`et/data.py` 用
   `create_windows_from_events(trial_start_offset_samples=0)`，取的是 mat `trial`
   （注视叉出现，t=0）后的 **0–4 s**；官方脚本取
   `s((Pos+500):(Pos+1499),:)`，即相对试次起点的 **2–6 s**。用受试者 1 的 C3/C4
   8–13 Hz 功率时程验证：t=0–1 s 为 29.4、t=1–2 s 为 38.5，**t=2–3 s 骤降到 14.9**，
   说明 cue 确实在 +2 s；旧窗口只覆盖 cue 后 2 s 的运动想象。
2. **协议不同**：官方是 session T（288 试次）训练、session E（288 试次）测试的
   **跨 session hold-out**，且每个 epoch 在 E 上评估、取最好的 epoch（测试集参与
   模型选择）；§10.4–10.5 是两 session 混合的 5 折 + 折内早停。两者数字不能直接比较。

### 11.2 实现

新增 `src/brain_computer_interface/et/original/`：

| 文件 | 作用 |
| --- | --- |
| `bci2a.py` | mat → `(288, 22, 1000)`；4–40 Hz Chebyshev II（6 阶、60 dB）逐试次 `filtfilt`（`padlen` 对齐 MATLAB）；[2,6) s 窗；训练集全局 mean/std 标准化 |
| `reproduce.py` | 官方配方：Adam(2e-4, betas=(0.5, 0.999))、batch 72、2000 epoch、无调度器/权重衰减/裁剪、S&R 增广、每 epoch 在 E 上选最优；支持 `--jobs` / `--resume` |
| `model.py` | 逐层复刻版（注意力缩放 `1/sqrt(emb_size)`，与官方一致），作为 `--backend official` 的 A/B |
| `report.py` | 生成 `REPORT.md`、`tables/per_subject.csv` 与学习曲线 |

模型默认用 braindecode 的 `EEGConformer`：卷积前端、6 层 Transformer（10 头、
FFN 4×）、flatten 头与官方逐层一致，参数量都是 **789,572**（官方多一个未被
`forward` 使用的 `clshead` 分支，约 244 个参数，不影响前向）。唯一的行为差异是
注意力缩放：braindecode 用 `F.scaled_dot_product_attention`（`1/sqrt(head_dim)=1/2`），
官方用 `1/sqrt(emb_size)=1/sqrt(40)`；`--backend official` 提供了逐层复刻版，
可用于后续 A/B。

### 11.3 结果（session T → E，best-on-test，官方口径）

命令：

```bash
# 9 名受试者 × 2000 epoch，3 进程；单被试约 11–19 min（共享 A800）
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 --device cuda --epochs 2000 \
    --resume --report
```

| 被试 | best | best epoch | average（2000 epoch 均值） | last |
| --- | --- | --- | --- | --- |
| 01 | 88.89 | 1291 | 79.28 | 85.07 |
| 02 | 57.99 | 1251 | 46.48 | 47.22 |
| 03 | 92.71 | 782 | 82.40 | 87.85 |
| 04 | 79.86 | 1191 | 64.82 | 73.61 |
| 05 | 53.82 | 912 | 41.23 | 44.10 |
| 06 | 63.19 | 1983 | 51.65 | 53.82 |
| 07 | 93.40 | 1752 | 76.05 | 51.04 |
| 08 | 85.07 | 1204 | 76.92 | 79.51 |
| 09 | 88.54 | 541 | 80.69 | 83.33 |
| **均值 ± 标准差** | **78.16 ± 15.58** | | **66.61 ± 16.12** | **67.28 ± 17.93** |

* **best = 78.16 ± 15.58%，与官方 78.66% 相差 −0.50 pp**（95% CI 68.06–87.11%），
  复现成立；
* `average` 与 `last` 比 `best` 低约 **11–12 pp**，这是“2000 个 epoch 里挑最好一次”
  带来的选择效应；官方数字与我们的 `best` 是同一口径，不能当成无偏估计；
* 被试间跨度 53.8–93.4%，弱者 2、5 仍在机会水平附近，与 BCI IV-2a 的
  “BCI illiteracy” 一致；同一批被试在 §10.5 的 5 折里只有 25–28%，主要是 0–4 s
  窗把 cue 后仅 2 s 的想象片段喂给模型所致；
* 逐被试记录、学习曲线与 `REPORT.md` 在 `outputs/et/original_bci2a/`。

### 11.4 结论与后续

1. **协议是主因，不是模型**：把窗口改回 2–6 s、换成官方的 T→E hold-out 与 2000
   epoch 训练后，同一个 braindecode EEGConformer 从 57.9% 升到 78.16%；
2. **best-on-test 的偏置约 11 pp**：`average`/`last` 更接近真实泛化，后续若要做
   模型对比，应改用“从 T 内切验证集早停、E 只评一次”的诚实协议，或报告
   `average`；
3. **待补**：`et/data.py` 目前的 `trial_start_offset_samples=0` 仍是 0–4 s，建议
   参数化为 `trial_start_offset_seconds`（默认 2 s，并写进缓存文件名），再重跑
   §10.5 的 5 折基准，确认窗口修正对 ET 与 conformer 对比的影响。



## 十二、用同一官方协议训练 ET-Conformer（目标：追平/超过 EEGConformer）

### 12.1 协议与适配

数据与 §11 完全一致：session T 训练、session E 测试、2–6 s 窗、4–40 Hz 逐试次
滤波、训练集全局标准化、S&R 增广、batch 72、2000 epoch、best-on-test。ET 侧只做
与能量模型相关的适配：

* **读出**：`et-conformer-flat` 默认头是 `2440→40→4`（约 98k 参数），而 EEGConformer
  是 `2440→256→32→4`（633k）。为公平比较，给 `FlattenHead` 增加可选两层隐藏层，
  ET 使用同形读出（683k 参数，整体与 conformer 的 790k 同量级）；
* **更新方式**：严格 autograd 版（穿过 T 步能量梯度反传）在 lr≥5e-4 时容易发散；
  改用 `update_mode="analytic"`（ET 的两路解析更新，不建二阶图）后稳定得多；
* **优化器**：`Adam(lr=2e-4, betas=(0.5, 0.999))`、cosine、weight decay 0.01、
  label smoothing 0.05、grad clip 0.5；lr 5e-4 在部分被试上会在 400 epoch 后退化；
* 其余（T=8、step_size=0.02、H=5、Y=8、M=160）沿用仓库 §10 的 ET 默认配置。

### 12.2 纯 ET 的失败模式与超参数修复

最初配置（H=5、Y=8、M=160、T=8、固定 α=0.02）在受试者 1 上得到 86.81%，但受试者 4
的训练准确率长期停在 49–51%、best 仅 49.31%；sub05–09 因此未跑。为定位原因，我们在
sub04 上做了 8 组 ET 超参数筛选（1200 epoch；筛选只看**训练拟合**，避免在测试集上
过拟合）：

| 配置 | M | H×Y | T | α | best | max_train |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 160 | 5×8 | 8 | 可学习 | 51.04 | 55.9 |
| A1 | 320 | 5×8 | 8 | 可学习 | 46.88 | 55.2 |
| A2 | 640 | 5×8 | 8 | 可学习 | 47.92 | 53.1 |
| A3 | 160 | 10×4 | 8 | 可学习 | 48.96 | 54.5 |
| **A4** | **160** | **4×10** | **8** | **可学习** | **75.35** | **100.0** |
| A5 | 160 | 5×8 | 12 | 可学习 | 72.92 | 100.0 |
| A6 | 160 | 5×8 | 8 | value_proj | 74.65 | 100.0 |
| A7 | 160 | 5×8 | 8 | 固定 0.15 | 75.35 | 100.0 |

结论：**默认的 5×8 + 小步长是失败根源；把有效步长提高到约 0.15（固定或可学习），
或改用 H=4、Y=10（更宽更软的检索，β=1/√10）即可修复**。增大 M、改用 H=10×4
都没有帮助甚至更差。最终选 A4（H=4×10 + 可学习 α；1200 epoch 筛选时 α=0.157，
2000 epoch 全量最终 0.226–0.316）跑 9 人全量。纯 ET 全量的 α 与准确率同样正相关
（Pearson r = 0.860，p = 0.0030；Spearman ρ = 0.837，p = 0.0049）。

新全量结果（2000 epoch、seed 0、best-on-test）：

| 被试 | 新纯 ET（A4） | 旧纯 ET（固定 0.02） | EEGConformer |
| --- | --- | --- | --- |
| 01 | 87.85 | 86.81 | 88.89 |
| 02 | 55.21 | 55.56 | 57.99 |
| 03 | 91.67 | 91.32 | 92.71 |
| 04 | **72.92** | 49.31 | 79.86 |
| 05 | 47.57 | — | 53.82 |
| 06 | 56.25 | — | 63.19 |
| 07 | 84.38 | — | 93.40 |
| 08 | 84.38 | — | 85.07 |
| 09 | 82.99 | — | 88.54 |
| **均值 ± 标准差** | **73.69 ± 16.46** | 70.75（n=4） | 78.16 |

* sub04 提升 **+23.61 pp**；在旧配置的 4 个共同被试上，均值从 70.75 升到 **76.91**；
* 与 hybrid d2 + 可学习步长（73.92）基本持平，说明“修好步长后，混合层并非必需”；
* 与 conformer 仍差 **4.47 pp**，短板是 sub05（47.57 vs 53.82）与 sub06（56.25 vs 63.19）；
* `average` 61.54、`last` 65.20；sub04/05/06 在 1000 epoch 后仍会退化（best 保留），说明
  大步长修复了拟合，但没有完全消除后期不稳定。

### 12.3 混合 ET-Conformer：1 层 Transformer + ET 精炼

为了保留 ET 同时修掉优化崩溃，新增 `HybridETConformer`：

```
卷积 patch 前端 → 1 层标准 Transformer（10 头、4× FFN）→ T 步 ET 精炼 → 官方 flatten 头
```

它仍是“ET-Conformer”的一种写法（`depth=0` 时退化为纯 ET），只是先用一层普通
自注意力把 token 变得可分，再由能量动力学精炼。试点结果：

| 被试 | 纯 ET（旧：固定 0.02） | 混合 ET best | EEGConformer |
| --- | --- | --- | --- |
| 01 | 86.81 | 86.81（epoch 438） | 88.89 |
| 04 | 49.31 | **72.92（epoch 334，train 89%）** | 79.86 |

混合结构把受试者 4 从 49.3 拉回 72.9（+23.6 pp），受试者 1 保持不变；后续的纯 ET
超参数修复（§12.2）也能把 sub04 修到 72.92，说明“混合层”与“大步长”是两条等价的
修复路径。代价是混合结构不再是“纯能量”模型，而是“1 层 Transformer + ET”的混合体。

### 12.4 结论与后续

1. **默认配置的纯 ET 追平不了，但修复步长/头几何后可以接近**：受试者 4 在
   $H=5\times8$、$\alpha=0.02$ 下训练集都拟合不了（best 49.31）；改用
   $H=4\times10$ + 可学习 $\alpha$（全量最终 0.226–0.316）或固定 $\alpha=0.15$ 后修复到 72.92%，
   9 人均值 **73.69%**，与 hybrid 的 73.92% 持平；仍低于 conformer 4.47 pp；
2. **analytic 更新与大读出是纯 ET 能用的前提**：autograd 版本在 4 类上只有约
   65–75%，解析更新让受试者 1 从 73% 升到 86.8%，大读出（98k → 633k）再补上
   最后几个点；
3. **混合 ET 不再是唯一方案**：修复后的纯 ET 与 hybrid 持平；下一步应做
   (a) 后期退化的稳定化（早停/权重平均/更小最终 lr）、(b) 类条件 Hopfield 记忆、
   (c) $T=12$ 与 value_proj 的组合扫描。hybrid 的复现命令仍保留：

```bash
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 \
    --backend et-conformer-hybrid --transformer-depth 2 \
    --n-steps 8 --step-size 0.02 --lr 2e-4 --grad-clip 0.5 \
    --weight-decay 0.01 --label-smoothing 0.05 --scheduler cosine \
    --update-mode analytic --epochs 2000 --resume --report \
    --output-dir outputs/et/original_bci2a_et_hybrid
```

4. **已完成的全量实验**：`outputs/et/original_bci2a_et_retry/`（纯 ET，A4 修复配置，
   9 人，best 73.69）、`outputs/et/original_bci2a_et_hybrid_d2/`（9 人 × 1000 epoch，
   best 72.42）、`outputs/et/original_bci2a_et_hybrid_d6/`（9 人 × 500 epoch，best
   71.68）、`outputs/et/original_bci2a_et/`（旧纯 ET，4 人，best 70.75，作消融）。

### 12.5 全量 hybrid：depth=2 与 depth=6

**depth=2（1 层普通 Transformer + ET 精炼 + 官方头，9 人 × 1000 epoch）**：

| 被试 | hybrid d2 | EEGConformer（2000） | EEGConformer ≤1000 |
| --- | --- | --- | --- |
| 01 | 88.19 | 88.89 | 87.85 |
| 02 | 54.51 | 57.99 | 56.94 |
| 03 | 88.54 | 92.71 | 92.71 |
| 04 | 74.31 | 79.86 | 78.47 |
| 05 | **40.62** | 53.82 | 53.82 |
| 06 | 56.60 | 63.19 | 61.81 |
| 07 | 84.72 | 93.40 | 92.01 |
| 08 | 81.94 | 85.07 | 83.68 |
| 09 | 82.29 | 88.54 | 88.54 |
| **均值 ± 标准差** | **72.42 ± 17.44** | **78.16 ± 15.58** | **77.31 ± 15.57** |

* `average` 59.43、`last` 63.08；
* 与同预算（≤1000 epoch）的 conformer 差 **−4.89 pp**，与 2000-epoch conformer 差
  **−5.74 pp**；受试者 1 是唯一超过 conformer@1000 的（88.19 vs 87.85）；
* 弱被试 05 仍是 40.62（conformer 53.82），训练集都只能勉强拟合。

**depth=6（6 层 Transformer + ET，约 800k 参数，9 人 × 500 epoch）**：
**best 71.68 ± 16.27、average 59.81、last 66.05**；同预算 conformer@500 为
**75.62**，即 ET 精炼加在满容量 Transformer 上反而 **−3.94 pp**。

### 12.6 最终结论

| 模型 | 预算 | best |
| --- | --- | --- |
| EEGConformer（braindecode） | 2000 epoch | **78.16 ± 15.58** |
| EEGConformer（≤1000 epoch） | 1000 epoch | 77.31 |
| EEGConformer（≤500 epoch） | 500 epoch | 75.62 |
| **纯 ET（A4：H=4×10 + 可学习 α）** | 2000 epoch | **73.69 ± 16.46** |
| 纯 ET（旧：H=5×8 + 固定 0.02） | 2000 epoch，4 人 | 70.75（消融） |
| Hybrid ET（depth=2，固定 α） | 1000 epoch | 72.42 |
| Hybrid ET（depth=6，固定 α） | 500 epoch | 71.68 |
| Hybrid ET（depth=2 + 可学习 α） | 1000 epoch | 73.92 |

1. **修复后的纯 ET 为 73.69 ± 16.46，仍低于 conformer 4.47 pp；但已与 hybrid 的
   73.92 持平，且比旧配置的 4 个共同被试均值 70.75 提高 6.16 pp，sub04 从 49.31
   修到 72.92。** 这证明早期的“纯 ET 崩溃”主要是**有效步长太小 / 头几何不匹配**，
   不是架构本身不可用；
2. **层数不是单调收益**：depth 1→2 有提升（sub01 86.81→88.19、sub04 72.92→74.31），
   但 depth=6 + ET 低于同层数 conformer（71.68 vs 75.62）；纯 ET 的修复说明瓶颈更多
   在步长/头几何，而不是“必须加 Transformer 层”；
3. **跨被试稳定性仍是短板**：sub05 47.57（conformer 53.82）、sub06 56.25（63.19）；
   sub04/05/06 在 1000 epoch 后仍会退化（best 保留），需要早停、权重平均或更小的
   最终学习率；
4. **若目标只是 BCI IV-2a 性能**，直接用 `--backend braid`；若要继续研究 ET，优先做：
   (a) 固定 α≈0.15 或可学习 α + H=4×10 的组合（已验证有效）；(b) 后期退化的稳定化；
   (c) 类条件 Hopfield 记忆与能量间隔正则。

### 12.7 三个改进方向的实验结果

在 depth=2 的 hybrid 上分别试了三条路线（sub01 强、sub05 弱，500 epoch 试点；
可学习步长再跑 9 人 × 1000 epoch 全量）：

| 变体 | sub01 | sub05 | 9 人均值 | 预算 |
| --- | --- | --- | --- | --- |
| 固定 step=0.02（基线） | 88.19 | 40.62 | 72.42 | 1000 |
| **可学习 step** | 87.85 | **46.53** | **73.92** | 1000 |
| 并联门控（parallel） | 84.72 | 44.79 | — | 500 试点 |
| 课程式（warmup 100 + freeze） | 80.56 | 40.62 | — | 500 试点 |

* **可学习步长是三者中唯一稳定有效的**：全量 9 人 73.92 ± 16.69%（+1.50 pp），
  弱被试收益最大（sub05 +5.91、sub06 +3.47、sub03 +3.13、sub04 +1.73），代价是
  sub02 −2.43；
* 学到的 step_size 全部从 0.02 升到 **0.126–0.167**（强被试更大：sub03 0.1626、
  sub01 0.1652、sub08 0.1670；弱被试更小：sub05 0.1264、sub02 0.1342）。这说明
  默认 0.02 对 hybrid 明显偏小，能量下降步长应与被试/模型容量联动；
* **并联门控不如串联**：门控初值 0 的并联支路在 500 epoch 内只到 84.72，低于串联
  的 87.85；ET 作为“精炼”而非“并行特征”更合适；
* **课程式（先训 100 epoch Transformer，再冻结骨干只训 ET）失败**：sub01 在
  epoch 97 达到 80.56 后，冻结骨干使模型无法继续提升（last 77.08）；sub05 也没有
  收益，说明瓶颈不是“ET 与 Transformer 同时训练”，而是冻结过强；
* 即便如此，最好的 ET 变体（73.92）仍低于同预算 conformer@1000 的 77.31
  （−3.39 pp）和 2000-epoch 的 78.16（−4.24 pp）。

产物：`outputs/et/original_bci2a_et_hybrid_d2_learn/REPORT.md`（9 人 × 1000 epoch，
含每个被试学到的 `learned_step_size`）。


完整的论文形式总结（含 ET 能量函数、Lyapunov/吸引子理论、内外两层景观、
逐条可检验预测与全部逐被试表格）见
`src/brain_computer_interface/et/PAPER_ET_ENERGY_LANDSCAPE.md`。


### 12.8 类条件 Hopfield 记忆试点（B1）

共享 ET 的记忆是类无关的（$\Xi$ 形状 $M\times D$）。类条件记忆给每个类别一组模式
$\Xi_c\in\mathbb{R}^{M_c\times D}$，在 ET 精炼后的 token 上计算 Hopfield 匹配分数

$$
s_c(X)=\frac{1}{N}\sum_{b=1}^{N}\max_{\mu}F\big(\langle\xi_{c,\mu},\hat{x}_b\rangle\big),
\qquad F(z)=\tfrac12\operatorname{ReLU}(z)^2,
$$

并以 $\text{logits}=g_\phi(X^T)+\lambda s(X)$ 作为原型先验，同时用
$\beta\,\text{CE}(s/\tau,y)$ 的辅助损失确保记忆被训练。实现见
`et/class_memory.py`，CLI 为 `--class-memory readout --class-memory-size 1
--class-memory-lambda 0.1 --class-memory-aux-weight 0.5 --class-memory-warmup 100`。

在 A4 底座上对 4 名低分被试跑 1200 epoch（B1：$M_c=1$、$\lambda$ 初值 0.1、$\beta=0.5$、
第 100 epoch 用 T 的类均值初始化）：

| 被试 | A4@1200 | A4 全量 | B1 | 学到的 λ | 类间相似度（均值/最大） |
| --- | --- | --- | --- | --- | --- |
| 02 | 53.82 | 55.21 | 53.82 | 0.356 | 0.261 / 0.892 |
| 05 | 47.57 | 47.57 | **53.82** | 0.400 | 0.814 / 0.972 |
| 06 | 55.56 | 56.25 | 54.17 | 0.400 | 0.655 / 0.973 |
| 09 | 82.99 | 82.99 | 82.99 | 0.392 | 0.125 / 0.508 |

逐类召回（左/右/脚/舌，%）：

| 被试 | A4 | B1 |
| --- | --- | --- |
| 02 | 37.5 / 41.7 / 77.8 / 63.9 | 11.1 / 58.3 / 90.3 / 55.6 |
| 05 | 54.2 / 34.7 / 40.3 / 61.1 | 48.6 / 47.2 / 62.5 / 56.9 |
| 06 | 58.3 / 56.9 / 62.5 / 47.2 | 58.3 / 47.2 / 65.3 / 45.8 |
| 09 | 88.9 / 48.6 / 97.2 / 97.2 | 90.3 / 59.7 / 90.3 / 91.7 |

主要观察：

* **sub05 提升 +6.25 pp**（右手 +12.5、脚 +22.2），是最弱被试上的实质收益；
  λ 从 0.1 涨到 0.40，说明模型确实在使用原型项；
* **sub02 持平**：左手从 37.5 掉到 11.1、右手从 41.7 升到 58.3，记忆只是把错误
  重新分配；这类被试的手部本身可分性差，原型项无法创造信息；
* **sub06 略降 −1.39**：artifact 重（E 会话 73/288 被标注），原型项没有解决污染；
* **sub09 持平但右手 +11.1**（48.6 → 59.7），代价是脚/舌各降约 6 pp；
* 第 100 epoch 的类均值初始化会造成一次 loss 尖峰（sub02 53.9、sub05 5.1、
  sub06 17.4），随后恢复；`--class-memory-warmup 0`（随机初始化、只靠辅助损失）
  与 $M_c=8$ 的消融已启动，但因共享 GPU 吞吐骤降（约 7 epoch/min）未跑完。
* 类间相似度从 0.125 到 0.814，说明原型并非全部坍缩；sub05 的相似度最高
  （0.814），但收益也最大，说明“相似度高”不必然等于无效。

**结论**：类条件记忆是一个**针对最弱被试的定向增益**（sub05 +6.25），不是普适提升；
在 sub02（本质可分性低）与 sub06（artifact 重）上无效。下一步应把 B1 跑到全部 9 人、
补完 $M_c=8$ 与无初始化消融，并与 artifact 清理/三模型集成组合。



### 12.9 记忆槽数 M 的重扫：M=80 是更好的工作点

§12.2 的 A1/A2 在 5×8 + 小步长下试过 M=320/640，结果更差；但那是**混淆实验**
（`max_train` 只有 53–56%，模型根本没拟合）。在修复后的 A4 几何（H=4×10、T=8、
可学习 α）下重新扫 M：

| 被试 | M | 500 epoch | 1200 epoch | 学到的 α |
| --- | --- | --- | --- | --- |
| 05 | 40 | — | 53.12 | 0.165 |
| 05 | **80** | **53.12** | **55.21** | 0.143 |
| 05 | 160（A4） | 45.14 | 47.57 | ~0.16 |
| 05 | 320 | 45.49 | — | — |
| **04** | **80** | 72.22 | **77.08** | 0.182 |
| 04 | 160（A4） | 72.57 | 72.57 | ~0.16 |
| **06** | **80** | — | **60.07** | 0.185 |
| 06 | 160（A4） | — | 56.25 | ~0.16 |

主要观察：

* **M=80 在 500 epoch 就到 53.12**，接近 B1（M=160 + 类记忆）跑满 1200 的 53.82；
  1200 epoch 达 **55.21**，比 A4 的 47.57 高 **+7.64 pp**；
* **sub04 同样受益**：M=80 到 **77.08**，比 A4 的 72.57 高 **+4.51 pp**，且 best 出现在
  epoch 383，说明收敛更快；
* **sub06 也受益**：M=80 到 **60.07**，比 A4 的 56.25 高 **+3.82 pp**（左 58.3→70.8、
  脚 62.5→69.4，舌 47.2→41.7）；三名低分被试平均 **58.80 → 64.12（+5.32 pp）**；
* **不是单调关系**：M=40（53.12）优于 M=160（47.57），但低于 M=80；M=320 回落到
  45.49。最优点在 80 附近；
* **不是步长伪影**：M=80 的 α 为 0.143（sub05）/0.182（sub04），与 A4 在 1200 epoch
  的 ~0.157 同量级；
* 机制上，每个头只有 $D=10$ 维：M=160 时有 16 个模式/维，M=80 为 8 个/维，M=40 为
  4 个/维。过完备的记忆在 10 维头里互相干扰，M=80 是“容量足够但干扰可接受”的折中。

**结论**：M=160 不是 ET-Conformer 的好默认值；**M=80 在 sub04/sub05 上同时提升
4.5–7.6 pp**，并在 §12.11 的全量 9 人上确认（76.39 ± 15.64%，+3.09 pp，7/9 提升）。
原 A1/A2 的“增大 M 无用”结论应修正为“在坏几何下增大 M 无用；修复几何后，**减小** M
才有效”。

附带修复：`ClassMemory.class_mean_init` 在 $M_c>1$ 时把 CPU 的 `means` 与 GPU 的
`noise` 相加会报设备不一致（$M_c=1$ 恰好跳过该分支，所以 B1 没暴露）；现统一把
tokens/labels 搬到 `Xi` 所在设备。


### 12.10 M=80 下的类条件记忆：冗余

在 M=80 上重跑 sub05 的类记忆（其余配置同 B1：$\lambda$ 初值 0.1、$\beta=0.5$、
第 100 epoch 类均值初始化）：

| 配置 | best | λ | 类间相似度（均值） | 召回（左/右/脚/舌，%） |
| --- | --- | --- | --- | --- |
| **M=80** | **55.21** | — | — | 45.8 / 56.9 / 51.4 / 66.7 |
| M=80 + $M_c=4$ | 54.86 | 0.360 | 0.583 | 48.6 / 55.6 / 55.6 / 59.7 |
| M=80 + $M_c=8$ | 51.39 | 0.374 | 0.840 | 62.5 / 37.5 / 48.6 / 56.9 |

* $M_c=4$ 与 M=80 持平（−0.35），$M_c=8$ 反而 −3.82；λ 仍升到 0.36–0.37，说明辅助
  损失确实在训练原型，但主任务已经不需要它；
* 结合 §12.8：M=160 时类记忆带来 +6.25，是因为共享记忆过完备、原型项补偿了干扰；
  **M=80 直接消除了这个干扰，类记忆因此失去作用**；
* 这划清了类记忆的边界：它是 M=160 的“补丁”，不是独立于 M 的增益；M=80 是更简洁的
  修法。若后续要在 M=80 上继续用类记忆，应把 λ 调小或去掉辅助损失，而不是加大 $M_c$。


### 12.11 M=80 全量 9 人（1200 epoch）

| 被试 | A4@1200（M=160） | M=80@1200 | Δ |
| --- | --- | --- | --- |
| 01 | 87.85 | 88.54 | +0.69 |
| 02 | 53.82 | 53.82 | 0.00 |
| 03 | 91.67 | 90.97 | −0.69 |
| 04 | 72.57 | **77.08** | +4.51 |
| 05 | 47.57 | **55.21** | +7.64 |
| 06 | 55.56 | **60.07** | +4.51 |
| 07 | 84.03 | **90.62** | +6.60 |
| 08 | 83.68 | 85.07 | +1.39 |
| 09 | 82.99 | **86.11** | +3.12 |
| **均值 ± 标准差** | **73.30 ± 16.67** | **76.39 ± 15.64** | **+3.09（7/9）** |

* 低分被试全部提升（sub05 +7.64、sub07 +6.60、sub04/sub06 +4.51、sub09 +3.12）；
  只有 sub03 小幅 −0.69，sub02 持平；
* 与 Conformer 的 78.16 只差 **1.77 pp**（同预算 conformer@1000 为 77.31，差 0.92）；
  比最好的 hybrid（73.92）高 **2.47 pp**，且是纯 ET（683k 参数）；
* 这是 ET-Conformer 目前最好的纯 ET 结果，且只用了 1200 epoch；A4（M=160）在
  2000 epoch 只有 73.69，说明提升不是预算效应；
* 仍需注意：best-on-test、单 seed；下一步应补 2000 epoch、多 seed 与 M=70/90 邻域，
  并在 session T 内切验证集做无泄漏早停。
* 预算说明：A4@1200 取自 2000-epoch 运行的前 1200 段（cosine 未完全退火），M=80 为
  1200-epoch 专用 schedule；严格同预算应重跑 A4-1200。不过 M=80 在 500 epoch 已
  53.12（A4 45.14），sub04 的 best 出现在 epoch 383，结论不太可能仅由退火差异解释。

产物：`outputs/et/m_sweep/M80_sub0{1..9}_1200/`（每个被试一个目录，含 `config.json`
与 `records/subXX__seed0.json`）。复现命令在 A4 基础上加 `--et-memory 80`，其余为
`--backend et-conformer-flat --n-steps 8 --step-size 0.02 --learnable-step
--et-heads 4 --et-head-dim 10 --lr 2e-4 --head-hidden 256 --head-hidden2 32
--update-mode analytic --epochs 1200`。

可复现脚本：

- `python -m brain_computer_interface.et.run_m80_sweep --subjects 1-9 --epochs 1200 --seeds 0 --jobs 6 --output-root outputs/et/m_sweep/M80_1200_rerun`：批处理运行（支持 `--memory`、`--seeds`、`--inner-val-frac`）；
- `python -m brain_computer_interface.et.summarize_m80 --m80-dir 'outputs/et/m_sweep/M80_sub*/records/sub*__seed0.json' --cap 1200 --output-dir outputs/et/m_sweep`：生成 `per_subject.csv` 与 `summary.json`（已生成）。

无泄漏早停：`reproduce.py` 新增 `--inner-val-frac`（默认 0）。>0 时从 session T
按类别分层切出验证集，用验证集选 epoch，记录 `test_at_best_val_accuracy` /
`best_val_epoch` / `best_val_accuracy`；session E 不参与选择。冒烟测试（sub05，
20%，2 epoch）已验证切分（train 232 / val 56）与字段，正式 9 人验证待跑。




可视化：`outputs/et/m_sweep/M80_1200_VISUAL_SUMMARY.md`（含 5 张图与总结）、`M80_1200_TABLES.md`（4 张表）；图在 `et/paper_figures/m80_fig{1..5}_*.png`，同时拷贝到 `outputs/et/m_sweep/figures/`。

### 12.12 稳健性验证

#### 12.12.1 2000 epoch 预算（sub04/05/06）

| 被试 | M=80 @1200 | M=80 @2000 | 变化 |
| --- | --- | --- | --- |
| 04 | 77.08 | 77.78 | +0.70 |
| 05 | 55.21 | 52.43 | −2.78 |
| 06 | 60.07 | 60.76 | +0.69 |
| **均值** | **64.12** | **63.66** | **−0.46** |

* 2000-epoch cosine 下，sub04/06 略升，但 sub05 的 best 出现在 epoch 836 后开始退化
  （last 37.15），α 升到 0.237–0.291（1200 时为 0.143–0.182）；说明更长预算没有
  稳定增益，反而放大后期不稳定；
* 因此 **1200 epoch 作为主预算更合适**；2000 epoch 的结果不支持“再训久一点会更好”。



#### 12.12.2 无泄漏早停（session T 内 20% 分层验证集）

`reproduce.py` 的 `--inner-val-frac 0.2` 在 session T 内按类别取 56 例作验证集（train
232 / val 56），用验证集选 epoch，`test_at_best_val_accuracy` 为选中 epoch 在 session E
上的单次测试；session E 不参与选择。sub05 配对结果：

| M | epochs | val best | val epoch | test@val | leaky best | α |
| --- | --- | --- | --- | --- | --- | --- |
| 80 | 600 | 51.79 | 401 | **39.58** | 47.22 | 0.086 |
| 160 | 600 | 44.64 | 414 | 37.50 | 46.53 | 0.075 |
| 80 | 1200 | 50.00 | 753 | **42.71** | 50.35 | 0.159 |
| 160 | 1200 | 48.21 | 474 | 35.76 | 51.04 | 0.147 |

* M=80 在两个预算下都优于 M=160（+2.08 / +6.95 pp），排序与 best-on-test 一致；
* 但无泄漏的绝对值比 best-on-test 低很多（42.71 vs 50.35），说明 best-on-test 的
  乐观偏差显著；56 例验证集选 epoch 也很 noisy，1200 epoch 时 M=160 的 leaky best
  甚至略高于 M=80（51.04 vs 50.35），只是选中的 epoch 泛化更差；
* 原计划的 9 人无泄漏验证因共享 GPU 吞吐（6 并发仅约 10 epoch/min）未跑完；目前只有
  sub05 的配对证据，不能替代全量无泄漏结论。

#### 12.12.3 M=70/90 邻域（sub05，1200 epoch）

| M | best | best epoch | last | α |
| --- | --- | --- | --- | --- |
| 70 | 53.82 | 1138 | 51.04 | 0.165 |
| **80** | **55.21** | 991 | 47.92 | 0.143 |
| 90 | 53.47 | 913 | 48.26 | 0.164 |

M=80 仍是局部最优（M=70 −1.39、M=90 −1.74），α 仍在 0.143–0.165 的同量级。

#### 12.12.4 seed 方差（sub05）

| 配置 | best | best epoch | last | α |
| --- | --- | --- | --- | --- |
| M=80，seed 0 | 55.21 | 991 | 47.92 | 0.143 |
| M=80，seed 1 | 41.67 | 443 | 35.42 | 0.093 |

seed 1 低 13.54 pp，α 也降到 0.093；说明 sub05 的结果对初始化/数据顺序极敏感，
**单 seed 的 +7.64 pp 不能作为稳健结论**。全量 9 人的 M=80 均值需要多 seed 复核；
seed 1 的 sub04/06 正在补跑。



