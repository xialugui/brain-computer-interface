# lixinling 静息态 EEG 数据集（AD vs HC）分析说明

本目录存放 AD（阿尔茨海默病）与 HC（健康对照）两类被试的静息态睁眼 EEG。
本文记录数据布局、采集参数、预处理流程、QC 结果与本次全量（23 名被试）的
组间探索性统计，分析代码全部位于 `src/brain_computer_interface/lixinling/`。

## 1. 数据概况

| 组别 | 人数 | 存放形式 | 被试标识 | 静息态文件命名示例 |
| --- | ---: | --- | --- | --- |
| AD | 7 | 已解压目录 `data/ad/<被试>/` | `1-fanjigang`、`2-wumeiling`、`3-hujiaxiang`、`4-wangmeizi`、`7-zhanghongrui`、`8-zhaicongkun`、`9-licuihua` | `fanjigang_resting_pre.cdt`、`wumeiling_rest.cdt`、`licuihua_EEG_resting.cdt` |
| HC | 16 | zip 包 `data/hc/sub*.zip`（`sub1.zip` … `sub16.zip`） | `sub1` … `sub16` | `sub1/Healthy_sub1_EEG_resting.cdt` |

* 合计 23 名被试；AD 用解压目录、HC 用 zip，两种形式均可由
  `dataset.list_subjects()` 统一发现。
* 每名被试除静息态外还有一份 oddball 记录，不在本次分析范围内
  （`8-zhaicongkun` 只有静息态，无 oddball）。
* 静息态时长 304.2–422.9 s（约 5–7 分钟，睁眼）。

## 2. 记录格式与采集参数

* 格式：CURRY 9 / SynAmps 导出，`.cdt`（无文件头，sample-major 交织的
  `float32`，小端）+ `.cdt.dpo`（UTF-8 BOM 文本头，记录元信息与电极坐标）。
* 通道：65 列 = 62 导 EEG（10–20 扩展导联，含 `Fp1`、`AF7`、`POz`、`Iz` 等）
  + `VEO`、`HEO`、`Trigger`；在线参考 FCz（不在 62 导内），地线 AFz。
* 采样率 1000 Hz，数据单位 µV（`.dpo` 中 `DataFormat = 6`、`DataUnit = uV`）。
* 采集设备均为同一台 SynAmps（EasyCap 64 TMS 配置），采集日期为
  2026-08-26 至 2026-12-04，AD 与 HC 交错采集，不存在整组设备/批次差异。
* `hc/sub15.zip` 的静息态缺 `.cdt.dpo`，读取时借用同一 zip 内 oddball 的
  导联与坐标信息，并按文件大小推断 `NumSamples = 338000`（338.0 s）。
* 本数据自带的 `VEO`/`HEO` 两导实为噪声（幅度 2–3 mV 且与额极导相关约为 0），
  不能作为眼电参考，预处理时直接丢弃，见第 4 节。

## 3. 被试清单与采集时间

| 被试 | 组别 | 静息态文件 | 采集时间 |
| --- | --- | --- | --- |
| `AD-1-fanjigang` | AD | `fanjigang_resting_pre.cdt` | 2026-08-31 09:23 |
| `AD-2-wumeiling` | AD | `wumeiling_rest.cdt` | 2026-10-19 14:21 |
| `AD-3-hujiaxiang` | AD | `hujiaxiang_rest_pre.cdt` | 2026-09-15 09:11 |
| `AD-4-wangmeizi` | AD | `wangmeizi_rest_pre.cdt` | 2026-09-01 15:03 |
| `AD-7-zhanghongrui` | AD | `zhanghongrui_rest.cdt` | 2026-11-18 15:24 |
| `AD-8-zhaicongkun` | AD | `zhaicongkun_rest.cdt` | 2026-11-25 09:08 |
| `AD-9-licuihua` | AD | `licuihua_EEG_resting.cdt` | 2026-12-04 11:03 |
| `HC-sub1` | HC | `sub1/Healthy_sub1_EEG_resting.cdt` | 2026-08-26 08:55 |
| `HC-sub2` | HC | `sub2/Healthy_sub2_EEG_resting.cdt` | 2026-08-28 13:38 |
| `HC-sub3` | HC | `sub3/Healthy_sub3_EEG_resting.cdt` | 2026-08-27 09:02 |
| `HC-sub4` | HC | `sub4/Healthy_sub4_EEG_resting.cdt` | 2026-09-01 09:21 |
| `HC-sub5` | HC | `sub5/Healthy_sub5_EEG_resting.cdt` | 2026-09-03 13:38 |
| `HC-sub6` | HC | `sub6/Healthy_sub6_EEG_resting.cdt` | 2026-09-04 13:38 |
| `HC-sub7` | HC | `sub7/Healthy_sub7_EEG_resting.cdt` | 2026-09-08 14:01 |
| `HC-sub8` | HC | `sub8/Healthy_sub8_EEG_resting.cdt` | 2026-09-05 13:43 |
| `HC-sub9` | HC | `sub9/Healthy_sub9_EEG_resting.cdt` | 2026-09-14 09:01 |
| `HC-sub10` | HC | `sub10/Healthy_sub10_EEG_resting.cdt` | 2026-09-15 14:33 |
| `HC-sub11` | HC | `sub11/Healthy_sub11_EEG_resting.cdt` | 2026-09-16 14:16 |
| `HC-sub12` | HC | `sub12/Healthy_sub12_EEG_resting.cdt` | 2026-09-17 09:58 |
| `HC-sub13` | HC | `sub13/Healthy_sub13_EEG_resting.cdt` | 2026-09-17 14:58 |
| `HC-sub14` | HC | `sub14/Healthy_sub14_EEG_resting.cdt` | 2026-09-20 09:01 |
| `HC-sub15` | HC | `sub15/Healthy_sub15_EEG_resting.cdt` | 缺 `.dpo`，日期未知 |
| `HC-sub16` | HC | `sub16/Healthy_sub16_EEG_resting.cdt` | 2026-12-04 15:11 |

## 4. 预处理流程

代码位于 `preprocess.py`，所有被试使用同一套固定参数：

1. 丢弃非 EEG 通道：`VEO`、`HEO`、`Trigger`；
2. 50/100/150/200 Hz 陷波（`notch_widths = 2 Hz`）；
3. 降采样 1000 → 500 Hz；
4. 0.5–45 Hz 带通滤波；
5. 坏导检测（仅用“绝对异常”三条判据：log 标准差的稳健 z 分数 > 4、标准差
   < 0.5 µV、与最相关的 5 导平均相关 < 0.2）并球面样条插值；
6. FastICA（30 个成分）去眼电：以 `Fp1`、`Fp2` 为眼电代理导，剔除与代理导
   滤波后相关绝对值 > 0.7 的成分；
7. 平均参考。

预处理的固定频带定义为：delta 1–4、theta 4–8、alpha 8–13、beta 13–30、
gamma 30–45 Hz；后部 ROI 为 `O1, O2, Oz, P3, P4, Pz`；脑区划分为
frontal / central / temporal / posterior 四区。

## 5. QC 结果

### 5.1 坏导与 ICA

* 坏导：23 名中 8 名检出坏导（AD 4 名、HC 4 名），全部集中在额区：
  `Fp1`（5 次）、`Fp2`（4 次）、`Fpz`（2 次）、`AF7`（2 次）、`AF4`（1 次）、
  `AF8`（1 次）、`F8`（1 次），均已在插值后恢复。其余 15 名无坏导。
* ICA：除 `HC-sub2` 未检出眼电成分外，其余 22 名均剔除 1 个眼电成分
  （多数为 IC0；`HC-sub3`、`HC-sub15` 为 IC1；`HC-sub5` 为 IC7）。
* 预处理后所有被试的 50 Hz 峰值比（峰值与邻带中位数之比）由各被试原始的
  2.4–56.0 降到 0.086–0.090，陷波有效且各导一致。

### 5.2 组间 QC 指标对比

| 指标 | AD（n=7）均值 ± SD | HC（n=16）均值 ± SD | Mann–Whitney U p |
| --- | ---: | ---: | ---: |
| 静息时长（s） | 360.8 ± 39.3 | 340.0 ± 26.8 | 0.1605 |
| 原始幅度标准差中位（µV） | 251.3 ± 76.1 | 251.6 ± 146.5 | 0.8705 |
| 原始 50 Hz 峰值比中位 | 4.95 ± 2.30 | 13.89 ± 14.56 | **0.0225** |
| 预处理后 50 Hz 峰值比中位 | 0.088 ± 0.001 | 0.089 ± 0.001 | 0.2490 |

唯一达到 p < 0.05 的指标是**原始** 50 Hz 噪声（AD 组更低），属于采集环境
差异而非神经活动差异，且经陷波后两组完全一致（0.088 vs 0.089）。两组原始
信号幅度量级一致（约 250 µV），说明没有整组增益或量级异常。

## 6. 组间探索性统计（AD vs HC）

特征计算见 `features.py`（Welch PSD，2 s 窗、4 s 补零，1/f 指数为 2–40 Hz 的
log–log 线性拟合斜率；排列熵在 125 Hz 抽取后逐导计算）。组间比较用双侧
Mann–Whitney U 检验（`scipy.stats.mannwhitneyu`），未做多重比较校正。

| 指标 | AD（n=7）均值 ± SD | HC（n=16）均值 ± SD | p |
| --- | ---: | ---: | ---: |
| 全脑相对 delta 功率 | 0.348 ± 0.085 | 0.318 ± 0.123 | 0.4515 |
| 全脑相对 theta 功率 | 0.133 ± 0.050 | 0.129 ± 0.044 | 0.9221 |
| 全脑相对 alpha 功率 | 0.151 ± 0.037 | 0.158 ± 0.095 | 0.5346 |
| 全脑相对 beta 功率 | 0.257 ± 0.071 | 0.290 ± 0.077 | 0.3760 |
| 全脑相对 gamma 功率 | 0.111 ± 0.017 | 0.105 ± 0.043 | 0.5346 |
| 后部 ROI 相对 delta 功率 | 0.336 ± 0.087 | 0.338 ± 0.169 | 0.6714 |
| 后部 ROI 相对 theta 功率 | 0.162 ± 0.051 | 0.132 ± 0.040 | 0.0887 |
| 后部 ROI 相对 alpha 功率 | 0.183 ± 0.044 | 0.179 ± 0.122 | 0.3084 |
| 后部 ROI 相对 beta 功率 | 0.248 ± 0.077 | 0.273 ± 0.095 | 0.4921 |
| 后部 ROI 相对 gamma 功率 | 0.071 ± 0.027 | 0.078 ± 0.065 | 0.5346 |
| 后部 θ/α 比 | 0.999 ± 0.440 | 0.997 ± 0.492 | 0.9740 |
| 额区 θ/α 比 | 1.239 ± 0.513 | 1.257 ± 0.516 | 0.3411 |
| 中央区 θ/α 比 | 0.911 ± 0.408 | 1.059 ± 0.499 | 0.2490 |
| 颞区 θ/α 比 | 0.835 ± 0.363 | 0.887 ± 0.373 | 1.0000 |
| 顶枕区 θ/α 比 | 0.944 ± 0.441 | 0.947 ± 0.465 | 1.0000 |
| IAF（后部 alpha 峰频，Hz） | 8.43 ± 0.75 | 9.16 ± 1.31 | 0.1672 |
| IAF 突出度 | 1.663 ± 0.456 | 1.584 ± 0.731 | 0.3084 |
| 1/f 指数（2–40 Hz） | 0.834 ± 0.231 | 0.872 ± 0.307 | 0.8705 |
| 排列熵（PE，62 导均值） | 0.921 ± 0.008 | 0.907 ± 0.027 | 0.3760 |
| DFA 指数（62 导均值） | 1.018 ± 0.104 | 0.969 ± 0.124 | 0.3084 |

要点：

* 除第 5.2 节中**原始** 50 Hz 噪声这一项采集质控指标外，上述所有神经电
  指标的组间差异均未达到 p < 0.05。
* 从方向上看，AD 组呈现轻微的“慢波化”倾向：后部 theta 相对功率偏高
  （0.162 vs 0.132，p = 0.089，最接近显著）、IAF 偏低（8.43 vs 9.16 Hz，
  p = 0.167）、1/f 指数偏低、排列熵偏高，方向上与文献报道的 AD 静息态
  慢波增多、alpha 峰左移的规律一致，但效应量小且不显著。
* 个体差异较大（见第 7 节明细）：`HC-sub14` 后部 alpha 相对功率高达 0.539、
  IAF 9.8 Hz；`HC-sub15` 后部 θ/α 为 2.21；`HC-sub10` IAF 11.2 Hz；
  `AD-1-fanjigang`、`AD-2-wumeiling` 后部 θ/α 超过 1.4。少量极端值会显著
  影响小样本组均值与检验结果。
* 样本量不均衡（AD 7 名 vs HC 16 名），统计功效有限，以上结果只能作为
  探索性描述，不能据此作诊断性结论。

## 7. 逐被试明细

坏导列列出插值前的检测结果（“无”表示未检出坏导；ICA 列的“无”表示未检出
眼电成分）。IAF、后部 θ/α、后部 alpha 相对功率与 1/f 指数基于预处理后的
数据计算（θ/α 为逐导 theta 与 alpha 功率比的平均）；PE（排列熵）、DFA 为
125 Hz 抽取后的 62 导均值。

| 被试 | 组别 | 时长（s） | 坏导 | ICA 剔除成分 | 原始 50 Hz 峰值比 | 预处理后 50 Hz 峰值比 | 原始 std 中位（µV） | IAF（Hz） | 后部 θ/α | 后部 alpha 相对功率 | 1/f 指数 | PE | DFA |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AD-1-fanjigang` | AD | 330.8 | Fp1, Fp2 | 0 | 6.9 | 0.089 | 117.8 | 8.0 | 1.64 | 0.145 | 0.79 | 0.914 | 0.92 |
| `AD-2-wumeiling` | AD | 422.9 | Fp1, Fp2, Fpz | 0 | 7.1 | 0.087 | 256.8 | 8.0 | 1.44 | 0.164 | 1.20 | 0.930 | 0.98 |
| `AD-3-hujiaxiang` | AD | 310.8 | 无 | 0 | 3.9 | 0.086 | 313.1 | 9.2 | 0.62 | 0.244 | 0.97 | 0.920 | 0.95 |
| `AD-4-wangmeizi` | AD | 330.0 | AF7 | 0 | 2.4 | 0.089 | 195.1 | 9.8 | 0.40 | 0.231 | 0.70 | 0.929 | 1.17 |
| `AD-7-zhanghongrui` | AD | 364.3 | 无 | 0 | 7.9 | 0.089 | 257.6 | 8.0 | 1.03 | 0.126 | 0.57 | 0.928 | 1.10 |
| `AD-8-zhaicongkun` | AD | 387.5 | Fp1, Fp2, AF7 | 0 | 2.6 | 0.086 | 348.8 | 8.0 | 1.07 | 0.166 | 1.00 | 0.912 | 1.10 |
| `AD-9-licuihua` | AD | 379.3 | 无 | 0 | 3.8 | 0.088 | 269.6 | 8.0 | 0.80 | 0.202 | 0.60 | 0.911 | 0.91 |
| `HC-sub1` | HC | 364.1 | 无 | 0 | 21.5 | 0.089 | 183.0 | 8.8 | 0.90 | 0.156 | 0.98 | 0.905 | 1.05 |
| `HC-sub2` | HC | 332.5 | 无 | 无 | 11.8 | 0.089 | 313.6 | 9.2 | 0.65 | 0.330 | 1.32 | 0.868 | 0.91 |
| `HC-sub3` | HC | 361.4 | Fp1, Fpz | 1 | 39.9 | 0.088 | 318.3 | 8.0 | 1.44 | 0.084 | 0.72 | 0.934 | 1.07 |
| `HC-sub4` | HC | 319.2 | 无 | 0 | 4.5 | 0.090 | 147.7 | 10.2 | 1.14 | 0.098 | 0.43 | 0.918 | 0.82 |
| `HC-sub5` | HC | 304.2 | 无 | 7 | 4.9 | 0.090 | 564.9 | 8.2 | 0.87 | 0.254 | 1.18 | 0.888 | 0.87 |
| `HC-sub6` | HC | 330.0 | 无 | 0 | 13.7 | 0.088 | 172.5 | 10.8 | 0.94 | 0.147 | 0.79 | 0.894 | 0.91 |
| `HC-sub7` | HC | 320.7 | 无 | 0 | 16.1 | 0.088 | 361.3 | 8.0 | 1.05 | 0.142 | 0.90 | 0.924 | 0.97 |
| `HC-sub8` | HC | 363.2 | Fp2 | 0 | 13.4 | 0.087 | 260.7 | 8.0 | 0.93 | 0.165 | 1.28 | 0.884 | 1.02 |
| `HC-sub9` | HC | 325.5 | 无 | 0 | 8.6 | 0.087 | 503.7 | 8.0 | 1.70 | 0.085 | 0.94 | 0.932 | 1.07 |
| `HC-sub10` | HC | 310.7 | Fp1 | 0 | 2.6 | 0.088 | 103.6 | 11.2 | 0.38 | 0.280 | 0.39 | 0.906 | 0.77 |
| `HC-sub11` | HC | 326.8 | 无 | 0 | 8.0 | 0.089 | 293.1 | 8.8 | 1.26 | 0.109 | 0.56 | 0.932 | 1.03 |
| `HC-sub12` | HC | 318.1 | 无 | 0 | 4.1 | 0.088 | 35.9 | 9.5 | 0.81 | 0.103 | 0.61 | 0.944 | 0.93 |
| `HC-sub13` | HC | 348.1 | 无 | 0 | 4.4 | 0.088 | 104.0 | 12.0 | 0.77 | 0.124 | 0.52 | 0.900 | 0.96 |
| `HC-sub14` | HC | 372.8 | 无 | 0 | 5.5 | 0.089 | 176.8 | 9.8 | 0.17 | 0.536 | 1.16 | 0.857 | 0.83 |
| `HC-sub15` | HC | 338.0 | F8, AF4, AF8 | 1 | 7.2 | 0.090 | 344.7 | 8.0 | 2.21 | 0.054 | 1.13 | 0.943 | 1.28 |
| `HC-sub16` | HC | 403.9 | 无 | 0 | 56.0 | 0.088 | 141.6 | 8.0 | 0.72 | 0.198 | 1.05 | 0.886 | 1.02 |

## 8. 结论与局限

1. 数据可用性：23 名被试（AD 7、HC 16）的静息态数据格式统一、设备一致、
   采集时段交错，预处理后 50 Hz 噪声被完全压制，坏导均已插值恢复，除
   `HC-sub2` 外的被试都剔除了 1 个眼电成分，整体质量适合做静息态组间
   探索分析。
2. 组间差异：在当前样本量下，频谱、θ/α 比、IAF、1/f 指数与复杂性指标均未
   呈现统计学显著差异；仅原始 50 Hz 噪声这一采集质控指标存在组间差异
   （AD 更低），陷波后消失。AD 组有轻微的慢波化倾向（后部 theta 偏高、
   IAF 偏低），与大样本文献方向一致但不显著。
3. 主要局限：
   * 样本量极小且不均衡（7 vs 16），单个被试对极端值高度敏感；
   * 未做多重比较校正，且当前仅考察了频谱与两项单导复杂性指标；连接性
     （wPLI / 图论）、能量景观（`run_l1.py`、`run_l2.py`、`run_klepl.py`）
     与 TFR（`run_tfr.py`）分析可按需进一步运行；
   * 仅使用静息态睁眼数据，oddball 数据未纳入；
   * 缺少年龄、性别、病程、用药等协变量信息，无法做匹配或回归分析。

## 9. 复现方式与输出文件

在仓库根目录执行（依赖已由 `pyproject.toml` / `uv` 管理）：

```powershell
# 1) 读取、预处理与 QC（全量 23 名被试）
python -m brain_computer_interface.lixinling.run_qc

# 2) 全队列频谱/复杂性特征与 AD vs HC 检验（本文第 6–7 节）
python -m brain_computer_interface.lixinling.run_cohort_stats

# 3) 可选：其他分析
python -m brain_computer_interface.lixinling.run_l1      # 频谱/连接/复杂性
python -m brain_computer_interface.lixinling.run_l2      # 能量景观
python -m brain_computer_interface.lixinling.run_klepl   # Klepl 吸引子特征
python -m brain_computer_interface.lixinling.run_tfr     # 时频图
python -m brain_computer_interface.lixinling.run_et_classify  # ET 留一法分类（本文第 10 节）
```

`run_qc` 会写出：

* `outputs/lixinling/qc/summary.json`：每名被试的原始幅度、线噪声、坏导、
  ICA 剔除成分与后部 ROI 频谱摘要；
* `outputs/lixinling/preprocessed/<组别>-<被试>_resting_eeg.fif`：预处理后的
  62 导 500 Hz 平均参考 EEG。

`run_cohort_stats` 会写出：

* `outputs/lixinling/cohort_stats.json`：每名被试的频谱/复杂性特征与 QC 字段；
* 终端打印本文第 6 节的组间统计表与第 7 节的逐被试明细表（Markdown 格式，
  可直接粘贴到本文）。

> 数据集发现逻辑已支持两种存放形式：`dataset.list_subjects()` 会同时扫描
> `data/ad` 下的解压被试目录与 `data/hc` 下的 zip 文件，静息态文件按文件名
> 含 `rest` 匹配（覆盖 `*_resting`、`*_rest`、`*_rest_pre` 三种命名）。

## 10. ET（Energy Transformer）留一法分类（探索）

按端到端思路，用仓库 `et` 模块的 ET 模型在预处理后的静息态 EEG 上做 AD vs HC 二分类，
采用逐被试留一法（leave-one-subject-out，不做 k 折交叉验证）。代码见
`run_et_classify.py`，核心设置：

* 输入与切窗：预处理后的 62 导 EEG 降采样到 100 Hz，按 4 s 不重叠窗切成 1980 个
  epoch（每名被试 76–105 个）；直接使用预处理后的微伏数据，不做指数滑动标准化
  或其它幅值标准化；
* 折划分：逐被试留一，共 23 折；每折以 1 名被试的全部 epoch 作测试，其余 22 名
  被试训练；训练被试内部再按被试抽取 1 名 AD 与 `val_fraction=0.15` 比例的 HC
  作为早停验证集（每折 fit 19 名、val 3 名、test 1 名），同一被试的 epoch 不会同时
  出现在训练与测试两侧；
* 模型：`et-c`（TopoMap patch tokenizer + ET 动力学 8 步 + CLS 读出，可训练参数
  1,875 个；严格 ET 的 autograd 更新，`n_steps=8`、`step_size=0.02`、`dim=16`、
  `heads=2`、`head_dim=8`、`memory=32`）；损失为带折内类别权重的交叉熵
  （label smoothing 0.05），AdamW（lr `1e-3`、weight decay 0.05）、余弦退火、
  最多 25 轮、patience 10、batch size 32；
* 推理：同一被试各 epoch 的 AD 概率取平均作为被试级预测，阈值 0.5 判定 AD。

结果（23 名被试各被留出一次）：

| 指标 | 值 |
| --- | ---: |
| 被试级 ROC-AUC | 0.509（95% CI 0.232–0.786） |
| balanced accuracy（阈值 0.5） | 0.589 |
| 灵敏度（AD，3/7） | 0.429 |
| 特异度（HC，12/16） | 0.750 |
| 固定预测下的标签置换 p（2000 次） | 0.487 |
| epoch 级 AUC（1980 个 epoch，仅参考） | 0.530 |

逐被试 AD 概率（p(AD)）：

| 被试 | p(AD) | 被试 | p(AD) | 被试 | p(AD) |
| --- | ---: | --- | ---: | --- | ---: |
| `AD-1-fanjigang` | 0.197 | `HC-sub1` | 0.613 | `HC-sub9` | 0.314 |
| `AD-2-wumeiling` | 0.470 | `HC-sub2` | 0.705 | `HC-sub10` | 0.419 |
| `AD-3-hujiaxiang` | 0.371 | `HC-sub3` | 0.482 | `HC-sub11` | 0.446 |
| `AD-4-wangmeizi` | 0.778 | `HC-sub4` | 0.329 | `HC-sub12` | 0.493 |
| `AD-7-zhanghongrui` | 0.421 | `HC-sub5` | 0.429 | `HC-sub13` | 0.505 |
| `AD-8-zhaicongkun` | 0.592 | `HC-sub6` | 0.447 | `HC-sub14` | 0.499 |
| `AD-9-licuihua` | 0.611 | `HC-sub7` | 0.335 | `HC-sub15` | 0.476 |
| | | `HC-sub8` | 0.681 | `HC-sub16` | 0.439 |

结论：留一法下被试级 AUC 为 0.509（95% CI 横跨 0.5，标签置换 p = 0.487），与随机
水平无差异；epoch 级 AUC 0.530 同样接近随机。这与第 5–6 节 QC、频谱与复杂性分析
均未见组间显著差异的结论一致，说明在这 23 名被试上未发现可泛化的静息态 AD/HC
分类信号；该结果只反映当前数据与配置，不能据此评价 ET 模型在其他数据集上的能力。

复现：

```powershell
# 默认即逐被试留一、100 Hz、不做标准化；23 折在 14 核 CPU 上约 25 分钟
python -m brain_computer_interface.lixinling.run_et_classify --models et-c --epochs 25 --patience 10 --batch-size 32

# 分批运行（配合 --resume 续跑），例如每批 4 折
python -m brain_computer_interface.lixinling.run_et_classify --models et-c --epochs 25 --patience 10 --batch-size 32 --fold-range 1 4 --resume
```

产物写到 `outputs/lixinling/et_classify/et-c__summary.json` 与 `summary.json`（含每折
记录、逐被试概率与指标），每折单独存于 `outputs/lixinling/et_classify/et-c/folds/fold_*.json`；
`--models et-conformer` 等其它 ET 变体亦可运行（CPU 上较慢）。

### 10.1 `et-conformer` 试跑 5 名被试（初步）

为快速检查 `et-conformer`（卷积 patch 前端 + ET 动力学 + 均值读出，112,524 个参数）在留一法下的表现，先跑了 fold 1/2/3/8/9 共 5 名被试（`AD-1-fanjigang`、`AD-2-wumeiling`、`AD-3-hujiaxiang`、`HC-sub1`、`HC-sub10`；被试按目录字典序排列，fold 8/9 分别是 `HC-sub1`、`HC-sub10`），配置 `--epochs 10 --patience 5 --batch-size 32`，其余同第 10 节（100 Hz、4 s 窗、不做标准化、`--cv loo`）。

| 指标 | 值 |
| --- | ---: |
| 被试级 ROC-AUC | 0.500（bootstrap 95% CI 0.000–1.000） |
| balanced accuracy | 0.500 |
| 灵敏度（AD，0/3） | 0.000 |
| 特异度（HC，2/2） | 1.000 |
| epoch 级 AUC（432 个 epoch） | 0.480 |

逐被试 p(AD)：AD-1-fanjigang 0.309、AD-2-wumeiling 0.302、AD-3-hujiaxiang 0.304；HC-sub1 0.227、HC-sub10 0.403。5 折均未见区分能力，与 `et-c` 跑满 23 折的结果（AUC 0.509）一致。每折训练耗时 4.6–7.2 分钟（14 核 CPU），逐折记录在 `outputs/lixinling/et_classify/et-conformer/folds/`，可用 `--models et-conformer --fold-range 1 23 --resume` 续跑剩余 18 折。
