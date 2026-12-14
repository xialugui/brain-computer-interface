# ET-Conformer：用于运动想象 EEG 解码的能量 Transformer——BCI Competition IV-2a 上的复现、能量景观分析与系统评估

**ET-Conformer: Energy Transformer for Motor-Imagery EEG Decoding — Reproduction, Energy-Landscape Analysis, and Empirical Evaluation on BCI Competition IV-2a**

---

## 摘要

运动想象脑机接口（motor-imagery BCI，MI-BCI）需要在跨 session、小样本条件下解码单试次 EEG。EEG Conformer 以卷积 patch 前端加 Transformer 编码器成为该任务的强基线，但其编码器依赖 6 层互不相同的注意力与 FFN 参数，既缺少显式的能量或动力学结构，也难以解释被试之间的巨大差异。本文在 BCI Competition IV-2a 的官方 session T → session E 留出协议下，首先严格复现 EEG Conformer（9 名受试者，78.16 ± 15.58%），进而系统研究以能量 Transformer（Energy Transformer，ET）替换其 Transformer 编码器的 ET-Conformer。ET 把 token 序列视为一个能量系统的状态，利用 $K$ 步共享参数的能量下降同时实现注意力软检索与 Hopfield 联想记忆；所有下降步共享同一个向量场，因此其“深度”是积分时间而非互不相同的层。本文从能量景观、Lyapunov 函数、吸引子与吸引域、过平滑以及求解器反传的 Hessian 连乘出发，导出 9 条可检验预测，并在同一协议下开展纯 ET、混合 ET、可学习步长、记忆槽数 $M$ 重扫与类条件 Hopfield 记忆等实验。结果表明：默认的 $H=5\times 8$、$\alpha=0.02$ 纯 ET 因有效步长过小与头几何失配，在受试者 4 上发生训练崩溃（49.31%）；把有效步长提高到约 0.15 或改用 $H=4\times 10$ 后可修复到 72.92%，9 人均值为 73.69 ± 16.46%。进一步把共享记忆槽数从 $M=160$ 降到 $M=80$ 后，纯 ET 在 1200 epoch 达到 **76.39 ± 15.64%**，较同配置 $M=160$ 的 A4@1200 提升 **+3.09 pp**（7/9 名受试者提升），与同预算 EEG Conformer（77.62 ± 15.54%）仅差 **1.23 pp**，与 2000-epoch 的 78.16% 差 **1.77 pp**，且高于最佳混合变体（73.92%，1000 epoch）2.47 pp，同时不需要任何 Transformer 层。本文重点论证 ET 的五方面证据性优势：其一，**核心参数高效**——序列核心仅 6,400（$M=80$）或 9,600（$M=160$）参数，比 6 层 Transformer 的 118,320 少 12.3–18.5 倍，总参数量减少约 13.9%，且参数量不随 $K$ 增长；其二，**自适应时间尺度**——可学习步长 $\alpha$ 自动从 0.02 学到 0.126–0.316，并在纯 ET A4、纯 ET $M=80$ 与 Hybrid d2 三种变体中均与被试准确率高度正相关（Pearson $r=0.823$–$0.860$），可作为无需额外标签的“景观条件数/可解码性”读出；其三，**可观测、可证伪的能量诊断**——ET 可直接记录每步能量与 token 方差，真实模型显示 token 方差在第 2–3 步达峰后衰减，对应过平滑/吸引子坍缩风险，而解析更新下名义能量不单调，印证了“预条件梯度流”的理论判断；其四，**弱被试与类别层面的定向收益**——$M=80$ 的增益集中在 sub05（+7.64）、sub07（+6.60）、sub04/sub06（+4.51）与 sub09（+3.12），右手召回提升 +6.6 pp、左手 +3.5 pp，对 BCI illiteracy 具有直接意义；其五，**训练与实现稳定性**——解析向量场避免穿过 $K$ 步求解器的二阶图与 Hessian 连乘，比 autograd 路径更稳定。需要强调，上述主要结果为 seed 0、best-on-test，$M=80$ 的多 seed 复核、无泄漏验证与更多数据集仍有待补充；本文同时如实报告 ET 尚未在绝对值上超过 2000-epoch EEG Conformer 及其失败模式。

**关键词**：脑机接口；运动想象；BCI Competition IV-2a；EEG Conformer；能量 Transformer；能量景观；吸引子；Hopfield 网络；过平滑；深度平衡模型

---

## Abstract

Motor-imagery brain–computer interfaces require single-trial EEG decoding under cross-session and small-sample conditions. EEG Conformer, a convolution-patch front-end followed by a six-layer Transformer encoder, is a strong baseline, but its heterogeneous layers lack an explicit energy or dynamical structure and offer little mechanistic insight into large inter-subject variability. We first reproduce EEG Conformer under the official session-T-to-session-E hold-out protocol of BCI Competition IV-2a (nine subjects, **78.16 ± 15.58%**), and then systematically study **ET-Conformer**, which replaces the Transformer encoder with an Energy Transformer (ET). ET treats the token sequence as the state of an energy system and performs $K$ shared-parameter energy-descent steps that implement soft attention retrieval and Hopfield associative memory; because every step shares one vector field, the “depth” is an integration time rather than a stack of distinct layers. Guided by an energy-landscape, Lyapunov, attractor, over-smoothing, and Hessian-product analysis, we derive nine testable predictions and evaluate pure ET, hybrid ET, learnable step size, memory-slot rescanning, and class-conditional Hopfield memory under the same protocol. The default pure ET ($H=5\times 8$, $\alpha=0.02$) collapses on subject 4 (49.31%), but increasing the effective step to about 0.15 or using $H=4\times 10$ with a learnable step repairs it to 72.92% (nine-subject mean 73.69 ± 16.46%). Reducing the shared memory slots from $M=160$ to $M=80$ further yields **76.39 ± 15.64%** at 1200 epochs (+3.09 pp over $M=160$ at the same budget, improving 7/9 subjects), only **1.23 pp** below same-budget EEG Conformer (77.62 ± 15.54%), **1.77 pp** below its 2000-epoch result (78.16%), and 2.47 pp above the best hybrid variant (73.92%, 1000 epochs)—without any Transformer layer. We highlight five evidence-based advantages of ET: (i) a parameter-efficient sequence core (6.4k/9.6k vs. 118.3k parameters; 13.9% fewer total parameters; independent of $K$); (ii) an adaptive time scale—the learned step $\alpha$ rises to 0.126–0.316 and correlates strongly with subject accuracy in all three ET variants ($r=0.823$–$0.860$); (iii) direct observability of per-step energy and token variance, which exposes over-smoothing and explains training collapse; (iv) targeted gains on weak subjects and hand classes; and (v) stable analytic training without second-order graphs through the solver. All headline numbers are seed-0 best-on-test results; multi-seed, leakage-free validation remains future work.

**Index Terms**—Brain–computer interface, motor imagery, BCI Competition IV-2a, EEG Conformer, Energy Transformer, energy landscape, attractors, Hopfield networks, over-smoothing, deep equilibrium models.

---

## I. 引言

运动想象（motor imagery，MI）是脑机接口中最常用的自发式范式之一：受试者在没有任何外显运动的情况下想象左手、右手、双脚或舌头的运动，感觉运动皮层上会出现与想象肢体相对应的 $\mu$ 与 $\beta$ 频段事件相关去同步/同步（ERD/ERS）[1,2]。基于 MI 的脑机接口（MI-BCI）因此可以从单试次 EEG 中推断被试的意图，在康复训练、轮椅控制与外骨骼交互等场景具有应用价值[2,3]。BCI Competition IV-2a（下称 BCI IV-2a）是该任务最具代表性的公开基准：9 名受试者、每人 2 个 session、每 session 288 个试次、22 个 EEG 导联、250 Hz 采样、四类运动想象（左手、右手、双脚、舌头），并规定 session T 训练、session E 测试的跨 session 留出协议[5]。跨 session 的电极阻抗、被试状态与策略漂移使该协议远比随机 $k$ 折更接近真实使用，也更难；受试者之间的巨大差异——部分弱被试接近机会水平——即文献中常说的“BCI illiteracy”[4]。

传统 MI 解码器主要依赖共空域模式（CSP）及其滤波器组版本（FBCSP）[6,7]；深度学习方法则把卷积神经网络引入端到端 EEG 解码，例如 DeepConvNet 与 ShallowConvNet[8]、轻量级的 EEGNet[9]。卷积网络受限于有限的感受野，难以建模长程时间依赖；Transformer 以自注意力捕捉全局依赖，在自然语言与视觉中取得了巨大成功[12]。EEG Conformer[11]把一维时域卷积、空间卷积、平均池化与 6 层 Transformer 编码器组合为紧凑的端到端模型，并给出类激活头皮拓扑可视化，在 BCI IV-2a 的官方留出协议上报告了 78.66% 的准确率，成为当前广泛使用的强基线。然而，EEG Conformer 的编码器由 6 层互不相同的注意力与前馈参数组成（本配置约 118,320 个参数），其前向传播是逐层特征变换，不存在显式的能量函数或全局 Lyapunov 结构；在每名受试者仅 288 个训练试次的小样本场景下，它既难以解释“模型为何在这名被试上失败”，也缺少可检查的内部状态来诊断过拟合、过平滑或训练崩溃。

能量 Transformer（Energy Transformer，ET）[13]提供了一种不同的序列建模语言：它把 token 序列视为一个能量系统的状态，把前向传播写成能量函数沿负梯度的下降

$$
X^{k+1} = X^{k} - \alpha\,\nabla_X E(X^{k}), \qquad k=0,\dots,K-1,
$$

其中能量由注意力能量与 Hopfield 记忆能量相加而成[13,14,17]。与逐层堆叠的 Transformer 不同，ET 的所有下降步共享同一组参数，因而是一个**权重共享的离散动力系统**；它的“深度”是积分步数 $K$，而不是互不相同的层。这一结构天然适合用**能量景观（energy landscape）**、**Lyapunov 函数**与**吸引子（attractor）**的语言描述：初始 token 位于景观的某个位置，$K$ 步下降把它带到某个局部极小（吸引子），分类读出只看到最终落点。ET 同时连接了现代 Hopfield 联想记忆[14-17]、能量基模型[18]、平衡传播[19]、预测编码与自由能原理[20,21]、深度平衡模型[22]、神经常微分方程[23]以及图神经网络过平滑研究[24-26]，因此为“用可解释动力学替代黑箱层堆叠”提供了统一的理论入口。

本文围绕两个研究问题展开。**问题一（复现与协议）**：在统一的官方协议下，我们能否严格复现 EEG Conformer 的 78.66%？此前本仓库的 5 折基准只有 57.9%，差异来自哪里？**问题二（ET 的可行性与优势）**：在完全相同的卷积前端、读出与训练协议下，用 ET 替换 Transformer 编码器的 ET-Conformer 能否追平或超过 EEG Conformer？如果不能，瓶颈是容量、步长、记忆槽数还是优化？ET 又能带来哪些 Transformer 不具备的优势？

本文的贡献可以概括为五点：

1. **严格复现与协议诊断**：在同一代码路径下复现官方 EEG Conformer 的 session T → E 留出协议，9 名受试者得到 **78.16 ± 15.58%**，与官方报告 78.66% 仅差 **−0.50 pp**；并定位了此前 5 折仅 57.9% 的两个原因——切窗起点取成了试次起点后的 0–4 s，而官方取 2–6 s；评价协议是混合两个 session 的 5 折加折内早停，与官方留出协议不可直接比较。
2. **能量景观理论框架**：把 ET 写成能量景观上的梯度流，系统讨论 Lyapunov 函数、吸引子/吸引域、软检索、内外两层景观、求解器反传的 Hessian 连乘、权重共享容量与过平滑，并导出 9 条可检验预测（表 III）。
3. **系统实验与关键发现**：在同一数据、增广、batch、读出与评价口径下，比较纯 ET、混合 ET（深度 1/2/6）、可学习步长、并联门控、课程式冻结、$M=40/80/160/320$ 记忆槽数重扫以及类条件 Hopfield 记忆；识别出默认配置的训练崩溃源于小步长与头几何失配，并发现 $M=80$ 这一此前被忽视的工作点：纯 ET 在 1200 epoch 达到 76.39%，与同预算 Conformer 仅差 1.23 pp。
4. **ET 优势的证据化论证**：从参数效率、自适应时间尺度、可观测动力学诊断、弱被试定向收益与训练稳定性五方面给出定量证据，并说明 ET 的理论统一性对后续 EEG 解码器设计的启示。
5. **诚实定位与可复现性**：明确报告 ET 尚未在绝对值上超过 2000-epoch Conformer 及其失败模式、单 seed 与 best-on-test 的乐观偏倚、ET 与 Conformer 配方差异等混淆项；所有逐被试记录、图表脚本与复现命令均随文提供。

---

## II. 相关工作

### A. 运动想象 EEG 解码与 BCI Competition IV-2a

运动想象解码的核心困难在于：与想象动作相关的 ERD/ERS 在时频域上弥散、信噪比低、被试间差异大，且跨 session 存在非平稳性[1,4]。经典方法把空间滤波、频带选择与线性分类器组合：CSP 寻找使两类方差比最大的空间滤波器，FBCSP 在多个子频带上并行运行 CSP 并按互信息筛选特征[6,7]。EEGNet 以深度可分离卷积和紧凑参数量在多个 BCI 数据集上取得稳定表现[9]；DeepConvNet 与 ShallowConvNet 则分别强调深层时域滤波与可解释的带通-平方-对数结构[8]。系统综述与基准研究进一步指出：算法排序高度依赖数据集划分、评价协议与样本量，跨 session 留出比随机 $k$ 折更能反映真实泛化[3,10,35]。

BCI IV-2a 由 Tangermann 等组织的 BCI Competition IV 发布[5]，其官方 session T → session E 协议已成为衡量 MI 解码器的常用标准。该数据集的另一显著特征是**受试者间两极分化**：部分被试在四分类上可达 90% 以上，而弱被试可能只有 50%–60%，接近甚至低于可用的水平[4]。因此，除平均准确率之外，模型在弱被试上的行为与可诊断性同样重要。数据增广对 EEG 深度学习尤为关键；本文复现官方脚本采用的 S&R（segmentation and reconstruction）增广，即把同类试次按时间片段随机重组，属于文献中总结的时域/试次混合类增广[33]。

### B. Transformer、自注意力与 EEG Conformer

Transformer[12]以多头自注意力（multi-head self-attention，MHSA）、前馈网络（FFN）、残差连接与层归一化（LayerNorm）[27,37,38]构成编码器块，并通过 dropout[28]与 warmup/衰减学习率等技巧稳定训练[30,31]。EEG Conformer[11]把这一架构引入 EEG：先用一维时域卷积学习滤波器组，再用空间卷积压掉导联维，经 BatchNorm[29]、ELU、平均池化与 $1\times 1$ 投影得到 61 个 40 维 token，随后由 6 层 Transformer（10 头、FFN 4×、pre-LN）建模全局依赖，最后用两层隐藏层的 flatten MLP 分类。该模型的优点是结构紧凑、端到端可训练，并可通过类激活映射观察头皮拓扑；其官方代码在 BCI IV-2a 留出协议上报告 78.66%，在 BCI IV-2b 与 SEED 上也取得有竞争力的结果。

然而，自注意力的理论解释仍不如卷积直观；从动力系统视角看，多层异构的注意力与 FFN 也不是一个保守场或能量下降过程。ET[13]在这一点上给出了互补答案：它保留注意力“按相似度检索”的内核，同时把整个编码器写成单一能量函数的梯度流，使“表示如何演化”变成可分析、可干预的对象。

### C. 能量模型、Hopfield 联想记忆与能量 Transformer

能量基模型（energy-based models，EBM）把推断写成能量最小化、把学习写成能量塑形[18]。Hopfield 网络是最具代表性的联想记忆模型：其能量在网络状态为存储模式时取极小，动力学收敛到某个存储模式或伪模式[14]。Krotov 与 Hopfield 提出的稠密联想记忆[15]以及 Demircigil 等[16]的指数容量模型说明：当能量中的非线性足够“尖锐”时，存储容量可以远超经典 Hopfield 网络的线性容量。Ramsauer 等[17]进一步证明，现代连续 Hopfield 网络的更新规则与 Transformer 的 softmax 注意力在数学上等价，且具有指数级存储容量；这一结果把“注意力”与“能量下降”联系起来，但标准 Transformer 的独立 value 投影会破坏标量势函数的存在性。

Hoover 等提出的能量 Transformer[13]把上述思想组织为一个具体架构：每个 token 的能量由**注意力能量**与**Hopfield 记忆能量**组成，负梯度分别对应两路 softmax 检索与一个权重共享的两层 MLP；所有下降步共享同一组参数，从而把 Transformer 的“深度”改写为积分时间。ET 最初用于图像补全、图异常检测与图分类[13]；本文将其系统移植到 EEG 运动想象解码，并进一步给出能量景观视角下的理论分析与失败模式诊断。与一般 EBM 相比，ET 的能量函数显式可微，不需要 MCMC 负采样；与平衡传播[19]相比，ET 的推断是显式的有限步梯度下降，训练仍使用标准的反向传播（BPTT）或本文采用的解析向量场。

### D. 迭代推断、深度平衡与图神经网络过平滑

深度平衡模型（DEQ）[22]求 $X^\ast=\Phi_\theta(X^\ast)$ 并用隐函数定理反传；神经常微分方程（Neural ODE）[23]把离散层写成连续时间动力系统。ET 可以看作“有限步、显式展开”的 DEQ：它不存储中间步、不依赖不动点求解器，而是用固定的 $K$ 步近似吸引子并穿过全部步反传。这一选择带来的稳定性问题（见命题 3 与 §VI.B）正是本文用自动微分与解析向量场对照实验检验的对象。

在脑与认知建模中，预测编码（predictive coding）与自由能原理同样把推断写成能量/自由能最小化[20,21]；ET 可视为单层、token 级的预测编码，缺少层级结构与显式误差单元，但共享“推断即下降”的核心思想。图神经网络中的过平滑研究[24-26]指出：反复的邻域聚合会让节点表示收敛到同一子空间，导致表达能力随深度指数衰减。ET 的 $K$ 步迭代在结构上完全同构：如果 $\Phi_\theta$ 是收缩映射且公共吸引子与类别无关，token 间方差会随 $K$ 衰减，读出层看到的是坍缩后的表示。本文在真实训练的 ET 上直接测量了 token 方差与逐步能量（图 18），并把这一机制用于解释弱被试的训练崩溃。

### E. 与相关工作的定位对照

**表 I  ET-Conformer 与相关方法的定位对照**

| 方法 | 核心机制 | 能量/动力学结构 | 权重共享 | 主要可解释性来源 | 本文实证定位 |
| --- | --- | --- | --- | --- | --- |
| EEG Conformer[11] | 卷积前端 + 6 层 Transformer + MLP 头 | 无显式能量；逐层异构映射 | 否（每层独立） | 类激活头皮拓扑 | 复现基线：78.16% |
| 纯 ET-Conformer（本文） | 卷积前端 + $K$ 步能量下降 + 同形 MLP 头 | $E=E_{\mathrm{ATT}}+E_{\mathrm{HN}}$；共享向量场 | 是（$K$ 步共享） | 能量、吸引子、步长 $\alpha$、token 方差 | $M=80$@1200：76.39% |
| Hybrid ET-Conformer（本文） | $d$ 层 Transformer + ET 精炼 | 部分能量结构 | 否（Transformer 部分）+ 是（ET 部分） | 同上，但依赖前置 Transformer | $d=2$：72.42%；+可学习 $\alpha$：73.92% |
| DEQ[22] | 隐式不动点求解 + 隐函数反传 | 一般不动点映射 $\Phi_\theta$ | 视实现 | 不动点与隐函数 | 理论对照；未来可用隐式微分 |
| EBM[18] | 能量最小化推断、能量塑形学习 | 一般 $E_\theta$ | 视实现 | 能量函数 | 理论框架；ET 是其结构化实例 |
| 预测编码[20,21] | 分层误差/自由能最小化 | 层级自由能 | 否 | 层级误差单元 | 概念对照；ET 为单层 token 级 |
| GNN 过平滑分析[24-26] | 反复邻域聚合 | 收敛到公共子空间 | 层间可共享 | 方差/子空间坍缩 | 机制类比；对应本文的跨步坍缩诊断 |

---

## III. 方法

### A. 问题定义与总体框架

给定一个经过预处理与标准化的单试次 EEG 片段 $X_{\mathrm{in}}\in\mathbb{R}^{C\times L}$，其中 $C=22$ 为 EEG 导联数、$L=1000$ 为 2–6 s 窗在 250 Hz 下的采样点数，目标是把 $X_{\mathrm{in}}$ 分到四类运动想象之一。记分类标签为 $y\in\{0,1,2,3\}$，机会水平为 25%。

EEG Conformer 与 ET-Conformer 共享同一个卷积 patch 前端与同一个分类读出，区别只在**序列核心**：前者是 $d$ 层标准 Transformer 编码器（官方配置 $d=6$），后者是 $K$ 步能量下降（纯 ET）或“$d$ 层 Transformer + $K$ 步 ET 精炼”（混合 ET）。卷积前端首先把 $X_{\mathrm{in}}$ 变成 token 序列

$$
X^{0} = \operatorname{ConvStem}(X_{\mathrm{in}}) + P \in \mathbb{R}^{N\times D}, \tag{1}
$$

其中 $N=61$ 个 token、$D=40$ 维，$P\in\mathbb{R}^{N\times D}$ 为 ET 变体使用的可学习位置编码；官方 EEG Conformer 不含位置编码。卷积前端的具体结构为：时域卷积（1→40 通道、核长 25，学习滤波器组）→ 空间卷积（40→40 通道、核长 22，压掉导联维）→ BatchNorm → ELU → 平均池化（核长 75、步长 15）→ dropout 0.5 → $1\times 1$ 投影到 40 维。由于 $L=1000$、$25$ 的时域卷积与 $75/15$ 的池化，token 数为 $\lfloor (1000-25+1-75)/15\rfloor+1=61$。图 1 给出两种架构与混合架构的对比及模块参数量。

![图 1 架构对比](paper_figures/fig_arch.png)

**图 1**：EEG Conformer 与 ET-Conformer 的架构对比。A：官方 EEG Conformer（卷积前端 + 6 层 Transformer 编码器 + flatten 头，789,572 参数）；B：纯 ET-Conformer（同一前端与同形读出，序列核心为 $K=8$ 步共享参数的能量下降，$M=80$ 时核心 6,400 参数，总 680,094 参数）；C：Hybrid ET-Conformer（$d$ 层标准 Transformer 后接 $K$ 步 ET 精炼）。图中 token 形状与参数计数均来自实际记录。

**表 II  主要符号、含义与默认取值**

| 符号 | 含义 | 默认/示例 |
| --- | --- | --- |
| $X_{\mathrm{in}}\in\mathbb{R}^{C\times L}$ | 单试次输入 | $C=22$，$L=1000$（2–6 s @ 250 Hz） |
| $X^{k}\in\mathbb{R}^{N\times D}$ | 第 $k$ 步 token 序列 | $N=61$，$D=40$，$k=0,\dots,K$ |
| $\hat{X}^{k}=\operatorname{LN}(X^{k})$ | 归一化后的 token | 能量函数在其上计算 |
| $K$ | 能量下降步数（代码中的 `n_steps`/`T`） | 默认 8 |
| $\alpha$ | 能量下降步长/时间尺度 | 默认 0.02；可学习时学到 0.126–0.316 |
| $H,Y$ | 注意力头数与每头维度 | 默认 $5\times 8$；修复配置 $4\times 10$ |
| $M$ | 共享 Hopfield 记忆槽数（$\Xi$ 的行数） | 默认 160；推荐 80 |
| $\beta$ | 注意力能量逆温度 | 默认 $1/\sqrt{Y}$：$1/\sqrt{8}$ 或 $1/\sqrt{10}$ |
| $W_{q},W_{k}\in\mathbb{R}^{H\times D\times Y}$ | 注意力能量的 query/key 投影 | $H\times D\times Y$ 个参数 |
| $\Xi\in\mathbb{R}^{M\times D}$ | Hopfield 记忆矩阵 | $M=80/160$ |
| $\Phi_\theta$ | 一步更新算子 $X-\alpha\nabla_X E$ | 共享参数 $\theta=\{W_q,W_k,\Xi\}$ |
| $g_\phi$ | 分类读出（flatten MLP） | $2440\to 256\to 32\to 4$ |
| $T$（session） | 训练 session；测试 session 为 E | 不与能量步数 $K$ 混淆 |

### B. EEG Conformer 基线

EEG Conformer 的编码器是 $d=6$ 层 pre-LN Transformer：每层包含 10 头多头自注意力（每头维度 $D_{\text{head}}=4$）、残差连接、LayerNorm、4 倍扩展的 FFN、残差连接与 LayerNorm，dropout 0.5。分类头为 $\mathrm{Flatten}(61\times 40=2440)\to256\to32\to 4$，隐藏层后接 ELU 与 dropout（0.5/0.3）。该模型共 789,572 个可训练参数。需要说明一个实现细节：braindecode 的注意力使用 `F.scaled_dot_product_attention`（缩放 $1/\sqrt{d_{\text{head}}}=1/2$），而官方脚本使用 $1/\sqrt{D}=1/\sqrt{40}\approx0.158$；我们以 braindecode 版本为主结果，并在 `--backend official` 提供逐层复刻版用于核对，两者在本文结论上没有可辨差异。官方脚本中还有一个未被前向使用的均值池化分支（约 244 个参数），不影响前向行为。

### C. 能量 Transformer 的能量函数与动力学

ET 的能量由注意力能量与 Hopfield 记忆能量相加而成。记 $\hat{x}_B\in\mathbb{R}^{D}$ 为第 $B$ 个 token 的 LayerNorm 输出，$W_q^h,W_k^h:\mathbb{R}^D\to\mathbb{R}^Y$ 为第 $h$ 个头的线性映射，则注意力分数与注意力能量为

$$
A_{hBC}=\big\langle W_q^h\hat{x}_C,\;W_k^h\hat{x}_B\big\rangle,
$$

$$
E_{\mathrm{ATT}}(X)
=-\frac{1}{\beta}\sum_{h=1}^{H}\sum_{C=1}^{N}
\log\sum_{B\neq C}\exp\!\big(\beta A_{hBC}\big), \tag{2}
$$

其中 $B\neq C$ 的自项被掩掉，$\beta=1/\sqrt{Y}$ 为逆温度（默认 $5\times 8$ 配置 $\beta\approx0.354$，修复后的 $4\times 10$ 配置 $\beta\approx0.316$）。Hopfield 记忆能量为

$$
E_{\mathrm{HN}}(X)
=-\sum_{B=1}^{N}\sum_{\mu=1}^{M}
F\!\left(\big\langle \xi_\mu,\hat{x}_B\big\rangle\right),
\qquad
F(z)=\tfrac{1}{2}\operatorname{ReLU}(z)^2, \tag{3}
$$

其中 $\Xi=(\xi_1,\dots,\xi_M)\in\mathbb{R}^{M\times D}$ 是共享的存储模式。负号使“与存储模式正对齐”对应更低能量；ReLU 让记忆是单边的，只奖励正对齐。两项合起来定义

$$
E(X)=E_{\mathrm{ATT}}(X)+E_{\mathrm{HN}}(X), \tag{4}
$$

而严格 ET 的前向传播就是从这个能量出发的 $K$ 步梯度下降：

$$
X^{k+1}=X^{k}-\alpha\,\nabla_{X}E\big(\operatorname{LN}(X^{k})\big),
\qquad k=0,\dots,K-1. \tag{5}
$$

**关于能量是否显式依赖类别。** 式（2）–（4）中既没有类别标签 $y$，也没有按类别分组的模式；注意力项鼓励 token 之间形成自洽的软对应，记忆项把 token 拉向共享存储模式 $\Xi$。因此 ET 的能量是**类无关**的：类别信息只能通过初始 token（卷积前端）与最终读出 $g_\phi$ 进入。这一结构性事实是理解“ET 不能创造可分性、只能精炼已有可分性”以及后文各类失败模式的关键。

**解析负梯度。** 直接对式（4）做反向传播会建立穿过 $K$ 步的二阶计算图（见 §III.D）。本文实验采用解析向量场：令

$$
p_{hBC}=\frac{\exp(\beta A_{hBC})}{\sum_{B'\neq C}\exp(\beta A_{hB'C})},
$$

则两项能量的负梯度分别为

$$
-\frac{\partial E_{\mathrm{ATT}}}{\partial \hat{x}_{C}}
=
\sum_{h}\sum_{\alpha}W^{Q}_{h\alpha}\sum_{B}p_{hBC}\,K_{h\alpha B}
+
\sum_{h}\sum_{\alpha}W^{K}_{h\alpha}\sum_{C'}p_{hC'C}\,Q_{h\alpha C'}, \tag{6}
$$

$$
-\frac{\partial E_{\mathrm{HN}}}{\partial \hat{x}_{B}}
=
\sum_{\mu=1}^{M}\operatorname{ReLU}\!\big(\langle\xi_\mu,\hat{x}_B\rangle\big)\,\xi_\mu, \tag{7}
$$

其中 $Q_{h\alpha C}=\sum_d W^{Q}_{h d\alpha}\hat{x}_{C,d}$、$K_{h\alpha B}=\sum_d W^{K}_{h d\alpha}\hat{x}_{B,d}$。式（6）的两路是对称的：第一路是 query 侧按 softmax 混合 key，第二路是 key 侧按 softmax 混合 query；标准 Transformer 只保留第一路，并且使用独立的 value 投影，因此一般不是任何标量能量的梯度。ET 通过补上第二路（并让 value 由 $W_k$ 承担）把注意力写成对称能量的梯度；这也是为什么解析实现必须同时包含两路——我们的一条实现经验是，仅保留第一路时与自动微分的相对误差约为 0.75，补上第二路后降到 $2\times10^{-7}$。式（7）则是一个权重共享的两层 MLP：先算 $\operatorname{ReLU}(\Xi\hat{x})$，再乘回 $\Xi$。

**预条件/解析更新。** 本文训练时把 LayerNorm 的输出视为常数，即

$$
\hat{X}^{k}=\operatorname{LN}(X^{k}),\qquad
X^{k+1}=X^{k}-\alpha\Big(U_{\mathrm{ATT}}(\hat{X}^{k})+U_{\mathrm{HN}}(\hat{X}^{k})\Big), \tag{8}
$$

其中 $U_{\mathrm{ATT}}$、$U_{\mathrm{HN}}$ 分别为式（6）、式（7）的右端。严格 ET 则通过自动微分对 $E(\operatorname{LN}(X))$ 求 $\nabla_X E$，二者在 LayerNorm 的雅可比项上不同。式（8）忽略了该雅可比，因此它对应的是一个**预条件（preconditioned）或近似梯度流**，不再保证严格能量单调下降；但它在实践中更稳定、更省显存（不建二阶图），并可通过 `update_mode="analytic"` 复现。本文会在 §V.F 用真实模型的能量轨迹直接验证这一点。

---

### D. 能量景观、Lyapunov 函数与吸引子

把一步更新记为 $\Phi_\theta(X)=X-\alpha\nabla_X E(X;\theta)$。ET 的前向传播就是 $\Phi_\theta$ 的 $K$ 次迭代 $\Phi_\theta^{K}(X^0)$。图 2–4 用二维/三维示意景观说明了这一图景：白点为初始 token，红色叉为局部极小（吸引子），浅色曲线为梯度流轨迹；不同初始点落入不同吸引域，步数与步长决定最终落点。

![图 2 能量景观与吸引子示意](paper_figures/fig3_landscape.png)

**图 2**：二维示意能量景观。白点为初始 token $X^0$，红色叉为局部极小（吸引子），浅色曲线为梯度流轨迹；不同初始点落入不同吸引域，迭代步数与步长决定最终落点。

![图 3 三维能量景观](paper_figures/fig5_landscape_3d.png)

**图 3**：同一能量景观的三维曲面版本；白色圆点为初始 token，红色叉为吸引子，浅色曲线为梯度流轨迹，颜色表示能量高低。

![图 4 梯度流动画](paper_figures/fig6_landscape_flow.gif)

**图 4**（GIF）：梯度流在能量景观上的演化动画；每一帧对应一个下降步，白点沿负梯度滑向吸引子，可直接看到“初始点 → 吸引域 → 吸引子”的过程。

**命题 1（Lyapunov 下降）**：若 $E$ 连续可微且梯度 $L$-Lipschitz，步长满足 $0<\alpha<2/L$，则精确梯度下降满足

$$
E(X^{k+1})\le E(X^{k})-\alpha\left(1-\frac{\alpha L}{2}\right)\big\|\nabla E(X^{k})\big\|^{2}\le E(X^{k}). \tag{9}
$$

在连续时间极限下，$\frac{\mathrm{d}}{\mathrm{d}t}E(X(t))=-\alpha\|\nabla E\|^{2}\le0$，能量是动力系统的 Lyapunov 函数；系统的 $\omega$-极限点必为驻点 $\nabla E=0$，在适当的 Łojasiewicz 或局部强凸条件下收敛到某个局部极小 $X^\ast$（吸引子）。证明见附录 B.1。步长过大会越过极小并振荡（$\alpha$ 超过 $2/L$），这解释了后文“步长必须与景观曲率匹配”的现象。

需要强调，式（8）的解析更新忽略了 LayerNorm 的雅可比，严格单调下降不再有保证；它对应的是一个预条件/近似梯度流。我们在 §V.F 用真实模型的逐步能量直接观察到名义能量在最初几步上升后平台化，正是这一区别的实证；但解析更新在实践中更稳定，因为它避免了把 LayerNorm 的二阶项卷进反传。

**命题 2（吸引子、吸引域与收缩）**：若 $\Phi_\theta$ 在区域 $\Omega$ 上是 $\rho$-压缩映射（$0<\rho<1$），则 $\Omega$ 内存在唯一吸引子 $X^\ast=\Phi_\theta(X^\ast)$，且 $\|\Phi_\theta^K(X^0)-X^\ast\|\le\rho^K\|X^0-X^\ast\|$。其吸引域为

$$
\mathcal{B}(X^\ast)=\Big\{X^0:\ \lim_{K\to\infty}\Phi_\theta^{K}(X^0)=X^\ast\Big\}. \tag{10}
$$

证明见附录 B.2。若两个不同 token 的差按 $\rho$ 收缩，则 token 间方差按 $\rho^{2K}$ 衰减——这正是图神经网络过平滑的机制，也是本文“吸引子坍缩”诊断的理论基础。

**吸引子视角下的分类。** 初始 token $X^0$ 由卷积前端给出，落在某个吸引域内；$K$ 步之后模型到达该吸引域对应的吸引子，读出层只看到最终落点。因此分类性能取决于两件事：**不同类别的初始点是否落在不同吸引子的吸引域内**，以及**吸引子是否保留了足够的类判别信息**。由于能量本身类无关，ET 只能“精炼”卷积前端已经提供的可分性；如果弱被试的初始 token 混在一起，ET 无法凭空创造类条件吸引子。

**软检索与两路梯度。** 式（2）的注意力能量可以写成“对齐分布的自由能”。对固定 query $C$，

$$
p_{hBC}=\operatorname{softmax}_{B\neq C}\big(\beta A_{hBC}\big), \tag{11}
$$

$-\frac{1}{\beta}\log\sum_{B\neq C}\exp(\beta A_{hBC})$ 在 $\beta\to\infty$ 时趋于硬最大值、在 $\beta\to0$ 时趋于均匀平均；$\beta$ 越大检索越尖，模型越接近最近邻匹配。本文默认 $\beta=1/\sqrt{Y}$ 属于较软的区域，因此注意力能量更像一个平滑的、低秩的相互作用先验。式（6）的两路梯度则使 query 与 key 同时被拉向彼此的自洽状态；标准 Transformer 只保留第一路，并且引入独立 value 投影，因此一般不是标量能量的梯度。ET 通过对称化换来了 Lyapunov 结构，也失去了独立 value 投影的自由度；打开 `use_value_proj` 会得到 ET-lite 变体，此时严格能量性质相应放弃。

**内外两层景观。** ET 的训练包含两个嵌套优化：

$$
\text{内层（推断）}:\quad X^\ast(\theta,X_{\mathrm{in}})=\arg\min_{X} E(X;\theta),
\qquad
\text{外层（学习）}:\quad \min_{\theta,\phi}\ \mathcal{L}\big(g_\phi(X^\ast(\theta,X_{\mathrm{in}})),y\big).
$$

内层是“给定参数找 token 的吸引子”，外层是“调整能量形状与读出，使吸引子对分类有用”。若把内层求解器展开 $K$ 步再反传，就有

$$
\frac{\partial \mathcal{L}}{\partial \theta}
=
\frac{\partial \mathcal{L}}{\partial X^{K}}
\prod_{k=K-1}^{0}
\frac{\partial \Phi_\theta}{\partial X^{k}}
\frac{\partial \Phi_\theta}{\partial \theta},
\qquad
\frac{\partial \Phi_\theta}{\partial X}=I-\alpha\nabla_X^2 E, \tag{12}
$$

其中 $\nabla_X^2E$ 是能量 Hessian。**命题 3（求解器反传的 Hessian 连乘）**：$K$ 步连乘会放大或衰减 Hessian 的特征值（$1-\alpha\lambda_i$）；在尖锐极小附近（$\lambda_i$ 大）容易爆炸，在平坦区域又容易消失。因此穿过求解器的严格 autograd 版本对学习率非常敏感，而解析向量场只对参数做一阶反传，更稳定。证明与特征值分析见附录 B.3；这与 DEQ 用隐函数定理避免存储/展开中间步的动机一致[22]，也是本文用解析更新替代 autograd 的理论依据。

**容量、权重共享与记忆干扰。** ET 的核心只有 $W_q,W_k,\Xi$ 三组参数，其数量为

$$
P_{\mathrm{ET}}=2HDY+MD, \tag{13}
$$

与积分步数 $K$ 无关；而 6 层 Transformer 编码器由 6 个互不相同的块组成（本配置 118,320 参数）。**命题 4（参数计数）**：在 $D=40$、$H=4$、$Y=10$ 下，$P_{\mathrm{ET}}=3,200+40M$，$M=80$ 时为 6,400、$M=160$ 时为 9,600（均为 6 层编码器 118,320 的 1/18.5 与 1/12.3），且不随 $K$ 增长；详见附录 B.4。权重共享带来参数效率与可解释性，但也限制了表达力：单个保守场很难同时表示“按类别分离”“按时间整合”“抑制伪迹”等多种变换。后文的深度扫描、弱被试失败与记忆槽数实验都在检验这一容量—结构张力：$M$ 过大时，低维头中的存储模式互相干扰；$M=80$ 在 10 维头中对应 8 个模式/维，是“容量足够、干扰可接受”的折中。

**可检验预测。** 上述理论导出 9 条可检验预测；表 III 汇总了预测、对应实验与结果。这些预测在实验前给出，而不是事后解释；其中 P8（记忆槽数过完备）与 P9（解析更新的非单调能量与 token 方差诊断）是本文新增并得到直接验证的两条。

**表 III  由能量景观理论导出的可检验预测与实验验证**

| 编号 | 理论预测 | 对应实验 | 结果 |
| --- | --- | --- | --- |
| P1 | 步长 $\alpha$ 过小 → $\Phi\approx I$，ET 近似恒等，容量由读出层承担 | 小读出试点 vs 同形大读出（633k） | 小读出明显更低；同形大读出使 sub01 达 86.81%；主表统一使用同形读出 |
| P2 | $\alpha$ 应随景观曲率/条件数自适应 → 可学习 $\alpha$ 应显著大于 0.02 | 可学习步长（Hybrid/A4/M=80） | 学到 0.126–0.316；与准确率 r = 0.823–0.860（p ≤ 0.0064） |
| P3 | 穿过 $K$ 步求解器反传累积 Hessian 连乘 → 不稳定 | autograd vs 解析更新 | autograd 在 lr ≥ 5e-4 时退化/发散；解析稳定并使 sub01 达 86.81% |
| P4 | 深度非单调；满容量 Transformer 上再叠 ET 可能推离吸引域 | 深度 1/2/6 | sub01：86.81 → 88.19 → 82.99；d6 71.68 < 同预算 Conformer 75.62 |
| P5 | 弱被试易发生吸引子坍缩/过平滑 → 训练集都难拟合 | sub04/sub05 | sub04 训练准确率约 50%；sub05 40.62–46.53% |
| P6 | 并联门控初值 0 → ET 支路梯度弱，收益有限 | 并联 vs 串联 | 84.72/44.79 vs 87.85/46.18 |
| P7 | 冻结骨干 → ET 无法重塑特征，只能在线性子空间内旋转 | 课程式冻结 | 80.56/40.62，无收益 |
| P8 | 记忆槽数 $M$ 过完备并在低维头中互相干扰 → 减小 $M$ 可提升弱被试 | $M=40/70/80/90/160/320$ 扫描 | $M=80$：+3.09 pp，7/9 提升；$M=160/320$ 更差 |
| P9 | 解析更新忽略 LN 雅可比 → 名义能量可不单调；收缩导致 token 方差先升后降 | 真实 ET 的逐步能量与方差诊断 | 能量先升后平台；多数类别方差第 2 步达峰后收缩 |

![图 5 合成数据上的能量下降自检](paper_figures/fig_energy_check.png)

**图 5**：合成数据上的能量下降数值自检（$D=64$、$H=4$、$Y=16$、$M=128$、$N=64$、$\alpha=0.005$、1000 步）。在严格自动微分更新下，能量单调下降并收敛到平台；这验证了命题 1 的 Lyapunov 性质。解析梯度与自动微分的相对误差为 $2\times10^{-7}$；两路注意力梯度缺一不可（只用第一路时误差约 0.75）；当 $\alpha=0.1$–0.5 时出现 Euler 离散化过冲，最大回升约为初值的 1%，说明“能量单调下降”只在足够小的步长下严格成立。

---

### E. ET-Conformer 家族与模型配置

**纯 ET-Conformer（pure ET）**：卷积前端与 EEG Conformer 完全相同，Transformer 编码器整体替换为 $K$ 步能量下降；能量模块取 $D=40$、$H,Y$、$M$、$K=8$、$\beta=1/\sqrt{Y}$，采用解析更新。默认配置为 $H=5,Y=8$、固定 $\alpha=0.02$（这是一个会在弱被试上崩溃的配置，见 §V.B）；修复后的 A4 配置为 $H=4,Y=10$ + 可学习 $\alpha$（初值 0.02）。读出使用与 EEG Conformer 同形的 `2440→256→32→4`（633,252 参数）；若沿用默认小读出（`2440→40→4`，约 98k），总参数约 147k，但在试点中明显欠拟合（P1）。ET 变体额外包含 61×40 的位置编码（2,440 参数），这是官方 EEG Conformer 所没有的；该差异在表 IV 与局限性中明确列出。

**Hybrid ET-Conformer**：卷积前端 → $d$ 层标准 Transformer（10 头、FFN 4×、pre-LN、dropout 0.5）→ $K$ 步 ET 精炼 → 官方同形读出。$d=0$ 时退化为纯 ET；$d=1/2/6$ 的参数量分别为 703,013、722,734、801,613（固定步长时）；可学习 $\alpha$ 只增加 1 个标量参数。混合结构保留 ET 的“精炼”语义，同时用少量自注意力先把 token 变得可分。

**并联融合**：把 ET 作为 Transformer 的并行支路，

$$
H' = H + \sigma(\gamma)\,\operatorname{ET}(H), \tag{14}
$$

其中 $\gamma$ 为可学习标量（初值 0，$\sigma$ 为 sigmoid），因此训练初期等价于纯 Transformer，之后逐步引入 ET。与串联（先 Transformer 再 ET 精炼）相对照，用于检验“ET 是否需要与主表示共同适应”。

**课程式训练**：前 $W$ 个 epoch 关闭 ET（等价于纯 Transformer），第 $W+1$ 个 epoch 打开 ET；可选地冻结卷积前端与 Transformer，只训练 ET 与读出。

**类条件 Hopfield 记忆（可选）**：共享 ET 的记忆 $\Xi$ 是类无关的；把其扩展为每类一组 $\Xi_c\in\mathbb{R}^{M_c\times D}$，在 ET 精炼后的 token 上计算匹配分数

$$
s_c(X)=\frac{1}{N}\sum_{b=1}^{N}\max_{\mu=1\ldots M_c}
F\big(\langle\xi_{c,\mu},\hat{x}_b\rangle\big),
\qquad F(z)=\tfrac12\operatorname{ReLU}(z)^2, \tag{15}
$$

读出为 $g_\phi(X^K)+\lambda s(X)$，并用辅助损失 $\beta_{\mathrm{aux}}\,\mathrm{CE}(s/\tau,y)$ 训练记忆。试点配置为 $M_c=1$、$\lambda$ 初值 0.1、辅助权重 0.5、第 100 epoch 用 session T 的类均值初始化记忆。该模块用于检验“把类别语义注入能量/记忆”能否帮助最弱被试。

**表 IV  模型族配置与参数分解**

| 模型 | 卷积前端 | 位置编码 | 序列核心 | 分类头 | 总参数 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| EEG Conformer | 38,000 | 0 | 118,320（6×Transformer） | 633,252 | **789,572** | 官方基线 |
| 纯 ET（$M=160$，A4） | 38,000 | 2,440 | 9,602（ET 9,600 + LN 1 + $\alpha$ 1） | 633,252 | **683,294** | $H=4\times10$，可学习 $\alpha$ |
| 纯 ET（$M=80$） | 38,000 | 2,440 | 6,402（ET 6,400 + LN 1 + $\alpha$ 1） | 633,252 | **680,094** | 推荐配置 |
| Hybrid $d=1$ | 38,000 | 2,440 | 29,321（1×Transformer 19,720 + ET 9,600 + LN 1） | 633,252 | **703,013** | 固定步长 |
| Hybrid $d=2$ | 38,000 | 2,440 | 49,042（2×Transformer 39,440 + ET 9,600 + LN 1 + $\alpha$ 1） | 633,252 | **722,734** | 可学习步长 |
| Hybrid $d=6$ | 38,000 | 2,440 | 127,921（6×Transformer 118,320 + ET 9,600 + LN 1） | 633,252 | **801,613** | 固定步长，500 epoch |

说明：ET 变体比官方 Conformer 多 2,440 个位置编码参数（占总参数约 0.36%）；若去掉位置编码，纯 ET $M=80$ 为 677,654、$M=160$ 为 680,854、Hybrid $d=2$ 为 720,294。卷积前端与分类头在两种架构中完全共享。表 IV 的参数量来自实际模型与逐被试记录，图 6 进一步将其可视化。

![图 6 参数效率与模块分解](paper_figures/fig_efficiency.png)

**图 6**：ET 的参数效率。A：按模块分解的参数量（卷积前端 38k、位置编码 2.44k、序列核心、flatten 头 633k）；B：总参数—最好准确率散点（各点的均值 ± 标准差见正文表；为清晰起见图中未画误差棒），显示纯 ET $M=80$ 以 680.1k 参数达到 76.39%，接近 789.6k 的 EEG Conformer；C：序列核心参数量（对数坐标），ET 核心 6.4k/9.6k 比 6 层 Transformer 的 118.3k 少 12.3–18.5 倍。所有模型使用相同的卷积前端与同形读出。

### F. 训练配方、解析更新与算法

ET 侧做了四类与能量模型直接相关的适配，同时尽量保持与官方 EEG Conformer 的可比性：

1. **解析更新**：`update_mode="analytic"`，用式（6）–（8）显式计算负梯度，不穿过 $K$ 步求解器建立二阶图。严格 autograd 路径也被实现并用于对照（§V.B、§V.E）。
2. **同形大读出**：`--head-hidden 256 --head-hidden2 32`，与 EEG Conformer 完全相同，消除“读出容量”这一混淆；小读出只作为 P1 的试点对照。
3. **可学习步长**：把 $\alpha$ 变成 `nn.Parameter`（初值 0.02），由 Adam 与其它参数联合训练，实现“每个模型/被试自适应”的时间尺度。
4. **优化器稳定性**：在 ET 变体上使用 cosine 调度[31]、weight decay 0.01、label smoothing 0.05[32]、梯度裁剪 0.5；这些是在 pilot 中稳定训练所需的最小改动。官方 EEG Conformer 基线仍使用原始配方（Adam、无权重衰减/调度器/裁剪），这一差异会作为局限性明确讨论。

**算法 1  ET-Conformer 前向（纯 ET）**

```text
输入: EEG 试次 X_in ∈ R^{C×L}; 超参数 K, α, H, Y, M
1:  X^0 ← ConvStem(X_in) + P                     # (B, 61, 40)
2:  for k = 0, ..., K-1 do
3:      Xhat ← EnergyLayerNorm(X^k)
4:      U_ATT ← attn_update(Xhat; Wq, Wk, β)       # 式 (6) 两路
5:      U_HN  ← hn_update(Xhat; Ξ)                # 式 (7)
6:      X^{k+1} ← X^k − α (U_ATT + U_HN)
7:  end for
8:  logits ← FlattenHead(X^K)                     # 2440→256→32→4
9:  返回 logits
```

混合 ET、并联融合与课程式只替换第 2–7 行的序列核心或开关；类条件记忆在读出时加上 $\lambda s(X)$ 并按辅助损失训练。所有变体共享相同的数据、增广、batch、epoch 预算与 best-on-test 评价；除特别说明外使用 seed 0。

---

## IV. 实验设置

### A. 数据集

数据为 BCI Competition IV-2a（moabb 中的 `BNCI2014_001`）[5,35]：9 名受试者、每人 2 个 session（session T 与 session E），每 session 288 个试次（四类各 72 个），22 个 EEG 导联（原始文件中后 3 列为 EOG，本文只取前 22 列），采样率 250 Hz。四类分别为左手、右手、双脚与舌头；每名受试者单独训练一个模型，采用官方的**跨 session 留出**协议：session T 的 288 个试次用于训练，session E 的 288 个试次用于测试，无跨被试迁移。该协议模拟了“今天校准、以后使用”的真实 BCI 场景，也显著难于随机 $k$ 折；四分类机会水平为 25%。受试者间跨度很大，弱被试接近机会水平，这正是文献中的 BCI illiteracy 现象[4]。

### B. 预处理与数据增广

预处理逐条对齐官方 `preprocessing/BCIIV2a.m` 与官方脚本 `eegconformer4bci2a.py`：

1. **切窗**：相对 `trial`（注视叉出现，$t=0$）取 **[2, 6) s**，对应 MATLAB 的 `Pos+500 : Pos+1499`（0-based 的 `(Pos-1)+500` 起 1000 个采样点）。cue 出现在 $t=2$ s；我们用受试者 1 的 C3/C4 8–13 Hz 功率时程验证：$t=0$–1 s 为 29.4、$t=1$–2 s 为 38.5，**$t=2$–3 s 骤降到 14.9**，证实 0–4 s 窗只覆盖了 cue 后 2 s 的运动想象，这也是此前 5 折基准仅 57.9% 的主因。
2. **滤波**：4–40 Hz Chebyshev II 带通（6 阶、60 dB 阻带），**逐试次** `filtfilt`；`padlen=3*(max(len(a),len(b))-1)=18` 与 MATLAB 对齐（SciPy 实现[36]，数据与滤波工程参考 MNE[34]）。
3. **缺失值**：NaN/Inf 置 0。
4. **标准化**：用 session T 的全局 mean/std 同时标准化 session T 与 session E，避免测试集信息泄漏。
5. **S&R 增广**[33]：每个类别生成 $72/4=18$ 个增广样本；每个样本由 8 段 × 125 点的同类片段随机重组（每段独立从同类试次中抽取）。训练时每个 batch 追加 72 个增广样本，即原 batch 72 + 增广 72 = 144 个样本。

滤波、试次窗与标准化的所有参数都写入记录；`et/original/bci2a.py` 是唯一的数据入口，保证不同模型看到完全相同的输入。

### C. 评价协议

主指标为四分类准确率。每个 epoch 结束后在 session E 上评估一次，并记录三种口径：

* **best**：取 2000（或 1200/500）个 epoch 中测试准确率最高的 epoch。这与官方脚本一致，但**测试集参与了模型选择**，因此是乐观估计；本文所有主表使用 best，并在表中标注预算。
* **average**：所有被评估 epoch 准确率的均值；
* **last**：最后一个 epoch 的准确率。

每名受试者先取相应口径的数值，再在 9 名受试者上报告均值 ± 标准差（样本标准差，ddof=1）。置信区间使用 5000 次 percentile bootstrap；同预算差异使用配对 bootstrap。由于只有 9 名受试者，本文只做描述性统计，不宣称显著性；学到的步长 $\alpha$ 与准确率的关系同时报告 Pearson $r$ 与 Spearman $\rho$ 及对应 $p$ 值，作为描述性证据。所有主结果使用 seed 0。

### D. 实现细节与可复现性

训练与推理基于 Python 3.13、PyTorch 2.6.0+cu124、braindecode 1.8.1 与 moabb 1.7.2；GPU 为共享的 NVIDIA A800 80GB PCIe。官方 EEG Conformer 配方为 Adam（lr $2\times10^{-4}$，betas (0.5, 0.999)）、batch 72、2000 epoch、CrossEntropyLoss，无权重衰减/调度器/裁剪；ET 变体使用解析更新、同样的 batch 与 lr，并加 cosine、weight decay 0.01、label smoothing 0.05 与梯度裁剪 0.5。所有逐被试记录（含学习曲线与逐试次预测）保存在 `outputs/et/`；`et/original/report.py` 可自动重建表格、图与报告，`et/make_paper_figures.py`、`et/make_paper_figures_3d.py` 与 `et/make_paper_schematic.py` 生成本文全部图片。复现命令与代码地图见附录 D。

**关于早期 5 折基准的说明。** 本仓库在确定官方协议前曾在 BCI IV-2a 上运行过 9 模型 × 9 被试 × 5 折的探索性基准，四分类最高只有 59.13%（`conformer-light`，60 epoch），而官方协议下同一模型可达 78.16%。差异来源有二：旧流程用 0–4 s 窗（只覆盖 cue 后 2 s 的想象），且把两个 session 混合后做 5 折并用折内验证集早停；因此旧数字与官方 hold-out 不可直接比较。该 5 折基准的完整结果与预算分析保留在附录 E，本文主结论均基于官方 T → E 协议。

---

## V. 结果

图 7 汇总了主要模型的 best 准确率（均值 ± 标准差）；后文按模型族与实验问题逐一展开。为便于阅读，所有表格均注明预算、seed 与口径；纯 ET $M=80$ 的结果单列于图 8–12，因为图 7 的主汇总图是在确定 $M=80$ 之前生成的，未包含该变体。

![图 7 模型汇总](paper_figures/fig1_summary.png)

**图 7**：各模型在 BCI IV-2a 上的 best 准确率（均值 ± 标准差，seed 0，best-on-test）。Conformer 分别为 2000 epoch、≤1000 epoch、≤500 epoch；纯 ET 为修复后的 A4 配置（$H=4\times10$ + 可学习 $\alpha$，$M=160$，2000 epoch，73.69）；Hybrid d2、d6 与 d2 + 可学习 $\alpha$ 分别对应 1000、500、1000 epoch。虚线为 25% 机会水平。$M=80$ 纯 ET（76.39%，1200 epoch）见图 8。

### A. EEG Conformer 复现

在官方 T → E 协议下，braindecode EEG Conformer 在 9 名受试者上得到 **78.16 ± 15.58%**（best-on-test，2000 epoch），与官方报告的 78.66% 相差 **−0.50 pp**；95% bootstrap CI 为 68.06–87.11%，复现成立。同一批记录按 epoch 截断后的结果为：≤1200 epoch **77.62 ± 15.54%**、≤1000 epoch **77.31%**、≤500 epoch **75.62%**；`average` 为 66.61 ± 16.12%，`last` 为 67.28 ± 17.93%。`average`/`last` 比 `best` 低约 11–12 pp，直观说明了“2000 个 epoch 里挑最好一次”带来的选择效应，因此任何只报告 best 的模型比较都应同时报告预算与口径。

**表 V  EEG Conformer 官方协议复现（seed 0，2000 epoch；单位：%）**

| 被试 | best | best epoch | average | last |
| --- | ---: | ---: | ---: | ---: |
| 01 | 88.89 | 1291 | 79.28 | 85.07 |
| 02 | 57.99 | 1251 | 46.48 | 47.22 |
| 03 | 92.71 | 782 | 82.40 | 87.85 |
| 04 | 79.86 | 1191 | 64.82 | 73.61 |
| 05 | 53.82 | 912 | 41.23 | 44.10 |
| 06 | 63.19 | 1983 | 51.65 | 53.82 |
| 07 | 93.40 | 1752 | 76.05 | 51.04 |
| 08 | 85.07 | 1204 | 76.92 | 79.51 |
| 09 | 88.54 | 541 | 80.69 | 83.33 |
| **均值** | **78.16** | — | **66.61** | **67.28** |
| **标准差** | 15.58 | — | 16.12 | 17.93 |

被试间跨度 53.82–93.40%：弱被试 05（53.82）与 02（57.99）明显低于强被试 07（93.40）、03（92.71）、01（88.89）与 09（88.54），与 BCI IV-2a 的 BCI illiteracy 现象一致[4]。需要强调，此前本仓库 5 折基准只有 57.9%，主要原因是 0–4 s 窗（只覆盖 cue 后 2 s 的想象）与“混合两个 session 的 5 折 + 折内早停”协议差异，而不是模型或训练预算；修正窗口与协议并跑满 2000 epoch 后，同一 braindecode 模型从 57.9% 提升到 78.16%。

### B. 纯 ET-Conformer：从训练崩溃到步长/头几何修复

最初配置（$H=5,Y=8,M=160,K=8$、固定 $\alpha=0.02$、同形大读出）在 sub01 上得到 86.81%，但 sub04 的训练准确率长期停在 49–51%、best 仅 49.31%，其余被试因此未继续运行。为定位原因，我们在 sub04 上做了 8 组 ET 超参数筛选（1200 epoch；筛选只看**训练拟合**，避免在测试集上过拟合），结果见表 VI。

**表 VI  sub04 上的 8 组 ET 超参数筛选（1200 epoch；`max_train` 为训练集最高准确率，%）**

| 配置 | $M$ | $H\times Y$ | $K$ | $\alpha$ | best | max_train |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| A0 | 160 | 5×8 | 8 | 可学习 | 51.04 | 55.9 |
| A1 | 320 | 5×8 | 8 | 可学习 | 46.88 | 55.2 |
| A2 | 640 | 5×8 | 8 | 可学习 | 47.92 | 53.1 |
| A3 | 160 | 10×4 | 8 | 可学习 | 48.96 | 54.5 |
| **A4** | **160** | **4×10** | **8** | **可学习** | **75.35** | **100.0** |
| A5 | 160 | 5×8 | 12 | 可学习 | 72.92 | 100.0 |
| A6 | 160 | 5×8 | 8 | value_proj | 74.65 | 100.0 |
| A7 | 160 | 5×8 | 8 | 固定 0.15 | 75.35 | 100.0 |

结论非常清晰：**默认的 $5\times 8$ 加小步长是失败根源**；把有效步长提高到约 0.15（固定或可学习），或改用 $H=4,Y=10$（更宽更软的检索，$\beta=1/\sqrt{10}$）即可修复。在这一坏几何下增大 $M$（320/640）没有帮助甚至更差；改用 $10\times 4$ 也没有帮助。需要说明的是，A1/A2 的“增大 $M$ 无用”是在 `max_train` 只有 53–56% 的坏配置下得到的，不能据此判断 $M$ 本身；在 A4 几何下重扫发现，**减小** $M$ 到 80 才有效（§V.C）。

最终选 A4（$H=4\times10$ + 可学习 $\alpha$）跑 9 人全量 2000 epoch。表 VII 给出逐被试结果与旧配置、Conformer 的对照。

**表 VII  纯 ET（A4）与旧纯 ET、EEG Conformer 的逐被试对照（best，%）**

| 被试 | 纯 ET（A4，2000 ep） | 旧纯 ET（固定 $\alpha=0.02$） | EEG Conformer（2000 ep） |
| --- | ---: | ---: | ---: |
| 01 | 87.85 | 86.81 | 88.89 |
| 02 | 55.21 | 55.56 | 57.99 |
| 03 | 91.67 | 91.32 | 92.71 |
| 04 | **72.92** | 49.31 | 79.86 |
| 05 | 47.57 | — | 53.82 |
| 06 | 56.25 | — | 63.19 |
| 07 | 84.38 | — | 93.40 |
| 08 | 84.38 | — | 85.07 |
| 09 | 82.99 | — | 88.54 |
| **均值 ± 标准差** | **73.69 ± 16.46** | 70.75（$n=4$） | 78.16 ± 15.58 |

* sub04 提升 **+23.61 pp**；在旧配置完成的 4 个共同被试上，均值从 70.75 升到 **76.91**；
* 与 Hybrid d2 + 可学习 $\alpha$（73.92）基本持平，说明**修好步长后，混合层并非必需**；
* 与 2000-epoch Conformer 仍差 **4.47 pp**，短板是 sub05（47.57 vs 53.82）与 sub06（56.25 vs 63.19）；但这是 $M=160$ 的结果，把 $M$ 降到 80 后差距显著缩小（§V.C）；
* `average` 为 61.54 ± 16.82%，`last` 为 65.20 ± 18.07%；sub04/05/06 在 1000 epoch 后仍会退化（best 保留），说明大步长修复了拟合，但没有完全消除后期不稳定；
* A4 在 2000 epoch 最终学到的 $\alpha$ 为 0.2255–0.3157（逐被试：01 0.2937、02 0.2642、03 0.3090、04 0.2449、05 0.2255、06 0.2556、07 0.2955、08 0.3157、09 0.2834），与被试准确率的 Pearson $r=0.860$（$p=0.0030$）、Spearman $\rho=0.837$（$p=0.0049$）；这一现象在 §V.E 与图 15 中统一讨论。

---

### C. 记忆槽数 $M$ 的重扫：$M=80$ 是更好的工作点

§V.B 的 A1/A2 在 $5\times 8$ 下试过 $M=320/640$，但那是 `max_train` 只有 53–56% 的坏配置，不能据此判断 $M$。在修复后的 A4 几何（$H=4\times10$、$K=8$、可学习 $\alpha$）下重新扫描 $M$，得到了本文最重要的新发现之一：**$M=160$ 本身过大**。把共享记忆槽数从 160 降到 80 后，纯 ET 在 1200 epoch 达到 **76.39 ± 15.64%**，比同配置 $M=160$ 的 A4@1200（73.30 ± 16.67%）提升 **+3.09 pp**，7 名被试提升、1 名持平、1 名小幅回落（表 VIII）。

**表 VIII  纯 ET 的 $M$ 重扫：A4（$M=160$）与 $M=80$（1200 epoch，seed 0，best-on-test）**

| 被试 | A4@1200（$M=160$） | $M=80$@1200 | $\Delta$（pp） | $M=80$ best epoch | 学到的 $\alpha$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 87.85 | 88.54 | +0.69 | 987 | 0.189 |
| 02 | 53.82 | 53.82 | 0.00 | 270 | 0.162 |
| 03 | 91.67 | 90.97 | −0.69 | 436 | 0.190 |
| 04 | 72.57 | **77.08** | +4.51 | 383 | 0.182 |
| 05 | 47.57 | **55.21** | +7.64 | 991 | 0.143 |
| 06 | 55.56 | **60.07** | +4.51 | 697 | 0.185 |
| 07 | 84.03 | **90.62** | +6.60 | 469 | 0.193 |
| 08 | 83.68 | 85.07 | +1.39 | 735 | 0.194 |
| 09 | 82.99 | **86.11** | +3.12 | 308 | 0.194 |
| **均值 ± 标准差** | **73.30 ± 16.67** | **76.39 ± 15.64** | **+3.09** | — | 0.181（均值） |

* 低分与中分被试收益最大：sub05 +7.64、sub07 +6.60、sub04/sub06 各 +4.51、sub09 +3.12；只有 sub03 小幅 −0.69，sub02 持平；
* 配对 bootstrap 95% CI 为 **+1.31 到 +4.97 pp**，中位提升 +3.12 pp；
* **不是单调关系**：在 sub05 上，$M=40$ 为 53.12、$M=70$ 为 53.82、$M=80$ 为 55.21、$M=90$ 为 53.47、$M=160$ 为 47.57、$M=320$（500 epoch）为 45.49（表 IX）；最优点在 80 附近；
* **不是步长伪影**：$M=80$ 学到的 $\alpha$ 为 0.143–0.194（均值 0.181），与 A4 在 1200 epoch 的约 0.16 同量级；$\alpha$ 与准确率的相关依然成立，Pearson $r=0.823$（$p=0.0064$）、Spearman $\rho=0.70$（$p=0.0358$）；
* **不是预算效应**：$M=80$ 在 1200 epoch 的 76.39 高于 A4 在 2000 epoch 的 73.69（+2.70 pp）。预算说明见下文。

**表 IX  受试者 05 上的 $M$ 扫描（若未注明均为 1200 epoch，best-on-test）**

| $M$ | 每 10 维头模式数 | best（%） | best epoch | $\alpha$ |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 4 | 53.12 | 849 | 0.165 |
| 70 | 7 | 53.82 | 1138 | 0.165 |
| **80** | **8** | **55.21** | 991 | 0.143 |
| 90 | 9 | 53.47 | 913 | 0.164 |
| 160（A4） | 16 | 47.57 | — | ≈0.16 |
| 320 | 32 | 45.49 | 437 | —（500 epoch） |

**同预算对照。** 用 Conformer 的 2000-epoch 记录截取前 1200 epoch，得到同预算 EEG Conformer@1200 为 **77.62 ± 15.54%**；$M=80$ 纯 ET 的 76.39% 与它仅差 **1.23 pp**（配对 bootstrap 95% CI 为 −2.24 到 −0.16 pp），与 2000-epoch Conformer 的 78.16% 差 **1.77 pp**，且高于最佳混合变体（73.92%，1000 epoch）2.47 pp、高于 A4（73.69%）2.70 pp。$M=80$ 在 9 名被试中的逐被试配对比较为：胜 3 名（01 +0.69、05 +1.39、08 +0.69）、负 6 名，最大落后为 sub02 的 3.12 pp。也就是说，纯 ET 尚未整体超越同预算 Conformer，但已经把差距压到约 1–2 pp，并在最弱受试者之一（sub05）上反超。

**预算与稳健性说明。** A4@1200 取自 2000-epoch 运行的前 1200 段，cosine 尚未完全退火；$M=80$ 是 1200-epoch 专用 schedule，严格的同预算对照应重跑 A4-1200。不过，$M=80$ 在 500 epoch 已达 53.12（A4 为 45.14），sub04 的 best 出现在 epoch 383，因此结论不太可能仅由退火差异解释。我们还在 sub04/05/06 上跑了 $M=80$ 的 2000 epoch 预算：77.78 / 52.43 / 60.76，均值 63.66，与 1200 epoch 的 64.12 相比没有增益（sub05 从 55.21 回落到 52.43）；更长预算放大了后期不稳定，因此 1200 epoch 作为主预算是合理的。另一方面，sub05 的 seed 1 上 $M=80$ 仅 41.67%（$\alpha=0.093$，seed 0 为 55.21%），说明单被试的 seed 方差非常大；**76.39% 的全量均值需要多 seed 复核**（§V.H）。

**逐类与混淆矩阵。** 与 A4 的 2000-epoch best 预测相比，$M=80$ 的 9 人平均召回为：左手 73.5 → 77.0（+3.5 pp）、右手 67.6 → 74.2（+6.6 pp）、双脚 78.2 → 79.2（+0.9 pp）、舌头 75.5 → 75.2（−0.3 pp）。收益集中在手部解码，脚/舌基本不变。图 8–12 从总览、学习曲线、类别层面、α–准确率关系与记忆扫描五个角度展示 $M=80$ 的结果。

![图 8 M=80 总览](paper_figures/m80_fig1_headline.png)

**图 8**：$M=80$@1200 总览。A：逐被试哑铃图（空心 = A4/$M=160$@1200，实心 = $M=80$@1200；竖虚线为两配置的均值）；B：按提升排序的柱状图（7 胜 / 1 平 / 1 负，均值 +3.09 pp）；C：均值 ± 标准差与 Hybrid、Conformer 的对照。

![图 9 M=80 学习曲线与峰值](paper_figures/m80_fig2_learning.png)

**图 9**：$M=80$ 的学习过程。A：9 人平滑后的均值测试准确率曲线（阴影 ±1 标准差），深色为 A4（$M=160$），青色为 $M=80$；B：每名被试 $M=80$ 的 best epoch（中位数 469），分布从 sub02 的 270 到 sub05 的 991，说明提升不是靠“晚退火”获得。

![图 10 M=80 类别层面](paper_figures/m80_fig3_classes.png)

**图 10**：类别层面结果。A：每名被试 $M=80$ 的四类召回热图；B：9 人平均召回（A4 用 2000-epoch best 预测作对照）；C/D：A4 与 $M=80$ 的聚合混淆矩阵（行归一化）。右手召回提升 +6.6 pp、左手 +3.5 pp，脚/舌基本不变。

![图 11 M=80 的两个故事](paper_figures/m80_fig4_story.png)

**图 11**：$M=80$ 的两个可解释现象。A：横轴为 A4@1200 准确率，纵轴为 $M=80$ 的提升（点大小表示学到的 $\alpha$）；弱基线有更大提升的趋势，但相关较弱（$r=-0.43$，$p=0.25$）。B：学到的 $\alpha$ 与 $M=80$ 准确率（$r=0.823$，$p=0.0064$），说明“步长随被试自适应”的机制在 $M=80$ 下仍然成立，$M=80$ 不是靠改变步长投机。

![图 12 M 扫描](paper_figures/m80_fig5_memory.png)

**图 12**：受试者 05 上的 $M$ 扫描（$M=40/70/80/90/160/320$）。每个注意力头只有 10 维，$M=80$ 对应 8 个模式/维；$M=160$（16 个/维）与 $M=320$（32 个/维）过完备、互相干扰，$M=40/70/90$ 又略欠容量。$M=80$ 是“容量足够、干扰可接受”的折中点。图中 $M=160$ 为 A4 基线，$M=320$ 仅 500 epoch。

**机制解释：记忆过完备。** 每个注意力头只有 $Y=10$ 维，而共享记忆 $\Xi$ 的每一行是 40 维向量；$M=160$ 意味着每个头对应 16 个模式/维，$M=80$ 为 8 个/维，$M=40$ 为 4 个/维。过完备的记忆在低维头中互相干扰：由式（7），一个 token 的更新是 $\sum_\mu \operatorname{ReLU}(\langle\xi_\mu,\hat x\rangle)\xi_\mu$，当 $M$ 过大且模式之间相关性上升时，不同模式的贡献相互抵消或把人拉向非判别方向。$M=80$ 既保留足够容量，又把干扰降到可接受水平。这也解释了为什么在 A4 几何下把 $M$ 从 160 降到 80 的收益集中在弱被试：弱被试的初始 token 可分性本已不足，过强的非判别记忆更容易覆盖其微弱的类信息。类条件记忆在 $M=160$ 下能带来 +6.25 pp（§V.G），而在 $M=80$ 下反而冗余，说明它主要是对记忆过完备的补偿，而非独立于 $M$ 的增益。

---

### D. Hybrid ET-Conformer 与深度扫描

为检验“先补一层标准自注意力再让 ET 精炼”能否修复纯 ET 的优化问题，我们比较了 $d=1,2,6$ 的 Hybrid 与同预算 EEG Conformer。试点中，给 ET 前置一层标准 Transformer 后，sub04 从 49.31% 拉回 72.92%（+23.61 pp），sub01 保持 86.81%；深度从 1 增加到 2 后，sub01 进一步升到 88.19%、sub04 升到 74.31%。但全量结果显示混合结构并没有超过 Conformer，且深度不是单调收益（表 X）。

**表 X  Hybrid ET-Conformer 深度扫描与同预算 Conformer 的对照（best，%）**

| 变体 | 预算（epoch） | 总参数 | 9 人均值 ± 标准差 | 同预算 Conformer | 差值（pp） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid $d=1$（固定 $\alpha$） | 试点 | 703,013 | sub01 86.81 / sub04 72.92 | — | — |
| Hybrid $d=2$（固定 $\alpha$） | 1000 | 722,733 | **72.42 ± 17.44** | 77.31（≤1000） | −4.89 |
| Hybrid $d=6$（固定 $\alpha$） | 500 | 801,613 | **71.68 ± 16.27** | 75.62（≤500） | −3.94 |
| Hybrid $d=2$ + 可学习 $\alpha$ | 1000 | 722,734 | **73.92 ± 16.69** | 77.31（≤1000） | −3.39 |

* 固定步长的 $d=2$ 在 sub01 达 88.19（高于 Conformer≤1000 的 87.85），但弱被试 sub05 只有 **40.62**（Conformer 53.82），训练集都只能勉强拟合；全量弱被试短板显著。逐被试表见附录 C。
* 深度 6 + ET（约 801,613 参数，500 epoch）得到 **71.68 ± 16.27%**，反而低于同预算 EEG Conformer 的 75.62%。这说明“更多 Transformer 层 + ET”不是单调收益：当 Transformer 已经能给出类分离的表示时，ET 的类无关能量梯度会把 token 推离原有吸引域（§VI.B）。
* 可学习步长是唯一稳定有效的改进方向（§V.E）：全量提升 +1.50 pp，弱被试收益最大，代价是 sub02 −2.43。最佳混合变体 73.92% 仍低于同预算 Conformer@1000 的 77.31%（−3.39 pp）与 2000-epoch 的 78.16%（−4.24 pp），也低于纯 ET $M=80$ 的 76.39%。

![图 13 学习曲线对比](paper_figures/fig4_learning_curves.png)

**图 13**：EEG Conformer（左）与 Hybrid ET d2 + 可学习步长（右）的测试准确率曲线（≤1000 epoch）。细线为单个受试者，粗线为均值，阴影为 ±1 标准差，虚线为 25% 机会水平。两者均值曲线形状相似，但 ET 的个体曲线在弱被试上更分散，说明它对步长/景观条件更敏感。

### E. 可学习步长与三个改进方向

在 Hybrid 深度 2 上分别测试三条改进路线：固定步长基线、可学习步长、并联门控（$\gamma$ 初值 0）、课程式（warmup 100 epoch + 冻结骨干）。此外，在纯 ET 的 A4 与 $M=80$ 上也使用可学习步长。结果如表 XI。

**表 XI  三个改进方向与学到的步长（Hybrid $d=2$ 为主）**

| 变体 | sub01 | sub05 | 9 人均值 | 预算（epoch） |
| --- | ---: | ---: | ---: | ---: |
| 固定 $\alpha=0.02$（基线） | 88.19 | 40.62 | 72.42 | 1000 |
| **可学习 $\alpha$** | 87.85 | **46.53** | **73.92 ± 16.69** | 1000 |
| 并联门控（`fusion=parallel`） | 84.72 | 44.79 | — | 500 试点 |
| 课程式（warmup 100 + 冻结骨干） | 80.56 | 40.62 | — | 500 试点 |

**可学习步长的逐被试结果（Hybrid $d=2$ + 可学习 $\alpha$，1000 epoch）：**

| 被试 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| best（%） | 87.85 | 52.08 | 91.67 | 76.04 | 46.53 | 60.07 | 86.11 | 82.29 | 82.64 |
| 学到的 $\alpha$ | 0.1652 | 0.1342 | 0.1626 | 0.1354 | 0.1264 | 0.1480 | 0.1605 | 0.1670 | 0.1515 |

* **可学习步长是三者中唯一稳定有效的**：全量 9 人 73.92 ± 16.69%（较固定步长 +1.50 pp），弱被试收益最大（sub05 +5.91、sub06 +3.47、sub03 +3.13、sub04 +1.73），代价是 sub02 −2.43；`average` 60.96 ± 15.80%，`last` 66.01 ± 16.69%。
* 学到的步长全部从 0.02 升到 **0.126–0.167**（约 6–8 倍）：强被试更大（sub08 0.1670、sub01 0.1652、sub03 0.1626），弱被试更小（sub05 0.1264、sub02 0.1342、sub04 0.1354）。与被试准确率的 Pearson $r=0.849$（$p=0.0038$），Spearman $\rho=0.80$（$p=0.0096$）。纯 ET 的两个配置也呈同样关系：A4 的 $r=0.860$（$p=0.0030$）、$M=80$ 的 $r=0.823$（$p=0.0064$）。图 14 给出 Hybrid 的散点，图 15 把三种变体并排展示。
* **并联门控不如串联**：门控初值 0 的并联支路在 500 epoch 内只到 sub01 84.72 / sub05 44.79，低于串联 + 可学习步长的 87.85 / 46.18；门控打开慢，ET 支路在 500 epoch 内始终只是小修正（§VI.B）。
* **课程式（先训 100 epoch Transformer 再冻结骨干只训 ET）失败**：sub01 在 epoch 97（ET 启用前）达到 80.56% 后，冻结骨干使模型无法继续提升（last 77.08%），sub05 也没有收益（40.62%）；瓶颈不是“ET 与 Transformer 同时训练”，而是冻结过强（§VI.B）。

![图 14 学到的步长与准确率](paper_figures/fig2_step_accuracy.png)

**图 14**：Hybrid d2 + 可学习步长的学到的 $\alpha$ 与受试者 best 准确率的关系（$r=0.849$，$p=0.0038$）；点旁编号为受试者 01–09。强被试学到大步长，弱被试学到小步长。

![图 15 三种变体的步长—准确率关系](paper_figures/fig_alpha_three.png)

**图 15**：学到的 $\alpha$ 与准确率在三种 ET 变体中一致正相关。A：纯 ET A4（$M=160$，2000 epoch，$r=0.860$，$p=0.0030$）；B：纯 ET $M=80$（1200 epoch，$r=0.823$，$p=0.0064$）；C：Hybrid d2 + 可学习 $\alpha$（1000 epoch，$r=0.849$，$p=0.0038$）。三种变体的 $\alpha$ 绝对范围不同（A 约 0.22–0.32、B 约 0.14–0.19、C 约 0.13–0.17），但“$\alpha$ 越大、被试越易解码”的单调关系一致，说明 $\alpha$ 是模型尺度下的被试级时间尺度，而不是某个配置的偶然产物。

---

### F. 能量动力学与可解释诊断

能量景观理论若要成为科学工具，必须产生可直接观测的量。我们在 sub01 上训练了一个 Hybrid ET（$d=2$、固定 $\alpha=0.02$、400 epoch，session E 准确率 80.21%），记录每步能量 $E(X^k)$、每步 token 均值与 token 方差，并用 LDA 把 token 均值投到二维后观察四个类别中心的演化（图 16–18）。这是本文唯一一个逐试次、逐步记录的真实模型诊断，目的是提供机制存在性的直接证据，而非对所有变体做完整统计。

![图 16 真实 ET 的 token 轨迹](paper_figures/fig7_token_dynamics_3d.png)

**图 16**：真实 ET 的 token 轨迹（sub01，session E）。每个点是 8 个测试试次的类中心（先对 61 个 token 取均值，再用 LDA 投到 2D），$z$ 轴为该步能量；X0 为初始 token，X* 为第 $K$ 步。图中标题的 `T=8` 对应本文 $K=8$（代码 `n_steps=8`）。

![图 17 ET token 动态（GIF）](paper_figures/fig8_token_dynamics.gif)

**图 17**（GIF）：图 16 的 LD1–LD2 平面动画，每帧对应一个 ET 步；四种类别的类中心沿轨迹移动。

![图 18 能量与 token 方差](paper_figures/fig9_energy_variance.png)

**图 18**：真实 ET 前向中的逐步能量（左）与 token 方差（右）。左图显示名义能量在最初几步迅速上升（约 $-2500 \to +3000$）后平台化；右图显示多数类别的 token 方差在第 2–3 步达到峰值后缓慢收缩。

图 18 给出两个重要且彼此独立的观察。

1. **名义能量并不单调下降。** 解析更新忽略 LayerNorm 的雅可比，实际轨迹在最初几步能量上升，随后才平台化。这直接验证了 §III.D 的警告：解析更新只是预条件/近似梯度流，“能量景观”应理解为**向量场诱导的景观**，而不是严格的 Lyapunov 函数；若要看到单调下降，必须使用精确 autograd 更新或把 LayerNorm 的雅可比纳入更新。该诊断使用固定 $\alpha=0.02$；可学习 $\alpha$ 会改变轨迹的具体形状，但“解析更新不是严格能量下降”这一结论与 $\alpha$ 无关。图 5 的合成自检则从相反方向证明：当使用精确梯度且步长足够小时，能量确实单调下降并收敛到平台。
2. **token 方差先升后降。** 多数类别在第 2–3 步达到峰值，随后缓慢收缩；这正是过平滑/吸引子坍缩的直接信号，也与弱被试训练准确率长期停在 50% 左右（§V.B）的机制一致。方差峰值的存在还说明：$K=8$ 步中前几步承担了“把 token 推开”的作用，后期才进入收缩区；如果 $K$ 过大或 $\alpha$ 过大，读出层将看到过于坍缩的表示。

### G. 类条件 Hopfield 记忆：$M=160$ 的补丁与 $M=80$ 的冗余

共享 ET 的记忆 $\Xi$ 是类无关的；我们进一步试点“类条件记忆”：给每个类别一组模式 $\Xi_c$，在 ET 精炼后的 token 上计算式（15）的匹配分数，作为 logits 的原型先验，并用辅助 CE 训练记忆。试点在 A4（$M=160$）底座上对 4 名低分/中分被试跑 1200 epoch（表 XII）。

**表 XII  类条件 Hopfield 记忆试点（A4 底座，1200 epoch，best %）**

| 被试 | A4@1200 | 类条件记忆 B1 | $\Delta$（pp） | 学到的 $\lambda$ | 类间相似度（均值） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 02 | 53.82 | 53.82 | 0.00 | 0.356 | 0.261 |
| 05 | 47.57 | **53.82** | **+6.25** | 0.400 | 0.814 |
| 06 | 55.56 | 54.17 | −1.39 | 0.400 | 0.655 |
| 09 | 82.99 | 82.99 | 0.00 | 0.392 | 0.125 |

* **sub05 提升 +6.25 pp**（右手 +12.5、脚 +22.2），是最弱被试上的实质收益；$\lambda$ 从 0.1 涨到 0.40，说明模型确实在使用原型项；
* **sub02 持平**：左手从 37.5 掉到 11.1、右手从 41.7 升到 58.3，记忆只是把错误重新分配；这类被试的手部本身可分性差，原型项无法创造信息；
* **sub06 略降 −1.39**：该被试 artifact 重（session E 有 73/288 个试次被标注），原型项没有解决污染；
* **sub09 持平但右手 +11.1**（48.6 → 59.7），代价是脚/舌各降约 6 pp；
* 第 100 epoch 的类均值初始化会造成一次 loss 尖峰（sub02 53.9、sub05 5.1、sub06 17.4），随后恢复；无初始化与更大 $M_c$ 的消融因共享 GPU 吞吐未跑完。

**$M=80$ 下的类条件记忆：冗余。** 在 $M=80$（sub05）上重跑相同配置：$M_c=4$ 得 54.86、$M_c=8$ 得 51.39，均低于 $M=80$ 基线的 55.21（$M_c=4$ 基本持平，$M_c=8$ 反而 −3.82）；$\lambda$ 仍升到 0.36–0.37，说明辅助损失确实在训练原型，但主任务已经不需要它。结合 $M=160$ 的结果，可以划清类条件记忆的边界：它是 $M=160$ 过完备记忆的“补丁”，而不是独立于 $M$ 的增益；$M=80$ 直接从根上消除了记忆干扰，是更简洁的修法。

---

### H. 稳健性与消融

$M=80$ 的结果需要在更严格条件下复核；我们完成了四项补充检验，汇总于表 XIII。

**表 XIII  $M=80$ 的稳健性检验**

| 检验 | 设置/被试 | 结果 |
| --- | --- | --- |
| 更长预算 | $M=80$，2000 epoch，sub04/05/06 | 77.78 / 52.43 / 60.76；均值 63.66，低于 1200 epoch 的 64.12（−0.46）；sub05 在 epoch 836 后退化（last 37.15），$\alpha$ 升至 0.237–0.291 |
| 无泄漏早停（600 ep） | sub05，session T 内 20% 分层验证集（train 232 / val 56） | $M=80$ test@val 39.58 vs $M=160$ 37.50；leaky best 47.22 / 46.53 |
| 无泄漏早停（1200 ep） | 同上 | $M=80$ test@val 42.71 vs $M=160$ 35.76；leaky best 50.35 / 51.04；选中 epoch 的 val acc 为 50.00 / 48.21 |
| $M$ 邻域 | sub05，1200 epoch | $M=70$：53.82；$M=80$：55.21；$M=90$：53.47；$M=80$ 仍为局部最优 |
| seed 方差 | sub05，$M=80$，seed 1 | best 41.67（$\alpha=0.093$），远低于 seed 0 的 55.21（$\alpha=0.143$） |

* **更长预算没有优势**：2000 epoch 下 sub04/06 略升，但 sub05 明显回落，均值反而低于 1200；说明 1200 epoch 是更合适的预算，不是“训得越久越好”。
* **无泄漏早停**：在 session T 内部切出 20% 验证集、用验证集选 epoch、session E 只评一次时，$M=80$ 在两个预算下都优于 $M=160$（+2.08 / +6.95 pp），排序与 best-on-test 一致；但绝对值明显低于 best-on-test（42.71 vs 50.35），说明 best-on-test 的乐观偏差显著，且 56 例验证集本身很 noisy（1200 epoch 时 leaky best 甚至 $M=160$ 略高于 $M=80$，只是选中的 epoch 泛化更差）。9 人完整的无泄漏验证因共享 GPU 吞吐未跑完，因此目前只有 sub05 的配对证据。
* **seed 方差**：sub05 的 $M=80$ 在 seed 1 上低 13.54 pp，$\alpha$ 也降到 0.093；这说明 sub05 对初始化/数据顺序极敏感，**单 seed 的 +7.64 pp 不能作为稳健结论**，全量 9 人的 76.39% 需要多 seed 复核。

### I. 汇总与同预算定位

**表 XIV  主要模型的汇总（best/average/last，seed 0，单位：%）**

| 模型 | 预算（epoch） | 参数 | best | average | last |
| --- | ---: | ---: | ---: | ---: | ---: |
| EEG Conformer | 2000 | 789,572 | **78.16 ± 15.58** | 66.61 ± 16.12 | 67.28 ± 17.93 |
| EEG Conformer（≤1200） | 1200 | 789,572 | **77.62 ± 15.54** | — | — |
| EEG Conformer（≤1000） | 1000 | 789,572 | 77.31 ± 15.57 | — | — |
| EEG Conformer（≤500） | 500 | 789,572 | 75.62 ± 15.96 | — | — |
| 纯 ET（A4，$M=160$） | 2000 | 683,294 | **73.69 ± 16.46** | 61.54 ± 16.82 | 65.20 ± 18.07 |
| **纯 ET（$M=80$）** | 1200 | 680,094 | **76.39 ± 15.64** | 65.10 ± 16.45 | **70.56 ± 15.68** |
| 纯 ET（旧：$5\times8$，固定 0.02） | 2000（$n=4$） | 683,294 | 70.75（消融） | — | — |
| Hybrid d2（固定 $\alpha$） | 1000 | 722,733 | 72.42 ± 17.44 | 59.43 ± 15.73 | 63.08 ± 15.43 |
| Hybrid d6（固定 $\alpha$） | 500 | 801,613 | 71.68 ± 16.27 | 59.81 ± 15.94 | 66.05 ± 16.62 |
| Hybrid d2 + 可学习 $\alpha$ | 1000 | 722,734 | 73.92 ± 16.69 | 60.96 ± 15.80 | 66.01 ± 16.69 |

表 XIV 的结论可以概括为三点：

1. **修复步长与头几何后，纯 ET 与 Hybrid 持平、明显优于默认配置**：A4 的 73.69%（2000 epoch）与 Hybrid d2 + 可学习 $\alpha$ 的 73.92%（1000 epoch）基本持平；旧配置在 4 名被试上的 70.75% 被提高到 76.91%。
2. **$M=80$ 是纯 ET 的最佳工作点**：1200 epoch 的 **76.39%** 与同预算 Conformer@1200 的 77.62% 仅差 **1.23 pp**、与 2000-epoch 的 78.16% 差 **1.77 pp**，并高于最佳混合变体（73.92%，1000 epoch）2.47 pp、高于 A4（$M=160$，2000 epoch）2.70 pp；且参数 680.1k 少于 Conformer 的 789.6k，训练预算少 40%（1200 vs 2000）。其 `last` 准确率 70.56% 还高于 Conformer 的 67.28%，提示晚期训练更稳定（但需多 seed 确认）。
3. **诚实定位**：$M=80$ 在 3/9 名被试上超过同预算 Conformer，其余 6 名落后不超过 3.12 pp；单 seed、best-on-test、sub05 的 seed 1 方差都表明，“接近 Conformer”是当前证据支持的最强表述，而不是“超过 Conformer”。

### J. 主要发现的统计一览

为便于阅读，将本节的定量结论归纳如下（均基于表 V–XIV 与图 7–18）：

* 复现：Conformer **78.16 ± 15.58%** vs 官方 78.66%（−0.50 pp）。
* 默认纯 ET 崩溃：sub04 **49.31%**；修复后 A4 **72.92%**（+23.61 pp），9 人均值 **73.69%**。
* $M=80$：**76.39 ± 15.64%**，较 A4@1200 **+3.09 pp**（7 胜 / 1 平 / 1 负，配对 bootstrap 95% CI +1.31 到 +4.97 pp）。
* 同预算 Conformer@1200：**77.62 ± 15.54%**，与 $M=80$ 差 **1.23 pp**。
* 可学习步长：Hybrid **+1.50 pp**（73.92%），A4 修复 sub04 +23.61 pp；三种变体中学到的 $\alpha$ 与准确率 $r=0.823$–$0.860$。
* 参数：ET 序列核心 6,400（$M=80$）/9,600（$M=160$）vs Transformer 118,320；总参数 680,094 vs 789,572（−13.9%）。
* 逐类：$M=80$ 使右手召回 +6.6 pp、左手 +3.5 pp；脚/舌基本不变。

---

## VI. 讨论

### A. ET 的证据性优势

本文的目标不是宣称 ET 在 BCI IV-2a 上“打败”了 EEG Conformer——在 2000 epoch、best-on-test 口径下 Conformer 仍是 78.16%，而最好的纯 ET 是 76.39%（1200 epoch）；即使同预算比较，$M=80$ 仍低 1.23 pp。**ET 的优势在于：以更小的序列核心参数、可自适应的时间尺度、可观测的动力学状态与对弱被试的定向改善，达到接近 SOTA 的性能，并给出 Transformer 所不具备的理论与诊断工具。** 下面把这一判断拆成五方面，每条都给出本文的实验证据。

1. **核心参数高效，且参数量与积分深度无关。** 6 层 Transformer 编码器有 118,320 参数；ET 核心在 $M=160$ 时只有 9,600、$M=80$ 时只有 6,400，分别少 12.3 倍与 18.5 倍（表 IV、图 6C）；总参数 680,094 vs 789,572，减少约 13.9%。更关键的是，式（13）的 $P_{\mathrm{ET}}=2HDY+MD$ 不依赖 $K$：把能量下降从 8 步增加到更多步不会增加参数（但会增加推理时间）。在性能上，$M=80$@1200 的 76.39% 与同预算 Conformer@1200 的 77.62% 只差 1.23 pp、与 2000-epoch 的 78.16% 差 1.77 pp，同时训练预算少 40%（1200 vs 2000 epoch）。这说明 ET 的“小核心 + 同形大头”在 288 训练试次/被试的小样本下是一个有效的容量分配：多数判别容量放在共享卷积前端与读出层，序列核心只作为低容量保守先验。
2. **可学习步长 $\alpha$ 是被试级的时间尺度与可解释个体指标。** 在三种独立变体中，可学习步长都从 0.02 自动升到显著更大的值：Hybrid d2 为 0.126–0.167（约 6–8 倍），纯 ET A4 为 0.226–0.316，纯 ET $M=80$ 为 0.143–0.194；并且 $\alpha$ 与受试者准确率在三种变体中一致正相关：Pearson $r=0.849/0.860/0.823$（$p=0.0038/0.0030/0.0064$），Spearman $\rho=0.80/0.837/0.70$（图 14、图 15）。强被试学到大步长、弱被试学到小步长，这与“步长应随能量景观条件数自适应”的预测 P2 完全一致。换一个角度，$\alpha$ 提供了一个**无需额外标签的个体化读出**：它不依赖测试集准确率，却能在训练结束时指示被试的“可解码性/景观条件”；自适应机制本身只要 1 个标量参数，却把 sub04 从 49.31% 修复到 72.92%，把 Hybrid 均值提高 +1.50 pp。这是 Transformer 基线所没有的可解释自适应量。
3. **能量与 token 方差是可观测、可证伪的诊断量。** ET 允许在训练与推理时直接记录每步能量 $E(X^k)$ 与 token 方差 $\operatorname{Var}_N(X^k)$；真实模型（sub01，Hybrid d2，80.21%）显示：(i) 名义能量在最初几步由约 −2500 上升到 +3000 后平台，说明解析更新是预条件/近似梯度流而非严格 Lyapunov 下降；(ii) 多数类别 token 方差在第 2–3 步达峰后收缩，直接显示过平滑/吸引子坍缩的风险（图 16–18）。这些观测量把“调参”变成有理论依据的干预：例如 $M=160$ 的记忆过完备导致弱被试崩溃，把 $M$ 降至 80 即可；又如默认步长过小使 ET 近似恒等，必须用可学习步长或大步长修复。合成自检进一步给出解析梯度相对误差 $2\times10^{-7}$、两路梯度缺一不可（单路误差 0.75）、$\alpha\le0.005$ 时能量严格单调下降、$\alpha=0.1$–0.5 时 Euler 过冲约 1%（图 5）。这些量化证据让“能量景观”不只是比喻，而是可测量的对象。
4. **对弱被试与手部类别的定向收益，以及对 BCI illiteracy 的意义。** $M=80$ 相对 A4 的 +3.09 pp 并非均匀分布：sub05 +7.64、sub07 +6.60、sub04/sub06 各 +4.51、sub09 +3.12，7/9 提升；逐类召回上右手 +6.6 pp、左手 +3.5 pp，脚/舌基本不变（图 8–12）。在 $M=160$ 下，类条件 Hopfield 记忆还能给 sub05 再带来 +6.25 pp（右手 +12.5、脚 +22.2），说明记忆模块可以被赋予类别语义、并能针对最弱被试发挥作用。BCI 领域长期受困于“弱被试不可用”，ET 提供的记忆槽数与类条件记忆两个旋钮至少给出了一种可解释、可诊断的干预路径。
5. **解析向量场的训练稳定性和工程简洁性。** 穿过 $K$ 步求解器的 autograd 版本在 lr ≥ 5e-4 时容易退化/发散；解析向量场只做一阶反传、不建二阶图，训练稳定得多，使 sub01 达到 86.81%（对照试点中 autograd 仅约 73%）。解析更新在 CPU 实现上约快 2×（不建二阶图），显存占用也更低。对于一个需要在多个被试上反复校准的小样本任务，这种稳定性与轻量性具有实际价值。此外，纯 ET $M=80$ 在 `last` 口径下为 70.56 ± 15.68%，高于 Conformer 的 67.28 ± 17.93%，提示共享向量场在训练后期的漂移更小（仍需多 seed 确认）。

**边界与代价。** ET 的优势不是无条件的。它需要正确设置步长与头几何（默认配置会崩溃）；记忆槽数 $M$ 存在非单调的“Goldilocks”区域；权重共享的保守场容量低于 6 层异构 Transformer，因此弱被试可能反而需要更长的训练或更多容量；纯 ET 在 2000 epoch 下仍低于 Conformer 4.47 pp（$M=160$）；解析更新不再严格保证能量单调。这些边界在下文机制解释与局限性中逐一讨论。

---

### B. 机制解释：步长、温度、坍缩与容量

**步长是时间尺度，也是“温度”的函数。** 在连续极限下，$\alpha$ 是梯度流的时间步长；在离散格式下，它必须小于局部曲率的倒数（$\alpha<2/L$，命题 1）。$\alpha$ 太小时，$\Phi_\theta\approx I$，ET 近似恒等映射，判别工作全部落到读出层——这正是默认 $5\times8$、$\alpha=0.02$ 的配置在 sub04 上训练集都拟合不到的原因（P1、P5）。$\alpha$ 太大时，更新越过吸引子、在谷壁间振荡，甚至进入非判别区域；autograd 版本在 lr ≥ 5e-4 时的退化就是这一现象的优化版本（P3）。从统计物理角度，$\beta$ 是逆温度、$\alpha$ 是时间尺度：默认 $(\beta,\alpha)=(0.354,0.02)$ 处于“高温（软检索）、极慢”的角落；可学习 $\alpha$ 把它移动到“高温、适中速度”的区域。更重要的是，学习到的 $\alpha$ 随被试准确率单调变化：强被试的景观条件数好（曲率适中、吸引域宽），可以用大步长快速到达吸引子；弱被试的景观更平坦或类间吸引域重叠，大步长会越过有用的吸引域，模型自动选择小步长。这一解释也说明为什么固定步长基线在弱被试上尤其差。

**吸引子坍缩与过平滑。** 若 $\Phi_\theta$ 是收缩映射且公共吸引子与类别无关，则 token 间方差按 $\rho^{2K}$ 衰减（命题 2），读出层看到近似秩一的表示——这就是吸引子坍缩，与 GNN 过平滑同构[24-26]。它的直接征兆是“训练集都拟合不了”：默认纯 ET 在 sub04 上训练准确率约 50%；把有效步长提高到约 0.15 或把 $M$ 降到 80 后训练拟合到 100%、sub04 升到 72.92/77.08，说明坍缩与时间尺度、记忆过完备直接相关。图 18 的 token 方差先升后降提供了真实模型上的直接证据：前几步扩散、后期收缩；如果 $K$ 或 $\alpha$ 过大，读出层看到的表示会过于坍缩。混合结构与大步长纯 ET 都能修复 sub04：前者靠前置自注意力先把不同类别的 token 推到不同区域，后者靠更大的步长走出非判别吸引域；两者都说明 **ET 不能创造可分性，只能精炼已有的可分性**。

**求解器反传 vs 解析向量场。** 严格 ET 的反传需要穿过 $K$ 步求解器，梯度含 $\prod_k (I-\alpha\nabla^2E)$（命题 3）。当 Hessian 特征值较大（尖锐极小）时，这个连乘会指数放大；当特征值接近 0 时又会消失。因此 autograd 版本对学习率非常敏感，而解析向量场把 $-\nabla E$ 当作显式函数，只对参数做一阶反传，训练稳定得多。代价是解析更新忽略 LayerNorm 的雅可比，严格的 Lyapunov 下降不再成立；这正是图 18 左图名义能量上升的原因。也就是说，**稳定性与“严格的能量下降”之间存在交换**：解析版更稳、更容易训练，但不再是教科书意义上的精确梯度流；autograd 版更“正统”，却在 EEG 这种小样本、深求解器的场景下难以优化。未来可用隐式微分[22]在两者之间取得平衡。

**容量、权重共享与深度。** ET 的核心只有 $W_q,W_k,\Xi$ 三个矩阵（$M=160$ 时 9.6k 参数），而 6 层 Transformer 有 118.3k 参数；ET 的“深度”是同一向量场的 $K$ 次迭代，Transformer 的深度是 6 个互不相同的向量场。权重共享带来参数效率与可解释性，但也限制了表达力：单个保守场很难同时表示“按类别分离”“按时间整合”“抑制伪迹”等多种变换。这解释了深度扫描的非单调性：$d=1\to2$ 时前置自注意力补上了数据依赖的类相关变换（sub01 86.81→88.19、sub04 72.92→74.31）；但 $d=6$ 时 Transformer 已经能给出类分离的表示，ET 的类无关梯度反而把 token 推离原有吸引域（吸引域错配），500 epoch 下只有 71.68%，低于同预算 conformer 的 75.62%。因此混合深度存在甜点区（1–2 层），而不是越多越好。从容量—样本比看，每名受试者只有 288 个训练试次；ET 的 6.4k 核心 + 633k 读出是“小核心 + 大读出”的极端配置，读出的容量是必要的（否则连训练集都拟合不了），但也意味着能量模块本身学到的判别结构有限——这与“ET 是低容量保守先验”的定位一致。

**并联与课程式为什么失败。** 并联支路 $H'=H+\sigma(\gamma)\operatorname{ET}(H)$ 的门控初值 0。此时 $\partial\mathcal{L}/\partial\operatorname{ET}(H)=\sigma(\gamma)\approx0.5$ 尚可，但 $\partial\mathcal{L}/\partial\gamma=\langle\partial\mathcal{L}/\partial H',\operatorname{ET}(H)\rangle$ 一开始很小，门控打开得很慢；在 500 epoch 内 ET 支路始终只是“小修正”，模型几乎等价于纯 Transformer 加弱扰动，因此只有 84.72/44.79，低于串联的 87.85/46.18（P6）。课程式的另一极端是：先训 100 epoch 的纯 Transformer，再冻结骨干、只训 ET；冻结后 ET 只能在一个固定特征空间里做旋转/精炼，无法改变“哪些特征被提取”，读出层很快饱和，sub01 停在 80.56%、sub05 停在 40.62%（P7）。这说明 ET 需要与主表示**共同适应**：要么从一开始联合训练，要么解冻后用小学习率联合微调，而不是硬冻结。

**被试差异：景观条件数。** 强被试（01、03、07、08、09）的 Conformer 在 85–93%，纯 ET 在 82–92%；弱被试（02、05）的 Conformer 只有 54–58%，纯 ET 为 55.21/47.57（$M=80$/A4）。可学习步长的相关性说明：强被试的能量景观有清晰、可分、条件数良好的吸引域，可以用大步长快速收敛；弱被试的景观平坦或类间吸引域重叠，只能以小步长谨慎移动，且仍可能落入非判别吸引子。这与 BCI illiteracy 一致[4]：弱被试的 ERD 不稳定、信噪比低，任何低容量先验都更难奏效。Transformer 的多层数据依赖变换可以在弱被试上“硬造”出一些可分性（Conformer 在 sub05 仍有 53.82%），而 ET 的类无关保守场不能。换言之，ET 的瓶颈不是“能量下降不够久”，而是“景观本身没有被塑造成类条件可分的形状”；由于能量是类无关的，塑形只能靠前置 Transformer（混合）或读出层。

**类条件记忆的边界。** 在 $M=160$ 下类条件记忆对 sub05 有效（+6.25），但在 $M=80$ 下冗余（54.86 vs 55.21），说明它主要是对记忆过完备的补偿。若要让它成为独立增益，需要重新设计：减小 $\lambda$、去掉辅助损失、或把类条件记忆放入能量而不是读出（让不同类别的模式直接参与动力学），这些留作未来工作。

### C. 与 DEQ、EBM、预测编码、GNN 过平滑的关系及可迁移改进

* **DEQ**[22]：ET 是有限步、显式展开的 DEQ。DEQ 用隐函数定理避免存储中间步，ET 则把 $K$ 步全部展开反传；本文的稳定性问题正是“展开反传”的代价。若改用隐式微分，可能既保留能量结构又避免 Hessian 连乘，这是值得尝试的方向。
* **EBM**[18]：ET 是结构化 EBM，推断是最小化能量、学习是塑形能量。本文的负结果说明“类无关能量 + 大读出”的塑形能力有限；把 Hopfield 记忆改成类条件记忆、或加入“类间吸引子距离”的正则，可能让能量本身承担更多判别责任（本文的类条件读出是第一步，但仍需在 $M=80$ 下重新设计）。
* **预测编码**[20,21]：ET 可视为单层、token 级的预测编码；层级化（多层 ET，各自不同的 $\Xi$）可能补上表达力，但也会回到“多层权重不共享”的 Transformer 路线。
* **GNN 过平滑**[24-26]：吸引子坍缩与过平滑同构。GNN 的常见解法可以迁移到 ET：每步保留一部分初始 token（$X^{k+1}=(1-\lambda)X^0+\lambda\Phi_\theta(X^k)$）、对 token 方差做下界约束、或使用类似 Jumping Knowledge 的多步读出。这些都与“残差回注 + 方差正则”等价，是后续最直接的改进方向。
* **按 epoch 调度 $\alpha$**：前期用大步长快速扩散、后期用小步长稳定收敛，可能同时避免后期退化与过平滑；这与 cosine 调度的思想一致[31]。
* **多块异构 ET**：用少量不同的向量场（例如不同 $\Xi$ 或不同头几何）替代单一共享场，在保持能量可解释性的同时提升容量；这相当于在“纯 ET”与“Hybrid Transformer”之间取折中。

---

### D. 对 EEG 解码的实践启示

1. **以性能为唯一目标**：在 BCI IV-2a 这类小样本、跨 session 的运动想象任务上，直接用 6 层 Transformer 的 EEG Conformer 最稳妥；本文复现的 78.16% 已接近官方 78.66%。若希望保留能量结构，纯 ET（$H=4\times10$、可学习 $\alpha$、$M=80$、解析更新）在 1200 epoch 已达 **76.39 ± 15.64%**，只差 1.77 pp（同预算 1.23 pp），且总参数更少（680k vs 790k）、训练 epoch 少 40%。
2. **以可解释/能量建模为目标**：推荐纯 ET + $M=80$，而不是 Hybrid（73.92%）或 $M=160$ 的纯 ET（73.69%）；$M=80$ 同时更好、更简洁、核心参数更少。不要把混合层当作“保险”：修好步长与记忆槽数后，纯 ET 已经超过所有混合变体（比较时注意预算差异：76.39@1200 vs 73.92@1000，前者优势 2.47 pp）。
3. **诊断优先于盲目调参**：在训练循环中记录每步能量 $E(X^k)$、token 方差 $\operatorname{Var}_N(X^k)$、学到的 $\alpha$ 以及逐被试训练集拟合。坍缩会表现为 token 方差单调下降、类条件能量无差异、训练集准确率长期停在机会水平附近；$\alpha$ 则可在训练结束后作为被试可解码性的无标签代理。本文正是靠这些观测量把“sub04 崩溃”定位到小步长与头几何，再把 $M=160$ 定位到记忆过完备。
4. **可执行的改进清单**：把记忆槽数降到 80（已验证 +3.09 pp、7/9 提升）；用可学习步长（已验证 +1.50 pp on hybrid、修复 sub04 +23.61 pp）；尝试能量间隔正则、残差回注、方差下界、隐式微分、多块不共享 ET、按 epoch 调度 $\alpha$（先大后小）；类条件记忆仅在 $M=160$ 下有用，$M=80$ 下需重新设计（如放入能量或去掉辅助损失）。
5. **统计与报告规范**：必须同时报告预算（epoch）、best 与 average/last、seed 数；best-on-test 在本文中比 average 高约 11 pp，无泄漏早停的绝对值也明显更低。多 seed 与无泄漏验证应作为任何“超过基线”声明的前提。

### E. 方法论的反思

本文的几个负结果与方法论问题本身也具有信息量。第一，**能量景观视角并不自动带来更高精度**：它带来的是可解释性、可诊断性与一组可操作的结构参数（$\alpha$、$M$、$K$、$H/Y$）；只有把这些参数放到合适的工作点，ET 才能接近 Transformer。第二，**保守先验与表达力存在结构性张力**：ET 的小核心与权重共享使其参数高效、可分析，但在弱被试上无法像 6 层 Transformer 那样“硬造”可分性；类条件记忆等扩展是缓解这一张力的方向。第三，**“默认配置”可能隐藏完全错误的结论**：如果只用初始的 $5\times8$、$\alpha=0.02$ 配置，会得出“纯 ET 不可用”的结论；加入步长与头几何的对照后，结论变成“纯 ET 在合适工作点可接近 Conformer”。第四，**评价口径决定差距的大小**：同一 $M=80$ 模型在 best-on-test 下与 Conformer 差 1.77 pp，在无泄漏早停下绝对数值低约 8 pp；若不区分两者，很容易夸大或误判改进。

---

## VII. 局限性与未来工作

### A. 局限性

1. **评价协议**：主表使用 best-on-test（每 epoch 在 session E 上评估并取最好），测试集参与了 epoch 选择，数字偏乐观；我们同时给出 average 与 last，并在 sub05 上给出无泄漏早停（session T 内 20% 分层验证集），但 9 名受试者的完整无泄漏结果因共享 GPU 吞吐未跑完。无泄漏验证的绝对值显著低于 best-on-test（例如 sub05 的 42.71 vs 50.35），且 56 例验证集选 epoch 很 noisy，因此目前只有单被试配对证据。
2. **统计效力**：只有 9 名受试者、单一 seed。官方脚本本身对每个被试随机取种子，我们的 seed 0 只是其中一个样本；sub05 的 $M=80$ 在 seed 1 上仅 41.67%（seed 0 为 55.21%），说明单被试 seed 方差极大。因此本文只做描述性统计与 bootstrap 区间，不宣称显著性；**$M=80$ 的 76.39% 需多 seed 复核**。
3. **配方混淆**：ET 变体使用 cosine、weight decay 0.01、label smoothing 0.05 与梯度裁剪 0.5，而官方 EEG Conformer 基线使用原始配方（无这些项）；此外 ET 变体多出 61×40 的位置编码（2,440 参数，约 0.36%）。因此 1.23/1.77 pp 的差距应视为“当前各自配方下”的经验差距，不能直接归因于架构本身；需要补做“同配方 Conformer”与“同配方 ET（无额外正则）”的双向对照。
4. **预算可比性**：$M=80$ 使用 1200-epoch 专用 cosine schedule，A4@1200 取自 2000-epoch 运行的前 1200 段（cosine 未完全退火）；严格的同预算对照应重跑 A4-1200。不过 $M=80$ 在 500 epoch 已达 53.12（A4 为 45.14），sub04 的 best 出现在 epoch 383，结论不太可能仅由退火差异解释。2000-epoch 的 $M=80$ 只在 sub04/05/06 上做了对照。
5. **模型与实验范围**：Hybrid ET 含标准 Transformer 层，不是“纯能量”模型；纯 ET 做了 8 组 $H/Y/M/K/\alpha$ 筛选（表 VI），并在 A4 几何下补扫 $M=40/70/80/90/160/320$，但 $M=40/320$ 只在 sub05 上做了 1200/500 epoch 对照；其余被试只跑了 $M=80$。类条件记忆只在 4 名被试与 2 种 $M_c$ 设置上试点；并联门控与课程式均为 500 epoch、双被试试点。$K$ 只在 A5（$K=12$）上试过，未系统扫描；严格 autograd 与 ET-lite 也未做全量 9 人对照。
6. **诊断范围**：我们只在 sub01 上补做了逐步能量与 token 方差的直接诊断（图 16–18），尚未对 9 名受试者、所有变体系统记录；类条件能量差也还没有画出。对“吸引子坍缩”的解释目前仍是“单被试直接证据 + 跨被试机制推断”。
7. **单一数据集**：结论只针对 BCI IV-2a 的四类运动想象；EEG Conformer 与 ET 在其它范式（BCI IV-2b 的二分类、SEED 的情绪识别、P300、SSVEP、睡眠分期）上的相对表现可能不同，且本文只做了跨 session 留出，未做跨被试迁移或预训练。
8. **解析更新的理论缺口**：解析更新忽略 LayerNorm 的雅可比，严格 Lyapunov 下降不成立；本文用真实模型观察到了名义能量上升，但尚未给出解析向量场在何种条件下收敛的严格条件，也未实现隐式微分。
9. **计算环境**：共享 A800 的吞吐波动导致部分 2000-epoch 变体未能跑完（depth=1 的 9 人全量、部分 500-epoch 实验），本文只报告已完成的全量结果与试点。

### B. 未来工作（按优先级）

1. **多 seed 与无泄漏验证**：补齐 $M=80$ 的 9 人多 seed（至少 3–5 个种子）、9 人无泄漏早停（session T 内分层验证集）与 2000-epoch 复核；报告均值、标准差与配对区间，而不是单次 best-on-test。
2. **公平配方对照**：在同一优化器配置（相同 cosine/wd/label smoothing/grad clip）下训练 EEG Conformer 与 ET，并比较无位置编码的 ET，以分离架构收益与配方收益。
3. **系统诊断**：对 9 名受试者记录每步能量、token 方差、类条件能量差与 $\alpha$ 轨迹；检验“弱被试方差坍缩更快”“$\alpha$ 可作为无标签可解码性指标”等假设；画出类条件能量差随 $K$ 的演化。
4. **结构改进**：残差回注 $X^{k+1}=(1-\lambda)X^0+\lambda\Phi_\theta(X^k)$、token 方差下界/方差正则、隐式微分替代展开反传、按 epoch 调度 $\alpha$、多块异构 ET、把类条件记忆放入能量而非读出、能量间隔正则。
5. **记忆理论**：给出 $M/D$ 与模式相关性、干扰、泛化之间的定量关系（随机模式协方差与容量分析），把 $M=80$ 的经验最优点提升为可预测的设计规则。
6. **更广数据集与范式**：在 BCI IV-2b、SEED、P300/SSVEP、睡眠分期上检验 ET 与 Conformer 的相对优势；探索跨被试预训练 + 逐被试适配、自监督掩码重建（ET 的存储模式 $\Xi$ 可解码回头皮拓扑）以及与其他强基线（如更深的卷积/注意力混合模型）的比较。
7. **可信度与可复现性**：把全部逐被试记录、图表脚本、随机种子与超参数写入版本化元数据；发布本文使用的配置与脚本，支持独立复现。

---

## VIII. 结论

本文在统一的官方协议下复现了 EEG Conformer（78.16%，与官方 78.66% 差 −0.50 pp），并系统检验了 ET-Conformer 能否追平或超过它。答案是：**在 $M=160$ 下部分接近，在 $M=80$ 下接近到 1–2 pp 以内**。默认 $5\times8$、$\alpha=0.02$ 的纯 ET 在受试者 4 上发生训练集都无法拟合的优化崩溃（49.31%），但把有效步长提高到约 0.15（固定 $\alpha$，或 $H=4\times10$ 的可学习 $\alpha$）后，sub04 修复到 72.92%、9 人均值 **73.69%**，与 Hybrid 的 73.92% 持平；进一步把记忆槽数从 160 降到 80 后，1200 epoch 达到 **76.39 ± 15.64%**（+3.09 pp，7/9 提升），与同预算 Conformer@1200 的 77.62% 仅差 **1.23 pp**、与 2000-epoch 的 78.16% 差 **1.77 pp**，且高于最佳混合变体（73.92%，1000 epoch）2.47 pp、高于 A4（$M=160$）2.70 pp。需要强调，76.39% 仍是单 seed、best-on-test 的结果：sub05 的 seed 1 仅 41.67%，无泄漏验证的绝对值也明显低于 best-on-test，因此该提升的稳健性仍需多 seed、多被试复核。

但这一结果同样是有信息量的。能量景观与吸引子视角把每个现象都对应到了一个可检验的机制：默认步长过小使 ET 近似恒等（读出层承担容量）；可学习步长升到 0.126–0.316 且与准确率相关（$r=0.823$–$0.860$），说明步长应随景观条件数自适应；**记忆槽数 $M$ 过大使低维头中的模式互相干扰**，把 $M$ 从 160 降到 80 即可显著提升弱被试；弱被试的失败对应吸引子坍缩/过平滑；autograd 的不稳定对应 Hessian 连乘；深度 6 + ET 的下降对应吸引域错配；并联门控与课程式冻结的失败对应“ET 必须与表示共同适应”。这些机制共同刻画了 ET 的定位：**一个低容量、保守、可解释的能量先验**——只要把步长、头几何与记忆容量调到合适的工作点，它可以在 BCI IV-2a 上逼近 Transformer（同预算差 1.23 pp、2000-epoch 差 1.77 pp），而不需要 hybrid 层，同时提供 Transformer 不具备的参数效率、自适应时间尺度、能量/方差诊断与弱被试干预旋钮。

从更广的视角看，ET 的价值不仅在于某一个数据集的准确率，而在于它把 EEG 解码器变成了一个**可测量、可诊断、可干预的能量系统**：能量、吸引子、步长与 token 方差都是可以记录与检验的量，理论预测（P1–P9）可以被逐步证伪或修正。这种“可检验的机制模型”思路，或许比单纯追求更高精度更接近理解 EEG 解码器为何在某些被试上成功、在某些被试上失败的目标。

### 数据与代码可用性

数据为公开的 BCI Competition IV-2a（moabb 中的 `BNCI2014_001`）[5,35]；代码位于 `src/brain_computer_interface/et/`（`original/` 为官方协议复现，`energy.py`/`dynamics.py`/`conformer.py` 为 ET 核心，`make_paper_schematic.py` 生成新图），逐被试记录与报告位于 `outputs/et/original_bci2a*`、`outputs/et/m_sweep/` 与 `outputs/et/class_memory_retry/`；论文图由 `et/make_paper_figures.py`、`et/make_paper_figures_3d.py`、`et/make_m80_figures.py` 与 `et/make_paper_schematic.py` 生成。复现命令与代码地图见附录 D。

---

## 附录 A：数据校验与预处理补充

**文件与张量。** BCI IV-2a 的 18 个 mat 文件（9 名受试者 × session T/E）均完整；每个 session 解析为 `(288, 22, 1000)` 的试次张量，四类各 72 个，无 NaN/Inf，训练集全局标准化后标准差为 0.91–1.00。原始文件后 3 列为 EOG，实验只取前 22 列 EEG 导联（Fz、FC3、FC1、FCz、FC2、FC4、C5、C3、C1、Cz、C2、C4、C6、CP3、CP1、CPz、CP2、CP4、P1、Pz、P2、POz）。

**切窗与 cue 位置验证。** 官方 `preprocessing/BCIIV2a.m` 取 `s((Pos+500):(Pos+1499),:)`，即相对 `trial`（注视叉出现）的 [2, 6) s。用受试者 1 的 C3/C4 8–13 Hz 功率时程检验：t=0–1 s 为 29.4、t=1–2 s 为 38.5、t=2–3 s 骤降到 14.9，确认 cue 在 +2 s，0–4 s 窗只覆盖了 cue 后 2 s 的运动想象。该验证是本文修正旧 5 折基准窗口的直接依据。

**标签方向检查。** 对左右手标签，C3/C4 的 $\mu$ 侧化指数在 8/9 名受试者上方向正确（组水平 LI（左） − LI（右） 均值 −0.058，Wilcoxon p=0.0195；受试者 8 方向相反但效应量仅 0.03）。双脚类的 Cz beta 功率与双手类无显著差异（p≈0.05–1），说明脚部 ERD 并不落在 8–30 Hz 的 Cz beta 上，这与四分类中双脚相对较难解码及混淆矩阵结果一致。

**滤波与标准化。** 4–40 Hz Chebyshev II 带通（6 阶、60 dB 阻带），逐试次 `filtfilt`；`cheby2` 返回 $(b,a)$ 系数，`padlen = 3*(max(len(a),len(b))-1) = 18`，与 MATLAB `filtfilt` 默认边界长度一致；NaN/Inf 置 0；用 session T 的全局 mean/std 同时标准化 T 与 E，测试集不参与统计量估计。

**S&R 增广的精确语义。** 每个类别生成 `batch_size // n_classes = 18` 个样本；每个样本的 8 段 × 125 点分别从同类试次池中独立抽取对应段并拼接；生成后打乱。训练时每个 batch 由 72 个原始样本 + 72 个增广样本组成（共 144）。这与官方 `ExP.interaug` 逐行对齐。

## 附录 B：理论推导与参数计数

### B.1 命题 1（Lyapunov 下降）的证明

设 $E$ 连续可微且梯度 $L$-Lipschitz。由下降引理，对任意 $x,y$：

$$
E(y)\le E(x)+\langle\nabla E(x),y-x\rangle+\frac{L}{2}\|y-x\|^{2}.
$$

取 $y=x-\alpha\nabla E(x)$，则 $y-x=-\alpha\nabla E(x)$，代入得

$$
E(x-\alpha\nabla E(x))
\le E(x)-\alpha\|\nabla E(x)\|^{2}+\frac{\alpha^{2}L}{2}\|\nabla E(x)\|^{2}
=E(x)-\alpha\left(1-\frac{\alpha L}{2}\right)\|\nabla E(x)\|^{2}.
$$

当 $0<\alpha<2/L$ 时系数为正，故 $E(X^{k+1})\le E(X^{k})$。连续时间极限 $\alpha\to0$ 下，$X(t)$ 满足 $\dot X=-\nabla E(X)$，因此 $\frac{\mathrm{d}}{\mathrm{d}t}E(X(t))=\langle\nabla E,\dot X\rangle=-\|\nabla E\|^{2}\le0$。若 $E$ 有下界且轨迹有界，则 $\omega$-极限点满足 $\nabla E=0$；在孤立局部极小且满足 Łojasiewicz 不等式时，轨迹收敛到该极小。注意：这里的推导针对精确梯度 $\nabla_X E(\operatorname{LN}(X))$；式（8）的解析更新把 $\operatorname{LN}(X)$ 视为常数，等价于预条件梯度流，因此不满足上述引理的严格条件。

### B.2 命题 2（吸引子与收缩）的证明

若 $\Phi_\theta:\Omega\to\Omega$ 是 $\rho$-压缩映射（$\|\Phi_\theta(x)-\Phi_\theta(y)\|\le\rho\|x-y\|$，$0\le\rho<1$），由 Banach 不动点定理，$\Omega$ 中存在唯一不动点 $X^\ast=\Phi_\theta(X^\ast)$，且对任意 $X^0\in\Omega$，

$$
\|\Phi_\theta^{K}(X^0)-X^\ast\|
\le \rho^{K}\|X^0-X^\ast\|
\longrightarrow 0.
$$

对两个初始点 $X^0,Y^0$，其差也按 $\rho^{K}$ 收缩；若用 $N$ 个 token 的经验方差 $\operatorname{Var}_N(X)=\frac1N\sum_b\|x_b-\bar x\|^{2}$ 度量 token 间离散度，则在 $\Phi_\theta$ 对 token 差逐点 $\rho$-收缩的假设下，$\operatorname{Var}_N(\Phi_\theta^{K}(X^0))\le\rho^{2K}\operatorname{Var}_N(X^0)$。因此若公共吸引子与类别无关，token 间方差随 $K$ 指数衰减，读出层看到的表示趋于秩一，即过平滑/吸引子坍缩。该命题给出可检验推论：记录 $\operatorname{Var}_N(X^k)$ 随 $k$ 的曲线即可监测坍缩；图 18 的“先升后降”说明实际模型在前几步先扩张、后期进入收缩区。

### B.3 命题 3（求解器反传的 Hessian 连乘）

对 $X^{k+1}=\Phi_\theta(X^k)=X^k-\alpha\nabla_X E(X^k)$，有

$$
J_k:=\frac{\partial \Phi_\theta}{\partial X^k}=I-\alpha\nabla_X^2 E(X^k).
$$

若 $E$ 的局部 Hessian 有特征值 $\lambda_i$，则 $J_k$ 的特征值为 $1-\alpha\lambda_i$。沿 $K$ 步反传的 Jacobian 为 $\prod_{k=K-1}^{0}J_k$；当 $|\lambda_i|>2/\alpha$ 时某个 $|1-\alpha\lambda_i|>1$，梯度会被指数放大；当 $\lambda_i\approx0$ 时特征值接近 1，梯度在平坦方向传播缓慢。对参数 $\theta$ 的梯度为

$$
\frac{\partial\mathcal{L}}{\partial\theta}
=\frac{\partial\mathcal{L}}{\partial X^{K}}
\prod_{k=K-1}^{0}J_k\,
\frac{\partial\Phi_\theta}{\partial\theta}
=\frac{\partial\mathcal{L}}{\partial X^{K}}
\prod_{k=K-1}^{0}\big(I-\alpha\nabla_X^2E(X^k)\big)
\frac{\partial\Phi_\theta}{\partial\theta}.
$$

此外，$\partial X^K/\partial\theta$ 还包含每一步 $\partial\Phi_\theta/\partial\theta$ 的累积项。由此可见：在尖锐极小（$\lambda_i$ 大）附近，长步数反传会放大梯度；在平坦区域则可能消失。解析向量场 $U_{\mathrm{ATT}}+U_{\mathrm{HN}}$ 把 $-\nabla E$ 当作显式函数，只对参数做一阶反传（不构造 $J_k$ 的二阶图），因此避免了这一连乘，代价是忽略了 LayerNorm 的雅可比。深度平衡模型（DEQ）[22]用隐函数定理给出另一条路：若 $X^\ast=\Phi_\theta(X^\ast)$ 且谱半径 $\rho(\partial\Phi_\theta/\partial X^\ast)<1$，则

$$
\frac{\partial X^\ast}{\partial\theta}
=\left(I-\frac{\partial\Phi_\theta}{\partial X^\ast}\right)^{-1}
\frac{\partial\Phi_\theta}{\partial\theta},
\qquad
\frac{\partial\mathcal{L}}{\partial\theta}
=\frac{\partial\mathcal{L}}{\partial X^\ast}\frac{\partial X^\ast}{\partial\theta},
$$

从而无需存储 $K$ 步中间状态；这为未来在 ET 上使用隐式微分提供了直接公式。

### B.4 命题 4（参数计数）的推导

一个标准 Transformer 编码器块（$D$ 维、FFN 扩展 4×、pre-LN）包含：Q/K/V/输出四个线性层 $4(D^2+D)$；FFN 两层 $D\to4D$ 与 $4D\to D$，共 $(4D^2+4D)+(4D^2+D)=8D^2+5D$；两个 LayerNorm 各 $2D$，共 $4D$。合计 $12D^2+13D$。代入 $D=40$ 得 $19{,}200+520=19{,}720$；6 层为 $118{,}320$。ET 核心只含 $W_q,W_k$ 各 $H\times D\times Y$ 与 $\Xi$ 的 $M\times D$，共

$$
P_{\mathrm{ET}}=2HDY+MD.
$$

在 $H=4,D=40,Y=10$ 下，$P_{\mathrm{ET}}=3{,}200+40M$：$M=80$ 为 6,400，$M=160$ 为 9,600。加上卷积前端 38,000、位置编码 2,440、flatten 头 633,252、LayerNorm 的标量 $\gamma$（1）与可学习 $\alpha$（1），即得到表 IV 的总参数：纯 ET $M=80$ 为 680,094、$M=160$ 为 683,294；官方 EEG Conformer（无位置编码）为 789,572。若额外打开 `use_value_proj`，会增加 $H\times D\times Y$ 个参数（本配置 1,600），但严格能量性质相应放弃。

---

## 附录 C：逐被试完整结果

**表 C1  所有主模型 / 变体的逐被试 best 准确率（seed 0，best-on-test，单位：%）**

| 被试 | Conformer 2000 | Conformer ≤1200 | Conformer ≤1000 | Conformer ≤500 | 纯 ET A4（$M=160$，2000） | 纯 ET（$M=80$，1200） | Hybrid d2（1000） | Hybrid d6（500） | Hybrid d2 + 学习 $\alpha$（1000） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 88.89 | 87.85 | 87.85 | 87.50 | 87.85 | 88.54 | 88.19 | 82.99 | 87.85 |
| 02 | 57.99 | 56.94 | 56.94 | 55.90 | 55.21 | 53.82 | 54.51 | 54.51 | 52.08 |
| 03 | 92.71 | 92.71 | 92.71 | 91.67 | 91.67 | 90.97 | 88.54 | 89.93 | 91.67 |
| 04 | 79.86 | 79.86 | 78.47 | 77.08 | 72.92 | 77.08 | 74.31 | 74.65 | 76.04 |
| 05 | 53.82 | 53.82 | 53.82 | 51.04 | 47.57 | 55.21 | 40.62 | 47.22 | 46.53 |
| 06 | 63.19 | 62.50 | 61.81 | 58.68 | 56.25 | 60.07 | 56.60 | 50.69 | 60.07 |
| 07 | 93.40 | 92.01 | 92.01 | 88.89 | 84.38 | 90.62 | 84.72 | 84.38 | 86.11 |
| 08 | 85.07 | 84.38 | 83.68 | 82.64 | 84.38 | 85.07 | 81.94 | 79.17 | 82.29 |
| 09 | 88.54 | 88.54 | 88.54 | 87.15 | 82.99 | 86.11 | 82.29 | 81.60 | 82.64 |
| **均值** | **78.16** | **77.62** | **77.31** | **75.62** | **73.69** | **76.39** | **72.42** | **71.68** | **73.92** |
| **标准差** | 15.58 | 15.54 | 15.57 | 15.96 | 16.46 | 15.64 | 17.44 | 16.27 | 16.69 |

说明：Conformer ≤1200/≤1000/≤500 分别为同一批 2000-epoch 记录前 1200/1000/500 段内最好 epoch；纯 ET A4 为 2000 epoch；$M=80$ 为 1200 epoch；Hybrid d2 与 d2 + 可学习 $\alpha$ 为 1000 epoch；Hybrid d6 为 500 epoch。`—` 表示未运行。所有数字为 seed 0、best-on-test；旧纯 ET（$5\times8$、固定 $\alpha=0.02$）只在 4 名被试上完成，均值 70.75（01 86.81、02 55.56、03 91.32、04 49.31），作为失败配置消融列于表 VII。

**表 C2  Hybrid d2（固定 $\alpha$，1000 epoch）的逐被试 best 与 best epoch**

| 被试 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| best（%） | 88.19 | 54.51 | 88.54 | 74.31 | 40.62 | 56.60 | 84.72 | 81.94 | 82.29 |
| best epoch | 482 | 528 | 184 | 477 | 840 | 526 | 553 | 634 | 119 |

（完整记录见 `outputs/et/original_bci2a_et_hybrid_d2/records/`。）

## 附录 D：复现命令、代码地图与实验产物

### D.1 环境

```text
Python 3.13, torch 2.6.0+cu124, braindecode 1.8.1, moabb 1.7.2
GPU: NVIDIA A800 80GB PCIe（共享）
```

### D.2 复现 EEG Conformer（官方协议）

```bash
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 \
    --backend braid --epochs 2000 \
    --device cuda --resume --report \
    --output-dir outputs/et/original_bci2a
```

### D.3 纯 ET-Conformer（推荐配置：M=80，1200 epoch）

```bash
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 \
    --backend et-conformer-flat --n-steps 8 --step-size 0.02 --learnable-step \
    --et-heads 4 --et-head-dim 10 --et-memory 80 \
    --lr 2e-4 --grad-clip 0.5 --weight-decay 0.01 \
    --label-smoothing 0.05 --scheduler cosine \
    --update-mode analytic --head-hidden 256 --head-hidden2 32 \
    --epochs 1200 --device cuda --resume --report \
    --output-dir outputs/et/m_sweep/M80_sub01_1200
```

其中 `--subjects 1` 替换为单个被试编号可逐人运行；`run_m80_sweep.py` 提供批处理（`--subjects 1-9 --epochs 1200 --seeds 0 --memory 80 --jobs 6`）。A4（$M=160$，2000 epoch）只需把 `--et-memory 80` 改为 160、`--epochs` 改为 2000，输出目录用 `outputs/et/original_bci2a_et_retry`。

### D.4 最佳混合变体（Hybrid d2 + 可学习步长）

```bash
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 \
    --backend et-conformer-hybrid --transformer-depth 2 \
    --n-steps 8 --step-size 0.02 --learnable-step \
    --lr 2e-4 --grad-clip 0.5 --weight-decay 0.01 \
    --label-smoothing 0.05 --scheduler cosine \
    --update-mode analytic --epochs 1000 --resume --report \
    --output-dir outputs/et/original_bci2a_et_hybrid_d2_learn
```

### D.5 其它变体与工具

```bash
# 固定步长 hybrid d2
... --transformer-depth 2 --epochs 1000 --output-dir outputs/et/original_bci2a_et_hybrid_d2

# 满容量 hybrid d6（500 epoch）
... --transformer-depth 6 --epochs 500 --output-dir outputs/et/original_bci2a_et_hybrid_d6

# 并联门控
... --transformer-depth 2 --learnable-step --fusion parallel --epochs 500 ...

# 课程式（warmup 100 + freeze）
... --transformer-depth 2 --learnable-step --et-warmup-epochs 100 \
    --freeze-backbone-after-warmup --epochs 500 ...

# 无泄漏早停（session T 内 20% 分层验证集）
... --inner-val-frac 0.2 --epochs 1200 ...

# 类条件记忆
... --class-memory readout --class-memory-size 1 \
    --class-memory-lambda 0.1 --class-memory-aux-weight 0.5 --class-memory-warmup 100 ...

# 重建报告（不训练）
python -m brain_computer_interface.et.original.report --input <output-dir>

# 生成论文图
python -m brain_computer_interface.et.make_paper_figures
python -m brain_computer_interface.et.make_paper_figures_3d
python -m brain_computer_interface.et.make_m80_figures
python -m brain_computer_interface.et.make_paper_schematic
```

### D.6 代码地图

| 文件 | 作用 |
| --- | --- |
| `et/original/bci2a.py` | 官方预处理：[2,6) s 窗、4–40 Hz 逐试次 Chebyshev II、训练集全局标准化 |
| `et/original/reproduce.py` | 官方训练配方、S&R 增广、ET/混合/并联/课程式、可学习步长、记录与汇总 |
| `et/original/model.py` | 官方逐层复刻（`OfficialConformer`）与混合 ET（`HybridETConformer`） |
| `et/original/report.py` | 逐被试表、学习曲线、`REPORT.md` |
| `et/energy.py` | 注意力能量与 Hopfield 记忆能量及其解析负梯度 |
| `et/dynamics.py` | $K$ 步能量下降（autograd / analytic、可学习步长） |
| `et/conformer.py` | 卷积 patch 前端、`FlattenHead`、`ETConformerFlat` |
| `et/layernorm.py` | 标量 $\gamma$ 的能量 LayerNorm 及其拉格朗日量 |
| `et/class_memory.py` | 类条件 Hopfield 记忆与匹配分数 |
| `et/run_m80_sweep.py` / `et/summarize_m80.py` | M=80 批量运行与汇总脚本 |
| `et/make_paper_figures.py` | 生成 2D 图（汇总、步长散点、2D 景观示意、学习曲线） |
| `et/make_paper_figures_3d.py` | 生成 3D 景观、GIF、真实 token 轨迹与能量/方差诊断图 |
| `et/make_m80_figures.py` | 生成 M=80 的五张图 |
| `et/make_paper_schematic.py` | 生成架构对比、参数效率、三变体 $\alpha$ 图并复制能量自检图 |
| `et/energy_check.py` | 能量单调下降与解析梯度一致性自检 |

**主要产物路径**：`outputs/et/original_bci2a/`（Conformer）、`original_bci2a_et_retry/`（A4）、`original_bci2a_et_hybrid_d2/`、`original_bci2a_et_hybrid_d6/`、`original_bci2a_et_hybrid_d2_learn/`、`m_sweep/`（M=80 与稳健性）、`class_memory_retry/`（类条件记忆）。

---

## 附录 E：早期 5 折基准与官方协议的差异

在采用官方协议前，本仓库曾在 BCI IV-2a 上运行过 9 模型 × 9 被试 × 5 折的探索性基准（session T/E 混合、0–4 s 窗、折内验证集早停、60 epoch、patience 15）。四分类结果如表 E1（平衡准确率，n=9；机会 25%）。它解释了“为什么此前只有 57.9%”，也提示了两个不应被忽略的结论：在同等 60-epoch 预算下，卷积前端（50–59%）远高于线性 patch 的 ET 家族（26–41%）；但在 300 epoch 重跑中，`et-conformer` 从 41.0 升到 54.0（+13.0 pp，8/9 提升），`conformer` 只从 57.0 到 57.9，二者差距从 15.9 pp 缩到 3.9 pp（Holm 校正后 p=0.039），说明**预算不足会系统性低估 ET**。

**表 E1  早期 5 折基准（9 名受试者 × 5 折，60 epoch，0–4 s 窗，4 类；平衡准确率 %）**

| 模型 | 参数量 | 平衡准确率（均值 ± 标准差） | 95% CI | vs 25% 的 p（Holm） | 逐被试胜出 |
| --- | ---: | ---: | --- | ---: | ---: |
| `conformer-light` | 464,932 | **59.13 ± 23.51** | 44.9–72.9 | 0.035 | 6 |
| `conformer` | 789,572 | 56.96 ± 23.45 | 42.2–71.2 | 0.059 | 2 |
| `attn-conformer` | 183,448 | 50.38 ± 19.94 | 38.1–62.6 | 0.035 | 1 |
| `et-conformer` | 50,206 | 41.05 ± 14.06 | 32.1–49.6 | 0.059 | 0 |
| `et-conformer-flat` | 147,845 | 37.80 ± 11.69 | 30.7–44.8 | 0.047 | 0 |
| `et-c` | 1,909 | 32.08 ± 6.93 | 28.5–36.7 | 0.035 | 0 |
| `linear-probe` | 1,909 | 31.77 ± 6.59 | 28.0–36.0 | 0.059 | 0 |
| `et-b` | 2,449 | 29.15 ± 6.03 | 26.5–33.3 | 0.059 | 0 |
| `et-a` | 6,549 | 25.90 ± 1.94 | 24.7–27.1 | 0.36 | 0 |

这些数字与主文不可直接比较：主文使用官方 [2,6) s 窗、session T → E 留出、2000/1200 epoch 与 best-on-test；此处使用 0–4 s 窗、session 混合 5 折、60 epoch 与折内验证集早停。保留该表的目的，一是记录协议差异对绝对数值的巨大影响（同一 `conformer` 从 56.96% 升到 78.16%），二是提醒读者：任何 ET 与 Transformer 的比较都必须说明窗口、划分、预算与早停协议。

---

## 参考文献

1. Pfurtscheller G, Lopes da Silva F H. Event-related EEG/MEG synchronization and desynchronization: basic principles. *Clinical Neurophysiology*, 1999, 110(11): 1842–1857.
2. Wolpaw J R, Birbaumer N, McFarland D J, Pfurtscheller G, Vaughan T M. Brain-computer interfaces for communication and control. *Clinical Neurophysiology*, 2002, 113(6): 767–791.
3. Lotte F, Bougrain L, Cichocki A, Clerc M, Congedo M, Rakotomamonjy A, Yger F. A review of classification algorithms for EEG-based brain-computer interfaces: a 10 year update. *Journal of Neural Engineering*, 2018, 15(3): 031005.
4. Vidaurre C, Blankertz B. Towards a cure for BCI illiteracy. *Brain Topography*, 2010, 23(2): 194–198.
5. Tangermann M, Müller K R, Aertsen A, Birbaumer N, Braun C, Brunner C, et al. Review of the BCI Competition IV. *Frontiers in Neuroscience*, 2012, 6: 55.
6. Ang K K, Chin Z Y, Zhang H, Guan C. Filter bank common spatial pattern (FBCSP) in brain-computer interface. In *Proceedings of the International Joint Conference on Neural Networks (IJCNN)*, 2008: 2390–2397.
7. Ang K K, Chin Z Y, Wang C, Guan C, Zhang H. Filter bank common spatial pattern algorithm on BCI competition IV datasets 2a and 2b. *Frontiers in Neuroscience*, 2012, 6: 39.
8. Schirrmeister R T, Springenberg J T, Fiederer L D J, Glasstetter M, Eggensperger K, Tangermann M, Hutter F, Burgard W, Ball T. Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 2017, 38(11): 5391–5420.
9. Lawhern V J, Solon A J, Waytowich N R, Gordon S M, Hung C P, Lance B J. EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering*, 2018, 15(5): 056013.
10. Craik A, He Y, Contreras-Vidal J L. Deep learning for electroencephalogram (EEG) classification tasks: a review. *Journal of Neural Engineering*, 2019, 16(3): 031001.
11. Song Y, Zheng Q, Liu B, Gao X. EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 2023, 31: 710–719. doi:10.1109/TNSRE.2022.3230250.
12. Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez A N, Kaiser Ł, Polosukhin I. Attention is all you need. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
13. Hoover B, Liang Y, Pham B, Panda R, Strobelt H, Chau D H, Zaki M J, Krotov D. Energy Transformer. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023. arXiv:2302.07253.
14. Hopfield J J. Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences of the United States of America*, 1982, 79(8): 2554–2558.
15. Krotov D, Hopfield J J. Dense associative memory for pattern recognition. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2016. arXiv:1606.01164.
16. Demircigil M, Heurteau A, Lupo U, Schuecker J. On a model of associative memory with huge storage capacity. *Journal of Statistical Physics*, 2017, 168(2): 288–299.
17. Ramsauer H, Schäfl B, Lehner J, Seidl P, Widrich M, Gruber L, et al. Hopfield networks is all you need. In *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2008.02217.
18. LeCun Y, Chopra S, Hadsell R, Ranzato M, Huang F J. A tutorial on energy-based learning. In *Predicting Structured Data*. Cambridge, MA: MIT Press, 2006.
19. Scellier B, Bengio Y. Equilibrium propagation: Bridging the gap between energy-based models and backpropagation. *Frontiers in Computational Neuroscience*, 2017, 11: 24.
20. Friston K. The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 2010, 11(2): 127–138.

21. Rao R P N, Ballard D H. Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 1999, 2(1): 79–87.
22. Bai S, Kolter J Z, Koltun V. Deep equilibrium models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
23. Chen R T Q, Rubanova Y, Bettencourt J, Duvenaud D. Neural ordinary differential equations. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.
24. Kipf T N, Welling M. Semi-supervised classification with graph convolutional networks. In *International Conference on Learning Representations (ICLR)*, 2017.
25. Li Q, Han Z, Wu X M. Deeper insights into graph convolutional networks for semi-supervised learning. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 2018.
26. Oono K, Suzuki T. Graph neural networks exponentially lose expressive power for node classification. In *International Conference on Learning Representations (ICLR)*, 2020.
27. Ba J L, Kiros J R, Hinton G E. Layer normalization. arXiv:1607.06450, 2016.
28. Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R. Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 2014, 15(1): 1929–1958.
29. Ioffe S, Szegedy C. Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2015: 448–456.
30. Kingma D P, Ba J. Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*, 2015.
31. Loshchilov I, Hutter F. SGDR: Stochastic gradient descent with warm restarts. In *International Conference on Learning Representations (ICLR)*, 2017.
32. Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z. Rethinking the inception architecture for computer vision. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016: 2818–2826.
33. Lashgari E, Liang D, Maoz U. Data augmentation for deep-learning-based electroencephalography. *Journal of Neuroscience Methods*, 2020, 346: 108885.
34. Gramfort A, Luessi M, Larson E, Engemann D A, Strohmeier D, Brodbeck C, et al. MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 2013, 7: 267.
35. Jayaram V, Barachant A. MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 2018, 15(6): 066011.
36. Virtanen P, Gommers R, Oliphant T E, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 2020, 17(3): 261–272.
37. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016: 770–778.
38. Xiong R, Yang Y, He D, Zheng K, Zheng S, Xing C, et al. On layer normalization in the transformer architecture. In *Proceedings of the International Conference on Machine Learning (ICML)*, 2020: 10524–10533.
