# 能量景观与吸引子视角下的 EEG Conformer 复现与 ET-Conformer 改进：BCI Competition IV-2a 实证研究

**Reproducing EEG Conformer and Probing ET-Conformer on BCI Competition IV-2a: An Energy-Landscape and Attractor Perspective**

---

## 摘要

**目的**：在统一的官方协议下复现 EEG Conformer，并检验把 Transformer 编码器替换为能量 Transformer（Energy Transformer，ET）的 ET-Conformer 能否在运动想象四分类上追平或超过前者；同时用能量景观与吸引子理论解释实验现象。

**方法**：使用 BCI Competition IV-2a（9 名受试者、2 个 session、每 session 288 试次、22 导联、250 Hz、四类运动想象），采用官方脚本的跨 session 协议（session T 训练、session E 测试）、2–6 s 试次窗、4–40 Hz 逐试次零相位滤波、训练集全局标准化、S&R 片段重组增广、batch 72、2000 epoch、best-on-test 评价。对比模型包括 braindecode EEG Conformer（789,572 参数）、纯 ET-Conformer（卷积前端 + T 步能量下降 + 同形读出，约 683k 参数）与混合 ET-Conformer（若干层标准 Transformer + T 步 ET 精炼，约 700–800k 参数），并尝试可学习步长、并联门控、“先训 Transformer 再解冻 ET”的课程式训练、8 组 ET 超参数筛选，以及 M=40/80/160/320 的记忆槽数重扫（纯 ET 的 M=80 为 1200 epoch）。

**结果**：EEG Conformer 复现得到 **78.16 ± 15.58%**，与官方报告的 78.66% 仅差 −0.50 pp；同预算（≤1000 epoch）为 77.31%，≤500 epoch 为 75.62%。纯 ET 经步长/头几何修复后（$H=4\times10$、可学习 $\alpha$；1200 epoch 筛选时约 0.157，2000 epoch 全量最终 0.226–0.316）在 9 人上为 **73.69 ± 16.46%**，其中受试者 4 从 49.31% 提升到 72.92%；它与 hybrid 的 73.92% 持平，但低于 conformer 4.47 pp（M=160）；把记忆槽数从 160 降到 80 后，纯 ET 在 1200 epoch 达到 **76.39 ± 15.64%**（+3.09 pp，7/9 提升），与 conformer 的 78.16% 只差 1.77 pp。混合 ET 在深度 2 时 72.42%，深度 6 时 71.68%；引入可学习步长后提升到 73.92%，学到的步长为 0.126–0.167（默认 0.02），且与被试准确率显著正相关（Pearson r = 0.849，p = 0.0038；Spearman ρ = 0.80，p = 0.0096）。并联门控（sub01 84.72 / sub05 44.79）与课程式冻结（80.56 / 40.62）均劣于串联 + 可学习步长。

**结论**：在这套协议下，M=160 的 ET-Conformer 仍未追平 EEG Conformer（最优变体低 3.39–4.24 pp）；但把记忆槽数降到 80 后，纯 ET 达到 76.39%，差距缩小到 1.77 pp，说明**记忆过完备**是此前被忽视的主要瓶颈之一。能量景观视角给出了自洽解释：默认步长过小使 ET 近似恒等映射，读出层被迫承担主要容量；“精炼式”ET 在弱被试上易发生吸引子坍缩（过平滑），表现为训练集无法拟合；对 T 步求解器反传会引入高阶雅可比而不稳定，解析向量场更稳；权重共享的单向量场容量远低于 6 层各异向量的 Transformer；在满容量 Transformer 上再叠加 ET 会把已类分离的表示推离其吸引域。可学习步长是唯一稳定正收益，说明“步长/时间尺度”应随被试的景观条件数自适应。

**关键词**：脑机接口；运动想象；BCI Competition IV-2a；EEG Conformer；能量 Transformer；能量景观；吸引子；Hopfield 网络；过平滑；深度平衡模型

---

## 1 引言

运动想象脑机接口（motor-imagery BCI）的核心任务之一，是从单试次 EEG 中解码被试设想的肢体动作。BCI Competition IV-2a（下称 BCI IV-2a）是该任务最常用的被试内基准：9 名受试者、2 个 session、每 session 288 个试次、22 个 EEG 导联、250 Hz 采样，四类分别为左手、右手、双脚与舌头。由于不同 session 之间存在电极阻抗、被试状态与策略漂移，跨 session 的 session T → session E 留出协议比随机 k 折更接近真实使用场景，也更难。

EEG Conformer（Song et al., 2023）把卷积前端、Transformer 编码器与全连接读出组合起来：时域卷积学习滤波器组、空间卷积压掉导联维、平均池化得到 token 序列，随后由 6 层多头自注意力建模全局依赖，最后用 `2440→256→32→4` 的读出层分类。官方脚本在 BCI IV-2a 的 T → E 留出协议上报告 78.66%。本文第一部分工作是在本仓库中严格复现这一协议与训练配方，并定位了此前“5 折只有 57.9%”的两个原因：其一切窗起点取成了试次起点后的 0–4 s，而官方取 2–6 s（运动想象主要发生在 cue 之后）；其二评价协议是混合两个 session 的 5 折 + 折内早停，与官方 hold-out 不可直接比较。修正后，同一 braindecode 模型在官方协议下得到 78.16%，与论文相差 −0.50 pp，复现成立。

第二部分工作关注一个更理论化的问题：能否用**能量 Transformer（ET）**替换 EEG Conformer 的 Transformer 编码器，并在同一协议下追平甚至超过它？ET（Hoover et al., 2023）把 token 序列视为一个能量系统的状态，把前向传播写成能量函数沿负梯度的下降：

$$
X^{t+1} = X^{t} - \alpha \nabla_X E(X^{t}), \qquad t=0,\dots,T-1,
$$

其中能量由“注意力能量”和“Hopfield 记忆能量”相加而成。与逐层堆叠的 Transformer 不同，ET 的所有下降步共享同一组参数，因而是一个**权重共享的离散动力系统**；它的“深度”是积分步数 T，而不是互不相同的层。这一结构天然适合用**能量景观（energy landscape）**与**吸引子（attractor）**语言描述：初始 token 位于景观的某个位置，T 步下降把它带到某个局部极小（吸引子），分类读出只看到最终落点。由此可以提出一系列可检验的预测：步长过小会让模型近似恒等、读出层承担主要容量；步长过大会过冲或振荡；迭代过度会让不同 token 收敛到同一吸引子（过平滑/吸引子坍缩）；对求解器反传会累积高阶雅可比而不稳定；权重共享的动力系统容量低于多层异构 Transformer。

我们围绕这些预测做了系统实验，得到的是一组**混合结果**：M=160 时 ET-Conformer 的最佳配置（混合深度 2 + 可学习步长）为 73.92%，仍低于 EEG Conformer 的 77.31%（≤1000 epoch）与 78.16%（2000 epoch）；纯 ET 在默认的 $H=5\times8$、$\alpha=0.02$ 下于受试者 4 出现训练集都无法拟合的优化崩溃（49.31%），但把有效步长提高到约 0.15（或改用 $H=4\times10$ 的可学习步长）后可修复到 72.92%、9 人均值 73.69%。进一步扫描记忆槽数发现，**M=160 本身过大**：在 A4 几何下把 M 降到 80，纯 ET 在 1200 epoch 达到 **76.39 ± 15.64%**（+3.09 pp，7/9 提升），与 Conformer 只差 1.77 pp。并联门控与课程式冻结仍没有收益；可学习步长把默认的 0.02 自动调到 0.126–0.167，并与被试准确率高度相关（r = 0.849），这正好对应“步长应随景观条件数自适应”的理论预期。

本文的贡献可以概括为四点：

1. **严格复现**：在统一代码路径下复现官方 EEG Conformer 协议，得到 78.16%，并给出此前 57.9% 偏差的可复现诊断（0–4 s 窗 + 5 折协议）；
2. **理论框架**：把 ET 写成能量景观上的梯度流，系统讨论 Lyapunov 函数、吸引子/吸引域、Hopfield 联想记忆、注意力软检索、内外两层景观、与 Transformer、DEQ、EBM、预测编码的关系，并由此导出 7 条可检验预测；
3. **系统实验**：纯 ET（含 8 组 ET 超参数筛选与 A4 几何下的 M=40/80/160/320 重扫）、混合 ET（深度 1/2/6）、可学习步长、并联门控、课程式冻结在同一协议下的对照，包含逐被试结果与失败模式；
4. **机制解释**：用吸引子坍缩、权重共享容量、反传不稳定性与“吸引域错配”解释每个实验现象，并给出下一步可执行的方向。


---

## 2 理论：能量 Transformer 作为能量景观上的推断

### 2.1 记号与总体图景

给定一个输入试次 $X_{\text{in}}\in\mathbb{R}^{C\times T}$（$C=22$，$T=1000$），卷积 patch 前端首先把它变成 token 序列

$$
X^{0} = \operatorname{ConvStem}(X_{\text{in}}) + P \in \mathbb{R}^{N\times D},
$$

其中 $N=61$ 个 token、$D=40$ 维，$P$ 为可学习位置编码。ET 层定义一个由参数 $\theta=\{W_q,W_k,\Xi\}$ 决定的能量函数 $E(X;\theta)$，前向传播就是从 $X^0$ 出发、沿负梯度方向走 $T$ 步：

$$
X^{t+1} = X^{t} - \alpha\, \nabla_X E\big(X^{t}\big), \qquad t=0,\dots,T-1,
$$

最后用读出层 $g_\phi$ 对 $X^{T}$ 分类。与 Transformer 的逐层映射不同，这里每一步都是同一个向量场 $\Phi_\theta(X)=X-\alpha\nabla E(X;\theta)$ 的迭代，因此 ET 是一个**权重共享的离散动力系统**；$T$ 是积分步数（推理时间），$\alpha$ 是步长（时间尺度）。

从动力系统角度看，前向传播不是“逐层特征变换”，而是“在能量景观上从初始点滑向某个局部极小”。这为后面所有现象提供了统一的解释语言。

### 2.2 能量函数

ET 的能量由两项组成（与 `et/energy.py` 的实现一致）：

$$
E(X)=E_{\text{ATT}}(X)+E_{\text{HN}}(X).
$$

**注意力能量**把每个 token 对其它 token 的对齐分数做 log-sum-exp：

$$
E_{\text{ATT}}(X)
= -\frac{1}{\beta}\sum_{h=1}^{H}\sum_{C=1}^{N}
\log\sum_{B\neq C}\exp\!\big(\beta A_{hBC}\big),
\qquad
A_{hBC}=\big\langle W_q^{h}\hat{x}_C,\; W_k^{h}\hat{x}_B\big\rangle,
$$

其中 $\hat{x}=\operatorname{LN}(x)$ 是 LayerNorm 后的 token，$H=5$ 为头数，$Y=8$ 为每头维度，$\beta=1/\sqrt{Y}\approx0.354$ 为逆温度。$B=C$ 的自项被掩掉，因此注意力能量只统计 token 之间的相互作用。

**Hopfield 记忆能量**把每个 token 投影到 $M=160$ 个存储模式 $\Xi=(\xi_1,\dots,\xi_M)$ 上，并用整流二次函数 $F(z)=\tfrac12\operatorname{ReLU}(z)^2$ 惩罚：

$$
E_{\text{HN}}(X)
= -\sum_{B=1}^{N}\sum_{\mu=1}^{M}
F\!\left(\big\langle \xi_\mu,\hat{x}_B\big\rangle\right).
$$

负号使得“与存储模式对齐”对应更低的能量；ReLU 让记忆是单边的（只奖励正对齐），这与经典 Hopfield 的对称二次型不同，但在梯度形式上仍然是一个联想记忆检索算子。

两项合起来定义了一个**类无关的 token 景观**：注意力项鼓励 token 之间形成自洽的软对应，记忆项把 token 拉向存储模式；景观的极小对应“自洽检索状态”，而类别信息并不显式出现在能量里，只能通过初始 token（卷积前端）与读出层进入。这一点是理解后文“ET 不能创造可分性、只能精炼已有可分性”的关键。

两项的负梯度就是 ET 的更新方向。对注意力项，由于 $A$ 同时线性依赖于 query 与 key，负梯度自然分成“ query 读 key”和“ key 读 query”两条对称路径：

$$
-\frac{\partial E_{\text{ATT}}}{\partial \hat{x}_C}
=
\sum_{h}\sum_{\alpha}W_{h\alpha}^{Q}
\sum_{B}p_{hBC}\,K_{h\alpha B}
+
\sum_{h}\sum_{\alpha}W_{h\alpha}^{K}
\sum_{C'}p_{hC'C}\,Q_{h\alpha C'},
$$

$$
p_{hBC}=\frac{\exp(\beta A_{hBC})}{\sum_{B'\neq C}\exp(\beta A_{hB'C})}.
$$

对记忆项，负梯度是权重共享的两层 MLP：

$$
-\frac{\partial E_{\text{HN}}}{\partial \hat{x}_B}
=
\sum_{\mu=1}^{M}\operatorname{ReLU}\!\big(\langle\xi_\mu,\hat{x}_B\rangle\big)\,\xi_\mu.
$$

本文实验采用**解析更新**：直接计算上面两项的负梯度并把 $\hat{x}=\operatorname{LN}(x)$ 视为常数（忽略 LayerNorm 的雅可比），即 $X^{t+1}=X^{t}-\alpha\,(-\nabla E)|_{\hat{x}=\operatorname{LN}(X^{t})}$。严格 ET 则通过自动微分对整条链路求导，二者在 LayerNorm 的雅可比项上不同（见 §2.7 与 §5.3）。

### 2.3 梯度流与 Lyapunov 函数

若更新使用精确梯度（不做 LayerNorm 近似），则能量是动力系统的 **Lyapunov 函数**：

$$
\frac{dE}{dt}
=
\big\langle \nabla E,\; \dot X\big\rangle
=
-\alpha\,\big\|\nabla E\big\|^{2}\le 0 .
$$

只要 $\nabla E\neq0$，能量严格下降；系统的 $\omega$-极限点必为驻点 $\nabla E(X^\ast)=0$。在适当的 Łojasiewicz 不等式或局部强凸条件下，轨迹收敛到某个局部极小 $X^\ast$（吸引子），而不会无限振荡。离散欧拉格式只在 $\alpha$ 小于景观局部曲率的倒数（$\alpha<2/L$，$L$ 为 Lipschitz 常数）时保持这一性质；$\alpha$ 过大会过冲、振荡甚至发散。这直接解释了后续实验中“步长必须与被试/模型匹配”的现象。

解析更新忽略了 LayerNorm 的雅可比，因此它对应的是一个**预条件（preconditioned）**或近似梯度流，严格的单调下降不再有保证；但它在实践中更稳定，因为它避免了把 LayerNorm 的二阶项卷进反传（§5.3）。

### 2.4 吸引子、吸引域与 Hopfield 联想记忆

把一步更新记为 $\Phi_\theta(X)=X-\alpha\nabla E(X;\theta)$。ET 的前向就是 $\Phi_\theta^{T}(X^0)$。一个状态 $X^\ast$ 是**吸引子**，若 $\Phi_\theta(X^\ast)=X^\ast$；其**吸引域**为

$$
\mathcal{B}(X^\ast)=\Big\{X^0:\ \lim_{t\to\infty}\Phi_\theta^{t}(X^0)=X^\ast\Big\}.
$$

初始 token $X^0$ 由卷积前端给出，落在某个吸引域内；$T$ 步之后模型到达该吸引域对应的吸引子，读出层只看到最终落点。于是分类性能取决于两件事：**不同类别的初始点是否落在不同吸引子的吸引域内**，以及**吸引子是否保留了足够的类判别信息**。

Hopfield 记忆项把这一图景具体化：经典 Hopfield 网络（Hopfield, 1982）的能量

$$
E_{\text{Hop}}(\xi)=-\tfrac12\sum_{\mu=1}^{M}\big(\xi_\mu^{\top}x\big)^2
$$

在存储模式 $\xi_\mu$ 处取极小，动力学 $x\leftarrow\sum_\mu\operatorname{softmax}(\beta\xi_\mu^{\top}x)\xi_\mu$ 就是联想检索；现代连续 Hopfield 网络（Ramsauer et al., 2020）证明这种检索具有指数级存储容量，并且与 Transformer 的注意力在数学上等价。ET 的 $E_{\text{HN}}$ 用整流二次函数替换对称二次型，得到单边检索；本文的记忆只有 $M=160$ 个 40 维模式（约 6.4k 参数），远小于 6 层 Transformer 的 118k，因此它更像一个**低秩的类无关先验**，而不是完整的类别记忆。

这里已经可以预见到一个关键风险：如果不同类别的初始点被同一个强吸引子“吸走”，或者 $T$ 步迭代把所有 token 拉向同一个公共吸引子（token 间方差指数衰减），读出层就再也分不开类别。这就是后文所说的**吸引子坍缩 / 过平滑**。

![图 1 能量景观与吸引子示意](paper_figures/fig3_landscape.png)

**图 1**：二维示意能量景观。白点为初始 token $X^0$，红色叉为局部极小（吸引子），浅色曲线为梯度流轨迹；不同初始点落入不同吸引域，迭代步数与步长决定最终落点。

![图 2 三维能量景观](paper_figures/fig5_landscape_3d.png)

**图 2**：同一能量景观的三维曲面版本；白色圆点为初始 token，红色叉为吸引子，浅色曲线为梯度流轨迹，颜色表示能量高低。

![图 3 梯度流动画](paper_figures/fig6_landscape_flow.gif)

**图 3**（GIF）：梯度流在能量景观上的演化动画；每一帧对应一个下降步，白点沿负梯度滑向吸引子，可直接看到“初始点 → 吸引域 → 吸引子”的过程。


### 2.5 注意力项：软检索与两路梯度

注意力能量可以写成“对齐分布的自由能”。对固定 query $C$，令

$$
p_{hBC}=\operatorname{softmax}_{B\neq C}\big(\beta A_{hBC}\big),
$$

则 $-\frac{1}{\beta}\log\sum_{B\neq C}\exp(\beta A_{hBC})$ 是 $\beta\to\infty$ 时的硬最大值、$\beta\to0$ 时的均匀平均之间的插值：$\beta$ 越大，检索越“尖”，模型越接近最近邻匹配；$\beta$ 越小，检索越“软”，模型更像对全部 token 做平均。本文 $\beta=1/\sqrt{8}\approx0.354$，属于较软的区域，因此注意力能量更像一个**平滑的、低秩的相互作用先验**。

值得注意的是，ET 的负梯度是**两路对称**的：第一项是 query 侧按 softmax 混合 key（标准注意力的写法），第二项是 key 侧按 softmax 混合 query。标准 Transformer 的注意力只保留第一项，因此其更新一般不是某个标量能量的梯度；ET 通过加入第二项，把注意力写成**对称能量**的梯度，从而获得 Lyapunov 结构。这是“可解释的动力学”与“表达力”之间的第一次交换：换来了能量下降的保证，失去了标准注意力中独立的 value 投影（除非打开 `use_value_proj` 的 ET-lite 变体，此时严格能量性质也相应放弃）。

### 2.6 内层推断与外层学习：两个耦合的景观

ET 的训练包含两个嵌套的优化：

$$
\text{内层（推断）}:\quad X^\ast(\theta,x_{\text{in}})=\arg\min_{X} E(X;\theta),
\qquad
\text{外层（学习）}:\quad \min_{\theta,\phi}\ \mathcal{L}\big(g_\phi(X^\ast(\theta,x_{\text{in}})),y\big).
$$

内层是“给定参数，找 token 的吸引子”；外层是“调整能量形状与读出，使得吸引子对分类有用”。若把内层求解器展开 $T$ 步再反传，就得到

$$
\frac{\partial \mathcal{L}}{\partial \theta}
=
\frac{\partial \mathcal{L}}{\partial X^{T}}
\prod_{t=T-1}^{0}
\frac{\partial \Phi_\theta}{\partial X^{t}}
\frac{\partial \Phi_\theta}{\partial \theta},
$$

其中 $\partial\Phi_\theta/\partial X=I-\alpha\nabla^2E$ 是能量 Hessian 的位移。$T$ 步连乘会放大或衰减 Hessian 的特征值：在尖锐的极小附近（Hessian 特征值大）容易爆炸，在平坦区域容易消失。这解释了为什么“穿过求解器反传”的严格 autograd 版本对学习率敏感、容易发散，而**解析向量场**（把 $-\nabla E$ 当作显式函数，只对参数做一阶反传）更稳定。

两个景观的耦合也解释了“强/弱被试”差异：强被试的输入让内层景观有清晰、宽广的类条件吸引域，外层只需轻微塑形；弱被试的景观可能只有一个主导的非判别吸引子，外层无论怎么调读出都难以把不同类别分开。

### 2.7 与 Transformer、DEQ、EBM、预测编码的关系

**与 Transformer**：标准 Transformer 的残差流是

$$
X^{l+1}=X^{l}+\operatorname{Attn}_l(\operatorname{LN}(X^{l}))+\operatorname{FFN}_l(\operatorname{LN}(X^{l+1})),
$$

每一层有独立的参数，整体不是一个保守动力系统，也没有全局 Lyapunov 函数；ET 则用同一个 $\Phi_\theta$ 迭代 $T$ 次，天然具有能量下降与吸引子结构。前者表达力强、后者可解释性强，这是本文实验反复出现的“容量—结构”张力。

**与深度平衡模型（DEQ）**：DEQ（Bai et al., 2019）求 $X^\ast=\Phi_\theta(X^\ast)$ 并用隐函数定理反传；ET 是“有限步、显式展开”的 DEQ。区别在于：DEQ 不存储中间步、可以用任意精度求解；ET 用固定 $T$ 步近似，反传穿过全部步。我们的实验说明，在 EEG 这种小样本任务上，有限步 + 解析向量场比“精确求解 + 隐式反传”更实际。

**与能量基模型（EBM）**：EBM 把推断写成能量最小化、把学习写成能量塑形（LeCun et al., 2006）；ET 是 EBM 的一个结构化实例：能量由注意力与 Hopfield 记忆组成，推断是 $T$ 步梯度下降，学习是外层分类损失。与一般 EBM 不同，ET 不需要 MCMC 负采样，因为能量是显式可微的。

**与预测编码**：预测编码（predictive coding）同样把推断写成能量/自由能最小化（Friston, 2010）；ET 可以看作“单层、token 级”的预测编码，缺少层级结构与误差单元，但共享“推断即下降”的核心思想。

**与 GNN 过平滑**：图神经网络中反复的邻域聚合会让所有节点表示收敛到同一子空间（过平滑，Oono & Suzuki, 2020）。ET 的 $T$ 步迭代在结构上完全类似：如果 $\Phi_\theta$ 是收缩映射且公共吸引子与类别无关，token 间方差会随 $T$ 指数衰减，读出层看到的是“坍缩后的表示”。这是后文解释弱被试失败的核心机制。

### 2.8 由理论导出的可检验预测

| 编号 | 理论预测 | 对应实验 | 结果 |
| --- | --- | --- | --- |
| P1 | 步长 $\alpha$ 过小 → $\Phi\approx I$，ET 近似恒等，容量由读出层承担 | 小读出（98k）vs 大读出（633k） | 小读出 65–75%，大读出 86.81% |
| P2 | $\alpha$ 应随景观曲率/条件数自适应 → 可学习 $\alpha$ 应显著大于默认 0.02 | 可学习步长全量 | 学到 0.126–0.167；与准确率 r = 0.849（p = 0.0038） |
| P3 | 穿过 $T$ 步求解器反传会累积 Hessian 连乘 → 不稳定 | autograd vs 解析更新 | autograd 在 lr ≥ 5e-4 时退化/发散；解析稳定 |
| P4 | 更多 Transformer 层先重塑景观；在满容量表示上再叠加 ET 可能推离吸引域 | 深度 1/2/6 | sub01：86.81 → 88.19 → 82.99；d6 71.68 < conformer@500 75.62 |
| P5 | 弱被试易发生吸引子坍缩/过平滑 → 训练集都难拟合 | sub04/sub05 | sub04 训练准确率约 50%；sub05 40.62–46.53% |
| P6 | 并联门控初值 0 → ET 支路梯度弱，收益有限 | 并联 vs 串联 | 84.72/44.79 vs 87.85/46.18 |
| P7 | 冻结骨干 → ET 无法重塑特征，只能在线性子空间内旋转 | 课程式冻结 | 80.56/40.62，无收益 |


---

## 3 方法

### 3.1 数据与官方协议

数据为 BCI Competition IV-2a（moabb 中的 `BNCI2014_001`）：9 名受试者、2 个 session（T 与 E），每 session 288 个试次、四类各 72；22 个 EEG 导联（后 3 列为 EOG，实验只取前 22 列）；250 Hz。采用与官方 `eegconformer4bci2a.py` 一致的**跨 session 留出**：session T 训练、session E 测试，每名受试者单独训练。

预处理逐条对齐官方 `preprocessing/BCIIV2a.m`：

* 试次窗取相对 `trial`（注视叉出现，t=0）的 **[2, 6) s**（MATLAB 的 `Pos+500 : Pos+1499`，对应 0-based 的 `(Pos-1)+500` 起 1000 点）。我们此前用 0–4 s 窗（`trial_start_offset_samples=0`）时，四分类只有 57.9%；受试者 1 的 C3/C4 8–13 Hz 功率时程在 t=2 s 从 38.5 骤降到 14.9，证实 cue 在 +2 s，0–4 s 只覆盖了 cue 后 2 s；
* 4–40 Hz Chebyshev II 带通（6 阶、60 dB 阻带），**逐试次** `filtfilt`，`padlen=3*(max(len(a),len(b))-1)=18` 对齐 MATLAB；
* NaN 置 0；用 session T 的全局 mean/std 同时标准化 T 与 E；
* S&R 增广：每类生成 18 个样本，每个样本由 8 段 × 125 点的同类片段随机重组，拼在每个 batch 后（共 72 个增广样本）；
* 训练：Adam（lr $2\times10^{-4}$，betas (0.5, 0.999)），batch 72，2000 epoch，CrossEntropyLoss；官方基线无权重衰减、无调度器、无梯度裁剪；每 epoch 在 session E 上评估，取最好 epoch（best-on-test），同时记录 2000 个 epoch 的平均值与最后一个 epoch。

由于 best-on-test 使用了测试集做模型选择，`best` 是乐观估计；`average` 与 `last` 是更保守的下界。本文所有主表使用 `best`，并在附录给出 `average/last`。

### 3.2 EEG Conformer 复现

模型为 braindecode 的 `EEGConformer`：时域卷积 40 个滤波器（核长 25）→ 空间卷积（核长 22）→ BatchNorm/ELU → 平均池化（75/15）→ dropout 0.5 → 1×1 投影到 40 维；6 层 Transformer（10 头、FFN 4×、pre-LN、dropout 0.5）；读出 `2440→256→32→4`（dropout 0.5/0.3）。参数量 **789,572**，与官方脚本逐层等价（官方多一个未被 `forward` 使用的均值池化分支，约 244 个参数）。

需要说明一个实现细节：braindecode 的注意力用 `F.scaled_dot_product_attention`（缩放 $1/\sqrt{d_{\text{head}}}=1/2$），官方脚本用 $1/\sqrt{d_{\text{model}}}=1/\sqrt{40}\approx0.158$。我们以 braindecode 为主结果，并在 `--backend official` 提供了逐层复刻版用于核对；二者在本文的结论上没有可辨差异。

### 3.3 ET-Conformer 家族

**纯 ET-Conformer**：卷积前端与 EEG Conformer 完全相同，Transformer 编码器替换为 $T$ 步能量下降；能量模块取 $D=40$、$M=160$（重扫后推荐 80）、$T=8$、$\beta=1/\sqrt{Y}$，采用解析更新。默认配置为 $H=5,Y=8$、固定 $\alpha=0.02$（这是会在弱被试上崩溃的配置）；修复后的配置为 $H=4,Y=10$ + 可学习 $\alpha$（初值 0.02；1200 epoch 筛选时约 0.157，2000 epoch 全量最终 0.226–0.316）。读出使用与 EEG Conformer 同形的 `2440→256→32→4`（633k），整体 **683,294** 参数；若沿用默认小读出（`2440→40→4`，98k），总参数为 147,845。M 的默认值 160 并非最优：在 A4 几何下重扫发现 **M=80** 在 1200 epoch 达到 **76.39 ± 15.64%**（§4.2.1），比 2000 epoch 的 M=160（73.69%）高 2.70 pp。

**类条件 Hopfield 记忆（可选）**：把共享的 $\Xi$ 扩展为每类一组 $\Xi_c$，在 ET 精炼后的 token 上计算 $s_c(X)=\frac1N\sum_b\max_\mu F(\langle\xi_{c,\mu},\hat{x}_b\rangle)$，读出为 $g_\phi(X^T)+\lambda s(X)$，并用 $\beta\,\text{CE}(s/\tau,y)$ 的辅助损失训练记忆；试点配置 $M_c=1$、$\lambda=0.1$、$\beta=0.5$、第 100 epoch 用 T 的类均值初始化。

**混合 ET-Conformer（hybrid）**：卷积前端 → $d$ 层标准 Transformer（10 头、FFN 4×）→ $T$ 步 ET 精炼 → 官方同形读出。$d=1$ 为 703,013 参数，$d=2$ 为 722,734，$d=6$ 为 801,614；$d=0$ 时退化为纯 ET。它保留 ET 的“精炼”语义，同时用少量自注意力先把 token 变得可分。

**并联融合**：把 ET 作为 Transformer 的并行支路，

$$
H' = H + \sigma(\gamma)\, \operatorname{ET}(H),
$$

其中 $\gamma$ 为可学习标量（门控初值 0，$\sigma$ 为 sigmoid），因此训练初期等价于纯 Transformer，之后逐步引入 ET。

**课程式**：前 $W$ 个 epoch 关闭 ET（等价于纯 Transformer），第 $W+1$ 个 epoch 打开 ET；可选地冻结卷积前端与 Transformer，只训练 ET 与读出。

### 3.4 训练适配

ET 侧做了四类与能量模型直接相关的适配：

1. **解析更新**：`update_mode="analytic"`，显式计算 $-\nabla E$，不穿过 $T$ 步求解器反传；
2. **同形大读出**：`--head-hidden 256 --head-hidden2 32`，消除“读出容量”这一混淆；
3. **可学习步长**：把 $\alpha$ 变成 `nn.Parameter`（初值 0.02），由 Adam 与其它参数联合训练，实现“每个模型/被试自适应”的时间尺度；
4. **优化器**：在 ET 变体上使用 cosine、weight decay 0.01、label smoothing 0.05、grad clip 0.5；这些是在 pilot 中稳定训练所需的最小改动，官方 EEG Conformer 基线仍使用原始配方。

所有变体共享相同的数据、增广、batch、epoch 预算与 best-on-test 评价；除特别说明外，使用 seed 0。

### 3.5 评价与统计

主指标为四分类准确率（机会水平 25%）。每名受试者先取其 `best`（或 `average`/`last`），再在 9 名受试者上报告均值 ± 标准差；置信区间用 5000 次 percentile bootstrap。由于只有 9 名受试者，本文只做描述性统计，不宣称显著性。所有逐被试记录（含 2000 轮曲线与逐试次预测）落在 `outputs/et/original_bci2a*/records/`，报告由 `report.py` 自动生成。


---

## 4 结果

### 4.1 EEG Conformer 复现

在官方 T → E 协议下，braindecode EEG Conformer 在 9 名受试者上得到 **78.16 ± 15.58%**，与官方报告的 78.66% 相差 **−0.50 pp**；95% bootstrap CI 为 68.06–87.11%。同一批记录按 epoch 截断后，≤1000 epoch 为 77.31%，≤500 epoch 为 75.62%——best-on-test 的选择效应随 epoch 数增加而增大，这提示任何“最优 epoch”指标都应同时报告预算。

| 预算 | best | 说明 |
| --- | --- | --- |
| 2000 epoch | **78.16 ± 15.58** | 与官方 78.66 同口径 |
| ≤1000 epoch | 77.31 | 前 1000 轮内最好 |
| ≤500 epoch | 75.62 | 前 500 轮内最好 |

被试间跨度 53.82–93.40%，弱者 05（53.82）与 02（57.99）明显低于强者 07（93.40）、03（92.71）、01（88.89）、09（88.54），与 BCI IV-2a 的“BCI illiteracy”现象一致。需要强调：此前本仓库 5 折基准只有 57.9%，主要原因是 0–4 s 窗（只覆盖 cue 后 2 s 的想象）与“混合两个 session 的 5 折 + 折内早停”协议差异，而不是模型或训练预算。

![图 4 模型汇总](paper_figures/fig1_summary.png)

**图 4**：各模型在 BCI IV-2a 上的 best 准确率（均值 ± 标准差，seed 0，best-on-test）。纯 ET 为修复后的 A4 配置（$H=4\times10$ + 可学习 $\alpha$，M=160，73.69）；M=80 的 76.39 见 §4.2.1。虚线为 25% 机会水平。

### 4.2 纯 ET-Conformer：从崩溃到修复

最初配置（$H=5,Y=8,M=160,T=8$、固定 $\alpha=0.02$）在 sub01 上得到 86.81%，但 sub04 的训练准确率长期停在 49–51%、best 仅 49.31%，sub05–09 因此未跑。为定位原因，我们在 sub04 上做了 8 组 ET 超参数筛选（1200 epoch；筛选只看**训练拟合**，避免在测试集上过拟合）：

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

结论非常清晰：**默认的 5×8 + 小步长是失败根源；把有效步长提高到约 0.15（固定或可学习），或改用 $H=4,Y=10$（更宽更软的检索，$\beta=1/\sqrt{10}$）即可修复**。在这一坏几何下增大 $M$（320/640）没有帮助甚至更差；但修复几何后重新扫描发现，**减小** $M$ 到 80 才有效（§4.2.1）。最终选 A4（$H=4\times10$ + 可学习 $\alpha$；1200 epoch 筛选时 $\alpha=0.157$，2000 epoch 全量最终 $\alpha=0.226$–$0.316$）跑 9 人全量：

| 被试 | 新纯 ET（A4） | 旧纯 ET（固定 0.02） | EEG Conformer |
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
* 与 hybrid d2 + 可学习 $\alpha$（73.92）基本持平，说明**修好步长后，混合层并非必需**；
* 与 conformer 仍差 **4.47 pp**（M=160），短板是 sub05（47.57 vs 53.82）与 sub06（56.25 vs 63.19）；把 M 降到 80 后差距缩小到 1.77 pp，sub05/06 分别升到 55.21/60.07（§4.2.1）；
* `average` 61.54、`last` 65.20；sub04/05/06 在 1000 epoch 后仍会退化（best 保留），说明大步长修复了拟合，但没有完全消除后期不稳定。

#### 4.2.1 记忆槽数 M 的重扫：M=80 是更好的工作点

§4.2 的 A1/A2 在 5×8 下试过 M=320/640，但那是 `max_train` 只有 53–56% 的坏配置，不能据此判断 M。在 A4 几何下重新扫描（1200 epoch，seed 0，best-on-test）：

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

* 低分被试收益最大：sub05 +7.64、sub07 +6.60、sub04/sub06 各 +4.51、sub09 +3.12；只有 sub03 小幅 −0.69，sub02 持平；
* **不是单调关系**：sub05 上 M=40 为 53.12、M=80 为 55.21、M=160 为 47.57、M=320（500 epoch）为 45.49；最优点在 80 附近；
* **不是步长伪影**：M=80 的 $\alpha$ 为 0.143–0.194，与 A4 在 1200 epoch 的 ~0.157 同量级；
* 机制上每个头只有 $D=10$ 维：M=160 对应 16 个模式/维，M=80 为 8 个/维，M=40 为 4 个/维。过完备记忆在低维头里互相干扰，M=80 是“容量足够、干扰可接受”的折中；
* M=80 在 1200 epoch 的 76.39 比 A4 在 2000 epoch 的 73.69 高 **2.70 pp**，因此提升不是预算差异。
* **预算说明**：A4@1200 取自 2000-epoch 运行的前 1200 段，cosine 尚未完全退火；M=80 是 1200-epoch 专用 schedule。严格的同预算对照应重跑 A4-1200；不过 M=80 在 500 epoch 已达 53.12（A4 为 45.14），sub04 的 best 出现在 epoch 383，因此结论不太可能仅由退火差异解释。
* **稳健性**：2000 epoch 在 sub04/05/06 上均值 63.66（1200 为 64.12，sub05 −2.78），更长预算没有增益；M=70/90 在 sub05 上为 53.82/53.47，低于 M=80 的 55.21；但 sub05 的 seed 1 仅 **41.67**（seed 0 为 55.21），单 seed 方差很大，**76.39 的均值仍需多 seed 复核**；无泄漏验证（session T 内 20% 分层验证集）在 sub05 上 M=80 的 test@val 为 42.71 vs M=160 的 35.76，排序保持但绝对值明显低于 best-on-test（50.35）。

![图 4b M=80 总览](paper_figures/m80_fig1_headline.png)

**图 4b**：M=80@1200 总览。A：逐被试哑铃图（空心=A4/M=160，实心=M=80）；B：按提升排序的柱状图（7 胜 / 1 平 / 1 负）；C：均值 ± 标准差与 Conformer/hybrid 的对照。学习曲线、逐类召回与混淆矩阵、α–准确率关系、M 扫描见 `paper_figures/m80_fig2_learning.png`–`m80_fig5_memory.png` 及 `outputs/et/m_sweep/M80_1200_VISUAL_SUMMARY.md`。

### 4.3 混合 ET-Conformer 与深度扫描

给 ET 前置一层标准 Transformer 后，受试者 4 从 49.31% 拉回 72.92%（+23.6 pp），受试者 1 保持 86.81%；把深度从 1 增加到 2，受试者 1 进一步升到 88.19%、受试者 4 升到 74.31%。全量 9 人结果如下：

| 被试 | hybrid d2（固定 α，1000 ep） | EEG Conformer ≤1000 | 差值 |
| --- | --- | --- | --- |
| 01 | 88.19 | 87.85 | +0.34 |
| 02 | 54.51 | 56.94 | −2.43 |
| 03 | 88.54 | 92.71 | −4.17 |
| 04 | 74.31 | 78.47 | −4.16 |
| 05 | **40.62** | 53.82 | **−13.20** |
| 06 | 56.60 | 61.81 | −5.21 |
| 07 | 84.72 | 92.01 | −7.29 |
| 08 | 81.94 | 83.68 | −1.74 |
| 09 | 82.29 | 88.54 | −6.25 |
| 均值 | **72.42 ± 17.44** | **77.31 ± 15.57** | **−4.89** |

深度 6（6 层 Transformer + ET，约 801,614 参数，500 epoch）得到 **71.68 ± 16.27%**，反而低于同预算的 EEG Conformer（75.62%）。这说明“更多 Transformer 层 + ET”并不是单调收益：当 Transformer 已经能给出类分离的表示时，ET 的类无关能量梯度会把 token 推离原有吸引域（§5.4）。

### 4.4 三个改进方向

在 hybrid 深度 2 上分别测试：

| 变体 | sub01 | sub05 | 9 人均值 | 预算 |
| --- | --- | --- | --- | --- |
| 固定 α=0.02（基线） | 88.19 | 40.62 | 72.42 | 1000 |
| **可学习 α** | 87.85 | **46.53** | **73.92 ± 16.69** | 1000 |
| 并联门控 | 84.72 | 44.79 | — | 500 试点 |
| 课程式（warmup 100 + freeze） | 80.56 | 40.62 | — | 500 试点 |

可学习步长是唯一稳定有效的方向：全量提升 +1.50 pp，弱被试收益最大（sub05 +5.91、sub06 +3.47、sub03 +3.13、sub04 +1.73），代价是 sub02 −2.43。学到的步长如下：

| 被试 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best（%） | 87.85 | 52.08 | 91.67 | 76.04 | 46.53 | 60.07 | 86.11 | 82.29 | 82.64 |
| 学到 α | 0.1652 | 0.1342 | 0.1626 | 0.1354 | 0.1264 | 0.1480 | 0.1605 | 0.1670 | 0.1515 |

所有学到的步长都从 0.02 升到 **0.126–0.167**（约 6–8 倍），且与被试准确率高度正相关：Pearson r = **0.849**（p = 0.0038），Spearman ρ = 0.80（p = 0.0096）。强被试学到大步长，弱被试学到小步长——这正是“步长应随景观条件数自适应”的直接证据。

![图 5 学到的步长与准确率](paper_figures/fig2_step_accuracy.png)

**图 5**：可学习步长与受试者 best 准确率的关系（r = 0.849，p = 0.0038）；编号为受试者 01–09。

并联门控在 500 epoch 内只到 84.72%（sub01）与 44.79%（sub05），低于串联 + 可学习步长的 87.85/46.18；课程式在 epoch 97（ET 启用前）达到 80.56%，冻结骨干后不再提升（last 77.08%），sub05 也没有收益。

### 4.5 汇总

| 模型 | 预算 | best |
| --- | --- | --- |
| EEG Conformer（braindecode） | 2000 | **78.16 ± 15.58** |
| EEG Conformer（≤1000） | 1000 | 77.31 |
| EEG Conformer（≤500） | 500 | 75.62 |
| **纯 ET（A4：H=4×10 + 可学习 α）** | 2000 | **73.69 ± 16.46** |
| **纯 ET（A4 + M=80）** | 1200 | **76.39 ± 15.64** |
| 纯 ET（旧：H=5×8 + 固定 0.02） | 2000，n=4 | 70.75（消融） |
| Hybrid d2（固定 α） | 1000 | 72.42 |
| Hybrid d6（固定 α） | 500 | 71.68 |
| **Hybrid d2 + 可学习 α** | 1000 | **73.92 ± 16.69** |

修复后的纯 ET（73.69，2000 epoch）与 hybrid d2 + 可学习 α（73.92，1000 epoch）基本持平；与同预算 conformer（77.31/78.16）仍差 **3.4–4.5 pp**。纯 ET 在 sub01（87.85 vs 87.85）已追平 conformer@1000，但 sub04/05/06 仍落后。把 M 从 160 降到 80 后，纯 ET 在 1200 epoch 达到 **76.39 ± 15.64%**，与 conformer@1000 的 77.31 只差 0.92、与 2000 epoch 的 78.16 差 1.77；低分被试 sub04/05/06/07/09 全部提升，说明**记忆容量而非架构**是此前的主要瓶颈。

![图 6 学习曲线对比](paper_figures/fig4_learning_curves.png)

**图 6**：EEG Conformer（左）与 Hybrid ET d2 + 可学习步长（右）的测试准确率曲线（≤1000 epoch）。细线为单个受试者，粗线为均值，阴影为 ±1 标准差，虚线为 25% 机会水平。


---

## 5 讨论：用能量景观与吸引子解释实验

### 5.1 步长是时间尺度，也是“温度”的倒数

在连续极限下，$\alpha$ 是梯度流的时间步长；在离散格式下，它必须小于局部曲率的倒数（$\alpha<2/L$）。$\alpha$ 太小时，$\Phi_\theta\approx I$，ET 近似恒等映射，所有判别工作落到读出层——这正是“小读出 98k 只有 65–75%、大读出 633k 升到 86.81%”的原因（P1）。$\alpha$ 太大时，更新会越过吸引子、在谷壁间振荡，甚至进入非判别区域；autograd 版本在 lr ≥ 5e-4 时的退化就是这一现象的优化版本（P3）。

可学习步长把 $\alpha$ 从 0.02 推到 0.126–0.167，等于把“几乎不动的 ET”变成了“真正走完若干步的 ET”。更值得注意的是，学到的 $\alpha$ 与被试准确率显著相关（r = 0.849）：强被试的景观条件数好（曲率适中、吸引域宽），可以用大步长快速到达吸引子；弱被试的景观更平坦或更尖锐，大步长会越过有用的吸引域，模型自动选择小步长。这与“步长应随条件数自适应”的预测（P2）一致，也解释了为什么固定 $\alpha$ 的基线在弱被试上尤其差。

纯 ET 的超参数筛选给出了更直接的证据：默认 $H=5,Y=8$ 时，可学习 $\alpha$ 只升到约 0.10–0.11，sub04 仍然坍缩；改用 $H=4,Y=10$（更宽的头、$\beta$ 更小、检索更软）后，1200 epoch 时 $\alpha=0.157$、sub04 训练拟合到 100%，2000 epoch 全量最终 $\alpha$ 进一步升到 0.226–0.316（sub01 0.294、sub04 0.245、sub05 0.226）；固定 $\alpha=0.15$ 也同样修复。也就是说，**决定成败的不是“是否可学习”，而是有效步长是否达到约 0.15 以上**；头几何通过改变能量尺度/检索软硬，决定了可学习 $\alpha$ 能否到达这个区间。纯 ET 全量的 $\alpha$ 与准确率同样正相关（Pearson r = 0.860，p = 0.0030；Spearman ρ = 0.837，p = 0.0049）。

从统计物理的角度，$\beta$ 是逆温度、$\alpha$ 是时间尺度：$\beta$ 控制检索分布的软硬，$\alpha$ 控制探索/收敛的速度。ET 的默认 $(\beta,\alpha)=(0.354,0.02)$ 处于“高温（软检索）、极慢”的角落，模型几乎停在初始点；可学习 $\alpha$ 把它移动到“高温、适中速度”的区域，才真正发挥出能量下降的作用。

### 5.2 吸引子坍缩与过平滑

若 $\Phi_\theta$ 是收缩映射且公共吸引子与类别无关，则 $T$ 步迭代后 token 间方差按 $\rho^{2T}$ 衰减（$\rho<1$ 为收缩率），读出层看到的是一个近似秩一的表示——这就是**吸引子坍缩**，与 GNN 的过平滑同构。它的直接征兆是“训练集都拟合不了”：默认 $5\times8$、$\alpha=0.02$ 的纯 ET 在受试者 4 上长期 49–51%；把有效步长提高到约 0.15 后训练拟合到 100%、sub04 升到 72.92，说明**坍缩与时间尺度/检索软硬直接相关**。受试者 5 在 hybrid 固定步长下也只有 40.62–46.53%，是弱被试坍缩的另一个例子。

混合结构（先 1–2 层 Transformer 再 ET）与“修复步长的纯 ET”都能把受试者 4 从 49.31 拉回 72.9–74.3：前者靠前置自注意力先把不同类别的 token 推到不同区域，后者靠更大的步长走出非判别吸引域；两者都说明 **ET 不能创造可分性，只能精炼已有的可分性**，这与“能量是类无关的、读出层承担判别”的结构一致。

一个可检验的推论是：记录每步能量 $E(X^t)$ 与 token 方差 $\operatorname{Var}_N(X^t)$，坍缩应表现为方差单调下降且与类别无关。我们用 sub01 上训练的 hybrid ET（d2、固定 $\alpha$、400 epoch，session E 准确率 80.21%）补做了这一诊断：

![图 7 真实 ET token 轨迹](paper_figures/fig7_token_dynamics_3d.png)

**图 7**：真实 ET 的 token 轨迹（sub01，session E）。每个点是 8 个测试试次的类中心（先对 61 个 token 取均值，再用 LDA 投到 2D），$z$ 轴为该步能量；X0 为初始 token，X* 为第 $T$ 步。

![图 8 ET token 动态（GIF）](paper_figures/fig8_token_dynamics.gif)

**图 8**（GIF）：图 7 的 LD1–LD2 平面动画，每帧对应一个 ET 步；四种类别的类中心沿轨迹移动。

![图 9 能量与 token 方差](paper_figures/fig9_energy_variance.png)

**图 9**：真实 ET 前向中逐步能量（左）与 token 方差（右）。左图显示名义能量在最初几步迅速上升（约 $-2500 \to +3000$）后平台化；右图显示多数类别的 token 方差在第 2 步达到峰值后缓慢收缩。

图 9 给出两个重要现象：

1. **名义能量并不单调下降**：解析更新忽略 LayerNorm 的雅可比，实际轨迹在最初几步能量上升，随后才平台化。这直接验证了 §2.3 的警告：解析更新只是预条件/近似梯度流，“能量景观”应理解为**向量场诱导的景观**，而不是严格的 Lyapunov 函数；若要看到单调下降，必须使用精确 autograd 更新或把 LayerNorm 的雅可比纳入更新。该诊断使用固定 $\alpha=0.02$；可学习 $\alpha$ 会改变轨迹的具体形状，但“解析更新不是严格能量下降”这一结论与 $\alpha$ 无关。
2. **token 方差先升后降**：多数类别在第 2 步达到峰值，随后缓慢收缩；这正是过平滑/吸引子坍缩的直接信号，也与弱被试训练准确率长期停在 50% 左右（§5.2）的机制一致。

### 5.3 反传穿过动力学 vs 解析向量场

严格 ET 的反传需要穿过 $T$ 步求解器，梯度含 $\prod_t (I-\alpha\nabla^2E)$。当 Hessian 特征值较大（尖锐极小）时，这个连乘会指数放大；当特征值接近 0（平坦区）时又会消失。于是 autograd 版本对学习率非常敏感：lr 1e-3 时受试者 1 只能到约 73%，lr 5e-4 在 400 epoch 后开始退化；而解析更新把 $-\nabla E$ 当作显式向量场，只对参数做一阶反传，训练稳定得多，受试者 1 达到 86.81%。

代价是解析更新忽略了 LayerNorm 的雅可比，严格的 Lyapunov 下降不再成立，它对应的是一个预条件/近似梯度流。也就是说，**稳定性与“严格的能量下降”之间也存在交换**：解析版更稳、更容易训练，但不再是教科书意义上的精确梯度流；autograd 版更“正统”，却在 EEG 这种小样本、深求解器的场景下难以优化。

### 5.4 容量、权重共享与深度

ET 的核心只有 $W_q,W_k,\Xi$ 三个矩阵（本文配置约 9.6k 参数），而 6 层 Transformer 有 118k 参数；ET 的“深度”是同一个向量场的 $T$ 次迭代，Transformer 的深度是 6 个互不相同的向量场。权重共享带来参数效率与可解释性，但也限制了表达力：单个保守场很难同时表示“按类别分离”“按时间整合”“抑制伪迹”等多种变换。

这解释了深度扫描的非单调性：$d=1\to2$ 时，前置自注意力补上了“数据依赖的、类别相关的”变换，受试者 1 从 86.81 升到 88.19、受试者 4 从 72.92 升到 74.31；但 $d=6$ 时 Transformer 已经能给出类分离的表示，ET 的类无关梯度反而把 token 推离原有吸引域（吸引域错配），500 epoch 下只有 71.68%，低于同预算 conformer 的 75.62%。因此“混合深度”存在一个甜点区（1–2 层），而不是越多越好。

从容量—样本比看，BCI IV-2a 每名受试者只有 288 个训练试次；ET 的 9.6k 核心 + 633k 读出已经是“小核心 + 大读出”的极端配置。读出的容量是必要的（否则连训练集都拟合不了），但它也意味着“能量模块本身学到的判别结构”非常有限——这与“ET 作为低容量保守先验”的定位一致。


### 5.5 并联与课程式为什么失败

并联支路写成 $H'=H+\sigma(\gamma)\operatorname{ET}(H)$，门控初值 0。此时 $\partial\mathcal{L}/\partial \operatorname{ET}(H)=\sigma(\gamma)\approx0.5$ 尚可，但 $\partial\mathcal{L}/\partial\gamma=\langle\partial\mathcal{L}/\partial H',\operatorname{ET}(H)\rangle$ 一开始很小，门控打开得很慢；在 500 epoch 内 ET 支路始终是“小修正”，模型几乎等价于纯 Transformer 加一个弱扰动，因此只有 84.72/44.79，低于串联的 87.85/46.18（P6）。这说明 ET 需要与主表示**共同适应**，而不是作为一个初始为零的旁路。

课程式的问题是另一个极端：先训 100 epoch 的纯 Transformer，再冻结骨干、只训 ET。冻结后，ET 只能在一个固定的特征空间里做旋转/精炼，无法改变“哪些特征被提取”；读出层很快饱和，sub01 停在 80.56%、sub05 停在 40.62%（P7）。若要保留课程式的思想，应该“先训 Transformer，再**联合微调** ET + Transformer（解冻但用小学习率）”，而不是硬冻结。

### 5.6 被试差异：景观条件数

强被试（01、03、07、08、09）的 conformer 在 85–93%，纯 ET 在 82–92%；弱被试（02、05）的 conformer 只有 54–58%，纯 ET 为 55.21/47.57。可学习步长的相关性（r = 0.849）说明：**强被试的能量景观有清晰、可分、条件数良好的吸引域，可以用大步长快速收敛；弱被试的景观平坦或类间吸引域重叠，只能以小步长谨慎移动，且仍可能落入非判别吸引子。**

这与 BCI IV-2a 的“BCI illiteracy”一致：弱被试的 ERD 不稳定、信噪比低，任何低容量先验都更难奏效。Transformer 的多层数据依赖变换可以在弱被试上“硬造”出一些可分性（conformer 在 sub05 仍有 53.82%），而 ET 的类无关保守场不能。换言之，**ET 的瓶颈不是“能量下降不够久”，而是“景观本身没有被塑造成类条件可分的形状”**；而能量是类无关的，塑形只能靠前置 Transformer 或读出层。

### 5.7 与 DEQ、EBM、预测编码、GNN 过平滑的关系

* **DEQ**：ET 是有限步、显式展开的 DEQ。DEQ 用隐函数定理避免存储中间步，ET 则把 $T$ 步全部展开反传；本文的稳定性问题正是“展开反传”的代价。若改用隐式微分，可能既保留能量结构又避免 Hessian 连乘，这是值得尝试的方向。
* **EBM**：ET 是结构化 EBM，推断是最小化能量、学习是塑形能量。本文的负结果说明“类无关能量 + 大读出”的塑形能力有限；把 Hopfield 记忆改成**类条件记忆**（每个类别一组 $\Xi_c$），或加入“类间吸引子距离”的正则，可能让能量本身承担更多判别责任。我们做了原型读出的试点（`et/class_memory.py`，见 §12.8）：sub05 **+6.25 pp**（右手 +12.5、脚 +22.2），sub02/09 持平，sub06 −1.4；说明类条件记忆对最弱被试有效，但不是普适增益。后续在 §4.2.1/§12.10 发现 M=160 过大，M=80 下类记忆反而冗余（54.86 vs 55.21），说明它主要是对记忆过完备的补偿，而非独立增益。
* **预测编码**：ET 可视为单层、token 级的预测编码；层级化（多层 ET，各自不同的 $\Xi$）可能补上表达力，但也会回到“多层权重不共享”的 Transformer 路线。
* **GNN 过平滑**：吸引子坍缩与过平滑同构。GNN 的常见解法（残差、Jumping Knowledge、归一化、DropEdge）可以迁移到 ET：例如每步保留一部分初始 token（$X^{t+1}=(1-\lambda)X^0+\lambda\Phi(X^t)$），或对 token 方差做下界约束。

### 5.8 对 EEG 解码的启示

1. **以性能为目标**：在 BCI IV-2a 这类小样本、跨 session 的运动想象任务上，直接用 6 层 Transformer 的 EEG Conformer 最稳妥；本文复现的 78.16% 已接近官方 78.66%。若希望保留能量结构，纯 ET（A4 几何 + M=80）在 1200 epoch 已达 **76.39%**，只差 1.77 pp，且参数更少（683k vs 790k）。
2. **以可解释/能量建模为目标**：推荐纯 ET + M=80（76.39%），而不是 hybrid（73.92%）或 M=160 的纯 ET（73.69%）；M=80 同时更好、更简洁。类条件记忆只在 M=160 下有用，M=80 下冗余。
3. **诊断优先**：在训练循环中记录每步能量 $E(X^t)$、token 方差 $\operatorname{Var}_N(X^t)$、类条件能量差 $E(X\mid y=c)-E(X\mid y=c')$。坍缩会表现为方差单调下降、类条件能量无差异；这比只看准确率更能指导改进。
4. **可执行的改进**：把记忆槽数降到 80（已验证 +3.09 pp，7/9 提升）、能量间隔正则、多块不共享 ET、隐式微分、按 epoch 调度 $\alpha$（先大后小）、以及“Transformer 预训练 + ET 联合微调（不冻结）”。类条件记忆仅在 M=160 下有用（sub05 +6.25），M=80 下冗余。

---

## 6 局限性与未来工作

* **评价协议**：best-on-test 使用测试集选择 epoch，数字偏乐观；本文同时给出 `average/last`，但主表仍是 `best`。更严格的做法是从 session T 内切验证集做早停，session E 只评一次。`reproduce.py` 已新增 `--inner-val-frac`（从 session T 分层切验证集，用验证集选 epoch，记录 `test_at_best_val_accuracy`）；sub05 配对显示 M=80 的 test@val 为 42.71% vs M=160 的 35.76%，排序保持，但绝对值明显低于 best-on-test（50.35%），无泄漏的 9 人结果仍待补。
* **统计效力**：只有 9 名受试者、单一 seed；本文不做显著性声明。官方脚本本身对每个被试随机取种子，我们的 seed 0 只是其中一个样本。M=80 的 sub05 在 seed 1 上仅 **41.67%**（seed 0 为 55.21%），说明单被试 seed 方差很大；**M=80 的 76.39% 需多 seed 复核**。
* **模型范围**：混合 ET 含 Transformer 层，不是“纯能量”模型；纯 ET 做了 8 组 $H/Y/M/T/\alpha$ 筛选（§4.2），并在 A4 几何下补扫 M=40/80/160/320（§4.2.1），但 40/320 只在 sub05 上做了 1200 epoch 对照；其余被试只跑了 M=80。混合 ET 的 $\alpha$ 初值与头宽也未穷举。
* **诊断范围**：我们只在 sub01 上补做了能量轨迹与 token 方差的直接诊断（图 7–9），尚未对 9 名受试者、所有变体系统记录；类条件能量差也还没有画出。对“吸引子坍缩”的解释目前仍是“单被试直接证据 + 跨被试机制推断”。
* **计算环境**：共享 A800 的吞吐波动导致部分 2000-epoch 变体未能跑完（depth=1 的 9 人全量、500-epoch 的若干尝试），本文只报告已完成的全量结果与试点。
* **单一数据集**：结论只针对 BCI IV-2a 的四类运动想象；EEG Conformer 与 ET 在其它范式（P300、SSVEP、睡眠分期）上的相对表现可能不同。

未来工作按优先级排列：（1）M=80 的全量 9 人只在 1200 epoch、单 seed 上验证，需补 2000 epoch、多 seed 与 M=70/90 邻域；（2）类条件记忆与能量间隔正则（M=160 下有效，M=80 下需重新设计）；（3）隐式微分替代展开反传；（4）按 epoch 调度 $\alpha$ 与多块 ET；（5）在 session T 内做验证集早停，给出无测试集泄漏的对照；（6）在更多数据集与更多 seed 上复核。

---

## 7 结论

本文在统一的官方协议下复现了 EEG Conformer（78.16%，与官方 78.66% 差 −0.50 pp），并系统检验了 ET-Conformer 能否追平。答案是**在 M=160 下部分、在 M=80 下接近**：默认 $5\times8$、$\alpha=0.02$ 的纯 ET 在受试者 4 上发生训练集都无法拟合的优化崩溃（49.31%），但把有效步长提高到约 0.15（固定 $\alpha$，或 $H=4\times10$ 的可学习 $\alpha$）后，sub04 修复到 72.92%、9 人均值 **73.69%**，与 hybrid 的 73.92% 持平；进一步把记忆槽数从 160 降到 80 后，1200 epoch 达到 **76.39 ± 15.64%**（+3.09 pp，7/9 提升），与 conformer@1000 的 77.31 差 0.92、与 2000-epoch 的 78.16 差 1.77。需要强调，76.39% 仍是单 seed、best-on-test 的结果：sub05 的 seed 1 仅 41.67%，无泄漏验证的绝对值也明显低于 best-on-test，因此该提升的稳健性仍需多 seed、多被试复核。

但这一结果同样是有信息量的。能量景观与吸引子视角把每个现象都对应到了一个可检验的机制：默认步长过小使 ET 近似恒等（读出层承担容量）；可学习步长升到 0.126–0.167 且与准确率相关（r = 0.849），说明步长应随景观条件数自适应；**记忆槽数 M 过大使低维头中的模式互相干扰**，把 M 从 160 降到 80 即可显著提升弱被试；弱被试的失败对应吸引子坍缩/过平滑；autograd 的不稳定对应 Hessian 连乘；深度 6 + ET 的下降对应吸引域错配；并联门控与课程式冻结的失败对应“ET 必须与表示共同适应”。这些机制共同刻画了 ET 的定位：**一个低容量、保守、可解释的能量先验**——只要把步长、头几何与记忆容量调到合适的工作点，它可以在 BCI IV-2a 上逼近 Transformer（差 1.77 pp），而不需要 hybrid 层。

代码、逐被试记录与四份报告均已开源在仓库中，复现命令见附录 A。

### 数据与代码可用性

数据为公开的 BCI Competition IV-2a（`BNCI2014_001`）；代码位于 `src/brain_computer_interface/et/`（`original/` 为官方协议复现，`energy.py`/`dynamics.py`/`conformer.py` 为 ET 核心），逐被试记录与报告位于 `outputs/et/original_bci2a*`，论文图由 `et/make_paper_figures.py` 与 `et/make_paper_figures_3d.py` 生成。


---

## 附录 A：复现命令与代码地图

### A.1 环境

```
Python 3.13, torch 2.6.0+cu124, braindecode 1.8.1, moabb 1.7.2
GPU: NVIDIA A800 80GB PCIe（共享）
```

### A.2 复现 EEG Conformer（官方协议）

```bash
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 \
    --backend braid --epochs 2000 \
    --device cuda --resume --report \
    --output-dir outputs/et/original_bci2a
```

### A.3 纯 ET-Conformer（修复后的 A4 配置）

```bash
python -m brain_computer_interface.et.original.reproduce \
    --subjects 1 2 3 4 5 6 7 8 9 --jobs 3 \
    --backend et-conformer-flat --n-steps 8 --step-size 0.02 --learnable-step \
    --et-heads 4 --et-head-dim 10 --et-memory 160 \
    --lr 2e-4 --grad-clip 0.5 --weight-decay 0.01 \
    --label-smoothing 0.05 --scheduler cosine \
    --update-mode analytic --head-hidden 256 --head-hidden2 32 \
    --epochs 2000 --device cuda --resume --report \
    --output-dir outputs/et/original_bci2a_et_retry
```

旧的固定 $H=5,Y=8$、$\alpha=0.02$ 配置（`outputs/et/original_bci2a_et`）只完成 4 名受试者，
作为“失败配置”的消融保留在 §4.2。

### A.4 最佳 ET 变体（hybrid depth=2 + 可学习步长）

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

### A.5 其它变体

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
# 重建报告（不训练）
python -m brain_computer_interface.et.original.report --input <output-dir>
```

### A.6 代码地图

| 文件 | 作用 |
| --- | --- |
| `et/original/bci2a.py` | 官方预处理：[2,6) s 窗、4–40 Hz 逐试次 Chebyshev II、训练集全局标准化 |
| `et/original/reproduce.py` | 官方训练配方、S&R 增广、ET/混合/并联/课程式、可学习步长、记录与汇总 |
| `et/original/model.py` | 官方逐层复刻（`OfficialConformer`）与混合 ET（`HybridETConformer`） |
| `et/original/report.py` | 逐被试表、学习曲线、`REPORT.md` |
| `et/energy.py` | 注意力能量与 Hopfield 记忆能量及其解析负梯度 |
| `et/dynamics.py` | `T` 步能量下降（autograd / analytic、可学习步长） |
| `et/conformer.py` | 卷积 patch 前端、`FlattenHead`、`ETConformerFlat` |
| `et/layernorm.py` | 标量 `gamma` 的能量 LayerNorm 及其拉格朗日量 |
| `et/make_paper_figures.py` | 生成 2D 图（汇总、步长散点、2D 景观示意、学习曲线） |
| `et/make_paper_figures_3d.py` | 生成 3D 景观、两个 GIF、真实 token 轨迹与能量/方差诊断图（需 GPU 训练 sub01 约 400 epoch） |

---

## 附录 B：逐被试完整结果

| 被试 | Conformer 2000 | Conformer ≤1000 | Conformer ≤500 | 纯 ET（A4, M=160） | 纯 ET（M=80） | Hybrid d2 | Hybrid d6 | Hybrid d2 + 学习 α |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | 88.89 | 87.85 | 87.50 | 87.85 | 88.54 | 88.19 | 82.99 | 87.85 |
| 02 | 57.99 | 56.94 | 55.90 | 55.21 | 53.82 | 54.51 | 54.51 | 52.08 |
| 03 | 92.71 | 92.71 | 91.67 | 91.67 | 90.97 | 88.54 | 89.93 | 91.67 |
| 04 | 79.86 | 78.47 | 77.08 | 72.92 | 77.08 | 74.31 | 74.65 | 76.04 |
| 05 | 53.82 | 53.82 | 51.04 | 47.57 | 55.21 | 40.62 | 47.22 | 46.53 |
| 06 | 63.19 | 61.81 | 58.68 | 56.25 | 60.07 | 56.60 | 50.69 | 60.07 |
| 07 | 93.40 | 92.01 | 88.89 | 84.38 | 90.62 | 84.72 | 84.38 | 86.11 |
| 08 | 85.07 | 83.68 | 82.64 | 84.38 | 85.07 | 81.94 | 79.17 | 82.29 |
| 09 | 88.54 | 88.54 | 87.15 | 82.99 | 86.11 | 82.29 | 81.60 | 82.64 |
| **均值** | **78.16** | **77.31** | **75.62** | **73.69** | **76.39** | **72.42** | **71.68** | **73.92** |
| **标准差** | 15.58 | 15.57 | 15.96 | 16.46 | 15.64 | 17.44 | 16.27 | 16.69 |

说明：所有数字为 seed 0、best-on-test（每 epoch 在 session E 上评估并取最好）。纯 ET（A4, M=160）为 2000 epoch；纯 ET（M=80）为 1200 epoch；旧纯 ET（固定 $H=5\times8$、$\alpha=0.02$）只完成 4 名（70.75），作为消融保留在 §4.2。`—` 表示未运行。

---

## 参考文献

1. Song Y, Zheng Q, Liu B, Gao X. EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 2023, 31: 710–719.
2. Hoover B, Liang Y, Pham B, et al. Energy Transformer. *Advances in Neural Information Processing Systems (NeurIPS)*, 2023. arXiv:2302.07253.
3. Ramsauer H, Schäfl B, Lehner J, et al. Hopfield Networks is All You Need. *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2008.02217.
4. Hopfield J J. Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences*, 1982, 79(8): 2554–2558.
5. Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. *NeurIPS*, 2017.
6. Bai S, Kolter J Z, Koltun V. Deep Equilibrium Models. *NeurIPS*, 2019.
7. LeCun Y, Chopra S, Hadsell R, Ranzato M, Huang F J. A Tutorial on Energy-Based Learning. In *Predicting Structured Data*, MIT Press, 2006.
8. Friston K. The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 2010, 11: 127–138.
9. Scellier B, Bengio Y. Equilibrium Propagation: Bridging the Gap between Energy-Based Models and Backpropagation. *Frontiers in Computational Neuroscience*, 2017, 11: 24.
10. Oono K, Suzuki T. Graph Neural Networks Exponentially Lose Expressive Power for Node Classification. *ICLR*, 2020.
11. Tangermann M, Müller K R, Aertsen A, et al. Review of the BCI Competition IV. *Frontiers in Neuroscience*, 2012, 6: 55.
12. Schirrmeister R T, Springenberg J T, Fiederer L D J, et al. Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 2017, 38(11): 5391–5420.
13. Jayaram V, Barachant A. MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 2018, 15(6): 066011.
14. Gramfort A, Luessi M, Larson E, et al. MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 2013, 7: 267.
15. Chen R T Q, Rubanova Y, Bettencourt J, Duvenaud D. Neural Ordinary Differential Equations. *NeurIPS*, 2018.
