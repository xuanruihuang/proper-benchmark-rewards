# AI 科研系统用过的任务：普查（方案 B）

子会话 openproblems-denoise，12-09。计划见 `notes/openproblems_denoise_icml_plan.md` §8。两部分：(1) AI 科学家 / 智能体类系统（本节，子代理读文献，12-09）；(2) 程序进化类系统（待补）。
分类：V = 分数就是目标量，精确核验；P = 未观测科学量的替代（留出的噪声数据、代理指标、参考资源当伪真值）；L = 对标签或留出实测值的准确率；U = 不明。标 [2nd] 的只读了二手摘要或摘要页；标 [mem] 的来自子代理已有知识，给了链接但本次没重读；其余读过原文或代码。

## 1. AI 科学家 / 智能体类

| # | 系统、论文（年） | 代码 | 任务 / 平台 | 分数怎么算 | 类 | 找到的程序是否公开 |
|---|---|---|---|---|---|---|
| 1 | TusoAI, "Agentic Optimization for Scientific Methods"（ICLR 2026）[arXiv 2509.23986](https://arxiv.org/abs/2509.23986) | [github](https://github.com/Alistair-Turcan/TusoAI) | OP 去噪 | log1p(CP10k) MSE（MCV），报 1−MSE；去掉了 Poisson；在 PBMC 1k 上搜索 | P | 仓库里的 zip（本题已用其 `denoise_tusoai.py`） |
| 2 | TusoAI | 同 | OP 标签投射 | 对作者细胞类型标签的 accuracy / F1 | L | 同 |
| 3 | TusoAI | 同 | OP 批次整合 | graph connectivity、ASW label、ASW batch（基于标签） | L | 同 |
| 4 | TusoAI | 同 | OP 空间可变基因 | scDesign3 模拟基因上二分类准确率 | V（模拟） | 同 |
| 5 | TusoAI | 同 | OP 空间解卷积 | 合成 spot 上比例的 R² | V（模拟） | 同 |
| 6 | TusoAI | 同 | OP 降维可视化 | trustworthiness、距离相关、密度保持（打平） | P | 同 |
| 7 | TusoAI | notebooks | scDRS | 模拟中检出植入基因的功效；真实数据上已知关联数 | V / L | notebooks |
| 8 | TusoAI | notebooks | pgBoost | 精细定位 eQTL 与 ABC 链接的富集 | P | notebooks |
| 9 | TusoAI v2（bioRxiv 2026-12-02）[doi](https://doi.org/10.64898/2026.12.01.770660) [2nd] | ? | 9 个单细胞/空间任务等 | 未读（bioRxiv 403） | U | U |
| 10 | Analogical Reasoning, Shen–Druckmann–Zou（NeurIPS 2026）[arXiv 2605.11258](https://arxiv.org/abs/2605.11258) | [ar_science](https://github.com/andrew7shen/ar_science) | OP v1 细胞通讯 ligand–target | 梯形 AUPRC 与变换后 OR，对细胞因子活性推出的二值"真值"；0.248；随机 0.241、常数 0.602（本仓库探针）；代码第 316 行读 `ccc_target` | P | 是 |
| 11 | 同 | 同 | PerturBench Srivatsan20 | PCA 空间 MMD、cosine logFC、RMSE，对留出实测细胞 | P/L | 是 |
| 12 | 同 | ? | 小鼠脑区相互作用 | 与原文耦合信号的 Spearman | P | ? |
| 13 | 同 | ? | OligoGym | 对实测性质的 ΔPearson | L | ? |
| 14 | SIA（2026）[arXiv 2605.27276](https://arxiv.org/abs/2605.27276) | 无 | 单细胞去噪（胰腺） | "mse_norm"，公式未给 | P/U | 否 |
| 15 | CytoCoScientist（2026-11-27）[arXiv 2611.37495](https://arxiv.org/abs/2611.37495) [2nd] | 无 | OP 去噪，3 个组织 | MSE，比 MAGIC 低 4.7% | P | 否 |
| 16 | 同 | 无 | TCGA-LUAD 生存 | C-index | V（观测结局） | 否 |
| 17 | CURIO [arXiv 2610.04851](https://arxiv.org/abs/2610.04851) | [github](https://github.com/ft2023/CURIO) | OP v1 去噪（TTT 协议） | 平台 MSE 为奖励、Poisson 为门槛 | P | 框架有，最终程序无 |
| 18 | Google ERA（Nature 2026）[arXiv 2509.06503](https://arxiv.org/abs/2509.06503) | [github](https://github.com/google-research/era) | OP v2.0.0 批次整合 | 13 个指标按对照缩放截断后平均 | L+P | 是（notebook，OP PR #84） |
| 19 | ERA | 同 | CDC COVID 住院预测 | 对之后公布的入院数的 WIS | V | 部分 |
| 20 | ERA | 同 | ZAPBench | 对留出记录的 MAE | L | 部分 |
| 21 | ERA | 同 | DLRSD 分割、GIFT-Eval、数值积分 | mIoU / MASE / 对精确积分的误差 | L / V / V | 部分 |
| 22 | CellForge [arXiv 2508.02276](https://arxiv.org/abs/2508.02276) | [github](https://github.com/gersteinlab/CellForge) | 扰动响应，6 个数据集 | 对留出实测谱的 MSE/PCC/R²；另有 LLM 评委 | P/L | 部分 |
| 23 | CellAgent（ICLR 2026）[arXiv 2407.09811](https://arxiv.org/abs/2407.09811) [2nd] | 网页 | 注释、空间插补、用时 | 标签；留出基因；时间 | L / P / V | 否 |
| 24 | scAgent [arXiv 2504.04698](https://arxiv.org/abs/2504.04698) [2nd] | 未找到 | 细胞类型注释 | 对作者标签的准确率 | L | 否 |
| 25 | BioDiscoveryAgent（ICLR 2025）[arXiv 2405.17631](https://arxiv.org/abs/2405.17631) | [github](https://github.com/snap-stanford/BioDiscoveryAgent) | 选择扰动基因，6 个 CRISPR 筛选 | 命中基因比例 | L | 代理代码 |
| 26 | Biomni [bioRxiv](https://doi.org/10.1101/2025.05.30.656746) | [github](https://github.com/snap-stanford/Biomni) | LAB-Bench 等 | 问答准确率 | L | 不适用 |
| 27 | BioML-bench [bioRxiv](https://doi.org/10.1101/2025.09.01.673319) | [github](https://github.com/science-machine/biomlbench) | 5 个 OP 任务 + Kaggle/Polaris/ProteinGym | 仓库内评分器 | L/P | 不适用 |
| 28 | AutoScientists [arXiv 2605.28655](https://arxiv.org/abs/2605.28655) | 无 | BioML-bench；ProteinGym | 百分位；对 DMS 的 Spearman | L | 否 |
| 29 | Praxist-RA → VenusCell [arXiv 2611.37759](https://arxiv.org/abs/2611.37759) | 无 | Virtual Cell Challenge 2026 | 官方评分器，留出扰动 | P/L | 否 |
| 30 | InternAgent / NovelSeek [arXiv 2505.16938](https://arxiv.org/abs/2505.16938) | [github](https://github.com/InternScience/SageAgent) | 反应产率、增强子活性、Perturb-seq DE、MD17 力、潮流计算 | 留出实测（L）；DFT 与求解器输出（V） | L / P / V | 称已公开（未核实） |
| — | Google AI co-scientist [arXiv 2502.18864](https://arxiv.org/abs/2502.18864) | 无 | 药物再利用、肝纤维化、cf-PICI | 湿实验与专家评分，不是数据算出的分数 | U | 否 |
| — | Sakana AI Scientist v1/v2 | 有 | 只做 ML 题 | LLM 审稿分 | P | 是 |
| — | Agent Laboratory、AIDE/MLE-bench [mem] | 有 | ML 研究；Kaggle | 人评；私榜指标 | U / L | 日志 |
| — | AIRS-Bench [2602.06855](https://arxiv.org/abs/2602.06855) | 有 | 含 QM9、ZINC | 科学任务未超 SOTA | V | — |
| — | Kosmos、Robin、Virtual Lab、Popper、CellVoyager [mem] | 各异 | 专家判断、湿实验 | 不是对人类方法的基准分数 | U | — |

同一去噪目标上的非智能体系统：TTT-Discover（程序公开）、OpenEvolve、EvoDuet、SimpleTES、Aster；ThetaEvolve 的去噪结果未核实。

## 2. Open Problems 任务与 AI 发现的使用

| 任务（版本） | 真值来源 / 类 | AI 发现用过的 |
|---|---|---|
| 去噪（v1、v2 指标相同） | MCV 留出分子，P | TusoAI、SIA(?)、CytoCoScientist、CURIO、TTT-Discover、OpenEvolve、EvoDuet、SimpleTES、Aster |
| 批次整合 | 标签，L/P | ERA（v2.0.0）、The Station（v2.0.0）、Idea Search（v2.0.0）、TusoAI |
| 标签投射 | L | TusoAI、BioML-bench 代理 |
| 降维 | P | TusoAI |
| 空间解卷积 | 模拟 spot，V（模拟） | TusoAI |
| 空间可变基因 | scDesign3，V（模拟） | TusoAI、BioML-bench |
| 细胞通讯 ligand–target | 推断的细胞因子活性，P | 2605.11258；BioML-bench（只用 OR） |
| 预测模态 | 实测 ADT/ATAC，L | BioML-bench |
| 扰动预测 | 实测 DE 统计量，P/L | BioML-bench |
| 其余（模态匹配、调控效应、GRN 等） | 多为 P | 未见 |

## 3. 未完成

- TusoAI v2 的 9 个单细胞任务与指标没读到（bioRxiv 403）。
- CytoCoScientist 只读了摘要；BioML-bench 的逐任务人机对比没读到。

## 4. 程序进化类系统（子代理读文献，12-09）

约 40 个系统、约 400 个（系统，任务）对，来源 37 篇。**绝大多数是 V 类**：数学构造的界（AlphaEvolve 题库、Tao 等 67 题、Ramsey、矩阵乘法秩）、带正确性测试的运行时间（GPU 内核、AlgoTune、KernelBench）、AtCoder 启发式（公开测试搜索、私有测试报告）、组合优化实例集。这些任务分数就是目标量，不在本文问题之内（但 V 类也出过评估器被利用：AlphaEvolve 题库论文报告过验证器漏洞，ThetaEvolve 修正过第三自相关的评估器，AI CUDA Engineer 撤回）。

**P 类（替代型奖励）逐一列出**（来源链接见子代理报告原文，已核对的读过摘要页或正文）：

| 任务 | 用过的系统 | 分数 | 真值是什么 |
|---|---|---|---|
| OP 单细胞去噪 | TTT-Discover [2601.16175](https://arxiv.org/abs/2601.16175)、SimpleTES [2604.19341](https://arxiv.org/abs/2604.19341)、Aster [2602.07040](https://arxiv.org/abs/2602.07040)、EvoDuet [2609.40340](https://arxiv.org/abs/2609.40340)、OpenEvolve（TTT 的基线）、EFT/Finch [2606.29082](https://huggingface.co/papers/2606.29082)、TusoAI、CURIO、CytoCoScientist、SIA | MCV 留出分子上的 log-MSE（+ Poisson 门槛） | 未观测的真实表达 |
| OP 批次整合 v2 | ERA [2509.06503](https://arxiv.org/abs/2509.06503)、The Station [2511.06309](https://arxiv.org/abs/2511.06309)、Idea Search [2608.08958](https://arxiv.org/abs/2608.08958)、TusoAI | 13 个指标按对照缩放后平均（标签类 + 批次混合类） | 未定义的"理想整合" |
| OP 细胞通讯 v1 | 2605.11258 | 梯形 AUPRC、变换 OR，对推断的细胞因子活性 | 未观测的通讯 |
| 扰动预测 | HarmonyCell [2603.01396](https://arxiv.org/abs/2603.01396)、CellForge、2605.11258（PerturBench）、InternAgent | ΔPCC、RMSE、MMD、cos logFC，对留出实测 | 留出的实测谱（带噪） |
| ZAPBench | ERA、SimpleTES、Aster | 留出记录上的 MAE | 未来的实测活动 |
| COVID 住院预测 | ERA | WIS，对之后公布的数 | 之后公布的数 |
| GIFT-Eval | ERA | MASE | 未来值 |
| 标度律发现（SLDBench） | SLDAgent [2507.21184](https://arxiv.org/abs/2507.21184)、SimpleTES、EvoDuet、OpenEvolve | 留出外推点上的 R² | 留出的实测点 |
| 符号回归（LLM-SRBench） | OpenEvolve、EvoDiverse、LLM-SR、EFT | 训练集 MSE 搜索，ID/OOD NMSE 报告 | 生成数据的真实方程 |
| 认知模型 | CogFunSearch | 留出行为数据的归一化似然 | 真实认知机制 |
| 模拟器定义的目标 | AlphaEvolve Borg、ADRS、SimpleTES 轨道设计、MadEvolve、PhyNex | 模拟器输出 | 模拟器之外的真实系统 |
| 学到的替代模型 | EvoDiverse（PMO/TDC 预言机）、LLEMA、EvoDuet（OLYMPUS、Summit） | 替代模型预测 | 真实测量 |
| 小尺度代理 | ShinkaEvolve MoE 损失 | 小模型上的损失 | 大模型上的质量 |
| LLM/VLM 评委 | GEPA 图像生成、AI Scientist | 评委打分 | 无客观真值 |
| pgBoost 链接 | TusoAI | 金标准集中的富集 | 真实调控链接 |

## 5. 读者要的那一列：这个分数在真值处最优吗

P 类不是一回事，要分三种看：
1. **分数在真值处最优（恰当评分规则）**：留出数据就是目标本身（或其无偏带噪观测），评分是恰当规则——WIS（分位数恰当）、MAE/MASE（条件中位数）、留出 MSE/R²/NMSE（条件均值）、对数似然、核 MMD。这类任务上，平均意义下真实答案得分最高；风险在别处（泄漏、按测试集选择、方差），不在本文问题之内。
2. **真值在分数之外（模拟器、替代模型、小尺度代理、LLM 评委）**：分数在其自身定义下就是目标，问题是模拟到现实的差距——另一类失效，不计入本文。
3. **平台构造了一个伪目标，评分规则对真值不恰当或未经证明**：去噪（命题 1：不恰当）、细胞通讯（伪真值加梯形 AUPRC，常数最优）、批次整合（满分由标签嵌入取得；真值已知的半合成数据上，组成不同时过度校正的输出得分高于真值）、pgBoost 富集（未经证明）。**AI 发现在单细胞上的增益主张，几乎都落在这一种里。**

这一列是普查给读者的结论：哪些任务上的 AI 进展可以按"分数在真值处最优"来信，哪些不能。第 3 种逐个做经验检查（预注册补充四）。

## 6. 逐任务的分析性归类（附录用；预注册补充四"分析部分"）

每行写：观测与真值的关系（噪声模型）→ 该评分在平均意义下被什么输出最小化（或最大化）→ 归类与依据。"真值"指任务想要的那个未观测量。

| 任务 | 噪声模型 | 评分的最优输出 | 归类 | 依据 |
|---|---|---|---|---|
| ZAPBench（留出记录 MAE） | 未来实测活动 = 真实活动 + 测量噪声 | 条件中位数 | 1 | MAE 对中位数恰当（Gneiting 2011, JASA 106:746）；噪声对称时中位数 = 均值 |
| COVID 住院（WIS） | 之后公布的数就是目标量 | 真实预测分布的分位数 | 1 | WIS 是分位数评分的加权和，恰当（Bracher et al. 2021, PLoS Comput Biol 17:e1008618） |
| GIFT-Eval（MASE；另报 CRPS） | 未来值就是目标量 | 条件中位数（MASE）；真实分布（CRPS） | 1 | MASE 是按常数缩放的 MAE；CRPS 严格恰当 |
| 标度律发现 SLDBench（留出外推点 R²） | 留出点 = 真实律 + 零均值噪声 | 条件均值 | 1 | R² 是按常数缩放的 MSE；风险在外推区间的选择，不在评分 |
| 符号回归 LLM-SRBench（ID/OOD NMSE） | 数据由真实方程加零均值噪声生成 | 真实方程（在 MSE 意义下） | 1 | 同上；搜索时用训练 MSE 有过拟合风险，报告用留出 NMSE |
| 认知模型 CogFunSearch（留出归一化似然） | 留出行为是真实机制的样本 | 真实的选择概率 | 1 | 对数似然严格恰当 |
| 扰动预测：RMSE、MMD | 留出细胞是真实扰动分布的样本 | 真实均值（RMSE）；真实分布（特征核 MMD） | 1 | MSE 对均值恰当；特征核下 MMD 为零当且仅当分布相同（Gretton et al. 2012, JMLR 13:723） |
| 扰动预测：ΔPCC、cos logFC | 同上，但比较的是相对共同对照的变化量 | 仿射意义下的真实变化量（基因数大时近似） | 未定 | 相关类指标对尺度不敏感；小样本时对照噪声被两边共享，是否仍在真值处最优没有一般结论，不硬归 |
| 模拟器目标（Borg、ADRS、轨道、MadEvolve、PhyNex） | 分数就是模拟器输出 | 模拟器的最优 | 2 | 模拟到现实的差距，另一类失效 |
| 替代模型（PMO/TDC 预言机、LLEMA、OLYMPUS、Summit） | 分数是学到的模型的预测 | 替代模型的最优（常在其训练分布外） | 2 | 同上；对抗性外推的问题有专门文献 |
| 小尺度代理（ShinkaEvolve MoE） | 小模型上的损失 | 小尺度最优 | 2 | 尺度迁移问题 |
| LLM/VLM 评委（GEPA 图像、AI Scientist） | 无客观真值 | 评委偏好 | 2 | 不计入 |
| **OP 去噪** | 观测计数 = 真实表达的 Poisson/二项抽样；MCV 把分子二项拆开 | 平台指标（不做深度缩放的 log1p(CP10k) MSE）的最优是压缩过的表达，不是真值 | **3，可证明不恰当** | 本文命题 1；U1、U2 在真值处最优（命题 2） |
| **OP 细胞通讯 v1** | 伪真值 = 推断的细胞因子活性；指标是梯形 AUPRC | 常数分数（全部并列）得分高于全部方法 | **3，可证明不恰当** | 梯形插值在并列时给常数打高分；11-30 探针，复现见预注册补充四 |
| **OP 批次整合 v2** | 无真值定义；评分 = 13 个指标按对照缩放后的平均 | 上界由只含细胞类型标签的嵌入取得（平台自己的 embed_cell_types 对照）；半合成检验（真值已知）：批次组成不同时，过度校正的输出（The Station 的方法、scVI、真值换批次平衡图）得分高于真值 | **3，不在真值处最优**（分析 + 半合成检验，预注册补充五：36 个数据集中 35 个真值不排第一） | 批次类指标（PCR、iLISI）把组成差异造成的批次相关方差当作残余批次效应；向簇中心压缩反而降分，机制是过度校正，不是压缩 |
| pgBoost 链接（金标准富集） | 金标准集不完整，偏向研究多的基因 | 未知 | 3，未经证明 | 没有能核查的真值，不做检查 |

**读法**：第 1 种任务上报告的 AI 进展，不受本文问题影响；第 2 种的风险不在本文范围；第 3 种是本文的对象，其中去噪与细胞通讯可以证明分数不在真值处最优，批次整合在分析上也不在真值处最优（满分由一个丢掉全部类内结构的标签嵌入取得）；半合成检验进一步表明，不读标签的过度校正输出也能胜过真值，The Station 相对 ComBat 的增益在 12 个配置中的 9 个里伴随离真值更远。
