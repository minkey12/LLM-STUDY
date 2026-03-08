# LLM-Dev-Study 学习进度追踪

**开始日期**: 2026-02-27  
**当前目标**: 第四章 - 智能体经典范式构建  

---

## 第四章：智能体经典范式构建 (进行中 🟡)

### 4.1 环境准备与基础工具定义

**掌握情况**: 🟢 已完全掌握  

- [x] 安装依赖 (openai, python-dotenv, serpapi)
- [x] 配置 .env 环境
- [x] 封装 HelloAgentsLLM 客户端类 (Streaming support)

### 4.2 ReAct (Reason + Act)

**掌握情况**: 🟢 已完全掌握  

- [x] ReAct 工作流程 (Thought -> Action -> Observation 循环)
- [x] 网页搜索工具实现 (SerpApi)
- [x] ToolExecutor 工具管理器实现
- [x] ReActAgent 提示词模板设计与核心循环实现

### 4.3 Plan-and-Solve

**掌握情况**: 🟢 已完全掌握  

- [x] “先谋后动” 两阶段工作流 (Planning -> Solving)
- [x] Planner 规划器实现 (Python list format output)
- [x] Executor 执行器实现 (State management/History injections)
- [x] PlanAndSolveAgent 协调者模式封装

### 4.4 Reflection (自我反思与迭代)

**掌握情况**: 🟢 已完全掌握  

- [x] 执行 -> 反思 -> 优化 (Execution-Reflection-Refinement) 循环
- [x] Memory “短期记忆”模块设计 (轨迹序列化)
- [x] ReflectionAgent 多角色提示词设计 (程序员 vs 评审员)
- [x] 迭代收敛判断 (识别“无需改进”终止符)

---

## 第三章：大语言模型基础

### 3.1 语言模型与 Transformer 架构

#### ✅ 3.1.1 从 N-gram 到 RNN

**掌握情况**: 🟢 已完全掌握  

**核心概念**:
- [x] 链式法则：$P(S)=\prod_{i=1}^{m} P(w_i \mid w_1,\dots,w_{i-1})$
- [x] 马尔可夫假设与 Bigram 模型  
- [x] 最大似然估计：$P(w_i \mid w_{i-1})=\frac{\text{Count}(w_{i-1},w_i)}{\text{Count}(w_{i-1})}$
- [x] 手工计算 Bigram 概率与 Python (split/zip/Counter)

**Bigram 实践**:
- [x] 用迷你语料库计算 $P(S)$ ≈ 0.167
- [x] 理解扩展语料后：$P(\text{learns}|\text{agent}) = 1/3$ (频率分散)

**N-gram 缺陷与解决方案** ✅:
- [x] **缺陷 1-稀疏性**: 未见词对→P=0，无法泛化
- [x] **缺陷 2-泛化差**: 无法理解"agent"与"robot"的语义相似
- [x] **解决**: 词向量(Word Embedding)→连续向量空间
- [x] **余弦相似度**: 衡量词义关系，实现语义泛化

**RNN/LSTM 的突破** ✅:
- [x] **问题 3**: 固定窗口→需要无限长记忆
- [x] **RNN**: 隐藏状态 $h_t = f(w_t, h_{t-1})$ 动态累积上下文
- [x] **问题 4**: 梯度消失（长序列反向传播）
- [x] **LSTM**: 细胞状态 + 三扇门(遗忘/输入/输出)避免梯度衰减
- [x] **局限**: 串行处理→无法充分并行

**转向 Transformer** ✅:
- [x] 核心转折：抛弃循环→注意力全局互动→完全并行

---

### 3.1.2 Transformer 架构解析

**掌握情况**: � 已完全掌握  

**核心概念**:
- [x] **Self-Attention**: Q/K/V 矩阵的“相亲匹配”逻辑
- [x] **Scaling**: 为什么除以 $\sqrt{d_k}$（防止 Softmax 饱和与梯度消失）
- [x] **Multi-Head**: 多路并行关注不同语义维度 (语法/指代/逻辑)
- [x] **Positional Encoding**: 正余弦位置编码为并行模型注入时序信息
- [x] **Masking (掩码)**: Decoder 防止“偷看未来”的核心机制

---

### 3.1.3 Decoder-Only 架构 (GPT)

**掌握情况**: � 已完全掌握  

**核心概念**:
- [x] **GPT 演进**: 为什么丢掉 Encoder (Next Token Prediction 的力量)
- [x] **Autoregressive**: 自回归生成的“单向性”
- [x] **Decoding Strategy**: 
    - [x] **Temperature**: 调高 = 随机/放飞，调低 = 严谨/稳健
    - [x] **Top-p (Nucleus Sampling)**: 动态概率核过滤，平衡多样性与准确性

---

## 第二章：Agent 基础（进行中 🟡）

### 2.1 Agent 的定义与组成

**掌握情况**: 🟡 进行中  

- [ ] 感知 (Perception)、大脑 (Brain)、行动 (Action)
- [ ] ReAct 模式原理 (Reason + Act)
- [ ] 实现一个最小化 Agent (无框架)

---

## Session 记录

**[2026-02-27] Session 1: LLM 基础入门 (Bigram → RNN/LSTM)**
- ✅ 语言模型定义与链式法则
- ✅ Bigram 模型的手工计算与 Python 实现
- ✅ N-gram 的稀疏性与泛化问题理解
- ✅ 词向量(embeddings)的语义表示
- ✅ RNN/LSTM 的动态记忆与梯度问题
- ✅ Transformer 的并行革新认识
- 📝 进度：完成"从 N-gram 到 RNN"的全景学习

---

## 学习笔记

### 核心进阶认知
1. **从离散到连续**: Bigram(离散计数) → 词向量(连续语义空间)
2. **从固定到动态**: 固定窗口 → RNN 动态记忆(h_t = f(w_t, h_{t-1}))
3. **从串行到并行**: RNN 串行处理 → Transformer 并行注意力机制
4. **语义泛化**: 模型能推理未见词组(如"robot learns")，因为 robot ≈ agent

### Python 关键知识
- `split()`: 按空格切割字符串为词列表
- `zip(tokens, tokens[1:])`: 配对相邻元素生成 bigrams
- `Counter(bigrams)`: 统计每个 bigram 的出现频率

### 数学核心
- **链式法则**: $P(S)=\prod P(w_i \mid w_1,\dots,w_{i-1})$
- **马尔可夫假设**: $P(w_i | \text{history}) ≈ P(w_i | w_{i-1})$
- **最大似然估计**: $P(w_i|w_{i-1})=\frac{\text{Count}(w_{i-1},w_i)}{\text{Count}(w_{i-1})}$
- **余弦相似度**: $\cos(\theta) = \frac{\vec{a} \cdot \vec{b}}{|\vec{a}||\vec{b}|}$

### 待深入
- [ ] Transformer 自注意力(Self-Attention)的 Q/K/V 矩阵计算
- [ ] 多头注意力(Multi-Head Attention)的并行机制
- [ ] 位置编码(Positional Encoding)的正弦/余弦公式

---

## 参考资源
- [Datawhale Hello Agents CH3](https://github.com/datawhalechina/hello-agents/blob/main/docs/chapter3/)
- [本地项目代码](../sessions/)
- 教学模式：概念先行 ✓ 代码次之 ✓ 问题驱动学习 ✓
