# Session 001: Bigram 到 RNN/LSTM 的演进

**日期**: 2026-02-27  
**时长**: ~1 小时  
**主题**: LLM 基础 - 语言模型的演变史（第三章 3.1.1）  

---

## 学习流程

### Part 1: Bigram 语言模型

#### 概念引入
- **目标**: 计算一句话出现的概率
- **链式法则**: $P(S)=P(w_1) \cdot P(w_2|w_1) \cdot P(w_3|w_1,w_2) \cdots$
- **问题**: 条件概率 $P(w_3|w_1,w_2)$ 难以估计（数据稀疏）
- **解决**: **马尔可夫假设** - 只看最近 n-1 个词

#### Bigram = 只看前一个词
$$P(w_i|w_1,\dots,w_{i-1}) ≈ P(w_i|w_{i-1})$$

#### 最大似然估计
$$P(w_i|w_{i-1}) = \frac{\text{Count}(w_{i-1},w_i)}{\text{Count}(w_{i-1})}$$

#### 手工计算示例
**语料库**: `datawhale agent learns datawhale agent works`

| 步骤 | 计算 | 结果 |
|------|------|------|
| 1. $P(\text{datawhale})$ | $\frac{2}{6}$ | 0.333 |
| 2. $P(\text{agent}\|\text{datawhale})$ | $\frac{2}{2}$ | 1.000 |
| 3. $P(\text{learns}\|\text{agent})$ | $\frac{1}{2}$ | 0.500 |
| **Final**: $P(S)$ | $0.333 \times 1.0 \times 0.5$ | **≈ 0.167** |

#### Python 实现（学员亲自编写）
```python
from collections import Counter

corpus = "datawhale agent learns datawhale agent works"
tokens = corpus.split()

# 生成 bigrams
bigrams = list(zip(tokens, tokens[1:]))
bigram_counts = Counter(bigrams)
token_counts = Counter(tokens)

# 计算条件概率
def bigram_prob(prev, curr):
    return bigram_counts[(prev, curr)] / token_counts[prev]

# 整句概率
p = (token_counts["datawhale"] / len(tokens)) \
    * bigram_prob("datawhale", "agent") \
    * bigram_prob("agent", "learns")
```

#### 疑难解答
**Q**: Python 中 `split()` 和 `zip()` 的作用？  
**A**: 
- `"a b c".split()` → `["a", "b", "c"]` (按空格切割)
- `zip([a,b,c], [b,c])` → `[(a,b), (b,c)]` (相邻配对)

#### 验证学习：频率变化
**情景**: 扩展语料 → `...datawhale agent learns/works/plays`  
**问题**: $P(\text{learns}|\text{agent})$ 变成什么？  
**答案**: $\frac{1}{3}$ (因为 agent 后面有 3 种等频词，各占 1 份)  
**理解**: Bigram 是纯频率统计，数据增多→词分布分散

---

### Part 2: N-gram 的死路

#### 缺陷 1: 稀疏性（Sparsity）
- **问题**: 训练数据中没有的词对，概率为 0
- **例子**: 语料无 `"robot learns"` → $P(\text{learns}|\text{robot}) = 0$ ❌
- **影响**: 模型对新组合无法泛化

#### 缺陷 2: 泛化差（Poor Generalization）
- **问题**: 无法理解词之间的语义相似性
- **例子**: 即使学过 `"agent learns"`，也无法推理 `"robot learns"`
- **原因**: 词被当成孤立离散符号，靠死板计数

#### 为什么会这样？
Bigram（乃至整个 N-gram）的本质：**离散计数**，没有词的语义表示

---

### Part 3: 词向量（Word Embedding）的救赎

#### 核心思想
不把词当符号，而当**向量** → 可以衡量相似度！

#### 词向量的例子
```python
import numpy as np

embeddings = {
    "agent": np.array([0.8, 0.7]),
    "robot": np.array([0.85, 0.72]),  # ← 很接近！
    "learns": np.array([0.3, 0.9]),
    "sleeps": np.array([0.2, 0.85]),  # ← learns 的语义邻居
}
```

#### 余弦相似度
$$\text{sim}(\vec{a}, \vec{b}) = \frac{\vec{a} \cdot \vec{b}}{|\vec{a}| |\vec{b}|}$$

- 值域: [-1, 1]
- = 1: 完全相同
- ≈ 0.99: agent 和 robot 的关系
- = 0: 正交（无关）
- = -1: 完全相反

#### 泛化的魔力
```
模型学到: P(learns | agent) 很高
词向量告诉模型: robot ≈ agent (余弦相似度 ≈ 0.99)
推理结果: P(learns | robot) 也应该很高！ ✓
```

**即使训练数据中没见过这个组合，模型也能推理出来！**

---

### Part 4: RNN - 动态记忆的出现

#### 问题 3：固定窗口的新局限
- **N-gram 和早期神经网络**: 上下文窗口固定（看前 n 个词）
- **实际需求**: 句子很长，早期信息不能丢
- **例子**: "谍报员在 CIA 工作了 20 年，他的...名誉..."  
  → "谍报员"和后面"名誉"隔了很多词，固定窗口无法连接

#### RNN 的回答：维护一个"记忆"（隐藏状态）

```
时间步 t=1: 读入 w₁ + 初始记忆(零向量) → 产生新记忆 h₁
时间步 t=2: 读入 w₂ + 旧记忆 h₁       → 产生新记忆 h₂  
时间步 t=3: 读入 w₃ + 旧记忆 h₂       → 产生新记忆 h₃
...
时间步 t=100: 读入 w₁₀₀ + 旧记忆 h₉₉  → 产生 h₁₀₀

关键: h_t = f(w_t, h_{t-1})
```

**魔力**: 最早的 w₁ 信息（通过层层传递）可以影响 h₁₀₀！

#### 伪代码直觉
```python
# RNN 伪代码
hidden_state = np.zeros(hidden_dim)  # 初始记忆

for word in sentence:
    embed = embedding[word]  # 当前词的向量
    # 新记忆 = 激活函数(旧记忆的影响 + 当前输入)
    hidden_state = tanh(W_hidden @ hidden_state + W_input @ embed)
```

---

### Part 5: LSTM - 梯度消失的克星

#### 问题 4：梯度消失（Vanishing Gradient）
反向传播时，梯度从句末往回，经过层层乘法：

$$\text{梯度}_{\text{早期}} = \text{梯度}_{\text{末}} \times W \times W \times \cdots \times W \quad (\text{多次连乘})$$

如果 $|W| < 1$，梯度趋向 0 → 模型无法学到早期词的影响 ❌

#### LSTM 的解决：细胞状态 + 门控机制

**三扇门**:
1. **遗忘门** (Forget Gate): 决定丢弃哪些旧信息
2. **输入门** (Input Gate): 决定存入哪些新信息
3. **输出门** (Output Gate): 决定输出哪些信息

#### 直觉例子
```
句子: "The bank officer who worked for 20 years...was respected"

t=1:  "The"       → 遗忘门=0.9, 输入门=0.8 → 记住"要找主角"
t=2:  "bank"      → 遗忘门=1.0, 输入门=0.9 → 更新"officer"
t=3-20: (长背景)  → 遗忘门=1.0  → 保持"officer"信息不衰减 ✓
t=21: "was"       → 遗忘门打开, 输入门激活
最后: 连接到"was respected" → 输出门返回 "officer" 的相关信息！
```

**关键**: 通过选择性地"打开""关闭"信息通道，避免梯度消失！

#### RNN/LSTM 的局限
- ✅ 解决了固定窗口和梯度消失
- ❌ 仍然是**串行处理** (t=1 → t=2 → t=3 → ...)
- ❌ 无法充分利用现代 GPU 的**并行计算**能力

---

### Part 6: Transformer 的并行革命

#### 核心转折：为什么抛弃循环？

**RNN 的本质问题**:
```
时间步 t 的计算必须等待时间步 t-1 完成
→ 即使有 100 个 GPU，也只能用 1 个（其他 99 个闲置）
→ 处理长序列非常慢
```

**Transformer 的大胆想法**:
```
为什么不让每个词直接"看到"所有其他词？
→ 用"注意力"衡量关联性，而不是靠循环传递信息
→ 所有位置可以并行计算
→ 速度提升 100 倍！
```

#### Transformer 的核心机制（预告）
- **自注意力(Self-Attention)**: 每个词对句子中所有词的"关注度"
- **多头注意力(Multi-Head)**: 多种关联维度并行捕捉
- **完全并行**: 所有位置同时计算

**下一课内容**: 详解自注意力的 Q/K/V 矩阵运算

---

## 关键收获

| 阶段 | 方法 | 优势 | 缺陷 |
|------|------|------|------|
| **N-gram** | 频率计数 | 简单高效 | 稀疏、无泛化 |
| **词向量** | 连续向量 | 语义相似 | 仍需窗口 |
| **RNN** | 动态记忆 | 无限上下文 | 串行慢、梯度消失 |
| **LSTM** | 细胞状态+门 | 避免梯度消失 | 仍串行，加速困难 |
| **Transformer** | 自注意力 | 完全并行 | 计算复杂，需更多数据 |

---

## 学习检查清单

- [x] 理解链式法则与马尔可夫假设
- [x] 手工计算 Bigram 概率
- [x] 为什么语料变多后频率会变化
- [x] N-gram 的两个致命缺陷
- [x] 词向量如何实现语义泛化
- [x] RNN 隐藏状态的动态机制
- [x] 梯度消失问题与 LSTM 的解决
- [x] 为什么 Transformer 要抛弃循环

---

## 下一步计划

1. **深入 Transformer**
   - 自注意力机制的数学细节（Q/K/V 矩阵）
   - 多头注意力的并行运作
   - 位置编码(Positional Encoding)

2. **Decoder-Only 架构**
   - 为什么 GPT 只用解码器
   - 掩码自注意力(Masked Self-Attention)
   - 自回归生成(Autoregressive Generation)

3. **提示工程与分词**
   - 采样参数(Temperature, Top-k, Top-p)
   - Zero-shot vs Few-shot vs Chain-of-Thought
   - BPE 分词算法

---

## 参考资源
- 📖 [Datawhale CH3 - 从 N-gram 到 RNN](https://github.com/datawhalechina/hello-agents/blob/main/docs/chapter3/%E7%AC%AC%E4%B8%89%E7%AB%A0%20%E5%A4%A7%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80.md)
- 🎓 教学方法：概念优先 → 代码其次 → 问题检验
