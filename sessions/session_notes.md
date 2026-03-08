# Session Notes - 2026-02-28

## 会话概览
- **日期**: 2026-02-28
- **主要内容**: Transformer 架构深度解析 & Decoder-Only 核心原理
- **学生初始理解**: 准确识别了 RNN 的信息冗余问题（“眉毛胡子一把抓”），理解了 Transformer 的并行优势。

## 解释的概念
1. **Self-Attention (自注意力)**:
   - **Q (Query)**: 我要找什么？
   - **K (Key)**: 我有什么？
   - **V (Value)**: 我具体代表什么语义？
   - **计算公式**: $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
2. **Scaled Dot-Product (缩放点积)**: 解释了方差随维度增加导致 Softmax 饱和与梯度消失的问题，引入 $\sqrt{d_k}$ 缩放。
3. **Multi-Head Attention (多头注意力)**: 并行学习不同子空间的特征（语法、指代、逻辑等）。
4. **Positional Encoding (位置编码)**: 为无序的注意力机制注入绝对/相对位置信息。
5. **Encoder vs Decoder**: Decoder-Only 架构（GPT 核心）与 Masking（掩码）机制。

## 实现的代码模式
- [session_002_transformer_weights.py](../sessions/session_002_transformer_weights.py): 模拟了缩放点积注意力的矩阵计算过程。

## 掌握的主题 (信心水平)
- [x] Q/K/V 匹配逻辑 (高)
- [x] 缩放 (Scaling) 的必要性 (高)
- [x] 多头注意力的直觉理解 (高)
- [x] 位置编码的必要性 (中)

## 下一步计划
- 进入 **3.1.3 Decoder-Only 架构与 GPT**，详细探讨接话茬的“幻觉”与“生成策略”。
- 准备进入 **第二章：Agent 基础**。
