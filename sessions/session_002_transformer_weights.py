import numpy as np

def softmax(x):
    """计算 softmax 函数"""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def scaled_dot_product_attention(q, k, v, mask=None):
    """
    计算缩放点积注意力 (Scaled Dot-Product Attention)
    公式: Softmax(QK^T / sqrt(d_k))V
    """
    d_k = q.shape[-1]
    
    # 1. 计算点积分数 QK^T
    # scores 形状: (n_words, n_words)
    matmul_qk = np.matmul(q, k.T)
    
    # 2. 缩放 (Scaling)
    # 为什么要缩放？防止点积结果过大导致 softmax 梯度消失
    scaled_attention_logits = matmul_qk / np.sqrt(d_k)
    
    # 3. 掩码 (Masking) - 可选，用于 Decoder
    if mask is not None:
        scaled_attention_logits += (mask * -1e9)
        
    # 4. Softmax 得到权重 (Attention Weights)
    attention_weights = softmax(scaled_attention_logits)
    
    # 5. 加权求和得到输出
    output = np.matmul(attention_weights, v)
    
    return output, attention_weights

# --- 模拟实验 ---

# 假设词向量维度 d_k = 4
# 序列包含 3 个词: ["The", "animal", "tired"]
# 每个词的 Query, Key, Value 向量 (简化模拟)
Q = np.array([
    [1, 0, 1, 0],  # The
    [0, 1, 0, 1],  # animal
    [1, 1, 0, 0]   # tired
])

K = Q  # 简化：Key 与 Query 相同
V = np.array([
    [10, 0, 0, 0], # The 的语义信息
    [0, 20, 0, 0], # animal 的语义信息
    [0, 0, 30, 0]  # tired 的语义信息
])

# 执行注意力计算
output, weights = scaled_dot_product_attention(Q, K, V)

print("--- Attention Weights (权重矩阵) ---")
# 每一行代表一个词对全句词的关注程度
print(weights)

print("\n--- Output (注意力后的新表示) ---")
print(output)

# 思考练习:
# 如果我们将向量维度 d_k 增加到 1000，且不进行缩放 (不除以 np.sqrt(1000))，
# 点积结果会发生什么？Softmax 后的权重分布会变得极其“尖锐”还是“平滑”？
