import numpy as np


def attention_blocked(Q, K, V, block_size):
    N, d = K.shape

    # 初始化分数表, 全局最大值和缩放因子
    scores = np.empty(N, dtype=np.float32)
    max_score = np.float32(-np.inf)
    scale = np.sqrt(np.float32(d))

    # 逐块计算缩放点积 更新全局最大值
    for start in range(0, N, block_size):
        end = min(start + block_size, N)

        K_block = K[start:end].astype(np.float32)
        block_scores = (Q @ K_block.T) / scale # 计算当前块的缩放点积, 长度为 32
        scores[start:end] = block_scores # 保存当前块的分数

        block_max = np.max(block_scores) # 求当前块的最大值
        max_score = max(max_score, block_max) # 更新全局最大值


    # 初始化累加器
    sum_exp = np.float32(0)
    weighted_sum = np.zeros(d, dtype=np.float32)

    # 逐块累加指数和与加权向量
    for start in range(0, N, block_size):
        end = min(start + block_size, N)

        block_scores = scores[start:end]
        V_block = V[start:end].astype(np.float32)

        exp_block = np.exp(block_scores - max_score) # 计算当前块的指数
        sum_exp = sum_exp + np.sum(exp_block) # 累加指数和

        weighted_sum = weighted_sum + (exp_block @ V_block)

    output = weighted_sum / sum_exp

    return output
