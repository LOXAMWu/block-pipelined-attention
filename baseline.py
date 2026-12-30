import numpy as np


def attention_baseline(Q, K, V):
    d = Q.shape[0]

    # 缩放点积
    K_fp32 = K.astype(np.float32)
    scores = Q @ K_fp32.T
    scores = scores / np.sqrt(np.float32(d))

    # Softmax
    max_score = np.max(scores)
    exp_scores = np.exp(scores - max_score)
    sum_exp = np.sum(exp_scores)
    weights = exp_scores / sum_exp

    # 加权求和
    V_fp32 = V.astype(np.float32)
    output = weights @ V_fp32

    return output

def analyze_complexity(N, d):
    # 缩放点积阶段运算量
    qk_mul = N * d
    qk_add = N * (d - 1)
    qk_div = N
    qk_sqrt = 1

    # 缩放点积阶段数据读取量（字节）
    q_read = d * 4
    k_read = N * d * 2
    qk_read = q_read + k_read

    print("缩放点积阶段")
    print(f"乘法次数：{qk_mul}")
    print(f"加法次数：{qk_add}")
    print(f"除法次数：{qk_div}")
    print(f"开方次数：{qk_sqrt}")
    print(f"数据读取量：{qk_read} B")
    print(f"数据读取量：{qk_read / 1024} KiB")

    # Softmax 阶段运算量
    softmax_cmp = N - 1
    softmax_sub = N
    softmax_exp = N
    softmax_add = N - 1
    softmax_div = N

    # Softmax 阶段数据读取量（字节）
    scores_read = N * 4 * 2
    exp_scores_read = N * 4 * 2
    softmax_onchip_read = scores_read + exp_scores_read
    softmax_offchip_read = 0

    print("\nSoftmax 阶段")
    print(f"比较次数：{softmax_cmp}")
    print(f"减法次数：{softmax_sub}")
    print(f"指数次数：{softmax_exp}")
    print(f"加法次数：{softmax_add}")
    print(f"除法次数：{softmax_div}")
    print(f"片上读取量：{softmax_onchip_read / 1024} KiB")
    print(f"片外读取量：{softmax_offchip_read} B")

    # 加权求和阶段运算量
    pv_mul = N * d
    pv_add = (N - 1) * d

    # 加权求和阶段数据读取量（字节）
    weights_read = N * 4
    v_read = N * d * 2
    output_write = d * 4

    print("\n加权求和阶段")
    print(f"乘法次数：{pv_mul}")
    print(f"加法次数：{pv_add}")
    print(f"片上读取量：{weights_read / 1024} KiB")
    print(f"片外读取量：{v_read / 1024} KiB")
    print(f"片外写入量：{output_write} B")

    # 总运算量
    total_mul = qk_mul + pv_mul
    total_add = qk_add + softmax_add + pv_add
    total_div = qk_div + softmax_div

    # 总片外数据传输量
    total_read = qk_read + softmax_offchip_read + v_read
    total_write = output_write
    total_transfer = total_read + total_write

    print("\nAttention 总计算开销")
    print(f"乘法次数：{total_mul}")
    print(f"加法次数：{total_add}")
    print(f"减法次数：{softmax_sub}")
    print(f"除法次数：{total_div}")
    print(f"比较次数：{softmax_cmp}")
    print(f"指数次数：{softmax_exp}")
    print(f"开方次数：{qk_sqrt}")

    print(f"片外读取量：{total_read / 1024} KiB")
    print(f"片外写入量：{total_write / 1024} KiB")
    print(f"片外总传输量：{total_transfer / 1024} KiB")


if __name__ == "__main__":
    analyze_complexity(N=1024, d=64)
