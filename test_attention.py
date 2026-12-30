import numpy as np
from baseline import attention_baseline
from blocked import attention_blocked

# 测试参数
N = 1024
D = 64
BLOCK_SIZES = [8, 32, 128]

ATOL = 1e-5     # 绝对容差
RTOL = 1e-4     # 相对容差


def make_inputs(n=N):
    rng = np.random.default_rng(42)
    Q = rng.standard_normal(D).astype(np.float32)
    K = rng.standard_normal((n, D)).astype(np.float16)
    V = rng.standard_normal((n, D)).astype(np.float16)
    return Q, K, V


def check_blocks(Q, K, V, expected=None):
    # 计算基准结果
    output_baseline = attention_baseline(Q, K, V)
    assert output_baseline.shape == (D,)
    assert output_baseline.dtype == np.float32
    if expected is not None:
        np.testing.assert_allclose(output_baseline, expected, atol=ATOL, rtol=RTOL)

    # 遍历不同分块大小
    for block_size in BLOCK_SIZES:
        output = attention_blocked(Q, K, V, block_size)
        assert output.shape == (D,)
        assert output.dtype == np.float32

        # 计算最大绝对误差
        max_abs_error = np.max(np.abs(output - output_baseline))

        # 验证计算精度
        np.testing.assert_allclose(
            output,
            output_baseline,
            atol=ATOL,
            rtol=RTOL,
            equal_nan=False,
            err_msg=f"分块大小：{block_size}",
        )
        if expected is not None:
            np.testing.assert_allclose(output, expected, atol=ATOL, rtol=RTOL)

        print(f"分块大小：{block_size}，最大绝对误差：{max_abs_error:.6e}，通过")
    return output_baseline


def test_random():
    print("\n随机输入测试")

    Q, K, V = make_inputs()
    output = check_blocks(Q, K, V)
    print("基准输出形状和类型：", output.shape, output.dtype)
    print("基准输出前五个元素：", output[:5])


def test_equal_scores():
    print("\n分数相等测试")
    Q, K, V = make_inputs()
    Q.fill(0)
    # 分数全为零，每行 V 的权重都是 1/N
    expected = np.mean(V, axis=0, dtype=np.float32)
    check_blocks(Q, K, V, expected)


def test_max_in_last_block():
    print("\n最大值位于末块测试")
    Q, K, V = make_inputs()
    Q.fill(1)
    K.fill(0)
    # 最后一行的分数为 96，其余为 0。漏掉末块最大值会导致 FP32 指数上溢。
    K[-1] = 12
    check_blocks(Q, K, V)


def test_incomplete_block():
    print("\n末块未满测试")
    # 1030 除以 8、32、128 的余数都是 6
    Q, K, V = make_inputs(N + 6)
    check_blocks(Q, K, V)


if __name__ == "__main__":
    test_random()
    test_equal_scores()
    test_max_in_last_block()
    test_incomplete_block()
