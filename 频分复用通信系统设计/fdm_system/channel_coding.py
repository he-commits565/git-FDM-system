"""
信道编码模块 — 卷积码
-----------------------
卷积码编码器 + Viterbi 硬判决译码器

默认使用 (2,1,6) 卷积码:
  - 约束长度 K = 7
  - 生成多项式 G = (0133, 0171)₈
  - 码率 R = 1/2

编码器上下文: context[0]=u[n] (当前输入), context[j]=u[n-j] (j=1..m)
生成多项式 bit j: 若置1，则将 context[j] 参与 XOR 输出
状态字: bit 0=u[n-1], bit 1=u[n-2], ..., bit m-1=u[n-m]

支持可配置参数:
  - 不同约束长度 (K=3,5,7)
  - 不同生成多项式 (对应不同码率)
"""

import numpy as np
from typing import Tuple, List


class ConvEncoder:
    """
    卷积码编码器

    参数:
        generators:        生成多项式列表 (整数，直接用位模式)
                          e.g. [0o133, 0o171] — Python 八进制字面量直接是整数
        constraint_length: 约束长度 K
    """

    def __init__(self, generators: List[int] = None, constraint_length: int = 7):
        if generators is None:
            generators = [0o133, 0o171]  # (2,1,6) 标准码
        self.generators = generators
        self.constraint_length = constraint_length  # K
        self.n_outputs = len(generators)  # n
        self.n_inputs = 1                 # k (二进制输入)
        self.rate = (self.n_inputs, self.n_outputs)
        self.memory = constraint_length - 1  # 记忆深度 m = K-1

    def encode(self, bits: np.ndarray) -> np.ndarray:
        """
        卷积编码: 输入比特 → 编码比特

        编码器: 移位寄存器保存最近 m 个输入，与当前输入组合成 K 位上下文
        context = [u[n], u[n-1], ..., u[n-m]]  (m = K-1)

        参数:
            bits: 输入比特数组 (0/1)
        返回:
            encoded: 编码后比特数组 (长度 = n * (len(bits) + m))
        """
        bits = np.asarray(bits, dtype=np.int8)
        N = len(bits)
        m = self.memory
        K = self.constraint_length

        # 移位寄存器: reg[j] = u[n-1-j], j=0..m-1
        # reg[0] = u[n-1], reg[1] = u[n-2], ..., reg[m-1] = u[n-m]
        reg = np.zeros(m, dtype=np.int8)

        encoded_list = []
        for i in range(N + m):
            input_bit = bits[i] if i < N else 0

            # 构建 context: context[0]=u[n]=input, context[j]=u[n-j]
            # → [input, reg[0], reg[1], ..., reg[m-1]]
            context = np.concatenate([[input_bit], reg])

            # 每个生成多项式
            for gen in self.generators:
                xor_val = 0
                for j in range(K):
                    if (gen >> j) & 1:
                        xor_val ^= int(context[j])
                encoded_list.append(xor_val)

            # 移位: reg[0] ← input, reg[j] ← old_reg[j-1]
            reg = np.concatenate([[input_bit], reg[:-1]])

        return np.array(encoded_list, dtype=np.int8)

    def encode_punctured(self, bits: np.ndarray,
                         desired_rate: Tuple[int, int]) -> np.ndarray:
        """凿孔卷积编码"""
        encoded = self.encode(bits)
        pattern = self._get_puncture_pattern(desired_rate)
        n_out = self.n_outputs
        period = pattern.shape[1]

        total = len(encoded)
        remainder = total % (n_out * period)
        if remainder != 0:
            encoded = np.pad(encoded, (0, n_out * period - remainder), 'constant')
        total = len(encoded)

        n_blocks = total // (n_out * period)
        reshaped = encoded.reshape(n_blocks, period, n_out)

        punctured_list = []
        for block in reshaped:
            for p in range(period):
                for o in range(n_out):
                    if pattern[o, p]:
                        punctured_list.append(block[p, o])

        return np.array(punctured_list, dtype=np.int8)

    def _get_puncture_pattern(self, desired_rate: Tuple[int, int]) -> np.ndarray:
        if desired_rate == (1, 2):
            return np.ones((2, 1), dtype=bool)
        elif desired_rate == (2, 3):
            return np.array([[True, False], [True, True]], dtype=bool)
        elif desired_rate == (3, 4):
            return np.array([[True, False, True], [True, True, False]], dtype=bool)
        else:
            raise ValueError(f"Unsupported rate: {desired_rate}")


class ViterbiDecoder:
    """
    Viterbi 硬判决译码器

    与 ConvEncoder 使用完全一致的编码约定:
      - 状态 = 移位寄存器的前 m 个单元的值
      - state bit 0 = u[n-1], bit 1 = u[n-2], ..., bit m-1 = u[n-m]
      - context = [u[n], state bit 0, state bit 1, ..., state bit m-1]
    """

    def __init__(self, generators: List[int] = None, constraint_length: int = 7,
                 mode: str = 'hard'):
        if generators is None:
            generators = [0o133, 0o171]
        self.generators = generators
        self.constraint_length = constraint_length
        self.mode = mode
        self.n_outputs = len(generators)
        self.memory = constraint_length - 1

        self._build_trellis()

    def _build_trellis(self):
        """构建格子图"""
        num_states = 1 << self.memory
        n = self.n_outputs
        m = self.memory
        K = self.constraint_length

        self.next_state = np.zeros((num_states, 2), dtype=np.int32)
        self.output_bits = np.zeros((num_states, 2, n), dtype=np.int8)

        for state in range(num_states):
            for inp in [0, 1]:
                # state bit j = u[n-1-j]
                # context = [inp, state bit 0, state bit 1, ..., state bit m-1]
                context = np.zeros(K, dtype=np.int8)
                context[0] = inp
                for j in range(m):
                    context[j + 1] = (state >> j) & 1

                # next_state: shift context right by 1
                # next_state bit 0 = inp (=context[0])
                # next_state bit j = old_state bit j-1
                next_s = ((state << 1) | inp) & (num_states - 1)
                self.next_state[state, inp] = next_s

                for oi, gen in enumerate(self.generators):
                    xor_val = 0
                    for j in range(K):
                        if (gen >> j) & 1:
                            xor_val ^= int(context[j])
                    self.output_bits[state, inp, oi] = xor_val

    def decode(self, received: np.ndarray) -> np.ndarray:
        """
        Viterbi 硬判决译码

        参数:
            received: 接收编码比特 (可能含错误)
        返回:
            decoded: 译码后比特 (已去除尾比特)
        """
        received_bits = np.asarray(received, dtype=np.int8)
        # 硬判决
        if received_bits.dtype == np.float64 or np.issubdtype(received_bits.dtype, np.floating):
            received_bits = (received_bits >= 0.5).astype(np.int8)

        n = self.n_outputs
        m = self.memory
        num_states = 1 << m

        remainder = len(received_bits) % n
        if remainder != 0:
            received_bits = np.pad(received_bits, (0, n - remainder), 'constant')
        num_steps = len(received_bits) // n

        path_metric = np.full(num_states, np.inf)
        path_metric[0] = 0.0

        path_history = np.zeros((num_steps, num_states), dtype=np.int32)
        input_history = np.zeros((num_steps, num_states), dtype=np.int8)

        for t in range(num_steps):
            rx_block = received_bits[t * n: (t + 1) * n]
            new_metric = np.full(num_states, np.inf)
            best_input = np.zeros(num_states, dtype=np.int8)
            best_prev = np.zeros(num_states, dtype=np.int32)

            for state in range(num_states):
                if np.isinf(path_metric[state]):
                    continue
                for inp in [0, 1]:
                    next_s = self.next_state[state, inp]
                    expected = self.output_bits[state, inp]
                    hamming = np.sum(rx_block != expected)
                    candidate = path_metric[state] + hamming
                    if candidate < new_metric[next_s]:
                        new_metric[next_s] = candidate
                        best_input[next_s] = inp
                        best_prev[next_s] = state

            path_metric = new_metric
            input_history[t] = best_input
            path_history[t] = best_prev

        # 回溯
        best_state = np.argmin(path_metric)
        decoded_list = []
        for t in range(num_steps - 1, -1, -1):
            decoded_list.append(int(input_history[t, best_state]))
            best_state = path_history[t, best_state]
        decoded_list.reverse()
        decoded = np.array(decoded_list, dtype=np.int8)

        # 去除尾比特
        if len(decoded) > m:
            decoded = decoded[:-m]
        return decoded

    def decode_punctured(self, received: np.ndarray,
                         desired_rate: Tuple[int, int]) -> np.ndarray:
        """凿孔后译码"""
        pattern = self._get_puncture_pattern(desired_rate)
        n = self.n_outputs
        period = pattern.shape[1]

        recv_idx = 0
        depunctured_list = []
        pattern_sum = int(np.sum(pattern))

        # 计算需要多少 block
        num_recv = len(received)
        while len(depunctured_list) < num_recv * n * period // pattern_sum + n * period:
            for p in range(period):
                for o in range(n):
                    if pattern[o, p]:
                        if recv_idx < num_recv:
                            val = received[recv_idx]
                            recv_idx += 1
                        else:
                            val = 0
                    else:
                        val = 0  # 擦除
                    depunctured_list.append(val)

            if recv_idx >= num_recv:
                break

        return self.decode(np.array(depunctured_list))

    def _get_puncture_pattern(self, desired_rate: Tuple[int, int]) -> np.ndarray:
        if desired_rate == (1, 2):
            return np.ones((2, 1), dtype=bool)
        elif desired_rate == (2, 3):
            return np.array([[True, False], [True, True]], dtype=bool)
        elif desired_rate == (3, 4):
            return np.array([[True, False, True], [True, True, False]], dtype=bool)
        else:
            raise ValueError(f"Unsupported rate: {desired_rate}")


# ── 编码性能分析 ──

def compute_coding_rate(k: int, n: int) -> float:
    """计算码率 R = k/n"""
    return k / n


def compute_coding_efficiency(k: int, n: int) -> float:
    """编码效率: 信息比特占比 = k/n"""
    return k / n


def compute_coding_gain(ber_uncoded: np.ndarray, ber_coded: np.ndarray) -> np.ndarray:
    """
    计算编码增益: SNR 差异 (以 dB 为单位)
    """
    gain = 10 * np.log10(np.maximum(ber_uncoded, 1e-12) /
                         np.maximum(ber_coded, 1e-12))
    return gain
