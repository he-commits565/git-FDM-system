"""
信道与噪声模块
----------------
AWGN 信道 + 多径衰落信道 (扩展)
"""

import numpy as np


def awgn(signal: np.ndarray, snr_db: float, signal_power: float = None) -> np.ndarray:
    """
    加性高斯白噪声信道
    参数:
        signal:   输入信号 (real or complex)
        snr_db:  信噪比 (dB)
        signal_power: 信号功率 (若为 None 则自动计算)
    返回:
        加噪后的信号 (与输入同类型)
    """
    is_real = np.isrealobj(signal)
    if signal_power is None:
        signal_power = (
            np.mean(np.abs(signal) ** 2) if not is_real else np.mean(signal**2)
        )

    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear

    if is_real:
        # Real-valued noise
        noise = np.sqrt(noise_power) * np.random.randn(len(signal))
    else:
        # Complex-valued noise (power split equally between I and Q)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )
    return signal + noise


def rayleigh_fading(signal: np.ndarray, fd: float = 10, fs: float = 16e6) -> np.ndarray:
    """
    瑞利衰落信道 (简化版 Jake's 模型)
    参数:
        signal: 输入信号
        fd:     最大多普勒频移 (Hz)
        fs:     采样率 (Hz)
    """
    # Jake's 模型: N 条路径
    N = 34
    N0 = (N // 2 - 1) // 2
    alpha = np.zeros(N, dtype=float)
    phi = np.zeros(N, dtype=float)
    fn = np.zeros(N, dtype=float)

    # 多普勒频率等距分布
    for n in range(1, N0 + 1):
        alpha[2 * n - 1] = 2 / np.sqrt(N - 0.5)
        alpha[2 * n] = 2 / np.sqrt(N - 0.5)
        fn[2 * n - 1] = fd * np.cos(2 * np.pi * n / N)
        fn[2 * n] = fd * np.cos(2 * np.pi * n / N)
        phi[2 * n - 1] = 2 * np.pi * np.random.rand()
        phi[2 * n] = 2 * np.pi * np.random.rand()

    alpha[N - 1] = 2 / np.sqrt(N - 0.5)
    phi[N - 1] = 2 * np.pi * np.random.rand()

    t = np.arange(len(signal)) / fs
    h = np.zeros(len(signal), dtype=complex)
    for n in range(N):
        h += alpha[n] * np.exp(1j * (2 * np.pi * fn[n] * t + phi[n]))

    h /= np.sqrt(np.mean(np.abs(h) ** 2))  # 归一化
    return signal * h


def compute_ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """计算误码率 (BER)"""
    # 确保长度一致
    min_len = min(len(tx_bits), len(rx_bits))
    tx = tx_bits[:min_len]
    rx = rx_bits[:min_len]
    errors = np.sum(tx != rx)
    return errors / min_len


def compute_ser(tx_symbols: np.ndarray, rx_symbols: np.ndarray) -> float:
    """计算误符号率 (SER)"""
    min_len = min(len(tx_symbols), len(rx_symbols))
    tx = tx_symbols[:min_len]
    rx = rx_symbols[:min_len]
    errors = np.sum(np.abs(tx - rx) > 1e-6)
    return errors / min_len
