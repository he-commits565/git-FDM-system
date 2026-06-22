"""
调制解调模块 — BPSK
--------------------
星座图映射:
  BPSK:  0 → -1,  1 → +1

简化为仅 BPSK，符合 task 要求。
"""

import numpy as np
from typing import Tuple


# ── BPSK 星座定义 ──
BPSK_SYMBOLS = np.array([-1 + 0j, 1 + 0j], dtype=complex)
BITS_PER_SYMBOL = 1


def generate_bits(num_bits: int, seed: int = 42) -> np.ndarray:
    """生成随机比特序列 (辅助函数)"""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=num_bits)


def bits_to_symbols(bits: np.ndarray) -> np.ndarray:
    """
    BPSK 调制: 比特 → 符号
    0 → -1, 1 → +1

    参数:
        bits: 二进制比特数组 (0/1), shape (N,)
    返回:
        symbols: 复数符号数组, shape (N,)
    """
    bits = np.asarray(bits, dtype=np.int8)
    symbols = 2.0 * bits.astype(np.float64) - 1.0  # 0→-1, 1→+1
    return symbols.astype(complex)


def symbols_to_bits(symbols: np.ndarray) -> np.ndarray:
    """
    BPSK 解调: 符号 → 比特 (硬判决)
    real ≥ 0 → 1, real < 0 → 0

    参数:
        symbols: 复数符号数组
    返回:
        bits: 二进制比特数组
    """
    return (np.real(symbols) >= 0).astype(np.int8)


def modulate(bits: np.ndarray, _mod_type: str = 'BPSK') -> Tuple[np.ndarray, str]:
    """
    调制接口: 比特 → 符号 (兼容旧接口)

    参数:
        bits:     二进制比特数组
        _mod_type: 忽略 (仅 BPSK)
    返回:
        (symbols, 'BPSK')
    """
    return bits_to_symbols(bits), 'BPSK'


def add_symbol_padding(symbols: np.ndarray, sps: int) -> np.ndarray:
    """
    将符号上采样到 SPS 倍，中间插入零 (用于后续脉冲成形)

    参数:
        symbols: 符号数组
        sps:     每符号采样点数
    返回:
        upsampled: 上采样后数组 (中间填充0)
    """
    upsampled = np.zeros(len(symbols) * sps, dtype=complex)
    upsampled[::sps] = symbols
    return upsampled


def downsample_and_demodulate(
    received: np.ndarray,
    sps: int,
    _mod_type: str = 'BPSK',
    delay: int = 0
) -> np.ndarray:
    """
    解调: 接收信号 → 抽取 → 硬判决 → 比特

    参数:
        received:  接收基带信号 (经过匹配滤波)
        sps:       每符号采样点数
        _mod_type: 忽略 (仅 BPSK)
        delay:     延迟补偿 (采样点数)
    返回:
        bits: 解调出的比特
    """
    if delay == 0:
        delay = sps // 2  # 默认在符号中心采样
    symbols = received[delay::sps]
    return symbols_to_bits(symbols)
