"""
量化模块
--------
μ-law 非均匀量化与解量化

μ-law (ITU-T G.711 标准) 用于语音信号的压扩:
  - 对小信号放大更多、对大信号压缩更多
  - 量化前压缩 → 均匀量化 → 量化后扩展
"""

import numpy as np


def mu_law_compress(x: np.ndarray, mu: float = 255) -> np.ndarray:
    """
    μ-law 压缩: 将输入信号映射到 [-1, 1] 范围。
        F(x) = sign(x) * ln(1 + μ|x|) / ln(1 + μ)

    参数:
        x:  输入信号 (应归一化到 [-1, 1])
        mu: 压缩参数 (标准值 255)
    返回:
        压缩后信号 y ∈ [-1, 1]
    """
    x = np.clip(x, -1.0, 1.0)
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)


def mu_law_expand(y: np.ndarray, mu: float = 255) -> np.ndarray:
    """
    μ-law 扩展 (逆压缩): 将压缩值恢复到原始线性域。
        F^{-1}(y) = sign(y) * (1/μ) * ((1 + μ)^{|y|} - 1)

    参数:
        y:  压缩信号 ∈ [-1, 1]
        mu: 压缩参数
    返回:
        扩展后信号 x ∈ [-1, 1]
    """
    y = np.clip(y, -1.0, 1.0)
    return np.sign(y) * (np.power(1 + mu, np.abs(y)) - 1) / mu


def mu_law_encode(signal: np.ndarray, bits: int = 8, mu: float = 255) -> np.ndarray:
    """
    μ-law 非均匀量化编码: 模拟信号 → 量化索引 (整数)

    参数:
        signal: 输入信号 (自动归一化)
        bits:   量化比特数 (默认 8)
        mu:     μ-law 压缩参数
    返回:
        quant_indices: 量化索引 [0, 2^bits - 1]
    """
    levels = 2 ** bits
    max_val = levels // 2 - 1  # 正区间的最大离散值

    # 归一化
    peak = np.max(np.abs(signal))
    if peak < 1e-12:
        peak = 1.0
    x_norm = signal / peak

    # μ-law 压缩
    y = mu_law_compress(x_norm, mu)

    # 均匀量化到 levels 个等级: 将 y ∈ [-1,1] 映射到 [0, levels-1]
    indices = np.floor((y + 1.0) / 2.0 * (levels - 1) + 0.5)
    indices = np.clip(indices, 0, levels - 1).astype(np.int32)

    return indices


def mu_law_decode(indices: np.ndarray, bits: int = 8, mu: float = 255,
                  peak: float = 1.0) -> np.ndarray:
    """
    μ-law 解量化: 量化索引 → 重构模拟信号

    参数:
        indices: 量化索引 [0, 2^bits - 1]
        bits:    量化比特数
        mu:      μ-law 压缩参数
        peak:    原始信号的峰值 (用于恢复尺度)
    返回:
        reconstructed: 重构的模拟信号
    """
    levels = 2 ** bits

    # 索引 → y ∈ [-1, 1]
    y = (indices.astype(np.float64) / (levels - 1)) * 2.0 - 1.0

    # μ-law 扩展
    x_norm = mu_law_expand(y, mu)

    # 恢复尺度
    return x_norm * peak


def uniform_quantize(signal: np.ndarray, bits: int = 8) -> np.ndarray:
    """
    均匀量化 (作为对比基准): 信号 → 均匀量化索引

    参数:
        signal: 输入信号
        bits:   量化比特数
    返回:
        quant_indices
    """
    levels = 2 ** bits
    peak = np.max(np.abs(signal))
    if peak < 1e-12:
        peak = 1.0
    x_norm = signal / peak
    indices = np.floor((x_norm + 1.0) / 2.0 * (levels - 1) + 0.5)
    indices = np.clip(indices, 0, levels - 1).astype(np.int32)
    return indices


def uniform_dequantize(indices: np.ndarray, bits: int = 8, peak: float = 1.0) -> np.ndarray:
    """均匀解量化: 索引 → 信号"""
    levels = 2 ** bits
    x_norm = (indices.astype(np.float64) / (levels - 1)) * 2.0 - 1.0
    return x_norm * peak


def compute_quantization_error(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    """
    计算量化误差指标

    返回:
        dict: {'sqnr': SQNR (dB), 'mse': 均方误差, 'max_error': 最大误差}
    """
    min_len = min(len(original), len(reconstructed))
    orig = original[:min_len]
    recon = reconstructed[:min_len]

    error = orig - recon
    mse = np.mean(error ** 2)
    signal_power = np.mean(orig ** 2)
    sqnr = 10 * np.log10(signal_power / (mse + 1e-20))

    return {
        'sqnr': sqnr,
        'mse': mse,
        'max_error': np.max(np.abs(error)),
    }
