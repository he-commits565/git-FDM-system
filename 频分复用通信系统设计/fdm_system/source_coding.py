"""
信源编码模块
------------
PCM (Pulse Code Modulation) 编码/解码

功能:
  - PCM 编码: 量化索引 → 二进制比特流 (每样本固定比特数)
  - PCM 解码: 二进制比特流 → 量化索引

扩展: 差分 PCM (DPCM) 作为备选低熵编码方案
"""

import numpy as np


def pcm_encode(quant_indices: np.ndarray, bits_per_sample: int = 8) -> np.ndarray:
    """
    PCM 编码: 将量化索引转为二进制比特流 (MSB first)

    参数:
        quant_indices:    量化索引数组 [0, 2^bits - 1]
        bits_per_sample:  每样本比特数
    返回:
        bitstream: 二进制比特数组
    """
    indices = np.asarray(quant_indices, dtype=np.int32)
    N = len(indices)
    bitstream = np.zeros(N * bits_per_sample, dtype=np.int8)

    for b in range(bits_per_sample):
        bit_position = bits_per_sample - 1 - b
        bits = (indices >> bit_position) & 1
        bitstream[b::bits_per_sample] = bits

    return bitstream


def pcm_decode(bitstream: np.ndarray, bits_per_sample: int = 8) -> np.ndarray:
    """
    PCM 解码: 将二进制比特流还原为量化索引 (MSB first)

    参数:
        bitstream:        二进制比特数组
        bits_per_sample:  每样本比特数
    返回:
        quant_indices: 量化索引数组
    """
    bitstream = np.asarray(bitstream, dtype=np.int8)
    # 截断到完整样本
    N = len(bitstream) // bits_per_sample
    bitstream = bitstream[:N * bits_per_sample]

    indices = np.zeros(N, dtype=np.int32)
    for b in range(bits_per_sample):
        bit_position = bits_per_sample - 1 - b
        indices += bitstream[b::bits_per_sample].astype(np.int32) * (1 << bit_position)

    return indices


def dpcm_encode(quant_indices: np.ndarray, bits_per_sample: int = 8) -> np.ndarray:
    """
    差分 PCM 编码: 编码相邻样本的差值 (减少冗余)

    参数:
        quant_indices:   量化索引数组
        bits_per_sample: 每样本比特数
    返回:
        bitstream: 二进制比特数组 (首样本用完整值，后续为差值)
    """
    indices = np.asarray(quant_indices, dtype=np.int32)
    N = len(indices)
    diff = np.zeros(N, dtype=np.int32)
    diff[0] = indices[0]  # 首样本存完整值
    diff[1:] = indices[1:] - indices[:-1]  # 后续存差值

    # 差值偏置到正数范围
    max_level = 2 ** bits_per_sample - 1
    offset = max_level // 2
    diff_biased = diff + offset
    diff_biased = np.clip(diff_biased, 0, max_level)

    return pcm_encode(diff_biased, bits_per_sample)


def dpcm_decode(bitstream: np.ndarray, bits_per_sample: int = 8) -> np.ndarray:
    """
    差分 PCM 解码

    参数:
        bitstream:        二进制比特数组
        bits_per_sample:  每样本比特数
    返回:
        quant_indices: 量化索引数组
    """
    diff_biased = pcm_decode(bitstream, bits_per_sample)
    max_level = 2 ** bits_per_sample - 1
    offset = max_level // 2
    diff = diff_biased - offset

    indices = np.cumsum(diff)
    return np.clip(indices, 0, max_level).astype(np.int32)
