"""
信源模块
--------
从 video.mp3 加载真实音频，执行抽样与内插重构

使用 librosa 读取 MP3 文件（pydub 在 Python 3.14 有兼容性问题）
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import resample
from typing import Tuple, Optional


def load_mp3(path: str, target_sr: Optional[int] = None,
             duration: Optional[float] = None, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    加载 MP3 音频文件，返回 (信号, 采样率)。

    参数:
        path:      MP3 文件路径
        target_sr: 目标采样率 (None = 保持原始)
        duration:  截取时长 (秒)，None = 全部
        mono:      是否强制单声道
    返回:
        (signal, sample_rate)
    """
    import librosa
    y, sr = librosa.load(path, sr=target_sr, mono=mono, duration=duration)
    return y.astype(np.float64), sr


def sample_signal(analog_signal: np.ndarray, fs_source: float,
                  fs_target: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """
    对模拟信号进行抽样。
    如果目标采样率与源不同，执行重采样。

    参数:
        analog_signal: 输入模拟信号
        fs_source:     源采样率 (Hz)
        fs_target:     目标采样率 (Hz)，None = 保持源采样率
    返回:
        (sampled, effective_fs)
    """
    if fs_target is None or fs_target == fs_source:
        return analog_signal.copy(), fs_source
    # 重采样
    num_samples = int(len(analog_signal) * fs_target / fs_source)
    sampled = resample(analog_signal, num_samples)
    return sampled, fs_target


def interpolate_signal(samples: np.ndarray, fs_in: float,
                       fs_out: float, kind: str = 'cubic') -> np.ndarray:
    """
    内插重构: 将离散样本恢复为更高采样率的模拟信号。

    参数:
        samples: 输入样本
        fs_in:   输入采样率 (Hz)
        fs_out:  目标采样率 (Hz)
        kind:    插值方法 ('linear', 'cubic', 'quadratic')
    返回:
        内插后的信号
    """
    N = len(samples)
    t_in = np.arange(N) / fs_in
    t_out = np.arange(0, t_in[-1], 1 / fs_out)
    # 限制 t_out 不超出 t_in 范围
    if t_out[-1] > t_in[-1]:
        t_out = t_out[t_out <= t_in[-1]]
    interpolator = interp1d(t_in, samples, kind=kind, fill_value='extrapolate')
    return interpolator(t_out)


def generate_multitone_signal(duration: float, fs: float,
                              freqs: list = None, amplitudes: list = None) -> np.ndarray:
    """
    生成多频正弦混合信号（备选，用于无音频文件时模拟语音）。

    参数:
        duration:   时长 (秒)
        fs:         采样率 (Hz)
        freqs:      频率列表 (Hz)
        amplitudes: 幅度列表
    返回:
        归一化信号
    """
    if freqs is None:
        freqs = [440, 554, 660, 880]  # A4, C#5, E5, A5
    if amplitudes is None:
        amplitudes = [0.5, 0.3, 0.2, 0.15]

    t = np.arange(0, duration, 1 / fs)
    signal = np.zeros_like(t)
    for f, a in zip(freqs, amplitudes):
        signal += a * np.sin(2 * np.pi * f * t)
    # 归一化
    signal /= np.max(np.abs(signal)) + 1e-12
    return signal


def compute_snr_audio(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """计算重构音频相对于原始信号的 SNR (dB)"""
    min_len = min(len(original), len(reconstructed))
    orig = original[:min_len]
    recon = reconstructed[:min_len]
    noise = orig - recon
    power_sig = np.mean(orig ** 2)
    power_noise = np.mean(noise ** 2)
    if power_noise < 1e-20:
        return 100.0
    return 10 * np.log10(power_sig / power_noise)
