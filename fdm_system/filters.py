"""
滤波器模块
-----------
FIR 带通/低通滤波器设计与脉冲成形

包含:
  - RRC (根升余弦) 脉冲成形滤波器
  - FIR 低通/带通滤波器设计
  - FilterBank: 带通滤波器组用于接收端解复用
"""

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import firwin, freqz, lfilter


def design_bandpass_filter(
    f_low: float, f_high: float, fs: float, num_taps: int = 127, window: str = "hamming"
) -> np.ndarray:
    """
    设计 FIR 带通滤波器

    参数:
        f_low:   下截止频率 (Hz)
        f_high:  上截止频率 (Hz)
        fs:      采样率 (Hz)
        num_taps: 滤波器阶数
        window:  窗函数类型
    返回:
        taps: FIR 滤波器系数
    """
    nyquist = fs / 2
    taps = firwin(
        num_taps, [f_low / nyquist, f_high / nyquist], pass_zero=False, window=window
    )
    return taps


def design_lowpass_filter(
    cutoff: float, fs: float, num_taps: int = 127, window: str = "hamming"
) -> np.ndarray:
    """设计 FIR 低通滤波器"""
    taps = firwin(num_taps, cutoff / (fs / 2), pass_zero=True, window=window)
    return taps


def rrc_filter(sps: int, span: int = 6, beta: float = 0.35) -> np.ndarray:
    """
    根升余弦 (Root Raised Cosine) 脉冲成形滤波器

    参数:
        sps:   samples per symbol
        span:  滤波器跨度 (符号数)
        beta:  滚降因子
    返回:
        h: FIR 滤波器系数 (能量归一化)
    """
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    t_safe = np.where(t == 0, 1e-12, t)

    num = np.sin(np.pi * t_safe * (1 - beta)) + 4 * beta * t_safe * np.cos(
        np.pi * t_safe * (1 + beta)
    )
    den = np.pi * t_safe * (1 - (4 * beta * t_safe) ** 2)
    h = np.where(den == 0, 0.0, num / den)

    # t=0 处的极限值
    h[t == 0] = 1 + beta * (4 / np.pi - 1)
    # 奇点处
    pole_mask = np.abs(np.abs(4 * beta * t_safe) - 1) < 1e-12
    if np.any(pole_mask):
        h[pole_mask] = (beta / np.sqrt(2)) * (
            (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
            + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
        )

    h /= np.sqrt(np.sum(h**2))  # 能量归一化
    return h


def apply_filter(signal: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """应用 FIR 滤波器"""
    return lfilter(taps, 1.0, signal)


def plot_filter_response(
    taps: np.ndarray,
    fs: float,
    title: str = "Filter Frequency Response",
    ax: plt.Axes = None,
):
    """绘制滤波器频响"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(10, 4))
    w, h = freqz(taps, worN=2048)
    freq = w / np.pi * (fs / 2)
    ax.plot(freq / 1e6, 20 * np.log10(np.abs(h) + 1e-12))
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-80, 5])
    return ax


class FilterBank:
    """
    FDM 滤波器组

    为每个子信道设计:
      - 低通滤波器 (用于接收端频移后分路)
      - 带通滤波器 (用于频谱可视化)

    接收端分路使用"频移+LFP"方式，
    在复数基带中等效于带通滤波分路。
    """

    def __init__(self, config):
        self.config = config
        cfg = config

        self.lowpass_filters = []
        self.rx_bandpass_filters = []

        for k in range(cfg.num_channels):
            f_c = cfg.carrier_freqs[k]
            bw = cfg.filter_bandwidth
            half_bw = bw / 2 * 1.5  # 稍宽的低通保留更多信号

            # 低通滤波器
            lpf = design_lowpass_filter(half_bw, cfg.fs, cfg.filter_order)
            self.lowpass_filters.append(lpf)

            # 带通滤波器 (可视化用)
            try:
                bpf = design_bandpass_filter(
                    f_c - bw / 2, f_c + bw / 2, cfg.fs, cfg.filter_order * 2
                )
            except ValueError:
                bpf = None
            self.rx_bandpass_filters.append(bpf)

    def apply_rx_filter(self, signal: np.ndarray, channel_idx: int) -> np.ndarray:
        """接收端低通滤波 (频移后)"""
        return apply_filter(signal, self.lowpass_filters[channel_idx])

    def apply_tx_filter(self, signal: np.ndarray, channel_idx: int) -> np.ndarray:
        """发射端低通滤波 (可选)"""
        return apply_filter(signal, self.lowpass_filters[channel_idx])

    def plot_all(self, figsize: Tuple = (12, 8)):
        """绘制所有接收端带通滤波器的频响"""
        cfg = self.config
        rows = (cfg.num_channels + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=figsize)
        if cfg.num_channels <= 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for k in range(cfg.num_channels):
            ax = axes[k]
            plot_filter_response(
                self.rx_bandpass_filters[k],
                cfg.fs,
                title=f"Ch{k + 1} BPF @ {cfg.carrier_freqs[k] / 1e6:.1f} MHz",
                ax=ax,
            )
            # 标注频率范围
            f_c = cfg.carrier_freqs[k]
            ax.axvline(f_c / 1e6, color="red", linestyle="--", alpha=0.5)
            ax.axvspan(
                (f_c - cfg.filter_bandwidth / 2) / 1e6,
                (f_c + cfg.filter_bandwidth / 2) / 1e6,
                alpha=0.1,
                color="green",
            )

        for k in range(cfg.num_channels, len(axes)):
            axes[k].set_visible(False)
        plt.tight_layout()
        return fig

    def plot_bandpass_bank(self, figsize: Tuple = (14, 6)):
        """在一张图上绘制所有带通滤波器"""
        cfg = self.config
        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.tab10(np.linspace(0, 1, cfg.num_channels))

        for k in range(cfg.num_channels):
            w, h = freqz(self.rx_bandpass_filters[k], worN=4096)
            freq = w / np.pi * (cfg.fs / 2)
            ax.plot(
                freq / 1e6,
                20 * np.log10(np.abs(h) + 1e-12),
                color=colors[k],
                linewidth=1.0,
                label=f"Ch{k + 1} BPF ({cfg.carrier_freqs[k] / 1e6:.1f} MHz)",
            )
            ax.axvline(
                cfg.carrier_freqs[k] / 1e6,
                color=colors[k],
                linestyle="--",
                alpha=0.5,
                linewidth=0.8,
            )

        ax.set_xlabel("Frequency (MHz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_title("Receiver Bandpass Filter Bank for Demultiplexing")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-80, 5])
        plt.tight_layout()
        return fig
