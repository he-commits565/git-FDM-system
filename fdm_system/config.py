"""
系统参数配置模块
--------------
频分复用通信系统全局参数 — 组号 14

关键参数:
  - RF中心频率: 2.4 GHz (1 + 14/10)
  - 信道编码:   卷积码 (偶数组号)
  - 调制方式:   仅 BPSK
  - 信源:       video.mp3

说明:
  实际 RF 频率为 2.4 GHz，仿真采用基带等效处理。
  各子载波分布在 fs/2 以下 Nyquist 范围内。
  基带等效不影响系统行为分析 (BER、SNR、编码性能)。
"""

import numpy as np

from .io_utils import DEFAULT_AUDIO_FILE

GROUP_NUMBER = 14


class SystemConfig:
    """FDM 系统参数配置"""

    def __init__(self):
        # ── 组号 ──
        self.group_number = GROUP_NUMBER

        # ── 信源 ──
        self.audio_file = DEFAULT_AUDIO_FILE
        self.source_sample_rate = 44100
        self.audio_duration = None

        # ── 量化 (μ-law) ──
        self.quant_bits = 8
        self.quant_levels = 2**self.quant_bits  # 256
        self.mu = 255

        # ── 信道编码 (卷积码) ──
        self.enable_channel_coding = True
        self.conv_constraint_length = 7
        self.conv_generators = [0o133, 0o171]  # (2,1,6) 标准码
        self.conv_rate = (1, 2)

        # ── FDM 参数 ──
        self.num_channels = 4
        self.modulation_type = "BPSK"
        self.symbol_rate = 200e3  # 200 ksps
        self.samples_per_symbol = 10  # sps
        self.fs = self.symbol_rate * self.samples_per_symbol  # 2.0 MHz

        # ── RF 参数 (仅供文档) ──
        self.rf_center_freq = (1 + GROUP_NUMBER / 10) * 1e9  # 2.4 GHz

        # ── 滤波器 ──
        self.rrc_beta = 0.35
        self.rrc_span = 6
        self.filter_order = 127
        self.filter_bandwidth = self.symbol_rate  # 200 kHz

        # ── 基带等效载波 ──
        actual_bw = self.symbol_rate * (1 + self.rrc_beta)  # 270 kHz
        # 4 路均匀分布在 fs/2 范围内
        usable_range = self.fs / 2 - actual_bw * 1.2
        self.channel_spacing = usable_range / max(self.num_channels - 1, 1)
        margin = actual_bw * 0.8
        start = margin
        self.carrier_freqs = start + np.arange(self.num_channels) * self.channel_spacing
        self.center_freq = np.mean(self.carrier_freqs)
        self.carrier_offsets = self.carrier_freqs - self.center_freq

        # ── 信道 ──
        self.snr_db = 10

        # ── 仿真状态 ──
        self.num_symbols = None
        self.total_samples = None

    @property
    def time_vector(self):
        if self.total_samples is None:
            raise RuntimeError("total_samples not set")
        return np.arange(self.total_samples) / self.fs

    def get_carrier(self, ch: int) -> np.ndarray:
        return np.exp(1j * 2 * np.pi * self.carrier_freqs[ch] * self.time_vector)

    def set_total_samples(self, n: int):
        self.total_samples = n
        self.num_symbols = n // self.samples_per_symbol

    def summary(self):
        print("=" * 60)
        print(f"FDM System Config — Group {self.group_number}")
        print("=" * 60)
        print(f"  RF center freq (doc):  {self.rf_center_freq / 1e9:.1f} GHz")
        print(f"  Sim base center:       {self.center_freq / 1e6:.3f} MHz")
        print(
            f"  Audio file:            {self.audio_file} @ {self.source_sample_rate} Hz"
        )
        print(f"  Quantization:          μ-law {self.quant_bits}-bit (μ={self.mu})")
        print(
            f"  Channel coding:        Conv K={self.conv_constraint_length}, R={self.conv_rate[0]}/{self.conv_rate[1]}"
        )
        print(f"  Channels:              {self.num_channels}")
        print(f"  Carrier freqs:         {self.carrier_freqs / 1e6} MHz")
        print(f"  Spacing:               {self.channel_spacing / 1e3:.0f} kHz")
        print(f"  Modulation:            {self.modulation_type}")
        print(f"  Symbol rate:           {self.symbol_rate / 1e3:.0f} ksps")
        print(
            f"  System sample rate:    {self.fs / 1e6:.2f} MHz (sps={self.samples_per_symbol})"
        )
        print(f"  RRC:                   β={self.rrc_beta}, span={self.rrc_span}")
        print(f"  Filter order:          {self.filter_order}")
        print(f"  Initial SNR:           {self.snr_db} dB")
        print("=" * 60)

    @property
    def coding_rate(self) -> float:
        k, n = self.conv_rate
        return k / n

    @property
    def coding_efficiency(self) -> float:
        k, n = self.conv_rate
        return k / n
