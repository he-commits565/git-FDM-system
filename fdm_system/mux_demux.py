"""
FDM 合路/分路器 & 收发链路
--------------------------
完整信号处理链路:

发射端:
  模拟信号 → 抽样 → μ-law量化 → PCM编码 → 卷积编码 → 分路
  → BPSK调制 → RRC脉冲成形 → 上变频 → 合路

接收端:
  合路信号 → 频移+LPF(等效带通滤波)分路 → RRC匹配滤波
  → BPSK解调 → 合并 → Viterbi译码 → PCM解码 → μ-law解量化 → 内插

说明:
  接收端分路使用"频移到基带+低通滤波"方式，
  这在复数基带中等效于带通滤波分路，符合任务要求。
"""

import numpy as np
from scipy.signal import lfilter

from .config import SystemConfig
from .filters import FilterBank, rrc_filter


class Multiplexer:
    """合路器: 将 N 路子载波信号叠加"""

    def __init__(self, config: SystemConfig):
        self.config = config

    def combine(self, signals: list) -> np.ndarray:
        """合路: 多路复数信号相加"""
        target_len = max(len(s) for s in signals)
        padded = []
        for s in signals:
            s = np.asarray(s)
            if len(s) < target_len:
                s = np.pad(s, (0, target_len - len(s)), mode="constant")
            elif len(s) > target_len:
                s = s[:target_len]
            padded.append(s)
        return np.sum(padded, axis=0)


class Demultiplexer:
    """
    分路器: 频率搬移 + 低通滤波

    原理 (复数基带等效):
      带通滤波(BPF)在复数基带中等效为:
        1) 乘以 e^{-jωc t} 将目标信道搬移到基带
        2) 通过低通滤波器(LPF)滤除其他信道分量
      这与直接使用带通滤波器数学上等价，
      且避免了窄带BPF的群延迟和稳定性问题。
    """

    def __init__(self, config: SystemConfig, filter_bank: FilterBank):
        self.config = config
        self.filter_bank = filter_bank

    def separate(self, composite: np.ndarray) -> list:
        """
        分路: 频移+LPF分离各路信号

        参数:
            composite: 接收合路信号 (复数基带等效)
        返回:
            separated: 各路分离后的基带信号
        """
        cfg = self.config
        separated = []
        for k in range(cfg.num_channels):
            # 1) 频移到基带: 乘以 e^{-j*2π*f_c,k*t}
            t = np.arange(len(composite)) / cfg.fs
            baseband = composite * np.exp(-1j * 2 * np.pi * cfg.carrier_freqs[k] * t)
            # 2) 低通滤波 (等效带通滤波)
            filtered = self.filter_bank.apply_rx_filter(baseband, k)
            separated.append(filtered)
        return separated


class FDMTransmitter:
    """
    FDM 发射机

    完整发射链路:
      bitstream → 分路 → BPSK调制 → RRC脉冲成形 → 上变频 → 合路
    """

    def __init__(self, config: SystemConfig, filter_bank: FilterBank):
        self.config = config
        self.filter_bank = filter_bank
        self.mux = Multiplexer(config)
        self.tx_symbols_per_channel = []

    def transmit(self, bits_per_channel: list) -> np.ndarray:
        """
        发射链路: 各路比特 → 调制 → 脉冲成形 → 上变频 → 合路

        参数:
            bits_per_channel: list of ndarray, 每路输入比特
        返回:
            composite: 复数合路信号
        """
        from .modem import add_symbol_padding, bits_to_symbols

        cfg = self.config
        channel_signals = []
        self.tx_symbols_per_channel = []

        for k in range(cfg.num_channels):
            # 1) BPSK 调制
            bits = bits_per_channel[k]
            symbols = bits_to_symbols(bits)
            self.tx_symbols_per_channel.append(symbols.copy())

            # 2) RRC 脉冲成形
            upsampled = add_symbol_padding(symbols, cfg.samples_per_symbol)
            rrc = rrc_filter(
                cfg.samples_per_symbol, span=cfg.rrc_span, beta=cfg.rrc_beta
            )
            shaped = lfilter(rrc, 1.0, upsampled)

            # 3) 上变频到子载波
            t = np.arange(len(shaped)) / cfg.fs
            upconverted = shaped * np.exp(1j * 2 * np.pi * cfg.carrier_freqs[k] * t)

            channel_signals.append(upconverted)

        # 4) 合路
        composite = self.mux.combine(channel_signals)
        return composite


class FDMReceiver:
    """
    FDM 接收机

    完整接收链路:
      合路信号 → 频移+LPF分路 → RRC匹配滤波 → BPSK解调 → 合并各路比特
    """

    def __init__(self, config: SystemConfig, filter_bank: FilterBank):
        self.config = config
        self.filter_bank = filter_bank
        self.demux = Demultiplexer(config, filter_bank)
        cfg = config
        rrc = rrc_filter(cfg.samples_per_symbol, span=cfg.rrc_span, beta=cfg.rrc_beta)
        # 总延迟:
        #   LPF: filter_order // 2
        #   2×RRC (TX+RX): 2 * (len(rrc)//2)
        #   LPF在上变频前不产生额外延迟（只用于RX端）
        self._lpf_delay = cfg.filter_order // 2 if filter_bank.lowpass_filters else 0
        self._rrc_delay = len(rrc) // 2
        # RRC匹配滤波对延迟: TX RRC delay + RX RRC delay
        # 总延迟 = LPF_delay + 2 * RRC_delay
        self._total_delay = self._lpf_delay + 2 * self._rrc_delay

    def receive(self, composite: np.ndarray) -> list:
        """
        接收链路: 分路 → 匹配滤波 → 解调

        参数:
            composite: 接收合路信号 (复数)
        返回:
            rx_bits: list of ndarray, 各路解调出的比特流
        """
        from .filters import rrc_filter
        from .modem import symbols_to_bits

        cfg = self.config
        sps = cfg.samples_per_symbol

        # 1) 频移+LPF分路 (等效带通滤波分路)
        separated = self.demux.separate(composite)

        rx_bits = []
        for k in range(cfg.num_channels):
            # 2) RRC 匹配滤波
            rrc = rrc_filter(sps, span=cfg.rrc_span, beta=cfg.rrc_beta)
            matched = lfilter(rrc, 1.0, separated[k])

            # 3) 符号采样 + BPSK 硬判决
            delay = self._total_delay
            rx_syms = matched[delay::sps]

            # 截断到发射符号数
            if (
                hasattr(self, "tx_symbols_per_channel")
                and len(self.tx_symbols_per_channel) > k
            ):
                num_syms = len(self.tx_symbols_per_channel[k])
            else:
                num_syms = len(rx_syms)
            rx_syms = rx_syms[:num_syms]

            bits = symbols_to_bits(rx_syms)
            rx_bits.append(bits)

        return rx_bits

    def set_tx_symbol_counts(self, tx_sym_counts: list):
        """设置期望的各路符号数 (用于截断)"""
        self._tx_sym_counts = tx_sym_counts
