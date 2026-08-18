"""
可视化与分析模块
-----------------
频谱图 / 星座图 / 眼图 / BER-SNR 曲线 / 信号波形 / 编码分析
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def plot_spectrum(
    signal: np.ndarray,
    fs: float,
    title: str = "Spectrum",
    ax: plt.Axes = None,
    color: str = "b",
    label: str = None,
    xlim: tuple = None,
):
    """绘制信号频谱"""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    N = len(signal)
    f = np.fft.fftshift(np.fft.fftfreq(N, 1 / fs))
    spectrum = np.fft.fftshift(np.fft.fft(signal))
    magnitude = 20 * np.log10(np.abs(spectrum) + 1e-12)
    ax.plot(f / 1e6, magnitude, color=color, label=label, linewidth=0.8)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if xlim:
        ax.set_xlim(xlim)
    if label:
        ax.legend()
    return ax


def plot_constellation(
    symbols: np.ndarray,
    title: str = "Constellation",
    ax: plt.Axes = None,
    ref_symbols: np.ndarray = None,
):
    """绘制 BPSK 星座图"""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(symbols.real, symbols.imag, s=3, alpha=0.6, label="Received")
    if ref_symbols is not None:
        ax.scatter(
            ref_symbols.real,
            ref_symbols.imag,
            s=50,
            marker="x",
            color="red",
            linewidths=2,
            label="Reference",
        )
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    if ref_symbols is not None:
        ax.legend(loc="upper right")
    return ax


def plot_eye_diagram(
    signal: np.ndarray,
    sps: int,
    title: str = "Eye Diagram",
    ax: plt.Axes = None,
    num_traces: int = 200,
):
    """绘制 BPSK 眼图"""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    usable = len(signal) // sps * sps
    data = signal[:usable].reshape(-1, sps)
    t = np.arange(sps) / sps
    traces = min(num_traces, len(data))
    for i in range(traces):
        ax.plot(t, data[i].real, color="blue", alpha=0.15, linewidth=0.5)
    ax.set_xlabel("Symbol Period")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


def plot_waveform(
    signal: np.ndarray,
    fs: float,
    title: str = "Waveform",
    ax: plt.Axes = None,
    color: str = "b",
    num_samples: int = 500,
    plot_envelope: bool = True,
):
    """绘制时域波形"""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    N = min(num_samples, len(signal))
    t = np.arange(N) / fs
    ax.plot(t, signal[:N].real, color=color, linewidth=0.6, alpha=0.8)
    if plot_envelope and np.iscomplexobj(signal):
        envelope = np.abs(signal[:N])
        ax.plot(t, envelope, color="red", linewidth=1.0, alpha=0.7, label="Envelope")
        ax.plot(t, -envelope, color="red", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if plot_envelope and np.iscomplexobj(signal):
        ax.legend()
    return ax


def plot_waveform_real(
    signal: np.ndarray,
    fs: float,
    title: str = "Signal Waveform",
    ax: plt.Axes = None,
    color: str = "b",
    num_samples: int = 500,
):
    """绘制实数信号时域波形"""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    N = min(num_samples, len(signal))
    t = np.arange(N) / fs
    ax.plot(t, signal[:N], color=color, linewidth=0.5, alpha=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


def plot_multi_spectrum(
    signals: list,
    fs: float,
    labels: list,
    title: str = "Multi-Signal Spectrum",
    xlim: tuple = None,
    figsize: tuple = (12, 6),
):
    """在同一张图上绘制多路信号的频谱"""
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(signals)))
    for s, label, c in zip(signals, labels, colors):
        N = len(s)
        f = np.fft.fftshift(np.fft.fftfreq(N, 1 / fs))
        spectrum = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(s))) + 1e-12)
        ax.plot(f / 1e6, spectrum, label=label, color=c, linewidth=0.8)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)
    if xlim:
        ax.set_xlim(xlim)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_ber_curve(
    snr_range: np.ndarray,
    ber_curves: dict,
    title: str = "BER-SNR Performance",
    theoretical: dict = None,
    figsize: tuple = (10, 6),
):
    """
    绘制 BER-SNR 曲线

    参数:
        snr_range:    SNR 范围 (dB)
        ber_curves:   {label: ber_array, ...}
        theoretical:  {label: ber_array, ...} 理论曲线
    """
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(ber_curves)))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p"]

    for (label, ber), c, m in zip(ber_curves.items(), colors, markers):
        ax.semilogy(
            snr_range,
            ber,
            marker=m,
            color=c,
            label=label,
            linewidth=1.5,
            markersize=5,
            linestyle="-",
        )

    if theoretical:
        for (label, ber), c in zip(theoretical.items(), colors):
            ax.semilogy(
                snr_range,
                ber,
                "--",
                color=c,
                label=f"{label} (theory)",
                linewidth=1.5,
                alpha=0.7,
            )

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("BER")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_ylim([1e-5, 1])
    return fig


def plot_coding_analysis(
    snr_range: np.ndarray,
    ber_coded: np.ndarray,
    ber_uncoded: np.ndarray,
    coding_rate: float,
    constraint_length: int,
    title: str = "Coding Analysis",
    ax: plt.Axes = None,
    figsize: tuple = (10, 6),
):
    """
    绘制编码性能分析图: 编码 vs 未编码 BER 对比

    参数:
        snr_range:         SNR 范围
        ber_coded:         编码后 BER
        ber_uncoded:       未编码 BER
        coding_rate:       码率 R
        constraint_length: 约束长度 K
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    ax.semilogy(
        snr_range,
        np.maximum(ber_uncoded, 1e-10),
        "ro--",
        linewidth=1.5,
        markersize=6,
        label="Uncoded BPSK",
    )
    ax.semilogy(
        snr_range,
        np.maximum(ber_coded, 1e-10),
        "bs-",
        linewidth=1.5,
        markersize=6,
        label=f"Conv Code (K={constraint_length}, R={coding_rate:.2f})",
    )

    # 计算编码增益
    ber_ref = 1e-4
    gain_text = ""
    for ber_arr, label in [(ber_uncoded, "Uncoded"), (ber_coded, "Coded")]:
        idx = np.argmax(ber_arr < ber_ref)
        if idx > 0:
            interp_snr = snr_range[idx - 1] + (snr_range[idx] - snr_range[idx - 1]) * (
                np.log10(ber_ref) - np.log10(ber_arr[idx - 1])
            ) / (np.log10(ber_arr[idx] + 1e-30) - np.log10(ber_arr[idx - 1] + 1e-30))
            gain_text += f"{label} SNR@{ber_ref:.0e}: {interp_snr:.1f} dB\n"

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("BER")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_ylim([1e-6, 1])

    # 添加编码效率标注
    ax.text(
        0.95,
        0.05,
        f"Coding Rate: {coding_rate:.3f}\n"
        f"Coding Efficiency: {coding_rate:.1%}\n"
        f"Constraint Length: K={constraint_length}",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    return ax.get_figure() if ax.figure else ax


def plot_system_overview(
    config,
    original_signal: np.ndarray,
    reconstructed: np.ndarray,
    composite: np.ndarray,
    rx_bits: list,
    tx_bits: list,
    save_path: str = None,
):
    """
    绘制系统总览图
    """
    from .modem import BPSK_SYMBOLS

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    cfg = config
    colors = plt.cm.tab10(np.linspace(0, 1, cfg.num_channels))

    # 1) 原始音频信号时域
    ax1 = fig.add_subplot(gs[0, 0])
    N_show = min(2000, len(original_signal))
    t_s = np.arange(N_show) / cfg.source_sample_rate * 1e3  # ms
    ax1.plot(t_s, original_signal[:N_show], "b", linewidth=0.5)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Original Audio Signal")
    ax1.grid(True, alpha=0.3)

    # 2) 重构音频信号
    ax2 = fig.add_subplot(gs[0, 1])
    N_rec = min(2000, len(reconstructed))
    t_r = np.arange(N_rec) / cfg.source_sample_rate * 1e3
    ax2.plot(t_r, reconstructed[:N_rec], "g", linewidth=0.5)
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Amplitude")
    ax2.set_title("Reconstructed Audio Signal")
    ax2.grid(True, alpha=0.3)

    # 3) 合路信号频谱
    ax3 = fig.add_subplot(gs[0, 2])
    f = np.fft.fftshift(np.fft.fftfreq(len(composite), 1 / cfg.fs))
    spect = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(composite))) + 1e-12)
    ax3.plot(f / 1e6, spect, "navy", linewidth=0.8)
    for k in range(cfg.num_channels):
        ax3.axvline(
            cfg.carrier_freqs[k] / 1e6,
            color="red",
            linestyle="--",
            alpha=0.5,
            linewidth=0.8,
        )
    ax3.set_xlabel("Frequency (MHz)")
    ax3.set_ylabel("Magnitude (dB)")
    ax3.set_title("Composite FDM Signal Spectrum")
    ax3.grid(True, alpha=0.3)

    # 4) 合路信号时域
    ax4 = fig.add_subplot(gs[1, :2])
    N_c = min(400, len(composite))
    t_c = np.arange(N_c) / cfg.fs * 1e6  # μs
    ax4.plot(t_c, composite[:N_c].real, "navy", linewidth=0.5, alpha=0.8)
    ax4.plot(
        t_c, np.abs(composite[:N_c]), "red", linewidth=1.0, alpha=0.6, label="Envelope"
    )
    ax4.set_xlabel("Time (μs)")
    ax4.set_ylabel("Amplitude")
    ax4.set_title("Composite FDM Signal — Time Domain")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    # 5) 星座图
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.scatter(
        BPSK_SYMBOLS.real,
        BPSK_SYMBOLS.imag,
        s=100,
        marker="x",
        color="red",
        linewidths=2,
        label="Reference",
    )
    ax5.axhline(0, color="gray", linewidth=0.5)
    ax5.axvline(0, color="gray", linewidth=0.5)
    ax5.set_xlabel("I")
    ax5.set_ylabel("Q")
    ax5.set_title("BPSK Constellation")
    ax5.set_aspect("equal")
    ax5.grid(True, alpha=0.3)
    ax5.legend()

    # 6) BER 柱状图
    ax6 = fig.add_subplot(gs[2, :2])
    from .channel import compute_ber

    ber_values = []
    ch_labels = []
    for k in range(cfg.num_channels):
        ber = compute_ber(tx_bits[k], rx_bits[k]) if tx_bits and rx_bits else 0
        ber_values.append(ber)
        ch_labels.append(f"Ch{k + 1}\nBPSK\n{cfg.carrier_freqs[k] / 1e6:.1f}MHz")
    bars = ax6.bar(
        range(cfg.num_channels), ber_values, color=colors[: cfg.num_channels]
    )
    ax6.set_xticks(range(cfg.num_channels))
    ax6.set_xticklabels(ch_labels, fontsize=8)
    ax6.set_ylabel("BER")
    ax6.set_title("Bit Error Rate per Channel")
    ax6.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, ber_values):
        if val > 0:
            ax6.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    # 7) 系统参数
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis("off")
    params = (
        f"System Parameters\n"
        f"{'─' * 25}\n"
        f"Group: {cfg.group_number} (Conv Code)\n"
        f"Center Freq: {cfg.center_freq / 1e9:.1f} GHz\n"
        f"Channels: {cfg.num_channels}\n"
        f"Modulation: BPSK\n"
        f"Quantization: μ-law 8-bit\n"
        f"Conv Code: K={cfg.conv_constraint_length}, "
        f"R={cfg.conv_rate[0]}/{cfg.conv_rate[1]}\n"
        f"Coding Rate: {cfg.coding_rate:.3f}\n"
        f"Source: {cfg.audio_file}"
    )
    ax7.text(
        0.05,
        0.95,
        params,
        transform=ax7.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8),
    )

    plt.suptitle("FDM Communication System Overview", fontsize=14, fontweight="bold")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
