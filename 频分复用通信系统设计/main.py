"""
FDM 频分复用通信系统 — 主仿真脚本 (组号 14)
=============================================

完整信号链路:
  信源(video.mp3) → 抽样 → μ-law量化 → PCM编码 → 卷积编码
      → 分路 → BPSK调制 → RRC成形 → 上变频 → 合路
      → AWGN信道
      → BPF分路 → 下变频 → RRC匹配滤波 → BPSK解调
      → 合并 → Viterbi译码 → PCM解码 → μ-law解量化 → 内插

用法:
    python main.py               # 运行仿真并显示图表
    python main.py --save        # 保存所有图表到 /output 目录
    python main.py --no-gui      # 不显示图表 (仅保存)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from fdm_system.config import SystemConfig

# ── 命令行参数 ──
SAVE_FIGS = '--save' in sys.argv
NO_GUI = '--no-gui' in sys.argv

if NO_GUI or SAVE_FIGS:
    matplotlib.use('Agg')

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def savefig(fig, name):
    """保存图表到 output/ 目录"""
    if SAVE_FIGS:
        path = os.path.join(OUTPUT_DIR, name)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  [Saved] {path}")


def run_full_pipeline(cfg: SystemConfig, snr_db: float = None):
    """
    运行完整 FDM 通信系统仿真链路

    返回:
        dict: 包含所有中间结果的字典
    """
    if snr_db is None:
        snr_db = cfg.snr_db

    from fdm_system.source import load_mp3
    from fdm_system.quantization import mu_law_encode, mu_law_decode, compute_quantization_error
    from fdm_system.source_coding import pcm_encode, pcm_decode
    from fdm_system.channel_coding import ConvEncoder, ViterbiDecoder
    from fdm_system.filters import FilterBank
    from fdm_system.mux_demux import FDMTransmitter, FDMReceiver
    from fdm_system.channel import awgn, compute_ber

    # ════════════════════════════════════════════════════════
    # Step 1: 信源 — 加载音频
    # ════════════════════════════════════════════════════════
    print("\n[Step 1/8] Loading audio source...")
    original, src_sr = load_mp3(
        cfg.audio_file,
        target_sr=cfg.source_sample_rate,
        duration=cfg.audio_duration
    )
    print(f"  Audio: {len(original)} samples @ {src_sr} Hz, "
          f"duration={len(original)/src_sr:.2f}s")

    # ════════════════════════════════════════════════════════
    # Step 2: μ-law 非均匀量化
    # ════════════════════════════════════════════════════════
    print("\n[Step 2/8] μ-law quantization (8-bit, μ=255)...")
    quant_indices = mu_law_encode(original, bits=cfg.quant_bits, mu=cfg.mu)
    print(f"  Quantized: {len(quant_indices)} indices, range [{quant_indices.min()}, {quant_indices.max()}]")

    # ════════════════════════════════════════════════════════
    # Step 3: PCM 信源编码
    # ════════════════════════════════════════════════════════
    print("\n[Step 3/8] PCM source coding...")
    pcm_bits = pcm_encode(quant_indices, bits_per_sample=cfg.quant_bits)
    print(f"  PCM bitstream: {len(pcm_bits)} bits")

    # ════════════════════════════════════════════════════════
    # Step 4: 卷积码信道编码
    # ════════════════════════════════════════════════════════
    print(f"\n[Step 4/8] Convolutional coding (K={cfg.conv_constraint_length}, "
          f"R={cfg.conv_rate[0]}/{cfg.conv_rate[1]})...")
    encoder = ConvEncoder(
        generators=cfg.conv_generators,
        constraint_length=cfg.conv_constraint_length
    )
    coded_bits = encoder.encode(pcm_bits)
    print(f"  Coded bitstream: {len(coded_bits)} bits "
          f"(rate {len(pcm_bits)}→{len(coded_bits)}, "
          f"efficiency {len(pcm_bits)/len(coded_bits):.3f})")

    # ════════════════════════════════════════════════════════
    # Step 5: 分路 + 调制 + 合路 (FDM 发射)
    # ════════════════════════════════════════════════════════
    print(f"\n[Step 5/8] FDM transmission ({cfg.num_channels} channels, BPSK)...")

    # 将编码 bitstream 按路均分
    n_channels = cfg.num_channels
    total_bits = len(coded_bits)
    # 确保每路比特数是 BPSK 符号数的整数倍
    bits_per_ch = total_bits // n_channels
    # 让每路比特数对 1 取整 (BPSK: 1 bit/symbol)
    bits_per_ch -= bits_per_ch % 1

    # 更新 num_symbols 和 total_samples
    cfg.num_symbols = bits_per_ch  # BPSK: 1 bit per symbol
    cfg.total_samples = cfg.num_symbols * cfg.samples_per_symbol

    tx_bits_per_channel = []
    for k in range(n_channels):
        start = k * bits_per_ch
        end = start + bits_per_ch
        tx_bits_per_channel.append(coded_bits[start:end])

    filter_bank = FilterBank(cfg)
    transmitter = FDMTransmitter(cfg, filter_bank)
    composite = transmitter.transmit(tx_bits_per_channel)
    print(f"  Composite signal: {len(composite)} samples @ {cfg.fs/1e6:.1f} MHz")

    # ════════════════════════════════════════════════════════
    # Step 6: AWGN 信道
    # ════════════════════════════════════════════════════════
    print(f"\n[Step 6/8] AWGN channel (SNR={snr_db} dB)...")
    noisy_signal = awgn(composite, snr_db)

    # ════════════════════════════════════════════════════════
    # Step 7: FDM 接收
    # ════════════════════════════════════════════════════════
    print(f"\n[Step 7/8] FDM reception (BPF demux → downconvert → MF → demod)...")
    receiver = FDMReceiver(cfg, filter_bank)
    receiver.tx_symbols_per_channel = transmitter.tx_symbols_per_channel
    rx_bits_per_channel = receiver.receive(noisy_signal)

    # 合并各路比特
    rx_coded_bits = np.concatenate([
        b[:bits_per_ch] if len(b) >= bits_per_ch
        else np.pad(b, (0, bits_per_ch - len(b)), 'constant')
        for b in rx_bits_per_channel
    ])

    # ════════════════════════════════════════════════════════
    # Step 8: 信道解码 + 信源解码 + 解量化 + 重构
    # ════════════════════════════════════════════════════════
    print(f"\n[Step 8/8] Decoding chain...")

    # 8a) Viterbi 译码
    decoder = ViterbiDecoder(
        generators=cfg.conv_generators,
        constraint_length=cfg.conv_constraint_length
    )
    decoded_pcm_bits = decoder.decode(rx_coded_bits)
    print(f"  Viterbi decoded: {len(decoded_pcm_bits)} bits")

    # 8b) PCM 解码
    rx_quant_indices = pcm_decode(decoded_pcm_bits, bits_per_sample=cfg.quant_bits)
    print(f"  PCM decoded: {len(rx_quant_indices)} indices")

    # 8c) μ-law 解量化
    peak = np.max(np.abs(original))
    reconstructed = mu_law_decode(rx_quant_indices, bits=cfg.quant_bits, mu=cfg.mu, peak=peak)

    # 8d) 对齐长度
    min_len = min(len(original), len(reconstructed))
    original_aligned = original[:min_len]
    reconstructed_aligned = reconstructed[:min_len]

    # ════════════════════════════════════════════════════════
    # 性能评估
    # ════════════════════════════════════════════════════════
    from fdm_system.source import compute_snr_audio
    audio_snr = compute_snr_audio(original, reconstructed)
    quant_err = compute_quantization_error(original_aligned, reconstructed_aligned)

    print(f"\n{'='*60}")
    print(f"System Performance @ SNR = {snr_db} dB")
    print(f"{'='*60}")
    print(f"  Audio Reconstruction SNR: {audio_snr:.2f} dB")
    print(f"  SQNR:                     {quant_err['sqnr']:.2f} dB")
    print(f"  MSE:                      {quant_err['mse']:.6f}")
    print(f"  Max Error:                {quant_err['max_error']:.6f}")

    # 各路 BER (编码后比特层面)
    for k in range(n_channels):
        ber = compute_ber(tx_bits_per_channel[k], rx_bits_per_channel[k])
        print(f"  Ch{k+1} BER (coded bits):   {ber:.6e}")

    # 整体 BER (信息比特层面)
    # 截取到一致长度
    info_len = min(len(pcm_bits), len(decoded_pcm_bits))
    ber_info = compute_ber(pcm_bits[:info_len], decoded_pcm_bits[:info_len])
    print(f"  Overall BER (info bits):  {ber_info:.6e}")

    # 编码效率
    coding_eff = cfg.coding_efficiency
    print(f"  Coding Rate:              {coding_eff:.3f}")
    print(f"  Coding Efficiency:        {coding_eff:.1%}")
    print(f"{'='*60}")

    # 返回所有结果
    return {
        'original': original_aligned,
        'reconstructed': reconstructed_aligned,
        'quant_indices': quant_indices,
        'pcm_bits': pcm_bits,
        'coded_bits': coded_bits,
        'composite': composite,
        'noisy': noisy_signal,
        'tx_bits_per_ch': tx_bits_per_channel,
        'rx_bits_per_ch': rx_bits_per_channel,
        'decoded_pcm_bits': decoded_pcm_bits,
        'rx_quant_indices': rx_quant_indices,
        'audio_snr': audio_snr,
        'ber_info': ber_info,
        'coding_efficiency': coding_eff,
        'filter_bank': filter_bank,
        'transmitter': transmitter,
    }


def main():
    print("╔══════════════════════════════════════════════════════╗")
    print("║     FDM 频分复用通信系统 (组号 14, 卷积码)          ║")
    print("╚══════════════════════════════════════════════════════╝")

    cfg = SystemConfig()
    cfg.summary()

    # ── 运行仿真 ──
    print("\n" + "=" * 60)
    print("Running Full System Simulation...")
    print("=" * 60)

    results = run_full_pipeline(cfg, snr_db=cfg.snr_db)

    # ── 可视化 ──
    print("\n" + "=" * 60)
    print("Generating visualizations...")
    print("=" * 60)

    from fdm_system.visualization import (
        plot_waveform_real, plot_spectrum, plot_constellation,
        plot_eye_diagram, plot_system_overview
    )
    from fdm_system.modem import BPSK_SYMBOLS

    original = results['original']
    reconstructed = results['reconstructed']
    composite = results['composite']
    noisy = results['noisy']
    filter_bank = results['filter_bank']
    tx_bits = results['tx_bits_per_ch']
    rx_bits = results['rx_bits_per_ch']

    # ── Figure 1: 音频波形对比 ──
    fig1, axes1 = plt.subplots(2, 1, figsize=(14, 6))
    N_show = min(2000, len(original))
    t_s = np.arange(N_show) / cfg.source_sample_rate * 1e3
    axes1[0].plot(t_s, original[:N_show], 'b', linewidth=0.5)
    axes1[0].set_xlabel('Time (ms)')
    axes1[0].set_ylabel('Amplitude')
    axes1[0].set_title('Original Audio Signal (video.mp3)')
    axes1[0].grid(True, alpha=0.3)

    axes1[1].plot(t_s, reconstructed[:N_show], 'g', linewidth=0.5)
    axes1[1].set_xlabel('Time (ms)')
    axes1[1].set_ylabel('Amplitude')
    axes1[1].set_title(f'Reconstructed Audio (SNR={results["audio_snr"]:.1f} dB)')
    axes1[1].grid(True, alpha=0.3)
    plt.tight_layout()
    savefig(fig1, '01_audio_comparison.png')

    # ── Figure 2: 频谱分析 ──
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

    # 原始音频频谱
    ax = axes2[0, 0]
    f_orig = np.fft.fftshift(np.fft.fftfreq(len(original), 1/cfg.source_sample_rate))
    sp_orig = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(original)))+1e-12)
    ax.plot(f_orig/1e3, sp_orig, 'b', linewidth=0.5)
    ax.set_xlabel('Frequency (kHz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title('Original Audio Spectrum')
    ax.set_xlim([0, 22])
    ax.grid(True, alpha=0.3)

    # 合路信号频谱 (低频部分)
    ax = axes2[0, 1]
    plot_spectrum(composite, cfg.fs, title='Composite FDM Spectrum', ax=ax,
                  xlim=((cfg.carrier_freqs[0]-cfg.channel_spacing)/1e6,
                        (cfg.carrier_freqs[-1]+cfg.channel_spacing)/1e6))
    for f_c in cfg.carrier_freqs:
        ax.axvline(f_c/1e6, color='red', linestyle='--', alpha=0.5, linewidth=0.8)

    # 合路信号 + 噪声频谱
    ax = axes2[1, 0]
    plot_spectrum(noisy, cfg.fs, title='Received Signal Spectrum (with Noise)',
                  ax=ax, color='darkred',
                  xlim=((cfg.carrier_freqs[0]-cfg.channel_spacing)/1e6,
                        (cfg.carrier_freqs[-1]+cfg.channel_spacing)/1e6))

    # 带通滤波器组频响
    ax = axes2[1, 1]
    from scipy.signal import freqz
    colors = plt.cm.tab10(np.linspace(0, 1, cfg.num_channels))
    for k in range(cfg.num_channels):
        w, h = freqz(filter_bank.rx_bandpass_filters[k], worN=4096)
        freq = w / np.pi * (cfg.fs/2)
        ax.plot(freq/1e6, 20*np.log10(np.abs(h)+1e-12),
                color=colors[k], linewidth=1.0,
                label=f'Ch{k+1} BPF ({cfg.carrier_freqs[k]/1e6:.1f} MHz)')
    ax.set_xlabel('Frequency (MHz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title('Receiver BPF Bank for Demultiplexing')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-80, 5])
    x_center = cfg.center_freq / 1e6
    ax.set_xlim([x_center - 1.5, x_center + 1.5])
    plt.tight_layout()
    savefig(fig2, '02_spectrum_analysis.png')

    # ── Figure 3: 星座图 ──
    fig3, axes3 = plt.subplots(2, (cfg.num_channels+1)//2, figsize=(12, 8))
    axes3 = axes3.flatten() if cfg.num_channels > 1 else [axes3]

    for k in range(cfg.num_channels):
        ax = axes3[k]
        # 从接收端抽取符号 (需重新解调获取符号)
        from fdm_system.mux_demux import FDMReceiver
        rx_temp = FDMReceiver(cfg, filter_bank)
        rx_temp.tx_symbols_per_channel = results['transmitter'].tx_symbols_per_channel
        sep = rx_temp.demux.separate(noisy)
        from scipy.signal import lfilter
        from fdm_system.filters import rrc_filter
        t_sep = np.arange(len(sep[k])) / cfg.fs
        bb = sep[k] * np.exp(-1j*2*np.pi*cfg.carrier_freqs[k]*t_sep)
        rrc = rrc_filter(cfg.samples_per_symbol, span=cfg.rrc_span, beta=cfg.rrc_beta)
        matched = lfilter(rrc, 1.0, bb)
        delay = rx_temp._total_delay
        rx_syms = matched[delay::cfg.samples_per_symbol][:cfg.num_symbols]
        n_plot = min(500, len(rx_syms))
        ax.scatter(rx_syms[:n_plot].real, rx_syms[:n_plot].imag,
                   s=3, alpha=0.4, color='blue', label='Rx')
        ax.scatter(BPSK_SYMBOLS.real, BPSK_SYMBOLS.imag,
                   s=80, marker='x', color='red', linewidths=2, label='Ref')
        ax.axhline(0, color='gray', linewidth=0.5)
        ax.axvline(0, color='gray', linewidth=0.5)
        ax.set_xlabel('I'); ax.set_ylabel('Q')
        ax.set_title(f'Ch{k+1} BPSK, fc={cfg.carrier_freqs[k]/1e6:.1f} MHz')
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    for k in range(cfg.num_channels, len(axes3)):
        axes3[k].set_visible(False)
    plt.tight_layout()
    savefig(fig3, '03_constellations.png')

    # ── Figure 4: 系统总览 ──
    fig4 = plot_system_overview(cfg, original, reconstructed, composite,
                                 rx_bits, tx_bits,
                                 save_path=(os.path.join(OUTPUT_DIR, '04_system_overview.png') if SAVE_FIGS else None))
    if not SAVE_FIGS:
        savefig(fig4, '04_system_overview.png')

    # ── Figure 5: BER-SNR 快速扫描 ──
    print("\n" + "=" * 60)
    print("BER-SNR Quick Scan...")
    print("=" * 60)

    from fdm_system.channel import compute_ber

    # 使用较短音频段做快速 BER 扫描
    snr_range = np.arange(-2, 18, 2)
    ber_coded_list = []
    ber_uncoded_list = []

    # 准备未编码基线: 仅用 PCM bits 直接 BPSK 传输
    for snr in snr_range:
        # 编码版本
        r2 = run_full_pipeline(cfg, snr_db=float(snr))
        ber_coded_list.append(r2['ber_info'])
        print(f"  SNR={snr:3d} dB: BER(coded)={r2['ber_info']:.2e}")

    # 未编码版本 (禁用信道编码) — 用相同配置但不编码
    original_coding = cfg.enable_channel_coding
    cfg.enable_channel_coding = False
    for snr in snr_range:
        r3 = run_full_pipeline(cfg, snr_db=float(snr))
        ber_uncoded_list.append(r3['ber_info'])
    cfg.enable_channel_coding = original_coding

    fig5, ax5 = plt.subplots(figsize=(10, 6))
    ax5.semilogy(snr_range, np.maximum(ber_uncoded_list, 1e-8), 'ro--',
                 linewidth=1.5, markersize=6, label='Uncoded BPSK')
    ax5.semilogy(snr_range, np.maximum(ber_coded_list, 1e-8), 'bs-',
                 linewidth=1.5, markersize=6,
                 label=f'Conv Code (K={cfg.conv_constraint_length}, R={cfg.coding_rate:.2f})')

    # BPSK 理论曲线
    from scipy.special import erfc
    snr_lin = 10**(snr_range.astype(np.float64) / 10)
    ber_theory = 0.5 * erfc(np.sqrt(snr_lin))
    ax5.semilogy(snr_range, ber_theory, 'k--', linewidth=1.0, alpha=0.5, label='BPSK Theory')

    ax5.set_xlabel('SNR (dB)')
    ax5.set_ylabel('BER')
    ax5.set_title('BER-SNR Performance: Convolutional Code vs Uncoded')
    ax5.grid(True, which='both', alpha=0.3)
    ax5.legend()
    ax5.set_ylim([1e-6, 1])

    # 编码效率标注
    ax5.text(0.95, 0.05,
             f'Coding Rate: {cfg.coding_rate:.3f}\n'
             f'Coding Efficiency: {cfg.coding_efficiency:.1%}\n'
             f'Constraint Length: K={cfg.conv_constraint_length}',
             transform=ax5.transAxes, fontsize=9,
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    savefig(fig5, '05_ber_snr.png')

    print("\n" + "=" * 60)
    print("Simulation Complete!")
    print("=" * 60)

    if not NO_GUI:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    main()
