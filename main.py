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
    python main.py --save-audio  # 保存重构的音频文件
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from fdm_system.config import SystemConfig
from fdm_system.io_utils import (
    DEFAULT_AUDIO_FILE,
    DEFAULT_OUTPUT_DIR,
    prepare_output_dir,
    resolve_audio_file,
    save_audio_data,
)

SAVE_FIGS = False
NO_GUI = False
SAVE_AUDIO = False
OUTPUT_DIR = DEFAULT_OUTPUT_DIR

# 设置中文字体
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def savefig(fig, name):
    """保存图表到 output/ 目录"""
    if SAVE_FIGS:
        path = OUTPUT_DIR / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  [已保存] {path}")


def save_audio_file(audio_data, sample_rate, filename):
    """
    保存音频数据为 WAV 文件

    参数:
        audio_data: 音频数据 (浮点数, 范围 -1 到 1)
        sample_rate: 采样率 (Hz)
        filename: 输出文件名
    """
    if not SAVE_AUDIO:
        return

    filepath, npy_path = save_audio_data(audio_data, sample_rate, OUTPUT_DIR, filename)
    print(f"  [已保存音频] {filepath}")
    print(f"  [已保存数据] {npy_path}")


def parse_args(argv=None):
    """解析主仿真命令行参数。"""
    parser = argparse.ArgumentParser(description="运行频分复用通信系统仿真")
    parser.add_argument(
        "--audio",
        type=Path,
        default=DEFAULT_AUDIO_FILE,
        help="输入音频路径（默认：assets/video.mp3）",
    )
    parser.add_argument("--save", action="store_true", help="保存图表及音频")
    parser.add_argument("--no-gui", action="store_true", help="不打开图形窗口")
    parser.add_argument("--save-audio", action="store_true", help="保存重构音频")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录（默认：output）",
    )
    return parser.parse_args(argv)


def run_full_pipeline(cfg: SystemConfig, snr_db: float = None):
    """
    运行完整 FDM 通信系统仿真链路

    返回:
        dict: 包含所有中间结果的字典
    """
    if snr_db is None:
        snr_db = cfg.snr_db

    from fdm_system.channel import awgn, compute_ber
    from fdm_system.channel_coding import ConvEncoder, ViterbiDecoder
    from fdm_system.filters import FilterBank
    from fdm_system.mux_demux import FDMReceiver, FDMTransmitter
    from fdm_system.quantization import (
        compute_quantization_error,
        mu_law_decode,
        mu_law_encode,
    )
    from fdm_system.source import load_mp3
    from fdm_system.source_coding import pcm_decode, pcm_encode

    # ════════════════════════════════════════════════════════
    # Step 1: 信源 — 加载音频
    # ════════════════════════════════════════════════════════
    print("\n[步骤 1/8] 加载音频源...")
    original, src_sr = load_mp3(
        cfg.audio_file, target_sr=cfg.source_sample_rate, duration=cfg.audio_duration
    )
    print(
        f"  音频: {len(original)} 个采样点 @ {src_sr} Hz, "
        f"时长={len(original) / src_sr:.2f}秒"
    )

    # ════════════════════════════════════════════════════════
    # Step 2: μ-law 非均匀量化
    # ════════════════════════════════════════════════════════
    print("\n[步骤 2/8] μ律量化 (8比特, μ=255)...")
    quant_indices = mu_law_encode(original, bits=cfg.quant_bits, mu=cfg.mu)
    print(
        f"  量化完成: {len(quant_indices)} 个索引, 范围 [{quant_indices.min()}, {quant_indices.max()}]"
    )

    # ════════════════════════════════════════════════════════
    # Step 3: PCM 信源编码
    # ════════════════════════════════════════════════════════
    print("\n[步骤 3/8] PCM 信源编码...")
    pcm_bits = pcm_encode(quant_indices, bits_per_sample=cfg.quant_bits)
    print(f"  PCM 比特流: {len(pcm_bits)} 比特")

    # ════════════════════════════════════════════════════════
    # Step 4: 卷积码信道编码
    # ════════════════════════════════════════════════════════
    print(
        f"\n[步骤 4/8] 卷积码编码 (约束长度K={cfg.conv_constraint_length}, "
        f"码率R={cfg.conv_rate[0]}/{cfg.conv_rate[1]})..."
    )
    encoder = ConvEncoder(
        generators=cfg.conv_generators, constraint_length=cfg.conv_constraint_length
    )
    coded_bits = encoder.encode(pcm_bits)
    print(
        f"  编码后比特流: {len(coded_bits)} 比特 "
        f"(速率 {len(pcm_bits)}→{len(coded_bits)}, "
        f"效率 {len(pcm_bits) / len(coded_bits):.3f})"
    )

    # ════════════════════════════════════════════════════════
    # Step 5: 分路 + 调制 + 合路 (FDM 发射)
    # ════════════════════════════════════════════════════════
    print(f"\n[步骤 5/8] FDM 发射 ({cfg.num_channels} 信道, BPSK)...")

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
    print(f"  合路信号: {len(composite)} 个采样点 @ {cfg.fs / 1e6:.1f} MHz")

    # ════════════════════════════════════════════════════════
    # Step 6: AWGN 信道
    # ════════════════════════════════════════════════════════
    print(f"\n[步骤 6/8] AWGN 信道 (信噪比={snr_db} dB)...")
    noisy_signal = awgn(composite, snr_db)

    # ════════════════════════════════════════════════════════
    # Step 7: FDM 接收
    # ════════════════════════════════════════════════════════
    print("\n[步骤 7/8] FDM 接收 (带通分路 → 下变频 → 匹配滤波 → 解调)...")
    receiver = FDMReceiver(cfg, filter_bank)
    receiver.tx_symbols_per_channel = transmitter.tx_symbols_per_channel
    rx_bits_per_channel = receiver.receive(noisy_signal)

    # 合并各路比特
    rx_coded_bits = np.concatenate(
        [
            b[:bits_per_ch]
            if len(b) >= bits_per_ch
            else np.pad(b, (0, bits_per_ch - len(b)), "constant")
            for b in rx_bits_per_channel
        ]
    )

    # ════════════════════════════════════════════════════════
    # Step 8: 信道解码 + 信源解码 + 解量化 + 重构
    # ════════════════════════════════════════════════════════
    print("\n[步骤 8/8] 解码链路...")

    # 8a) Viterbi 译码
    decoder = ViterbiDecoder(
        generators=cfg.conv_generators, constraint_length=cfg.conv_constraint_length
    )
    decoded_pcm_bits = decoder.decode(rx_coded_bits)
    print(f"  维特比译码完成: {len(decoded_pcm_bits)} 比特")

    # 8b) PCM 解码
    rx_quant_indices = pcm_decode(decoded_pcm_bits, bits_per_sample=cfg.quant_bits)
    print(f"  PCM 解码完成: {len(rx_quant_indices)} 个索引")

    # 8c) μ-law 解量化
    peak = np.max(np.abs(original))
    reconstructed = mu_law_decode(
        rx_quant_indices, bits=cfg.quant_bits, mu=cfg.mu, peak=peak
    )

    # 8d) 对齐长度
    min_len = min(len(original), len(reconstructed))
    original_aligned = original[:min_len]
    reconstructed_aligned = reconstructed[:min_len]

    # ════════════════════════════════════════════════════════
    # 保存重构音频 (如果启用)
    # ════════════════════════════════════════════════════════
    if SAVE_AUDIO:
        # 保存原始音频作为参考
        save_audio_file(
            original_aligned,
            cfg.source_sample_rate,
            f"original_audio_snr{snr_db:.0f}dB.wav",
        )
        # 保存重构音频
        save_audio_file(
            reconstructed_aligned,
            cfg.source_sample_rate,
            f"reconstructed_audio_snr{snr_db:.0f}dB.wav",
        )
        # 保存误差信号 (原始 - 重构)
        error_signal = original_aligned - reconstructed_aligned
        save_audio_file(
            error_signal / np.max(np.abs(error_signal) + 1e-12),
            cfg.source_sample_rate,
            f"error_signal_snr{snr_db:.0f}dB.wav",
        )

    # ════════════════════════════════════════════════════════
    # 性能评估
    # ════════════════════════════════════════════════════════
    from fdm_system.source import compute_snr_audio

    audio_snr = compute_snr_audio(original, reconstructed)
    quant_err = compute_quantization_error(original_aligned, reconstructed_aligned)

    print(f"\n{'=' * 60}")
    print(f"系统性能 @ 信噪比 = {snr_db} dB")
    print(f"{'=' * 60}")
    print(f"  音频重构信噪比:        {audio_snr:.2f} dB")
    print(f"  量化信噪比 SQNR:       {quant_err['sqnr']:.2f} dB")
    print(f"  均方误差 MSE:          {quant_err['mse']:.6f}")
    print(f"  最大误差:              {quant_err['max_error']:.6f}")

    # 各路 BER (编码后比特层面)
    for k in range(n_channels):
        ber = compute_ber(tx_bits_per_channel[k], rx_bits_per_channel[k])
        print(f"  信道{k + 1} 误码率 (编码比特): {ber:.6e}")

    # 整体 BER (信息比特层面)
    # 截取到一致长度
    info_len = min(len(pcm_bits), len(decoded_pcm_bits))
    ber_info = compute_ber(pcm_bits[:info_len], decoded_pcm_bits[:info_len])
    print(f"  整体误码率 (信息比特): {ber_info:.6e}")

    # 编码效率
    coding_eff = cfg.coding_efficiency
    print(f"  编码速率:              {coding_eff:.3f}")
    print(f"  编码效率:              {coding_eff:.1%}")
    print(f"{'=' * 60}")

    # 返回所有结果
    return {
        "original": original_aligned,
        "reconstructed": reconstructed_aligned,
        "quant_indices": quant_indices,
        "pcm_bits": pcm_bits,
        "coded_bits": coded_bits,
        "composite": composite,
        "noisy": noisy_signal,
        "tx_bits_per_ch": tx_bits_per_channel,
        "rx_bits_per_ch": rx_bits_per_channel,
        "decoded_pcm_bits": decoded_pcm_bits,
        "rx_quant_indices": rx_quant_indices,
        "audio_snr": audio_snr,
        "ber_info": ber_info,
        "coding_efficiency": coding_eff,
        "filter_bank": filter_bank,
        "transmitter": transmitter,
    }


def main(argv=None):
    global NO_GUI, OUTPUT_DIR, SAVE_AUDIO, SAVE_FIGS

    args = parse_args(argv)
    SAVE_FIGS = args.save
    NO_GUI = args.no_gui
    SAVE_AUDIO = args.save_audio or args.save
    OUTPUT_DIR = prepare_output_dir(args.output_dir)
    if NO_GUI or SAVE_FIGS:
        plt.switch_backend("Agg")

    print("╔══════════════════════════════════════════════════════╗")
    print("║     FDM 频分复用通信系统 (组号 14, 卷积码)          ║")
    print("╚══════════════════════════════════════════════════════╝")

    cfg = SystemConfig()
    try:
        cfg.audio_file = resolve_audio_file(args.audio)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    cfg.summary()

    # ── 运行仿真 ──
    print("\n" + "=" * 60)
    print("运行完整系统仿真...")
    print("=" * 60)

    results = run_full_pipeline(cfg, snr_db=cfg.snr_db)

    # ── 可视化 ──
    print("\n" + "=" * 60)
    print("生成可视化图表...")
    print("=" * 60)

    from fdm_system.modem import BPSK_SYMBOLS
    from fdm_system.visualization import (
        plot_spectrum,
        plot_system_overview,
    )

    original = results["original"]
    reconstructed = results["reconstructed"]
    composite = results["composite"]
    noisy = results["noisy"]
    filter_bank = results["filter_bank"]
    tx_bits = results["tx_bits_per_ch"]
    rx_bits = results["rx_bits_per_ch"]

    # ── Figure 1: 音频波形对比 ──
    fig1, axes1 = plt.subplots(2, 1, figsize=(14, 6))
    N_show = min(2000, len(original))
    t_s = np.arange(N_show) / cfg.source_sample_rate * 1e3
    axes1[0].plot(t_s, original[:N_show], "b", linewidth=0.5)
    axes1[0].set_xlabel("时间 (毫秒)")
    axes1[0].set_ylabel("幅度")
    axes1[0].set_title("原始音频信号 (video.mp3)")
    axes1[0].grid(True, alpha=0.3)

    axes1[1].plot(t_s, reconstructed[:N_show], "g", linewidth=0.5)
    axes1[1].set_xlabel("时间 (毫秒)")
    axes1[1].set_ylabel("幅度")
    axes1[1].set_title(f"重构音频信号 (信噪比={results['audio_snr']:.1f} dB)")
    axes1[1].grid(True, alpha=0.3)
    plt.tight_layout()
    savefig(fig1, "01_audio_comparison.png")

    # ── Figure 2: 频谱分析 ──
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

    # 原始音频频谱
    ax = axes2[0, 0]
    f_orig = np.fft.fftshift(np.fft.fftfreq(len(original), 1 / cfg.source_sample_rate))
    sp_orig = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(original))) + 1e-12)
    ax.plot(f_orig / 1e3, sp_orig, "b", linewidth=0.5)
    ax.set_xlabel("频率 (千赫兹)")
    ax.set_ylabel("幅度 (分贝)")
    ax.set_title("原始音频频谱")
    ax.set_xlim([0, 22])
    ax.grid(True, alpha=0.3)

    # 合路信号频谱 (低频部分)
    ax = axes2[0, 1]
    plot_spectrum(
        composite,
        cfg.fs,
        title="FDM 合路信号频谱",
        ax=ax,
        xlim=(
            (cfg.carrier_freqs[0] - cfg.channel_spacing) / 1e6,
            (cfg.carrier_freqs[-1] + cfg.channel_spacing) / 1e6,
        ),
    )
    for f_c in cfg.carrier_freqs:
        ax.axvline(f_c / 1e6, color="red", linestyle="--", alpha=0.5, linewidth=0.8)

    # 合路信号 + 噪声频谱
    ax = axes2[1, 0]
    plot_spectrum(
        noisy,
        cfg.fs,
        title="接收信号频谱 (含噪声)",
        ax=ax,
        color="darkred",
        xlim=(
            (cfg.carrier_freqs[0] - cfg.channel_spacing) / 1e6,
            (cfg.carrier_freqs[-1] + cfg.channel_spacing) / 1e6,
        ),
    )

    # 带通滤波器组频响
    ax = axes2[1, 1]
    from scipy.signal import freqz

    colors = plt.cm.tab10(np.linspace(0, 1, cfg.num_channels))
    for k in range(cfg.num_channels):
        w, h = freqz(filter_bank.rx_bandpass_filters[k], worN=4096)
        freq = w / np.pi * (cfg.fs / 2)
        ax.plot(
            freq / 1e6,
            20 * np.log10(np.abs(h) + 1e-12),
            color=colors[k],
            linewidth=1.0,
            label=f"信道{k + 1} 带通 ({cfg.carrier_freqs[k] / 1e6:.1f} MHz)",
        )
    ax.set_xlabel("频率 (兆赫兹)")
    ax.set_ylabel("幅度 (分贝)")
    ax.set_title("接收端带通滤波器组 (分路用)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-80, 5])
    x_center = cfg.center_freq / 1e6
    ax.set_xlim([x_center - 1.5, x_center + 1.5])
    plt.tight_layout()
    savefig(fig2, "02_spectrum_analysis.png")

    # ── Figure 3: 星座图 ──
    fig3, axes3 = plt.subplots(2, (cfg.num_channels + 1) // 2, figsize=(12, 8))
    axes3 = axes3.flatten() if cfg.num_channels > 1 else [axes3]

    for k in range(cfg.num_channels):
        ax = axes3[k]
        # 从接收端抽取符号 (需重新解调获取符号)
        from fdm_system.mux_demux import FDMReceiver

        rx_temp = FDMReceiver(cfg, filter_bank)
        rx_temp.tx_symbols_per_channel = results["transmitter"].tx_symbols_per_channel
        sep = rx_temp.demux.separate(noisy)
        from scipy.signal import lfilter

        from fdm_system.filters import rrc_filter

        t_sep = np.arange(len(sep[k])) / cfg.fs
        bb = sep[k] * np.exp(-1j * 2 * np.pi * cfg.carrier_freqs[k] * t_sep)
        rrc = rrc_filter(cfg.samples_per_symbol, span=cfg.rrc_span, beta=cfg.rrc_beta)
        matched = lfilter(rrc, 1.0, bb)
        delay = rx_temp._total_delay
        rx_syms = matched[delay :: cfg.samples_per_symbol][: cfg.num_symbols]
        n_plot = min(500, len(rx_syms))
        ax.scatter(
            rx_syms[:n_plot].real,
            rx_syms[:n_plot].imag,
            s=3,
            alpha=0.4,
            color="blue",
            label="接收符号",
        )
        ax.scatter(
            BPSK_SYMBOLS.real,
            BPSK_SYMBOLS.imag,
            s=80,
            marker="x",
            color="red",
            linewidths=2,
            label="参考星座点",
        )
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
        ax.set_xlabel("同相分量 I")
        ax.set_ylabel("正交分量 Q")
        ax.set_title(f"信道{k + 1} BPSK, 中心频率={cfg.carrier_freqs[k] / 1e6:.1f} MHz")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    for k in range(cfg.num_channels, len(axes3)):
        axes3[k].set_visible(False)
    plt.tight_layout()
    savefig(fig3, "03_constellations.png")

    # ── Figure 4: 系统总览 ──
    fig4 = plot_system_overview(
        cfg,
        original,
        reconstructed,
        composite,
        rx_bits,
        tx_bits,
        save_path=(OUTPUT_DIR / "04_system_overview.png" if SAVE_FIGS else None),
    )
    if not SAVE_FIGS:
        savefig(fig4, "04_system_overview.png")

    # ── Figure 5: BER-SNR 快速扫描 ──
    print("\n" + "=" * 60)
    print("BER-SNR 快速扫描...")
    print("=" * 60)

    # 使用较短音频段做快速 BER 扫描
    snr_range = np.arange(-2, 18, 2)
    ber_coded_list = []
    ber_uncoded_list = []

    # 准备未编码基线: 仅用 PCM bits 直接 BPSK 传输
    for snr in snr_range:
        # 编码版本
        r2 = run_full_pipeline(cfg, snr_db=float(snr))
        ber_coded_list.append(r2["ber_info"])
        print(f"  信噪比={snr:3d} dB: 误码率(编码)={r2['ber_info']:.2e}")

    # 未编码版本 (禁用信道编码) — 用相同配置但不编码
    original_coding = cfg.enable_channel_coding
    cfg.enable_channel_coding = False
    for snr in snr_range:
        r3 = run_full_pipeline(cfg, snr_db=float(snr))
        ber_uncoded_list.append(r3["ber_info"])
        print(f"  信噪比={snr:3d} dB: 误码率(未编码)={r3['ber_info']:.2e}")
    cfg.enable_channel_coding = original_coding

    fig5, ax5 = plt.subplots(figsize=(10, 6))
    ax5.semilogy(
        snr_range,
        np.maximum(ber_uncoded_list, 1e-8),
        "ro--",
        linewidth=1.5,
        markersize=6,
        label="未编码 BPSK",
    )
    ax5.semilogy(
        snr_range,
        np.maximum(ber_coded_list, 1e-8),
        "bs-",
        linewidth=1.5,
        markersize=6,
        label=f"卷积码 (约束长度K={cfg.conv_constraint_length}, 码率R={cfg.coding_rate:.2f})",
    )

    # BPSK 理论曲线
    from scipy.special import erfc

    snr_lin = 10 ** (snr_range.astype(np.float64) / 10)
    ber_theory = 0.5 * erfc(np.sqrt(snr_lin))
    ax5.semilogy(
        snr_range, ber_theory, "k--", linewidth=1.0, alpha=0.5, label="BPSK 理论值"
    )

    ax5.set_xlabel("信噪比 SNR (分贝)")
    ax5.set_ylabel("误码率 BER")
    ax5.set_title("BER-SNR 性能对比: 卷积码 vs 未编码")
    ax5.grid(True, which="both", alpha=0.3)
    ax5.legend()
    ax5.set_ylim([1e-6, 1])

    # 编码效率标注
    ax5.text(
        0.95,
        0.05,
        f"编码速率: {cfg.coding_rate:.3f}\n"
        f"编码效率: {cfg.coding_efficiency:.1%}\n"
        f"约束长度: K={cfg.conv_constraint_length}",
        transform=ax5.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    savefig(fig5, "05_ber_snr.png")

    print("\n" + "=" * 60)
    print("仿真完成!")
    if SAVE_AUDIO:
        print(f"音频文件已保存到: {OUTPUT_DIR}")
    print("=" * 60)

    if not NO_GUI:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
