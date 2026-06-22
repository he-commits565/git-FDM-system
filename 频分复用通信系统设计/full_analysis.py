"""
FDM 频分复用通信系统 — 完整仿真与分析 (组号 14)
===============================================

分析内容:
  1) 信源分析 — 音频波形与频谱
  2) 量化分析 — μ-law vs 均匀量化 SQNR 对比
  3) 信道编码效率分析 — 编码前后 BER 对比
  4) 卷积码不同参数对比 — 不同约束长度/码率的 BER-SNR 曲线
  5) 滤波器设计与频响分析
  6) 系统综合总览
  7) PDF 报告生成

重点: 同一编码算法(卷积码)在不同参数下的 BER-SNR 曲线对比

用法:
    python full_analysis.py
    在 output/ 目录下保存所有图表和 PDF 报告
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import lfilter, freqz
from scipy.special import erfc

from fdm_system.config import SystemConfig
from fdm_system.source import load_mp3, compute_snr_audio
from fdm_system.quantization import (
    mu_law_encode, mu_law_decode, compute_quantization_error,
    uniform_quantize, uniform_dequantize
)
from fdm_system.source_coding import pcm_encode, pcm_decode
from fdm_system.channel_coding import (
    ConvEncoder, ViterbiDecoder,
    compute_coding_rate, compute_coding_efficiency
)
from fdm_system.filters import (
    FilterBank, rrc_filter, design_lowpass_filter,
    design_bandpass_filter, plot_filter_response
)
from fdm_system.mux_demux import FDMTransmitter, FDMReceiver
from fdm_system.channel import awgn, compute_ber
from fdm_system.modem import BPSK_SYMBOLS

# ── 输出目录 ──
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def savefig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  [Saved] {path}")
    plt.close(fig)


# ════════════════════════════════════════════════════════════
# 全局配置
# ════════════════════════════════════════════════════════════
cfg = SystemConfig()
cfg.audio_duration = 0.15  # 使用短音频加速分析

print("=" * 60)
print("FDM 频分复用通信系统 — 完整仿真分析")
print(f"组号: {cfg.group_number} (卷积码)")
print(f"中心频率: {cfg.center_freq/1e9:.1f} GHz")
print("=" * 60)


# ════════════════════════════════════════════════════════════
# 1. 信源分析
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[1/7] Source Analysis")
print("=" * 60)

original, src_sr = load_mp3(cfg.audio_file, target_sr=cfg.source_sample_rate,
                            duration=cfg.audio_duration)
print(f"  Audio: {len(original)} samples @ {src_sr} Hz, {len(original)/src_sr:.2f}s")

fig1, axes1 = plt.subplots(2, 2, figsize=(14, 8))

# 波形
ax = axes1[0, 0]
N_show = min(5000, len(original))
t_ms = np.arange(N_show) / src_sr * 1e3
ax.plot(t_ms, original[:N_show], 'b', linewidth=0.4)
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Amplitude')
ax.set_title('Original Audio Waveform (video.mp3)')
ax.grid(True, alpha=0.3)

# 频谱
ax = axes1[0, 1]
f_orig = np.fft.fftshift(np.fft.fftfreq(len(original), 1/src_sr))
sp_orig = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(original)))+1e-12)
ax.plot(f_orig/1e3, sp_orig, 'b', linewidth=0.6)
ax.set_xlabel('Frequency (kHz)')
ax.set_ylabel('Magnitude (dB)')
ax.set_title('Original Audio Spectrum')
ax.set_xlim([0, src_sr/2000])
ax.grid(True, alpha=0.3)

# 直方图
ax = axes1[1, 0]
ax.hist(original, bins=100, color='steelblue', alpha=0.7, density=True)
ax.set_xlabel('Amplitude')
ax.set_ylabel('Probability Density')
ax.set_title('Amplitude Distribution')
ax.grid(True, alpha=0.3)

# 自相关
ax = axes1[1, 1]
max_lag = min(500, len(original)//4)
corr = np.correlate(original[:len(original)//2], original[:len(original)//2], mode='full')
lags = np.arange(-max_lag, max_lag+1)
center = len(corr)//2
ax.plot(lags/src_sr*1e3, corr[center-max_lag:center+max_lag+1], 'b', linewidth=0.6)
ax.set_xlabel('Lag (ms)')
ax.set_ylabel('Autocorrelation')
ax.set_title('Audio Autocorrelation')
ax.grid(True, alpha=0.3)

plt.tight_layout()
savefig(fig1, '01_source_analysis.png')
print("  [OK] Source analysis complete")


# ════════════════════════════════════════════════════════════
# 2. 量化分析: μ-law vs Uniform
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[2/7] Quantization Analysis: μ-law vs Uniform")
print("=" * 60)

mu_values = [15, 63, 127, 255]
bits_to_test = [4, 6, 8, 10]
peak = np.max(np.abs(original))

# μ-law vs uniform SQNR for different bits
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

# SQNR vs bits
ax = axes2[0, 0]
for mu_val, color in zip(mu_values, ['red', 'green', 'blue', 'purple']):
    sqnr_list = []
    for b in bits_to_test:
        idx = mu_law_encode(original, bits=b, mu=mu_val)
        recon = mu_law_decode(idx, bits=b, mu=mu_val, peak=peak)
        min_l = min(len(original), len(recon))
        err = compute_quantization_error(original[:min_l], recon[:min_l])
        sqnr_list.append(err['sqnr'])
    ax.plot(bits_to_test, sqnr_list, 'o-', color=color, linewidth=1.5,
            label=f'μ={mu_val}')

# Uniform baseline
uni_sqnr = []
for b in bits_to_test:
    idx = uniform_quantize(original, bits=b)
    recon = uniform_dequantize(idx, bits=b, peak=peak)
    min_l = min(len(original), len(recon))
    err = compute_quantization_error(original[:min_l], recon[:min_l])
    uni_sqnr.append(err['sqnr'])
ax.plot(bits_to_test, uni_sqnr, 'ks--', linewidth=1.5, label='Uniform')

ax.set_xlabel('Quantization Bits')
ax.set_ylabel('SQNR (dB)')
ax.set_title('SQNR vs Quantization Bits')
ax.legend()
ax.grid(True, alpha=0.3)

# μ-law 压缩特性曲线
ax = axes2[0, 1]
x_curve = np.linspace(-1, 1, 500)
for mu_val, color in zip(mu_values, ['red', 'green', 'blue', 'purple']):
    from fdm_system.quantization import mu_law_compress
    y_curve = mu_law_compress(x_curve, mu_val)
    ax.plot(x_curve, y_curve, color=color, linewidth=1.5, label=f'μ={mu_val}')
ax.plot(x_curve, x_curve, 'k--', linewidth=1.0, alpha=0.5, label='Linear')
ax.set_xlabel('Input (normalized)')
ax.set_ylabel('Output (normalized)')
ax.set_title('μ-law Compression Characteristic')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

# 量化误差分布
ax = axes2[1, 0]
idx_8 = mu_law_encode(original, bits=8, mu=255)
recon_8 = mu_law_decode(idx_8, bits=8, mu=255, peak=peak)
min_l = min(len(original), len(recon_8))
err_8 = original[:min_l] - recon_8[:min_l]
ax.hist(err_8, bins=80, color='coral', alpha=0.7, density=True)
ax.axvline(0, color='black', linestyle='--', linewidth=1)
ax.set_xlabel('Quantization Error')
ax.set_ylabel('Probability Density')
ax.set_title('Quantization Error Distribution (μ=255, 8-bit)')
ax.grid(True, alpha=0.3)

# 量化阶距可视化
ax = axes2[1, 1]
# 展示量化阶距的非均匀性
levels = 2**8
y_quant = np.linspace(-1, 1, levels)
from fdm_system.quantization import mu_law_expand
x_quant = mu_law_expand(y_quant, 255)
diffs = np.diff(x_quant)
ax.plot(range(len(diffs)), diffs, 'b', linewidth=0.5)
ax.set_xlabel('Quantization Level')
ax.set_ylabel('Step Size')
ax.set_title('μ-law Quantization Step Size (μ=255, 8-bit)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
savefig(fig2, '02_quantization_analysis.png')

# SQNR 数值表
print("\n  SQNR Comparison (dB):")
print(f"  {'Bits':<6} {'Uniform':<12} {'μ=15':<12} {'μ=63':<12} {'μ=127':<12} {'μ=255':<12}")
for i, b in enumerate(bits_to_test):
    mu_sqnrs = []
    for mu_val in mu_values:
        idx = mu_law_encode(original, bits=b, mu=mu_val)
        recon = mu_law_decode(idx, bits=b, mu=mu_val, peak=peak)
        ml = min(len(original), len(recon))
        err = compute_quantization_error(original[:ml], recon[:ml])
        mu_sqnrs.append(err['sqnr'])
    print(f"  {b:<6} {uni_sqnr[i]:<12.2f} {mu_sqnrs[0]:<12.2f} "
          f"{mu_sqnrs[1]:<12.2f} {mu_sqnrs[2]:<12.2f} {mu_sqnrs[3]:<12.2f}")

print("  [OK] Quantization analysis complete")


# ════════════════════════════════════════════════════════════
# 3. 卷积码编码效率与 BER 分析 (核心)
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[3/7] Convolutional Code: BER-SNR Analysis")
print("=" * 60)

# 使用更短的数据段加速 (BER 分析是计算密集型的)
test_duration = 0.15  # 150ms
test_audio, _ = load_mp3(cfg.audio_file, target_sr=cfg.source_sample_rate,
                          duration=test_duration)
peak_test = np.max(np.abs(test_audio))

# 编码参数
quant_bits = cfg.quant_bits
snr_range = np.arange(0, 18, 3)  # 更大的步长减少耗时

# ── 3a) 不同约束长度对比 (相同码率 1/2) ──
conv_configs = [
    {'K': 3, 'gens': [0o5, 0o7], 'label': 'K=3, R=1/2'},
    {'K': 5, 'gens': [0o23, 0o35], 'label': 'K=5, R=1/2'},
    {'K': 7, 'gens': [0o133, 0o171], 'label': 'K=7, R=1/2'},
]

ber_results_K = {}  # {label: [ber_list]}
ber_uncoded = []

for snr in snr_range:
    # 未编码基线
    idx = mu_law_encode(test_audio, bits=quant_bits, mu=255)
    pcm_bits = pcm_encode(idx, quant_bits)

    # 分路数
    n_ch = cfg.num_channels
    bits_per_ch = len(pcm_bits) // n_ch
    bits_per_ch -= bits_per_ch % 1

    cfg.num_symbols = bits_per_ch
    cfg.total_samples = bits_per_ch * cfg.samples_per_symbol
    filter_bank = FilterBank(cfg)

    tx_bits_uc = [pcm_bits[k*bits_per_ch:(k+1)*bits_per_ch] for k in range(n_ch)]
    transmitter = FDMTransmitter(cfg, filter_bank)
    composite = transmitter.transmit(tx_bits_uc)
    noisy = awgn(composite, snr)
    receiver = FDMReceiver(cfg, filter_bank)
    rx_bits_uc = receiver.receive(noisy)
    rx_pcm_uc = np.concatenate([
        b[:bits_per_ch] if len(b)>=bits_per_ch else np.pad(b,(0,bits_per_ch-len(b)))
        for b in rx_bits_uc
    ])
    ber_u = compute_ber(pcm_bits[:len(rx_pcm_uc)], rx_pcm_uc)
    ber_uncoded.append(ber_u)

    for conf in conv_configs:
        encoder = ConvEncoder(generators=conf['gens'], constraint_length=conf['K'])
        coded = encoder.encode(pcm_bits)

        bits_per_ch_c = len(coded) // n_ch
        bits_per_ch_c -= bits_per_ch_c % 1
        cfg.num_symbols = bits_per_ch_c
        cfg.total_samples = bits_per_ch_c * cfg.samples_per_symbol

        filter_bank = FilterBank(cfg)
        tx_bits = [coded[k*bits_per_ch_c:(k+1)*bits_per_ch_c] for k in range(n_ch)]
        transmitter = FDMTransmitter(cfg, filter_bank)
        composite_c = transmitter.transmit(tx_bits)
        noisy_c = awgn(composite_c, snr)
        receiver = FDMReceiver(cfg, filter_bank)
        rx_bits_c = receiver.receive(noisy_c)
        rx_coded = np.concatenate([
            b[:bits_per_ch_c] if len(b)>=bits_per_ch_c else np.pad(b,(0,bits_per_ch_c-len(b)))
            for b in rx_bits_c
        ])

        decoder = ViterbiDecoder(generators=conf['gens'], constraint_length=conf['K'])
        decoded = decoder.decode(rx_coded)
        min_l = min(len(pcm_bits), len(decoded))
        ber_c = compute_ber(pcm_bits[:min_l], decoded[:min_l])

        if conf['label'] not in ber_results_K:
            ber_results_K[conf['label']] = []
        ber_results_K[conf['label']].append(ber_c)

    print(f"  SNR={snr:3d}dB: Uncoded={ber_u:.2e}, "
          + " ".join([f"{k}={ber_results_K[k][-1]:.2e}" for k in ber_results_K]))

# ── 3b) 不同码率对比 (相同约束长度 K=7, 凿孔) ──
print("\n  --- Different Code Rates (K=7, punctured) ---")
rate_configs = [
    {'rate': (1, 2), 'label': 'R=1/2'},
    {'rate': (2, 3), 'label': 'R=2/3'},
]

ber_results_rate = {}

test_audio2, _ = load_mp3(cfg.audio_file, target_sr=cfg.source_sample_rate,
                           duration=0.1)
peak_test2 = np.max(np.abs(test_audio2))
idx2 = mu_law_encode(test_audio2, bits=quant_bits, mu=255)
pcm_bits2 = pcm_encode(idx2, quant_bits)

for snr in snr_range:
    for rc in rate_configs:
        encoder = ConvEncoder(generators=cfg.conv_generators,
                              constraint_length=cfg.conv_constraint_length)
        if rc['rate'] == (1, 2):
            coded2 = encoder.encode(pcm_bits2)
        else:
            coded2 = encoder.encode_punctured(pcm_bits2, rc['rate'])

        n_ch = cfg.num_channels
        bpch = len(coded2) // n_ch
        bpch -= bpch % 1
        cfg.num_symbols = bpch
        cfg.total_samples = bpch * cfg.samples_per_symbol

        filter_bank = FilterBank(cfg)
        tx_bits = [coded2[k*bpch:(k+1)*bpch] for k in range(n_ch)]
        transmitter = FDMTransmitter(cfg, filter_bank)
        composite_c2 = transmitter.transmit(tx_bits)
        noisy_c2 = awgn(composite_c2, snr)
        receiver = FDMReceiver(cfg, filter_bank)
        rx_bits_c2 = receiver.receive(noisy_c2)
        rx_coded2 = np.concatenate([
            b[:bpch] if len(b)>=bpch else np.pad(b,(0,bpch-len(b)))
            for b in rx_bits_c2
        ])

        decoder = ViterbiDecoder(generators=cfg.conv_generators,
                                  constraint_length=cfg.conv_constraint_length)
        if rc['rate'] == (1, 2):
            decoded2 = decoder.decode(rx_coded2)
        else:
            decoded2 = decoder.decode_punctured(rx_coded2, rc['rate'])

        min_l = min(len(pcm_bits2), len(decoded2))
        ber_r = compute_ber(pcm_bits2[:min_l], decoded2[:min_l])

        if rc['label'] not in ber_results_rate:
            ber_results_rate[rc['label']] = []
        ber_results_rate[rc['label']].append(ber_r)

    print(f"  SNR={snr:3d}dB: "
          + " ".join([f"{k}={ber_results_rate[k][-1]:.2e}" for k in ber_results_rate]))

# ── 绘图 ──
fig3, axes3 = plt.subplots(1, 2, figsize=(16, 6))

# 左: 不同约束长度
ax = axes3[0]
ax.semilogy(snr_range, np.maximum(ber_uncoded, 1e-8), 'ko--',
            linewidth=1.5, markersize=6, label='Uncoded BPSK')
colors_K = ['#2196F3', '#FF9800', '#4CAF50']
markers = ['s', '^', 'D']
for (label, ber_list), c, m in zip(ber_results_K.items(), colors_K, markers):
    ax.semilogy(snr_range, np.maximum(ber_list, 1e-8),
                marker=m, color=c, linewidth=1.5, markersize=6, label=label)
# 理论
snr_lin = 10**(snr_range.astype(np.float64)/10)
ax.semilogy(snr_range, 0.5*erfc(np.sqrt(snr_lin)), 'k--',
            linewidth=1.0, alpha=0.4, label='BPSK Theory')
ax.set_xlabel('SNR (dB)')
ax.set_ylabel('BER')
ax.set_title('Convolutional Code: Different Constraint Lengths')
ax.grid(True, which='both', alpha=0.3)
ax.legend(fontsize=9)
ax.set_ylim([1e-5, 1])

# 右: 不同码率
ax = axes3[1]
colors_r = ['#2196F3', '#FF5722', '#9C27B0']
for (label, ber_list), c, m in zip(ber_results_rate.items(), colors_r,
                                    ['s', '^', 'o']):
    ax.semilogy(snr_range, np.maximum(ber_list, 1e-8),
                marker=m, color=c, linewidth=1.5, markersize=6, label=label)
ax.semilogy(snr_range, np.maximum(ber_uncoded, 1e-8), 'ko--',
            linewidth=1.5, markersize=6, label='Uncoded BPSK')
ax.set_xlabel('SNR (dB)')
ax.set_ylabel('BER')
ax.set_title('Convolutional Code: Different Code Rates (K=7)')
ax.grid(True, which='both', alpha=0.3)
ax.legend(fontsize=9)
ax.set_ylim([1e-5, 1])

plt.tight_layout()
savefig(fig3, '03_coding_ber_analysis.png')

# 编码效率分析表
print(f"\n  Coding Efficiency Analysis:")
print(f"  {'Config':<25} {'Code Rate':<12} {'Efficiency':<12} {'BER@10dB':<14}")
for label, ber_list in {**ber_results_K, **ber_results_rate}.items():
    if 'K=' in label:
        for conf in conv_configs:
            if conf['label'] == label:
                K_val = conf['K']
                rate = 0.5
                break
    else:
        K_val = 7
        rate = float(label.split('=')[1].split('/')[0]) / float(label.split('=')[1].split('/')[1])
    idx10 = min(range(len(snr_range)), key=lambda i: abs(snr_range[i]-10))
    print(f"  {label:<25} {rate:<12.3f} {rate:<12.1%} {ber_list[idx10]:<14.2e}")

print("  [OK] Coding analysis complete")


# ════════════════════════════════════════════════════════════
# 4. 滤波器分析
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[4/7] Filter Analysis")
print("=" * 60)

# 该分析使用 cfg 当前的 num_symbols (可能已被修改)，参数可能不同，
# 统一用初始系统参数运行一个快速的滤波器绘制即可
# 重建滤波器组
fb_cfg = SystemConfig()
fb_cfg.audio_duration = 0.1
fb = FilterBank(fb_cfg)

fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))

# RRC 脉冲成形滤波器频响
ax = axes4[0, 0]
import matplotlib as mpl
for beta, color in [(0.15, 'blue'), (0.25, 'green'), (0.35, 'red'), (0.5, 'orange'), (0.75, 'purple')]:
    taps_b = rrc_filter(fb_cfg.samples_per_symbol, span=6, beta=beta)
    w, h = freqz(taps_b, worN=2048)
    freq = w / np.pi * (fb_cfg.fs/2)
    ax.plot(freq/1e6, 20*np.log10(np.abs(h)+1e-12), linewidth=1.0, label=f'β={beta}')
ax.set_xlabel('Frequency (MHz)')
ax.set_ylabel('Magnitude (dB)')
ax.set_title('RRC Frequency Response vs Roll-off Factor')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim([-80, 5])
ax.set_xlim([0, 0.5])

# 接收端带通滤波器组
ax = axes4[0, 1]
colors_f = plt.cm.tab10(np.linspace(0, 1, fb_cfg.num_channels))
for k in range(fb_cfg.num_channels):
    w, h = freqz(fb.rx_bandpass_filters[k], worN=4096)
    freq = w / np.pi * (fb_cfg.fs/2)
    ax.plot(freq/1e6, 20*np.log10(np.abs(h)+1e-12),
            color=colors_f[k], linewidth=1.0,
            label=f'Ch{k+1} BPF ({fb_cfg.carrier_freqs[k]/1e6:.1f} MHz)')
ax.set_xlabel('Frequency (MHz)')
ax.set_ylabel('Magnitude (dB)')
ax.set_title('Receiver BPF Bank')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim([-80, 5])
xlim = ((fb_cfg.carrier_freqs[0]-fb_cfg.channel_spacing)/1e6,
        (fb_cfg.carrier_freqs[-1]+fb_cfg.channel_spacing)/1e6)
ax.set_xlim(xlim)

# 滤波器阶数对过渡带的影响
ax = axes4[1, 0]
orders = np.arange(31, 200, 16)
for order in [31, 63, 95, 127, 191]:
    taps_o = design_lowpass_filter(fb_cfg.filter_bandwidth/2, fb_cfg.fs, order)
    w, h = freqz(taps_o, worN=2048)
    freq = w / np.pi * (fb_cfg.fs/2)
    ax.plot(freq/1e6, 20*np.log10(np.abs(h)+1e-12), linewidth=1.0, alpha=0.8, label=f'N={order}')
ax.set_xlabel('Frequency (MHz)')
ax.set_ylabel('Magnitude (dB)')
ax.set_title('LPF Frequency Response vs Order')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim([-80, 5])
ax.set_xlim([0, 1])

# RRC 脉冲时域响应
ax = axes4[1, 1]
rrc_taps = rrc_filter(fb_cfg.samples_per_symbol, span=6, beta=0.35)
t_rrc = (np.arange(len(rrc_taps)) - len(rrc_taps)//2) / fb_cfg.samples_per_symbol
ax.plot(t_rrc, rrc_taps, 'b-', linewidth=1.5)
# 叠加 RC (RRC自卷积) 显示零交点
rc_taps = lfilter(rrc_taps, 1.0, rrc_taps)
t_rc = (np.arange(len(rc_taps)) - len(rc_taps)//2) / fb_cfg.samples_per_symbol
ax.plot(t_rc, rc_taps/max(rc_taps)*max(rrc_taps), 'r--', linewidth=1.0, alpha=0.6, label='RC (RRC*RRC)')
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Time (symbol periods)')
ax.set_ylabel('Amplitude')
ax.set_title('RRC Impulse Response (β=0.35)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
savefig(fig4, '04_filter_analysis.png')
print("  [OK] Filter analysis complete")


# ════════════════════════════════════════════════════════════
# 5. 系统频谱分析 (单次仿真)
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[5/7] System Spectrum Analysis")
print("=" * 60)

# 简短的仿真用于频谱展示
spec_cfg = SystemConfig()
spec_cfg.audio_duration = 1.0
spec_audio, _ = load_mp3(spec_cfg.audio_file, target_sr=spec_cfg.source_sample_rate,
                          duration=spec_cfg.audio_duration)
spec_peak = np.max(np.abs(spec_audio))
spec_idx = mu_law_encode(spec_audio, bits=spec_cfg.quant_bits, mu=spec_cfg.mu)
spec_pcm = pcm_encode(spec_idx, spec_cfg.quant_bits)
encoder = ConvEncoder(generators=spec_cfg.conv_generators,
                       constraint_length=spec_cfg.conv_constraint_length)
spec_coded = encoder.encode(spec_pcm)

n_ch = spec_cfg.num_channels
bpch = len(spec_coded) // n_ch
bpch -= bpch % 1
spec_cfg.num_symbols = bpch
spec_cfg.total_samples = bpch * spec_cfg.samples_per_symbol

spec_fb = FilterBank(spec_cfg)
spec_tx_bits = [spec_coded[k*bpch:(k+1)*bpch] for k in range(n_ch)]
spec_tx = FDMTransmitter(spec_cfg, spec_fb)
spec_comp = spec_tx.transmit(spec_tx_bits)

fig5, axes5 = plt.subplots(2, 3, figsize=(18, 10))

# 各阶段频谱: 基带符号 → 成形后 → 上变频后 → 合路 → AWGN → 分路后
k = 0
sps = spec_cfg.samples_per_symbol
from fdm_system.modem import bits_to_symbols, add_symbol_padding

syms = spec_tx.tx_symbols_per_channel[k]
up = add_symbol_padding(syms, sps)
N_fft = 4096
f_axis = np.fft.fftshift(np.fft.fftfreq(N_fft, 1/spec_cfg.fs))

# (0,0) 基带符号频谱
ax = axes5[0, 0]
spect_u = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(up[:N_fft])))+1e-12)
ax.plot(f_axis/1e6, spect_u, 'b', linewidth=0.6)
ax.set_xlabel('Frequency (MHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('BPSK Baseband (Upsampled)')
ax.set_xlim([-1.5, 1.5]); ax.grid(True, alpha=0.3)

# (0,1) RRC成形后
ax = axes5[0, 1]
rrc = rrc_filter(sps, span=6, beta=0.35)
shaped = lfilter(rrc, 1.0, up)
spect_s = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(shaped[:N_fft])))+1e-12)
ax.plot(f_axis/1e6, spect_s, 'b', linewidth=0.6)
ax.set_xlabel('Frequency (MHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('After RRC Pulse Shaping')
ax.set_xlim([-1.5, 1.5]); ax.grid(True, alpha=0.3)

# (0,2) 上变频后
ax = axes5[0, 2]
t_ch = np.arange(len(shaped)) / spec_cfg.fs
upconv = shaped * np.exp(1j * 2*np.pi * spec_cfg.carrier_freqs[k] * t_ch)
spect_up = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(upconv[:N_fft])))+1e-12)
ax.plot(f_axis/1e6, spect_up, 'navy', linewidth=0.6)
ax.axvline(spec_cfg.carrier_freqs[k]/1e6, color='red', linestyle='--', alpha=0.5)
ax.set_xlabel('Frequency (MHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title(f'Ch1 Upconverted (fc={spec_cfg.carrier_freqs[k]/1e6:.1f}MHz)')
ax.grid(True, alpha=0.3)

# (1,0) 合路信号频谱
ax = axes5[1, 0]
spect_c = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(spec_comp)))+1e-12)
f_c = np.fft.fftshift(np.fft.fftfreq(len(spec_comp), 1/spec_cfg.fs))
ax.plot(f_c/1e6, spect_c, 'darkgreen', linewidth=0.6)
for fc_k in spec_cfg.carrier_freqs:
    ax.axvline(fc_k/1e6, color='red', linestyle='--', alpha=0.5, linewidth=0.8)
ax.set_xlabel('Frequency (MHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('Composite FDM Signal Spectrum')
ax.grid(True, alpha=0.3)

# (1,1) 接收信号 (AWGN SNR=10dB)
ax = axes5[1, 1]
noisy_10 = awgn(spec_comp, snr_db=10)
spect_n = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(noisy_10)))+1e-12)
ax.plot(f_c/1e6, spect_n, 'darkred', linewidth=0.6, alpha=0.7)
for fc_k in spec_cfg.carrier_freqs:
    ax.axvline(fc_k/1e6, color='red', linestyle='--', alpha=0.5, linewidth=0.8)
ax.set_xlabel('Frequency (MHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('After AWGN (SNR=10dB)')
ax.grid(True, alpha=0.3)

# (1,2) 分路后 Ch1 基带
ax = axes5[1, 2]
rx_temp = FDMReceiver(spec_cfg, spec_fb)
sep = rx_temp.demux.separate(noisy_10)
t_sep = np.arange(len(sep[k])) / spec_cfg.fs
bb = sep[k] * np.exp(-1j*2*np.pi*spec_cfg.carrier_freqs[k]*t_sep)
spect_b = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(bb[:N_fft])))+1e-12)
ax.plot(f_axis/1e6, spect_b, 'purple', linewidth=0.6)
ax.set_xlabel('Frequency (MHz)'); ax.set_ylabel('Magnitude (dB)')
ax.set_title('Ch1 After Demux + Downconvert')
ax.set_xlim([-1.5, 1.5]); ax.grid(True, alpha=0.3)

plt.tight_layout()
savefig(fig5, '05_spectrum_stages.png')
print("  [OK] Spectrum analysis complete")


# ════════════════════════════════════════════════════════════
# 6. 编码增益深度分析
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[6/7] Coding Gain Analysis")
print("=" * 60)

# 使用 BER-K 结果计算编码增益
fig6, axes6 = plt.subplots(1, 2, figsize=(16, 6))

# 编码增益 vs SNR
ax = axes6[0]
ber_ref_unc = np.array(ber_uncoded)
for (label, ber_list), c in zip(ber_results_K.items(), colors_K):
    ber_coded_arr = np.array(ber_list)
    gain = 10 * np.log10(np.maximum(ber_ref_unc, 1e-12) /
                         np.maximum(ber_coded_arr, 1e-12))
    ax.plot(snr_range, gain, '-o', color=c, linewidth=1.5, markersize=5, label=label)
ax.set_xlabel('SNR (dB)')
ax.set_ylabel('Coding Gain (dB)')
ax.set_title('Coding Gain vs SNR')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axhline(0, color='gray', linestyle='--', alpha=0.5)

# 编码效率 vs 约束长度的权衡
ax = axes6[1]
K_values = [conf['K'] for conf in conv_configs]
# 从 BER 结果中取 SNR=8dB 时的 BER
snr_target_idx = min(range(len(snr_range)), key=lambda i: abs(snr_range[i]-8))
ber_at_snr = [np.array(ber_results_K[conf['label']])[snr_target_idx]
              for conf in conv_configs]
ax.barh(range(len(K_values)), ber_at_snr, color=colors_K, tick_label=[f'K={k}' for k in K_values])
ax.set_xlabel('BER @ SNR=8dB')
ax.set_title('BER vs Constraint Length (SNR=8dB, R=1/2)')
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
savefig(fig6, '06_coding_gain.png')

# 编码效率表
print(f"\n  Coding Efficiency Summary:")
print(f"  {'Constraint Length':<20} {'Code Rate':<12} {'Efficiency':<12} {'Coding Gain@10dB':<18}")
for conf in conv_configs:
    label = conf['label']
    K = conf['K']
    ber_arr = np.array(ber_results_K[label])
    idx10 = min(range(len(snr_range)), key=lambda i: abs(snr_range[i]-10))
    gain10 = 10*np.log10(max(ber_ref_unc[idx10], 1e-12) / max(ber_arr[idx10], 1e-12))
    print(f"  K={K:<18} {'1/2':<12} {0.5:<12.1%} {gain10:.2f} dB")

print("  [OK] Coding gain analysis complete")


# ════════════════════════════════════════════════════════════
# 7. 系统综合总览
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[7/7] System Overview")
print("=" * 60)

fig7 = plt.figure(figsize=(20, 14))
gs = fig7.add_gridspec(4, 4, hspace=0.35, wspace=0.3)

# (0,0)-(0,1): 系统框图
ax_arch = fig7.add_subplot(gs[0, :2])
ax_arch.set_xlim([0, 16])
ax_arch.set_ylim([0, 6])
ax_arch.axis('off')
blocks = [
    (0.2, 3.5, 1.5, 1.2, 'Audio\nSource', '#e8f5e9'),
    (2.0, 3.5, 1.5, 1.2, 'Sampling\n+ μ-law Quant', '#c8e6c9'),
    (3.8, 3.5, 1.3, 1.2, 'PCM\nEncode', '#bbdefb'),
    (5.4, 3.5, 1.3, 1.2, 'Conv.\nEncoder', '#b3e5fc'),
    (7.0, 3.5, 1.2, 1.2, 'Split+\nBPSK', '#e1bee7'),
    (8.5, 3.5, 1.2, 1.2, 'RRC+\n↑Conv', '#f3e5f5'),
    (10.0, 3.5, 1.0, 1.2, 'MUX\nΣ', '#ffccbc'),
    (11.3, 3.5, 1.2, 1.2, 'AWGN\nCh.', '#ef9a9a'),
    (11.3, 2.0, 1.2, 1.2, 'BPF\nDemux', '#80cbc4'),
    (10.0, 2.0, 1.0, 1.2, '↓Conv\n+RRC', '#ce93d8'),
    (8.5, 2.0, 1.2, 1.2, 'Demod\n+Merge', '#90caf9'),
    (7.0, 2.0, 1.2, 1.2, 'Viterbi\nDecoder', '#a5d6a7'),
    (5.4, 2.0, 1.3, 1.2, 'PCM\nDecode', '#fff9c4'),
    (3.8, 2.0, 1.3, 1.2, 'μ-law\nExpand', '#ffe0b2'),
    (2.0, 2.0, 1.5, 1.2, 'Interp.\nOutput', '#ffab91'),
]
for x, y, w, h, txt, color in blocks:
    rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='black',
                          linewidth=1.2, alpha=0.85)
    ax_arch.add_patch(rect)
    ax_arch.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=7, fontweight='bold')
# 箭头
arrow_pairs = [(1.7,4.1,2.0,4.1),(3.5,4.1,3.8,4.1),(5.1,4.1,5.4,4.1),
               (6.7,4.1,7.0,4.1),(8.2,4.1,8.5,4.1),(9.7,4.1,10.0,4.1),
               (11.0,4.1,11.3,4.1),(11.9,3.5,11.9,3.2),(11.3,2.6,10.0,2.6),
               (9.6,2.6,8.5,2.6),(8.2,2.6,7.0,2.6),(6.7,2.6,5.4,2.6),
               (5.1,2.6,3.8,2.6),(3.5,2.6,2.0,2.6)]
for x1,y1,x2,y2 in arrow_pairs:
    ax_arch.annotate('', xy=(x2,y2), xytext=(x1,y1),
                      arrowprops=dict(arrowstyle='->', lw=1.2))
ax_arch.set_title('FDM Communication System Block Diagram', fontsize=13, fontweight='bold', loc='left')

# (0,2)-(0,3): 系统参数
ax_params = fig7.add_subplot(gs[0, 2:])
ax_params.axis('off')
params_text = (
    f"System Configuration\n"
    f"{'─'*28}\n"
    f"  Group: {cfg.group_number} (Conv Code)\n"
    f"  Center Freq: {cfg.center_freq/1e9:.1f} GHz\n"
    f"  Channels: {cfg.num_channels}\n"
    f"  Modulation: BPSK\n"
    f"  Quantization: μ-law 8-bit (μ={cfg.mu})\n"
    f"  Channel Coding: Convolutional\n"
    f"    K={cfg.conv_constraint_length}, R={cfg.conv_rate[0]}/{cfg.conv_rate[1]}\n"
    f"  Symbol Rate: {cfg.symbol_rate/1e3:.0f} ksps\n"
    f"  System Sample Rate: {cfg.fs/1e6:.1f} MHz\n"
    f"  RRC: β={cfg.rrc_beta}, span={cfg.rrc_span}\n"
    f"  Source: {cfg.audio_file}\n"
    f"  Audio SR: {cfg.source_sample_rate/1e3:.1f} kHz"
)
ax_params.text(0.05, 0.95, params_text, transform=ax_params.transAxes,
               fontsize=9, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='#f5f5f5', alpha=0.8))

# (1,0)-(1,1): 原始/重构音频对比
ax_t1 = fig7.add_subplot(gs[1, :2])
ax_t1.plot(t_ms[:2000], original[:2000], 'b', linewidth=0.4, alpha=0.7, label='Original')
# 重构(用最后一次仿真结果)
idx_final = mu_law_encode(original, bits=8, mu=255)
recon_final = mu_law_decode(idx_final, bits=8, mu=255, peak=np.max(np.abs(original)))
min_l_final = min(len(original), len(recon_final))
ax_t1.plot(t_ms[:min(min_l_final, 2000)], recon_final[:2000], 'r--', linewidth=0.6, alpha=0.7, label='Reconstructed')
ax_t1.set_xlabel('Time (ms)'); ax_t1.set_ylabel('Amplitude')
ax_t1.set_title('Audio Signal: Original vs Reconstructed (μ=255, 8-bit)')
ax_t1.legend(fontsize=8); ax_t1.grid(True, alpha=0.3)

# (1,2)-(1,3): 合路信号频谱
ax_f = fig7.add_subplot(gs[1, 2:])
spect_cv = 20*np.log10(np.abs(np.fft.fftshift(np.fft.fft(spec_comp)))+1e-12)
f_cv = np.fft.fftshift(np.fft.fftfreq(len(spec_comp), 1/spec_cfg.fs))
ax_f.plot(f_cv/1e6, spect_cv, 'darkgreen', linewidth=0.6)
for fc_k in spec_cfg.carrier_freqs:
    ax_f.axvline(fc_k/1e6, color='red', linestyle='--', alpha=0.6, linewidth=0.8)
ax_f.set_xlabel('Frequency (MHz)'); ax_f.set_ylabel('Magnitude (dB)')
ax_f.set_title('Composite FDM Signal Spectrum')
ax_f.set_xlim([(spec_cfg.carrier_freqs[0]-spec_cfg.channel_spacing)/1e6,
               (spec_cfg.carrier_freqs[-1]+spec_cfg.channel_spacing)/1e6])
ax_f.grid(True, alpha=0.3)

# (2,0)-(2,1): BER-SNR 对比图 (不同K)
ax_ber = fig7.add_subplot(gs[2, :2])
ax_ber.semilogy(snr_range, np.maximum(ber_uncoded, 1e-8), 'ko--', linewidth=1.5, markersize=6, label='Uncoded BPSK')
for (label, ber_list), c, m in zip(ber_results_K.items(), colors_K, markers):
    ax_ber.semilogy(snr_range, np.maximum(ber_list, 1e-8), marker=m, color=c, linewidth=1.5, markersize=6, label=label)
snr_lin_f = 10**(snr_range.astype(np.float64)/10)
ax_ber.semilogy(snr_range, 0.5*erfc(np.sqrt(snr_lin_f)), 'k--', linewidth=1.0, alpha=0.4, label='BPSK Theory')
ax_ber.set_xlabel('SNR (dB)'); ax_ber.set_ylabel('BER')
ax_ber.set_title('BER-SNR: Convolutional Code Performance')
ax_ber.grid(True, which='both', alpha=0.3); ax_ber.legend(fontsize=9); ax_ber.set_ylim([1e-5, 1])

# (2,2): 编码增益
ax_gain = fig7.add_subplot(gs[2, 2])
for (label, ber_list), c in zip(ber_results_K.items(), colors_K):
    gain = 10*np.log10(np.maximum(np.array(ber_uncoded), 1e-12) / np.maximum(np.array(ber_list), 1e-12))
    ax_gain.plot(snr_range, gain, '-o', color=c, linewidth=1.5, markersize=4, label=label)
ax_gain.set_xlabel('SNR (dB)'); ax_gain.set_ylabel('Coding Gain (dB)')
ax_gain.set_title('Coding Gain')
ax_gain.legend(fontsize=8); ax_gain.grid(True, alpha=0.3)
ax_gain.axhline(0, color='gray', linestyle='--', alpha=0.5)

# (2,3): 星座图 (BPSK)
ax_const = fig7.add_subplot(gs[2, 3])
ax_const.scatter(BPSK_SYMBOLS.real, BPSK_SYMBOLS.imag, s=100, marker='x', color='red', linewidths=2)
ax_const.axhline(0, color='gray', linewidth=0.5)
ax_const.axvline(0, color='gray', linewidth=0.5)
ax_const.set_xlabel('I'); ax_const.set_ylabel('Q')
ax_const.set_title('BPSK Constellation'); ax_const.set_aspect('equal'); ax_const.grid(True, alpha=0.3)

# (3,0)-(3,3): 性能摘要表
ax_table = fig7.add_subplot(gs[3, :])
ax_table.axis('off')
table_data = [
    ['Constraint\nLength K', 'Generators\n(octal)', 'Code Rate R', 'Efficiency',
     'BER@6dB', 'BER@12dB', 'BER@18dB', 'Coding Gain\n@BER=1e-4']
]
for conf in conv_configs:
    K = conf['K']
    gen_str = str([f'{g:03o}' for g in conf['gens']])
    rate = '1/2'
    eff = f'{0.5:.1%}'
    idx6 = min(range(len(snr_range)), key=lambda i: abs(snr_range[i]-6))
    idx12 = min(range(len(snr_range)), key=lambda i: abs(snr_range[i]-12))
    idx18 = min(range(len(snr_range)), key=lambda i: abs(snr_range[i]-18))
    ber_arr = np.array(ber_results_K[conf['label']])
    ber6 = f'{ber_arr[idx6]:.2e}'
    ber12 = f'{ber_arr[idx12]:.2e}'
    ber18 = f'{ber_arr[min(idx18, len(snr_range)-1)]:.2e}'

    # 编码增益估算
    ber_arr_unc = np.array(ber_uncoded)
    gain = 10*np.log10(max(ber_arr_unc[-1], 1e-12)/max(ber_arr[-1], 1e-12))
    gain_str = f'{gain:.2f} dB'

    table_data.append([f'K={K}', gen_str, rate, eff, ber6, ber12, ber18, gain_str])

# 添加未编码行
table_data.append(['Uncoded', '—', '1', '100%',
                    f'{ber_uncoded[idx6]:.2e}', f'{ber_uncoded[idx12]:.2e}',
                    f'{ber_uncoded[min(idx18, len(snr_range)-1)]:.2e}', '0 dB (ref)'])

table = ax_table.table(cellText=table_data, cellLoc='center', loc='center',
                       colWidths=[0.1, 0.15, 0.1, 0.1, 0.13, 0.13, 0.13, 0.16])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.0, 1.6)
for i in range(len(table_data)):
    for j in range(len(table_data[0])):
        cell = table[(i, j)]
        if i == 0:
            cell.set_facecolor('#37474f')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#fafafa')
ax_table.set_title('FDM System Performance Summary — Convolutional Code', fontsize=13, fontweight='bold', loc='left', pad=20)

plt.suptitle('FDM Frequency Division Multiplexing Communication System\n'
             'Group 14 — Comprehensive Analysis Report (Convolutional Code)',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
savefig(fig7, '07_system_overview.png')
print("  [OK] System overview complete")


# ════════════════════════════════════════════════════════════
# 生成 PDF 报告
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Generating PDF Report...")
print("=" * 60)

pdf_path = os.path.join(OUTPUT_DIR, 'FDM_System_Report.pdf')
with PdfPages(pdf_path) as pdf:
    all_figs = [
        ('01_source_analysis.png', '1. Source Analysis — Audio Waveform & Spectrum'),
        ('02_quantization_analysis.png', '2. Quantization Analysis — μ-law vs Uniform'),
        ('03_coding_ber_analysis.png', '3. Channel Coding BER-SNR Analysis'),
        ('04_filter_analysis.png', '4. Filter Design & Frequency Response'),
        ('05_spectrum_stages.png', '5. FDM Spectrum Analysis — Baseband to Composite'),
        ('06_coding_gain.png', '6. Coding Gain Analysis'),
        ('07_system_overview.png', '7. Complete System Overview'),
    ]

    for fname, title in all_figs:
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath):
            img = plt.imread(fpath)
            fig_pdf, ax_pdf = plt.subplots(figsize=(12, 8))
            ax_pdf.imshow(img)
            ax_pdf.set_title(title, fontsize=14, fontweight='bold')
            ax_pdf.axis('off')
            pdf.savefig(fig_pdf)
            plt.close(fig_pdf)
            print(f"  [PDF] Added: {title}")

    # BER 数值表
    fig_table, ax_tb = plt.subplots(figsize=(12, 7))
    ax_tb.axis('off')
    col_labels = ['SNR (dB)', 'Uncoded', 'K=3, R=1/2', 'K=5, R=1/2', 'K=7, R=1/2']
    table_rows = []
    for j, snr_db in enumerate(snr_range):
        row = [f'{snr_db}']
        row.append(f'{ber_uncoded[j]:.2e}')
        for conf in conv_configs:
            row.append(f'{ber_results_K[conf["label"]][j]:.2e}')
        table_rows.append(row)

    tb = ax_tb.table(cellText=table_rows, colLabels=col_labels, cellLoc='center', loc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1.0, 1.5)
    ax_tb.set_title('BER-SNR Numerical Results — Convolutional Code', fontsize=14, fontweight='bold', pad=20)
    pdf.savefig(fig_table)
    plt.close(fig_table)
    print(f"  [PDF] Added: BER Numerical Table")

print(f"\n  [OK] PDF Report: {pdf_path}")


# ════════════════════════════════════════════════════════════
# 完成
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("All Analysis Complete!")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 60)
print("\nGenerated files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    fpath = os.path.join(OUTPUT_DIR, f)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"  {f} ({size_kb:.1f} KB)")
