"""
频分复用(FDM)通信系统设计
==========================

系统架构 (符合 task 要求):
  模拟信源(video.mp3) → 抽样 → μ-law非均匀量化 → PCM信源编码
      → 卷积码信道编码 → 分路 → BPSK调制(各路)
      → RRC脉冲成形 → 上变频 → 合路
      → AWGN信道
      → 带通滤波器组分路 → 下变频 → RRC匹配滤波
      → BPSK解调 → 合并 → Viterbi信道解码
      → PCM信源解码 → μ-law解量化 → 内插 → 恢复信源

参数:
  - 组号: 14 (偶数 → 卷积码)
  - 中心频率: 2.4 GHz
  - 调制: 仅 BPSK
  - 信源: video.mp3

模块:
  source.py         — 信源加载/抽样/内插
  quantization.py   — μ-law 非均匀量化
  source_coding.py  — PCM 信源编码
  channel_coding.py — 卷积码编解码 (Viterbi)
  modem.py          — BPSK 调制解调
  filters.py        — 滤波器设计 + 带通滤波器组
  mux_demux.py      — FDM 收发链路
  channel.py        — AWGN 信道
  visualization.py   — 可视化分析
  config.py         — 系统参数配置
"""

__version__ = "2.0.0"
__author__ = "FDM Design Team — Group 14"
