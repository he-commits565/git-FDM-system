# 频分复用通信系统设计

这是一个面向通信原理课程设计的 Python 仿真项目。项目以真实 MP3 音频为信源，完整实现 μ 律非均匀量化、PCM 信源编码、卷积码信道编码、BPSK 调制、根升余弦（RRC）成形、四路频分复用（FDM）、AWGN 信道、匹配滤波、硬判决解调、Viterbi 译码及音频重构，并提供波形、频谱、星座图、BER–SNR 曲线和 PDF 综合报告。

> 本项目记录的射频中心频率为 2.4 GHz。为避免按 2.4 GHz 射频载波直接采样带来的巨大计算量，程序采用复基带等效仿真，在 2 MHz 系统采样率内设置等效子载波。该处理保留调制、滤波、复用、AWGN、BER 和编码性能等关注指标，但不模拟射频器件的非理想特性。

## 系统总体流程

```mermaid
flowchart LR
    A[音频信源] --> B[μ律量化]
    B --> C[PCM 编码]
    C --> D[卷积编码]
    D --> E[分路与 BPSK 调制]
    E --> F[RRC 成形与 FDM 合路]
    F --> G[AWGN 信道]
    G --> H[FDM 分路与匹配滤波]
    H --> I[BPSK 解调]
    I --> J[Viterbi 译码]
    J --> K[PCM 解码与音频重构]
```

主要模块说明：

- **μ 律量化与 PCM**：将归一化音频压扩并量化为 8 bit 索引，再按高位优先转换为 PCM 比特流。
- **卷积编码与 Viterbi 译码**：使用约束长度 `K=7`、生成多项式 `(133, 171)`（八进制）、码率 `1/2` 的卷积码；接收端以汉明距离进行硬判决 Viterbi 译码。
- **BPSK 与 RRC**：每路采用 BPSK，发送端和接收端分别使用 RRC 成形与匹配滤波，滚降系数为 `0.35`。
- **FDM**：编码比特均分为四路，调制后搬移到不同等效子载波并相加；接收端通过频移和低通滤波完成等效带通分路。
- **AWGN**：按指定信噪比加入复高斯白噪声，并统计各子信道及信息比特层面的 BER。

## 主要功能

- 读取并重采样真实 MP3 音频；
- 完整执行端到端 FDM 通信链路；
- 展示音频波形、频谱、星座图、滤波器响应和 BER–SNR 曲线；
- 可选保存图表、重构音频及 NumPy 数据；
- 生成包括量化、编码、滤波和频谱分析在内的完整 PDF 报告；
- 支持通过命令行指定输入音频和输出目录。

## 项目结构

```text
frequency-division-multiplexing/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── full_analysis.py
├── fdm_system/
│   ├── __init__.py
│   ├── config.py
│   ├── source.py
│   ├── quantization.py
│   ├── source_coding.py
│   ├── channel_coding.py
│   ├── modem.py
│   ├── filters.py
│   ├── mux_demux.py
│   ├── channel.py
│   ├── visualization.py
│   └── io_utils.py
├── assets/
│   └── video.mp3
├── docs/
│   ├── task.docx
│   └── images/system_overview.png
└── output/
    └── .gitkeep
```

`assets/video.mp3` 是默认且必需的输入音频，`docs/task.docx` 是原始课程任务文档。`output/` 只存放运行时生成物，除 `.gitkeep` 外均由 Git 忽略。

## 环境与安装

- Python 3.10 或更高版本；
- 支持 Windows、macOS 和 Linux；
- 完整分析需要足够的内存和磁盘空间，具体消耗取决于音频长度。

建议在虚拟环境中安装依赖：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

项目直接导入 `numpy`、`scipy`、`matplotlib` 和 `librosa`。MP3 解码所需的音频后端由 `librosa` 的依赖自动安装，因此没有重复列入未直接使用的包。

## 快速运行

在仓库根目录执行：

```bash
python main.py
python main.py --audio assets/video.mp3
python main.py --save
python main.py --no-gui
python main.py --save-audio
```

默认读取 `assets/video.mp3`。输入文件不存在时，程序会显示实际解析到的路径，并提示使用 `--audio` 指定有效文件。

### `main.py` 参数

| 参数 | 说明 |
|---|---|
| `--audio PATH` | 输入音频；默认 `assets/video.mp3` |
| `--save` | 保存全部图表，并同时保存音频和 `.npy` 数据 |
| `--no-gui` | 使用非交互后端，不打开图形窗口 |
| `--save-audio` | 保存原始、重构及误差信号的 WAV/NPY 文件 |
| `--output-dir DIR` | 输出目录；默认 `output/` |

`--no-gui` 本身只关闭图形窗口；如需保存结果，请同时使用 `--save` 或 `--save-audio`。

## 生成完整分析报告

```bash
python full_analysis.py
python full_analysis.py --audio assets/video.mp3 --output-dir output
```

完整分析固定使用原程序的 7 秒音频段，生成七张分析图、重构音频、浮点数据和 `FDM_System_Report.pdf`。该过程包含多组 BER–SNR 扫描，耗时明显长于单次信号链运行。

### `full_analysis.py` 参数

| 参数 | 说明 |
|---|---|
| `--audio PATH` | 输入音频；默认 `assets/video.mp3` |
| `--output-dir DIR` | 图表、音频和 PDF 输出目录；默认 `output/` |

## 输出文件

`main.py --save` 生成音频对比、频谱、星座图、系统总览和 BER–SNR 图；`full_analysis.py` 生成：

- `01_source_analysis.png` 至 `07_system_overview.png`；
- `original_audio.wav`、`reconstructed_audio.wav`、`error_signal.wav`；
- 与音频对应的 `.npy` 浮点数组；
- `FDM_System_Report.pdf`。

这些文件均写入所选输出目录，不纳入版本控制。

## 核心系统参数

| 参数 | 数值 |
|---|---:|
| 组号 | 14 |
| 文档 RF 中心频率 | 2.4 GHz |
| 音频采样率 | 44.1 kHz |
| μ 律量化 | 8 bit，μ = 255 |
| 卷积码 | K = 7，生成多项式 133/171（八进制） |
| 编码码率 | 1/2 |
| 子信道数 | 4 |
| 调制方式 | BPSK |
| 符号率 | 200 ksym/s |
| 每符号采样点 | 10 |
| 等效系统采样率 | 2 MHz |
| 等效子载波 | 0.216、0.441、0.667、0.892 MHz（约） |
| RRC 滚降系数 / 跨度 | 0.35 / 6 symbols |
| FIR 滤波器阶数 | 127 |
| 默认 AWGN SNR | 10 dB |
| 完整分析音频长度 | 7 s |

## 示例结果

下图是项目现有参数下生成的系统综合总览，展示原始/重构音频、FDM 合路频谱、时域包络、BPSK 星座和各路 BER：

![FDM 系统综合总览](docs/images/system_overview.png)

## 已知限制

- 仿真采用复基带等效模型，不包含真实 2.4 GHz 射频前端、载波频偏、相位噪声、功放非线性和硬件量化误差；
- 接收端采用理想同步与硬判决 Viterbi 译码；
- 长音频会产生较大的中间复数组和输出文件，完整 BER 扫描耗时较长；
- MP3 解码能力取决于本机 `librosa` 音频后端支持；
- `main.py` 保留原实验的完整 BER 扫描行为，因此即使单次链路完成，后续性能扫描仍可能需要较长时间。

## 课程项目说明

本项目为组号 14 的通信系统课程设计整理版，原始任务要求见 [`docs/task.docx`](docs/task.docx)。感谢 NumPy、SciPy、Matplotlib 和 librosa 等开源项目提供的数值计算、信号处理与可视化能力。

仓库目前未附带许可证：在项目所有者明确许可条款前，请勿默认其可被任意复制、修改或再分发。
