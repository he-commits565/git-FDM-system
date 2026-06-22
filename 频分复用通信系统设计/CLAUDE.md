# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FDM (频分复用) communication system — Group 14 (卷积码). A Python physical-layer simulation implementing:

```
Audio (video.mp3) → Sampling → μ-law Quantization → PCM Encoding
  → Convolutional Coding → Split → BPSK Modulation → RRC Pulse Shaping
  → Upconversion → MUX → AWGN → DEMUX (freq-shift+LPF)
  → Downconvert → RRC Matched Filter → BPSK Demod → Merge
  → Viterbi Decoding → PCM Decode → μ-law Expand → Reconstructed Audio
```

**Key specs:** RF center 2.4 GHz (doc), simulation baseband-equivalent. Convolutional code K=7, R=1/2. Modulation: BPSK only. Source: real MP3 audio.

## Commands

```bash
python main.py               # Interactive simulation (displays plots)
python main.py --save        # Save all figures to output/
python main.py --no-gui      # Save figures without displaying
python full_analysis.py      # Comprehensive analysis — headless, saves PNGs + PDF report to output/
```

Dependencies: `numpy scipy matplotlib librosa`

## Architecture

### Module map (`fdm_system/`)

| Module | Role |
|---|---|
| `config.py` | `SystemConfig` — all params (group=14, carriers, conv code, μ-law) |
| `source.py` | `load_mp3()` via librosa, `sample_signal()`, `interpolate_signal()` |
| `quantization.py` | `mu_law_encode/decode()` — μ-law non-uniform (μ=255, 8-bit) |
| `source_coding.py` | `pcm_encode/decode()` — PCM bitstream conversion |
| `channel_coding.py` | `ConvEncoder`, `ViterbiDecoder` — (2,1,6) conv code + hard Viterbi |
| `modem.py` | BPSK only: `bits_to_symbols()`, `symbols_to_bits()`, `add_symbol_padding()` |
| `filters.py` | `rrc_filter()`, FIR LPF/BPF design, `FilterBank` (LPFs for demux) |
| `mux_demux.py` | `FDMTransmitter` (modulate→shape→upconvert→combine), `FDMReceiver` (demux→match→decide) |
| `channel.py` | `awgn()`, Rayleigh fading, `compute_ber()` |
| `visualization.py` | Spectrum, constellation, eye diagram, waveform, BER curves, system overview |

### Signal pipeline detail

1. **Source**: `load_mp3()` reads `video.mp3` via librosa (44.1 kHz mono)
2. **Quantization**: μ-law companding (μ=255) → 8-bit indices (256 levels)
3. **PCM**: Each quantized sample → 8 binary bits (MSB-first)
4. **Conv coding**: (2,1,6) with generators `[0o133, 0o171]` — each input bit → 2 output bits, with 6 tail bits for trellis termination
5. **FDM TX**: Split coded bitstream into 4 channels → BPSK modulate → RRC upsample (sps=10) → upconvert to subcarriers (0.2–0.9 MHz baseband-equivalent) → sum
6. **AWGN**: Complex-valued Gaussian noise
7. **FDM RX**: Frequency-shift each channel to DC → LPF → RRC matched filter → sample at `total_delay::sps` → hard decision
8. **Viterbi**: Hard-decision trellis decoding, removes 6 tail bits
9. **PCM + μ-law decode**: Bits → indices → analog values → reconstructed audio

### Key design choices

- **Baseband-equivalent simulation**: Carriers are at 0.2–0.9 MHz (not 2.4 GHz RF) to satisfy Nyquist at 2.0 MHz sample rate. The 2.4 GHz RF center is documented in `rf_center_freq` but not simulated directly — this doesn't affect BER/SNR/coding analysis.
- **Demux approach**: Frequency-shift + LPF (mathematically equivalent to bandpass filtering in complex baseband). This avoids narrow-band BPF group delay issues.
- **Timing**: Total delay = `lpf_delay + 2*rrc_delay` samples. Sampling at this offset extracts peak RC eye opening.
- **Conv code**: Encoder and Viterbi use identical `context = [u[n], u[n-1], ..., u[n-m]]` convention. Viterbi uses Hamming distance metric for hard decisions. Tail bits return encoder to zero state.

### `main.py` vs `full_analysis.py`

- `main.py`: Single simulation run, audio waveform+spectrum, constellations, BPF bank plot, BER-SNR scan. Support `--save` and `--no-gui`.
- `full_analysis.py`: Multi-section analysis — source analysis, quantization comparison, BER-SNR for different constraint lengths (K=3,5,7) and code rates, filter analysis, spectrum stages, coding gain, system overview table, PDF report.
