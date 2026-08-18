"""项目路径、输入校验和仿真音频输出工具。"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO_FILE = PROJECT_ROOT / "assets" / "video.mp3"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


def resolve_audio_file(value: str | Path | None) -> Path:
    """解析音频路径，并在文件不存在时给出清晰错误。"""
    path = DEFAULT_AUDIO_FILE if value is None else Path(value).expanduser()
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到输入音频：{path}\n"
            "请确认 assets/video.mp3 存在，或通过 --audio 指定有效文件。"
        )
    return path


def prepare_output_dir(value: str | Path | None) -> Path:
    """解析并创建输出目录。"""
    path = DEFAULT_OUTPUT_DIR if value is None else Path(value).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_audio_data(
    audio_data: np.ndarray,
    sample_rate: int,
    output_dir: Path,
    filename: str,
    *,
    normalize: bool = False,
) -> tuple[Path, Path]:
    """将音频保存为 16-bit WAV，并同时保存原始浮点数组。"""
    data = np.asarray(audio_data)
    if normalize:
        max_value = np.max(np.abs(data))
        if max_value > 1e-12:
            data_for_wav = data / max_value
        else:
            data_for_wav = data
    else:
        data_for_wav = data

    wav_path = output_dir / filename
    wavfile.write(
        wav_path,
        sample_rate,
        (np.clip(data_for_wav, -1, 1) * 32767).astype(np.int16),
    )
    npy_path = wav_path.with_suffix(".npy")
    np.save(npy_path, data)
    return wav_path, npy_path
