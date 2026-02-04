"""Video to audio conversion and basic silence removal for lecture videos.

Requires ffmpeg available on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import argparse
import wave
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

@dataclass(frozen=True)
class AudioProcessConfig:
    sample_rate: int = 16000
    channels: int = 1
    audio_format: str = "wav"
    # Silence removal parameters (ffmpeg silenceremove filter)
    silence_threshold_db: float = -45.0
    min_silence_duration: float = 1.0
    silence_detection: str = "rms"
    # Keep a small amount of audio around speech to avoid hard cuts
    padding: float = 0.2
    # If silence removal makes output too short, keep original
    min_output_ratio: float = 0.2
    min_output_seconds: float = 5.0
    # Silero VAD parameters
    vad_threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 1000
    speech_pad_ms: int = 200


class VideoToAudioConverter:
    """Convert videos to audio and remove long silent segments."""

    def __init__(
        self,
        ffmpeg_path: str = "ffmpeg",
        config: AudioProcessConfig | None = None,
        video_exts: Sequence[str] = (".mp4",),
        silero_repo: str = "snakers4/silero-vad",
    ) -> None:
        self.ffmpeg_path = ffmpeg_path
        self.config = config or AudioProcessConfig()
        self.video_exts = tuple(ext.lower() for ext in video_exts)
        self.silero_repo = silero_repo
        self._ensure_ffmpeg()

    def _ensure_ffmpeg(self) -> None:
        if shutil.which(self.ffmpeg_path) is None:
            raise RuntimeError(
                "ffmpeg not found on PATH. Please install ffmpeg and retry."
            )

    def _run(self, args: list[str]) -> None:
        subprocess.run(args, check=True)

    def _ensure_torch(self) -> None:
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "PyTorch is required for Silero VAD. Please install torch and torchaudio."
            ) from exc

    def _wav_duration_seconds(self, wav_path: Path) -> float | None:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate <= 0:
                    return None
                return frames / float(rate)
        except Exception:
            return None

    def convert_video_to_audio(self, video_path: Path, output_path: Path | None = None) -> Path:
        """Convert a single video to raw wav (no silence removal yet)."""
        video_path = Path(video_path)
        if output_path is None:
            output_path = video_path.with_suffix(f".{self.config.audio_format}")
        output_path = Path(output_path)

        args = [
            self.ffmpeg_path,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            str(self.config.channels),
            "-ar",
            str(self.config.sample_rate),
            str(output_path),
        ]
        self._run(args)
        return output_path

    def remove_silence(self, audio_path: Path, output_path: Path | None = None) -> Path:
        """Remove long silent segments from audio using ffmpeg."""
        audio_path = Path(audio_path)
        if output_path is None:
            output_path = audio_path.with_name(f"{audio_path.stem}_nosilence{audio_path.suffix}")
        output_path = Path(output_path)
        temp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")

        cfg = self.config
        # Using silenceremove to trim leading/trailing and internal silences.
        # padding keeps a little audio around speech to avoid harsh cuts.
        silence_filter = (
            "silenceremove="
            f"start_periods=1:"
            f"start_duration={cfg.min_silence_duration}:"
            f"start_threshold={cfg.silence_threshold_db}dB:"
            f"stop_periods=1:"
            f"stop_duration={cfg.min_silence_duration}:"
            f"stop_threshold={cfg.silence_threshold_db}dB:"
            f"detection={cfg.silence_detection}"
        )

        # Keep it simple: silenceremove only. padding is reserved for future enhancement.
        filters = silence_filter

        args = [
            self.ffmpeg_path,
            "-y",
            "-i",
            str(audio_path),
            "-af",
            filters,
            "-ac",
            str(cfg.channels),
            "-ar",
            str(cfg.sample_rate),
            str(temp_path),
        ]
        self._run(args)

        if output_path.suffix.lower() == ".wav":
            original_seconds = self._wav_duration_seconds(audio_path)
            processed_seconds = self._wav_duration_seconds(temp_path)
            if (
                original_seconds
                and processed_seconds is not None
                and original_seconds > cfg.min_output_seconds
                and (
                    processed_seconds < cfg.min_output_seconds
                    or processed_seconds / original_seconds < cfg.min_output_ratio
                )
            ):
                # Keep original audio if silence removal was too aggressive.
                temp_path.unlink(missing_ok=True)
                return output_path

        temp_path.replace(output_path)
        return output_path

    def remove_silence_silero(self, audio_path: Path, output_path: Path | None = None) -> Path:
        """Remove non-speech segments using Silero VAD."""
        self._ensure_torch()
        import torch

        audio_path = Path(audio_path)
        if output_path is None:
            output_path = audio_path.with_name(f"{audio_path.stem}_nosilence{audio_path.suffix}")
        output_path = Path(output_path)
        temp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")

        model, utils = torch.hub.load(
            repo_or_dir=self.silero_repo,
            model="silero_vad",
            trust_repo=True,
        )
        (get_speech_timestamps, save_audio, read_audio, _, collect_chunks) = utils

        cfg = self.config
        wav = read_audio(str(audio_path), sampling_rate=cfg.sample_rate)
        speech_timestamps = get_speech_timestamps(
            wav,
            model,
            sampling_rate=cfg.sample_rate,
            threshold=cfg.vad_threshold,
            min_speech_duration_ms=cfg.min_speech_ms,
            min_silence_duration_ms=cfg.min_silence_ms,
            speech_pad_ms=cfg.speech_pad_ms,
        )

        if not speech_timestamps:
            # If no speech detected, keep original audio.
            return output_path

        save_audio(str(temp_path), collect_chunks(speech_timestamps, wav), sampling_rate=cfg.sample_rate)
        temp_path.replace(output_path)
        return output_path

    def process_directory(
        self,
        input_dir: Path,
        output_dir: Path | None = None,
        remove_silence: bool = True,
        silence_backend: str = "silero",
    ) -> list[Path]:
        """Process all videos in a directory into audio files."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir) if output_dir else input_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        outputs: list[Path] = []
        for video_path in sorted(input_dir.iterdir()):
            if not video_path.is_file():
                continue
            if video_path.suffix.lower() not in self.video_exts:
                continue

            wav_path = output_dir / f"{video_path.stem}.{self.config.audio_format}"
            if wav_path.exists():
                print(f"Skipping {video_path.name}: {wav_path.name} already exists.")
                outputs.append(wav_path)
                continue
            wav_path = self.convert_video_to_audio(video_path, wav_path)

            if remove_silence:
                if silence_backend == "ffmpeg":
                    wav_path = self.remove_silence(wav_path, wav_path)
                else:
                    wav_path = self.remove_silence_silero(wav_path, wav_path)
            outputs.append(wav_path)
        return outputs


if __name__ == "__main__":
    # Process videos from ./data/video into ./data/audio
    parser = argparse.ArgumentParser(description="Convert videos to audio with optional silence removal.")
    parser.add_argument("--input-dir", default="data/video", help="Directory containing input videos.")
    parser.add_argument("--output-dir", default="data/audio", help="Directory to store output audio files.")
    parser.add_argument("--video-exts", default=".mp4", help="Comma-separated video extensions (e.g. .mp4,.mov).")
    parser.add_argument("--audio-format", default="wav", help="Output audio format (default: wav).")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Output sample rate, e.g. 16000.")
    parser.add_argument("--channels", type=int, default=1, help="Number of output channels, e.g. 1.")
    parser.add_argument("--no-silence-removal", action="store_true", help="Disable silence removal.")
    parser.add_argument("--silence-threshold-db", type=float, default=-30.0, help="Silence threshold in dBFS (lower = keep more).")
    parser.add_argument("--min-silence-duration", type=float, default=1.0, help="Min silence duration (seconds) to cut.")
    parser.add_argument("--silence-detection", default="rms", choices=["rms", "peak"], help="Silence detection mode.")
    parser.add_argument("--min-output-ratio", type=float, default=0.2, help="If output/original < ratio, keep original.")
    parser.add_argument("--min-output-seconds", type=float, default=5.0, help="If output shorter than this, keep original.")
    parser.add_argument("--silence-backend", default="silero", choices=["silero", "ffmpeg"], help="Silence removal backend.")
    parser.add_argument("--vad-threshold", type=float, default=0.5, help="Silero VAD threshold (higher = stricter).")
    parser.add_argument("--min-speech-ms", type=int, default=250, help="Silero min speech duration in ms.")
    parser.add_argument("--min-silence-ms", type=int, default=1000, help="Silero min silence duration in ms.")
    parser.add_argument("--speech-pad-ms", type=int, default=200, help="Silero padding around speech in ms.")

    args = parser.parse_args()
    config = AudioProcessConfig(
        sample_rate=args.sample_rate,
        channels=args.channels,
        audio_format=args.audio_format,
        silence_threshold_db=args.silence_threshold_db,
        min_silence_duration=args.min_silence_duration,
        silence_detection=args.silence_detection,
        min_output_ratio=args.min_output_ratio,
        min_output_seconds=args.min_output_seconds,
        vad_threshold=args.vad_threshold,
        min_speech_ms=args.min_speech_ms,
        min_silence_ms=args.min_silence_ms,
        speech_pad_ms=args.speech_pad_ms,
    )
    video_exts = tuple(ext.strip() for ext in args.video_exts.split(",") if ext.strip())
    converter = VideoToAudioConverter(config=config, video_exts=video_exts)
    converter.process_directory(
        Path(args.input_dir),
        Path(args.output_dir),
        remove_silence=not args.no_silence_removal,
        silence_backend=args.silence_backend,
    )
