"""Transcribe audio files to text using faster-whisper."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import concurrent.futures
import json
import shutil
import subprocess
import tempfile
import threading
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="faster_whisper")


@dataclass(frozen=True)
class WhisperConfig:
    model: str = "base"
    language: str | None = None
    task: str = "transcribe"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    chunk_minutes: int = 30
    chunk_overlap_minutes: int = 1
    parallel_workers: int = 2


class AudioToTextTranscriber:
    """Transcribe audio files in a directory using faster-whisper."""

    def __init__(
        self,
        config: WhisperConfig | None = None,
        audio_exts: Sequence[str] = (".wav", ".mp3", ".m4a"),
    ) -> None:
        self.config = config or WhisperConfig()
        self.audio_exts = tuple(ext.lower() for ext in audio_exts)
        self._model = None
        self._thread_local = threading.local()
        self._temp_dirs: list[tempfile.TemporaryDirectory] = []

    def _load_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except Exception as exc:
                raise RuntimeError(
                    "faster-whisper package not found. Please install faster-whisper."
                ) from exc
            device = self._resolve_device(self.config.device)
            self._model = WhisperModel(
                self.config.model,
                device=device,
                compute_type=self.config.compute_type,
            )
        return self._model

    def _resolve_device(self, device: str) -> str:
        if device.lower() == "mps":
            print("MPS is not supported by faster-whisper. Falling back to CPU.")
            return "cpu"
        return device

    def _load_thread_model(self):
        model = getattr(self._thread_local, "model", None)
        if model is None:
            try:
                from faster_whisper import WhisperModel
            except Exception as exc:
                raise RuntimeError(
                    "faster-whisper package not found. Please install faster-whisper."
                ) from exc
            device = self._resolve_device(self.config.device)
            model = WhisperModel(
                self.config.model,
                device=device,
                compute_type=self.config.compute_type,
            )
            self._thread_local.model = model
        return model

    def transcribe_file(self, audio_path: Path) -> str:
        model = self._load_model()
        segments, _info = model.transcribe(
            str(audio_path),
            language=self.config.language,
            task=self.config.task,
            beam_size=self.config.beam_size,
        )
        parts: list[str] = []
        for segment in segments:
            parts.append(segment.text)
        return "".join(parts).strip()

    def _ensure_ffprobe(self) -> None:
        if shutil.which("ffprobe") is None:
            raise RuntimeError("ffprobe not found on PATH. Please install ffmpeg.")

    def _ensure_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH. Please install ffmpeg.")

    def _get_duration_seconds(self, audio_path: Path) -> float | None:
        self._ensure_ffprobe()
        args = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(audio_path),
        ]
        result = subprocess.run(args, check=True, capture_output=True, text=True)
        data = json.loads(result.stdout)
        duration = data.get("format", {}).get("duration")
        if duration is None:
            return None
        return float(duration)

    def _split_audio_ffmpeg(self, audio_path: Path) -> list[Path]:
        """Split long audio into overlapped chunks using ffmpeg."""
        self._ensure_ffmpeg()
        duration = self._get_duration_seconds(audio_path)
        if duration is None:
            return [audio_path]

        chunk_sec = self.config.chunk_minutes * 60
        overlap_sec = self.config.chunk_overlap_minutes * 60
        if duration <= chunk_sec:
            return [audio_path]

        temp_dir = tempfile.TemporaryDirectory()
        self._temp_dirs.append(temp_dir)
        chunks: list[Path] = []
        start = 0.0
        idx = 0
        while start < duration:
            end = min(start + chunk_sec, duration)
            clip_start = max(start - overlap_sec, 0.0)
            clip_end = min(end + overlap_sec, duration)
            clip_len = max(clip_end - clip_start, 0.1)

            chunk_path = Path(temp_dir.name) / f"{audio_path.stem}_chunk{idx:03d}.wav"
            args = [
                "ffmpeg",
                "-y",
                "-ss",
                str(clip_start),
                "-i",
                str(audio_path),
                "-t",
                str(clip_len),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(chunk_path),
            ]
            subprocess.run(args, check=True)
            chunks.append(chunk_path)
            start += chunk_sec
            idx += 1

        # Attach temp_dir to object so files survive until finished.
        self._thread_local._temp_dir = temp_dir
        return chunks

    def _transcribe_chunk(self, chunk_path: Path) -> str:
        model = self._load_thread_model()
        segments, _info = model.transcribe(
            str(chunk_path),
            language=self.config.language,
            task=self.config.task,
            beam_size=self.config.beam_size,
        )
        parts: list[str] = []
        for segment in segments:
            parts.append(segment.text)
        return "".join(parts).strip()

    def _dedupe_overlap(self, parts: list[str]) -> str:
        """Naive overlap de-duplication by removing repeated prefix between chunks."""
        if not parts:
            return ""

        def normalize(text: str) -> str:
            return "".join(text.split()).lower()

        output = parts[0].strip()
        for idx in range(1, len(parts)):
            prev = output
            curr = parts[idx].strip()
            if not prev or not curr:
                output = (prev + "\n" + curr).strip()
                continue

            prev_norm = normalize(prev)
            curr_norm = normalize(curr)

            max_overlap = min(len(prev_norm), len(curr_norm), 800)
            overlap_len = 0
            # Find the longest suffix of prev that matches prefix of curr.
            for size in range(max_overlap, 50, -1):
                if prev_norm.endswith(curr_norm[:size]):
                    overlap_len = size
                    break

            if overlap_len == 0:
                output = (prev + "\n" + curr).strip()
                continue

            # Map normalized prefix length to original string length.
            count = 0
            cut_idx = 0
            for i, ch in enumerate(curr):
                if not ch.isspace():
                    count += 1
                if count >= overlap_len:
                    cut_idx = i + 1
                    break

            merged = (prev + " " + curr[cut_idx:]).strip()
            output = merged

        return output

    def process_directory(self, input_dir: Path, output_dir: Path) -> list[Path]:
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        outputs: list[Path] = []
        try:
            for audio_path in sorted(input_dir.iterdir()):
                if not audio_path.is_file():
                    continue
                if audio_path.suffix.lower() not in self.audio_exts:
                    continue

                out_path = output_dir / f"{audio_path.stem}.txt"
                if out_path.exists():
                    print(f"Skipping {audio_path.name}: {out_path.name} already exists.")
                    outputs.append(out_path)
                    continue

                print(f"Processing {audio_path.name}...")
                duration = None
                try:
                    duration = self._get_duration_seconds(audio_path)
                except Exception:
                    duration = None

                if duration is not None and duration > self.config.chunk_minutes * 60:
                    chunks = self._split_audio_ffmpeg(audio_path)
                    results: list[str] = [""] * len(chunks)
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=self.config.parallel_workers
                    ) as executor:
                        future_map = {
                            executor.submit(self._transcribe_chunk, chunk): idx
                            for idx, chunk in enumerate(chunks)
                        }
                        for future in concurrent.futures.as_completed(future_map):
                            idx = future_map[future]
                            results[idx] = future.result()
                            print(f"  chunk {idx + 1}/{len(chunks)} done")

                    text = self._dedupe_overlap([part for part in results if part])
                else:
                    text = self.transcribe_file(audio_path)

                out_path.write_text(text, encoding="utf-8")
                outputs.append(out_path)
                print(f"Finished {audio_path.name} -> {out_path.name}")
        finally:
            for temp_dir in self._temp_dirs:
                temp_dir.cleanup()
            self._temp_dirs.clear()
        return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe audio files using faster-whisper.")
    parser.add_argument("--input-dir", default="data/audio", help="Directory containing input audio files.")
    parser.add_argument("--output-dir", default="data/transcripts", help="Directory to store output text files.")
    parser.add_argument("--audio-exts", default=".wav,.mp3,.m4a", help="Comma-separated audio extensions.")
    parser.add_argument("--model", default="base", help="Whisper model size (e.g. tiny, base, small, medium, large-v3).")
    parser.add_argument("--language", default=None, help="Language hint (e.g. en, zh).")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"], help="Task type.")
    parser.add_argument("--device", default="cpu", help="Device: cpu, cuda, or mps.")
    parser.add_argument("--compute-type", default="int8", help="Compute type: int8, int8_float16, float16, float32.")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size for decoding.")
    parser.add_argument("--chunk-minutes", type=int, default=30, help="Chunk size in minutes for long audio.")
    parser.add_argument("--chunk-overlap-minutes", type=float, default=1.0, help="Overlap minutes for each chunk.")
    parser.add_argument("--parallel-workers", type=int, default=2, help="Number of parallel workers for chunks.")

    args = parser.parse_args()
    config = WhisperConfig(
        model=args.model,
        language=args.language,
        task=args.task,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        chunk_minutes=args.chunk_minutes,
        chunk_overlap_minutes=args.chunk_overlap_minutes,
        parallel_workers=args.parallel_workers,
    )
    audio_exts = tuple(ext.strip() for ext in args.audio_exts.split(",") if ext.strip())

    transcriber = AudioToTextTranscriber(config=config, audio_exts=audio_exts)
    transcriber.process_directory(Path(args.input_dir), Path(args.output_dir))
