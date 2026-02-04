# SkipClass

SkipClass helps you turn lecture recordings into useful notes quickly:
1) extract audio from video, 2) transcribe audio, 3) match transcript with slides, 4) generate notes.

## What it does

- Convert lecture videos to clean audio (`scripts/video2audio.py`)
- Transcribe audio to text (`scripts/audio2text.py`)
- Retrieve most relevant slides for each transcript (`scripts/find_matched_slides.py`)
- Support a repeatable note workflow under `data/`

## Project structure

```text
data/
  video/          # input videos
  audio/          # extracted audio
  transcripts/    # generated transcripts
  class_slides/   # slide PDFs
  notes/          # final notes + slide match outputs
scripts/
  video2audio.py
  audio2text.py
  find_matched_slides.py
```

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` available in PATH

## Quick start

Install dependencies:

```bash
uv sync
```

### 1) Video -> Audio

```bash
uv run scripts/video2audio.py \
  --input-dir data/video \
  --output-dir data/audio \
  --silence-backend silero \
  --vad-threshold 0.5 \
  --min-speech-ms 250 \
  --min-silence-ms 1000 \
  --speech-pad-ms 200
```

### 2) Audio -> Transcript

```bash
uv run scripts/audio2text.py \
  --input-dir data/audio \
  --output-dir data/transcripts \
  --model base \
  --chunk-minutes 30 \
  --chunk-overlap-minutes 0.2 \
  --parallel-workers 2 \
  --language en \
  --device cpu \
  --compute-type int8
```

### 3) Transcript -> Slide matching

```bash
uv run scripts/find_matched_slides.py \
  --mode hybrid \
  --hybrid-weight 0.7 \
  --transcript data/transcripts/25S2-SD6104-week3_lect_tues.txt \
  --slides-dir data/class_slides \
  --top-k 5
```
