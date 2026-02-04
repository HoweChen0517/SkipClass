# SkipClass

## Video-to-Audio

```python
uv run scripts/video2audio.py \
  --input-dir data/video \
  --output-dir data/audio \
  --silence-backend silero \
  --vad-threshold 0.5 \
  --min-speech-ms 250 \
  --min-silence-ms 1000 \
  --speech-pad-ms 200
```

## Audio-to-Text

```python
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

```python
uv run scripts/find_matched_slides.py \
  --mode hybrid \
  --hybrid-weight 0.7 \
  --transcript data/transcripts/25S2-SD6104-week3_lect_tues.txt
```