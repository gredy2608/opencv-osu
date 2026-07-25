# OsuCam

An osu!-style aim game played with your hands through the webcam. Circles spawn
on the mirrored camera feed with a shrinking approach ring — move your index
fingertip into the circle right as the ring closes in for a PERFECT.

## Setup

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
```

## Play

```powershell
.venv\Scripts\python osu_cam.py
```

- First run downloads MediaPipe's hand landmark model (~7.5 MB) next to the script.
- Show a hand to the camera to start (3-second countdown).
- Both hands work — each index fingertip is a cursor.
- Timing matters: hitting when the approach ring meets the circle edge scores
  PERFECT (300), earlier/later in the window scores GOOD (100). Letting a
  circle expire is a MISS — it breaks your combo and drains HP.
- Combo multiplies your score; the game speeds up the longer you survive.
- Starts in borderless fullscreen; pass `--windowed` for a normal window.
- Keys: `F` toggle fullscreen, `R` restart after game over, `Q`/`ESC` quit.
