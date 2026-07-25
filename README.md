# OsuCam

An osu!-style aim game played with your hands through the webcam. Circles spawn
on the mirrored camera feed with a shrinking approach ring — move your index
fingertip into the circle right as the ring closes in for a PERFECT.

## Setup

Windows (PowerShell):

```powershell
python3 -m venv .venv
uv pip install -r requirements.txt --python .venv\Scripts\python.exe
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Play

```powershell
.venv\Scripts\python osu_cam.py     # Windows
```

```bash
.venv/bin/python osu_cam.py         # macOS / Linux
```

Options: `--windowed` (skip fullscreen), `--camera N` (pick a webcam if 0 is
wrong). On macOS, grant your terminal Camera access in
System Settings > Privacy & Security > Camera, then restart the terminal.

- First run downloads MediaPipe's hand landmark model (~7.5 MB) next to the script.
- Show a hand to the camera to start (3-second countdown).
- Both hands work — each index fingertip is a cursor.
- Timing matters: hitting when the approach ring meets the circle edge scores
  PERFECT (300), earlier/later in the window scores GOOD (100). Letting a
  circle expire is a MISS — it breaks your combo and drains HP.
- Combo multiplies your score; the game speeds up the longer you survive.
- Starts in borderless fullscreen; pass `--windowed` for a normal window.
- Game over? Hold your fingertip on the on-screen RESTART button (~1.2 s) to
  play again — no keyboard needed. `R` still works too.
- Keys: `F` toggle fullscreen, `R` restart after game over, `Q`/`ESC` quit.
