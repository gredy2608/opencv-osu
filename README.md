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

## Building a standalone app (no Python needed to play)

PyInstaller bundles everything — Python, the libraries, and the hand model —
into one executable. Builds are per-platform (build on the OS you target).

Windows:

```powershell
.\build.ps1        # -> dist\OsuCam.exe  (~100 MB, double-click to play)
```

macOS:

```bash
chmod +x build.sh
./build.sh         # -> dist/OsuCam.app  (drag to Applications)
```

macOS notes: the app is unsigned, so the first launch needs right-click >
Open (Gatekeeper). It will ask for camera permission on first run.
Verify a build without a camera: `dist\OsuCam.exe --selftest`.

- First run downloads MediaPipe's hand landmark model (~7.5 MB) next to the script.
- Show a hand to the camera to start. During every 5-second countdown the game
  quietly measures your body (shoulder position + arm length) and computes
  your comfortable reach — circles only spawn where you can actually get to
  them (great for big screens or players of different heights). If several
  people are visible, the closest one to the camera is the player, and since
  it happens every countdown, swapping players needs no extra step.
- Both hands work — each index fingertip is a cursor.
- Timing matters: hitting when the approach ring meets the circle edge scores
  PERFECT (300), earlier/later in the window scores GOOD (100). Letting a
  circle expire is a MISS — it breaks your combo and drains HP.
- Combo multiplies your score; the game speeds up the longer you survive, and
  every difficulty level (LV on the HUD, one per 20s survived) multiplies hit
  scores Tetris-style — late-game circles are worth far more.
- Bonus circles (labeled x2/x3/x4/x10 inside) multiply the hit's score — but
  their ring closes faster, and the bigger the bonus the faster it shrinks.
- The all-time high score shows top-center (arcade "HI") and updates live the
  moment you pass it. It persists between sessions (per user, no names) in
  `%APPDATA%\OsuCam` / `~/Library/Application Support/OsuCam`.
- Starts in borderless fullscreen; pass `--windowed` for a normal window.
- The screen won't sleep or lock while the game is running (hand-waving isn't
  OS input) — normal sleep behavior returns when you quit.
- Game over? Hold your fingertip on the on-screen RESTART button (~1.2 s) to
  play again — reach is re-measured automatically during the next countdown.
  No keyboard needed; `R` works too.
- A smaller calibrated reach area means circles are quicker to get to, so the
  difficulty ramps up proportionally faster to compensate.
- Keys: `F` toggle fullscreen, `R` restart after game over, `Q`/`ESC` quit.
