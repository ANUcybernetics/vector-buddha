# Vector Buddha

An installation after Nam June Paik's _TV Buddha_ (1974). A camera watches a
projection; [Unlimited-SVG](https://unlimited-svg.github.io), Baidu's
image-to-SVG model, redraws what the camera sees as an SVG, stroke by stroke;
the drawing is projected; the camera watches it again. The model sits where
Paik's Buddha sat, contemplating its own image. Anyone who steps into the frame
joins the drawing and is carried into the next one.

The model has two gazes. Inward, the camera frame is cropped to the drawing and
the model contemplates its own image, plus anyone standing in front of it.
Outward, it takes in the whole camera view: the room, the screen and its
visitors. A small homeostat (`src/vector_buddha/gaze.py`) keeps it inward until
the drawing fades, settles or has held its attention too long, then looks up. A
closed loop left to itself loses detail every generation until nothing is left;
looking outward is what keeps a long-running piece alive.

This repo is still the study stage: the room, projector, camera and visitors are
simulated (`src/vector_buddha/scene.py`), and every step goes through the real
calibration and cropping code the installation will use.

The drawing fills the screen. The model works in squares, so its input (the
cropped screen or the whole camera view) is letterboxed into one, and its
drawing is cut back to the screen's shape for display.

## Setup

Needs an NVIDIA GPU with BF16 (developed on an RTX 6000 Ada, 48 GB).

```sh
mise install
uv sync
mise run serve            # vLLM on 127.0.0.1:10000; first launch compiles for a few minutes
```

`server/` is a separate uv project pinned to upstream's tested vLLM, torch and
cuDNN versions (Python 3.12). `server/serve.sh` documents the processor patch it
applies and its environment variables (`MAX_NUM_SEQS` should be at least the
sweep's `concurrency`).

## Use

```sh
uv run vector-buddha bench photo.jpg --repeat 3     # time to first token, tokens, tok/s
uv run vector-buddha preview sweeps/long.toml       # each preset's camera view, inward and outward
uv run vector-buddha sweep sweeps/long.toml         # run every preset in every room
uv run vector-buddha sheet runs/long                # contact sheet of the drawings
uv run vector-buddha sheet runs/long --layer camera # ...or of the camera's whole view
uv run vector-buddha summary runs/long              # per-run table
```

A sweep config (see `sweeps/long.toml`) sets the scene (room image, screen
geometry), and named presets of optics, visitors, attention, temperature and
spiral framing; each is a model in `scene.py`, `gaze.py` or `sweep.py`. Rooms
are image paths or `skimage:<name>`. Sweeps resume: rerunning skips finished
runs.

Each run directory holds `run.json`, the run's calibration and its check image,
`seed.png` (the camera's view of the dark screen), `metrics.csv`, and an
`iter-NNN/` per step: `camera.png` (the whole view), `input.png` (what the model
saw), `raw-N.txt` per attempt, `out.svg` and `render.png`. A failed generation
retries, then leaves the current drawing up.

Metrics per step: gaze and the reason for it, visitors present, attempts,
status, completion tokens, timings, SVG size and element count, and `sim_prev`,
the SSIM of the drawing against the previous one (near 1 means unchanged).

## Calibration

The camera can sit anywhere, as long as the screen is prominent in its view.
Show the calibration pattern full screen, photograph it with the installation
camera (or a phone at the camera's position), and fit:

```sh
uv run vector-buddha pattern --screen 1920x1080            # calibration-pattern.png
uv run vector-buddha calibrate photo.jpg --screen 1920x1080 # calibration.json + calibration-check.png
uv run vector-buddha rectify frame.jpg calibration.json    # crop a frame to the screen
```

The pattern has a unique ArUco marker in each corner, so a rotated or
upside-down camera still comes out the right way up, and any two markers are
enough if people or glare hide the others. `calibration-check.png` shows the
screen it found; the mean residual should be a pixel or two. `rectify` crops a
frame to the screen and squares it up. Lock the camera's exposure and white
balance after calibrating, or auto-exposure will renormalise every frame of the
loop.

## Checks

```sh
mise run check   # ruff, ruff format, ty, pytest (no GPU; tests use a fake vLLM server)
```

## Licence

MIT. See `LICENSE`.
