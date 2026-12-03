# Vector Buddha

An installation after Nam June Paik's _TV Buddha_ (1974). A camera watches a
projection; [Unlimited-SVG](https://unlimited-svg.github.io), Baidu's
image-to-SVG model, redraws what the camera sees as an SVG, stroke by stroke;
the drawing is projected; the camera watches it again. The model sits where
Paik's Buddha sat, contemplating its own image. Anyone who steps into the frame
joins the drawing and is carried into the next one.

This repo is the study stage: the projector and camera are simulated, to find
whether the loop settles on a fixed point, drifts or dissolves into noise, and
which conditions keep it in between.

## Setup

Needs an NVIDIA GPU with BF16 (developed on an RTX 6000 Ada, 48 GB).

```sh
mise install
uv sync
mise run serve            # vLLM on 127.0.0.1:10000; first launch compiles for a few minutes
```

`server/` is a separate uv project pinned to upstream's tested vLLM, torch and
cuDNN versions (Python 3.12). `server/serve.sh` documents the processor patch it
applies.

## Use

```sh
uv run vector-buddha bench photo.jpg --repeat 3      # time to first token, tokens, tok/s
uv run vector-buddha preview sweeps/first.toml       # camera presets alone, no model
uv run vector-buddha sweep sweeps/first.toml         # all seed x preset x temperature runs
uv run vector-buddha sheet runs/first                # contact sheet of model renders
uv run vector-buddha sheet runs/first --layer input  # ...or of what the camera saw
uv run vector-buddha summary runs/first              # per-run outcome table
```

A sweep config (see `sweeps/first.toml`) lists seeds (image paths, or
`skimage:<name>` for scikit-image's bundled samples), temperatures and named
camera presets. Each preset's fields are `CameraParams` in
`src/vector_buddha/camera.py`. Sweeps resume: rerunning skips finished runs.

Each run directory holds `run.json`, `seed.png`, `metrics.csv` and an
`iter-NNN/` per step: `input.png` (the frame the model saw), `raw.txt`,
`out.svg` and `render.png`. A run stops early if the model doesn't close its SVG
(status `incomplete`) or resvg can't render it (`unrenderable`).

Metrics per step: completion tokens, time to first token, decode tok/s, SVG size
and element count, and SSIM of the render against the previous render
(`sim_prev`, which nears 1 at a fixed point) and against the seed (`sim_seed`).

## Calibration

The camera can sit anywhere, as long as the screen is prominent in its view.
Show the calibration pattern full screen, photograph it with the installation
camera (or a phone at the camera's position), and fit:

```sh
uv run vector-buddha pattern --screen 1920x1080            # calibration-pattern.png
uv run vector-buddha calibrate photo.jpg --screen 1920x1080 # calibration.json + calibration-check.png
uv run vector-buddha rectify frame.jpg calibration.json    # crop a frame to the drawing area
```

The pattern has a unique ArUco marker in each corner, so a rotated or
upside-down camera still comes out the right way up, and any two markers are
enough if people or glare hide the others. `calibration-check.png` shows the
screen it found; the mean residual should be a pixel or two. `rectify` crops to
the centred square where the drawing is shown (`--full` for the whole screen).
Lock the camera's exposure and white balance after calibrating, or auto-exposure
will renormalise every frame of the loop.

## Checks

```sh
mise run check   # ruff, ruff format, ty, pytest (no GPU; tests use a fake vLLM server)
```

## Licence

MIT. See `LICENSE`.
