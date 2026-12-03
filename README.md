# svg-feedback

Feedback loops through [Unlimited-SVG](https://unlimited-svg.github.io), Baidu's
image-to-SVG model: render the model's SVG, pass it through a simulated
projector and camera, and feed the photographed result back in. The question is
whether a loop settles on a fixed point, drifts somewhere interesting or
dissolves into noise, and which projector and camera conditions keep it in the
middle. This is a study for an installation where a camera watches the
projection it is feeding.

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
uv run svg-feedback bench photo.jpg --repeat 3      # time to first token, tokens, tok/s
uv run svg-feedback preview sweeps/first.toml       # camera presets alone, no model
uv run svg-feedback sweep sweeps/first.toml         # all seed x preset x temperature runs
uv run svg-feedback sheet runs/first                # contact sheet of model renders
uv run svg-feedback sheet runs/first --layer input  # ...or of what the camera saw
uv run svg-feedback summary runs/first              # per-run outcome table
```

A sweep config (see `sweeps/first.toml`) lists seeds (image paths, or
`skimage:<name>` for scikit-image's bundled samples), temperatures and named
camera presets. Each preset's fields are `CameraParams` in
`src/svg_feedback/camera.py`. Sweeps resume: rerunning skips finished runs.

Each run directory holds `run.json`, `seed.png`, `metrics.csv` and an
`iter-NNN/` per step: `input.png` (the frame the model saw), `raw.txt`,
`out.svg` and `render.png`. A run stops early if the model doesn't close its SVG
(status `incomplete`) or resvg can't render it (`unrenderable`).

Metrics per step: completion tokens, time to first token, decode tok/s, SVG size
and element count, and SSIM of the render against the previous render
(`sim_prev`, which nears 1 at a fixed point) and against the seed (`sim_seed`).

## Checks

```sh
mise run check   # ruff, ruff format, ty, pytest (no GPU; tests use a fake vLLM server)
```
