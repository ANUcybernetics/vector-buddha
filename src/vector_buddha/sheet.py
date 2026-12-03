"""Contact sheets, previews and summaries over a directory of runs."""

from pathlib import Path
from typing import Literal

import polars as pl
from PIL import Image, ImageDraw, ImageFont

from vector_buddha.calibration import detect, pattern
from vector_buddha.gaze import Gaze
from vector_buddha.imaging import load_image
from vector_buddha.loop import RunSpec, model_view
from vector_buddha.scene import (
    Scene,
    Visitor,
    camera_frame,
    screen_image,
)
from vector_buddha.sweep import Preset

type Layer = Literal["render", "input", "camera"]

_LABEL_W = 220
_CAPTION_H = 20
_PAD = 4
_BG = (250, 250, 248)
_INK = (30, 30, 30)
_OUT = (30, 90, 200)
_FAIL = (200, 60, 60)


def run_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/run.json"))


def load_metrics(run_dir: Path) -> pl.DataFrame:
    path = run_dir / "metrics.csv"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_csv(path, infer_schema_length=None)


def summary(root: Path) -> pl.DataFrame:
    """One row per run: how it spent its gaze and how lively the drawing stayed.

    The `late_` columns cover the second half of the run, after the opening.
    """
    rows = []
    for run_dir in run_dirs(root):
        spec = RunSpec.model_validate_json((run_dir / "run.json").read_text())
        m = load_metrics(run_dir)
        if not m.height:
            continue
        late = m.filter(pl.col("iteration") > spec.iterations // 2)
        ok = m.filter(pl.col("status") == "ok")
        outward = m.filter(pl.col("gaze") == "outward")
        reasons = outward.group_by("reason").len().sort("reason")
        rows.append(
            {
                "run": spec.name,
                "steps": m.height,
                "failed": m.height - ok.height,
                "outward": outward.height,
                "why_outward": " ".join(f"{r}:{n}" for r, n in reasons.iter_rows()),
                "late_elements": late["elements"].mean(),
                "late_sim_prev": late["sim_prev"].mean(),
                "mean_tokens": ok["completion_tokens"].mean(),
                "mean_step_s": m["total_s"].mean(),
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def _thumb(path: Path, width: int) -> Image.Image | None:
    if not path.exists():
        return None
    with Image.open(path) as image:
        height = round(width * image.height / image.width)
        return image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)


def _caption(row: dict) -> tuple[str, tuple[int, int, int]]:
    visitors = " +" * min(row["visitors"], 3)
    if row["status"] != "ok":
        return f"{row['status']}{visitors}", _FAIL
    sim = f"{row['sim_prev']:.2f}" if row["sim_prev"] is not None else ""
    if row["gaze"] == "outward":
        return f"out:{row['reason']} {sim}{visitors}", _OUT
    return f"{sim}{visitors}", _INK


def contact_sheet(
    root: Path, layer: Layer = "render", thumb: int = 160, every: int = 1
) -> Image.Image:
    """Rows are runs; columns are the camera's first view, then every `every`th step.

    Captions give SSIM to the previous drawing (near 1 is settled), mark
    outward looks in blue with their reason, failures in red, and a `+` per
    visitor in front of the screen.
    """
    dirs = run_dirs(root)
    if not dirs:
        raise FileNotFoundError(f"no runs (*/run.json) under {root}")
    specs = [RunSpec.model_validate_json((d / "run.json").read_text()) for d in dirs]
    columns = list(range(every, max(s.iterations for s in specs) + 1, every))
    cam_w, cam_h = specs[0].scene.camera_size
    screen_w, screen_h = specs[0].scene.screen_size
    shape = {"input": 1.0, "render": screen_w / screen_h, "camera": cam_w / cam_h}
    cell_h = round(thumb / shape[layer]) + _CAPTION_H + _PAD
    seed_w = round(thumb * cam_w / cam_h)
    cell_w = thumb + _PAD
    sheet = Image.new(
        "RGB",
        (
            _LABEL_W + seed_w + _PAD + cell_w * len(columns),
            cell_h * len(dirs) + _CAPTION_H,
        ),
        _BG,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)

    draw.text((_LABEL_W, 2), "camera at start", fill=_INK, font=font)
    first = _LABEL_W + seed_w + _PAD
    for c, i in enumerate(columns):
        draw.text((first + c * cell_w, 2), f"step {i}", fill=_INK, font=font)

    for r, (run_dir, spec) in enumerate(zip(dirs, specs, strict=True)):
        y = _CAPTION_H + r * cell_h
        draw.multiline_text(
            (_PAD, y + _PAD),
            f"{spec.preset}\n{spec.scene.room}\nT={spec.temperature:g}",
            fill=_INK,
            font=font,
        )
        if (seed := _thumb(run_dir / "seed.png", seed_w)) is not None:
            sheet.paste(
                seed.crop((0, 0, seed_w, min(seed.height, cell_h - _PAD))),
                (_LABEL_W, y),
            )
        metrics = {
            row["iteration"]: row for row in load_metrics(run_dir).iter_rows(named=True)
        }
        for c, i in enumerate(columns):
            x = first + c * cell_w
            image = _thumb(run_dir / f"iter-{i:03d}" / f"{layer}.png", thumb)
            if image is not None:
                sheet.paste(image, (x, y))
            if (row := metrics.get(i)) is not None:
                text, colour = _caption(row)
                draw.text(
                    (x, y + cell_h - _CAPTION_H - 2), text, fill=colour, font=font
                )
    return sheet


def scene_preview(
    scene: Scene,
    presets: dict[str, Preset],
    size: int = 512,
    thumb: int = 240,
    drawing: str = "skimage:astronaut",
) -> Image.Image:
    """Per preset: the camera's view of a drawing with a visitor in front, then
    what the model would see looking inward and looking outward. No model."""
    room = load_image(scene.room)
    shown = screen_image(load_image(drawing), scene)
    visitor = Visitor(x=0.42, height=0.6, colour=(70, 55, 45))
    cam_w = round(thumb * scene.camera_size[0] / scene.camera_size[1])
    cell_h = thumb + _CAPTION_H + _PAD
    widths = [cam_w, thumb, thumb]
    sheet = Image.new(
        "RGB",
        (_LABEL_W + sum(widths) + _PAD * 3, cell_h * len(presets) + _CAPTION_H),
        _BG,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    xs = [_LABEL_W, _LABEL_W + cam_w + _PAD, _LABEL_W + cam_w + thumb + 2 * _PAD]
    for x, title in zip(xs, ["camera", "inward", "outward"], strict=True):
        draw.text((x, 2), title, fill=_INK, font=font)
    for r, (name, preset) in enumerate(presets.items()):
        y = _CAPTION_H + r * cell_h
        draw.text((_PAD, y + _PAD), name, fill=_INK, font=font)
        cal = detect(
            camera_frame(
                pattern(*scene.screen_size), room, scene, preset.optics, [], 0
            ),
            *scene.screen_size,
        )
        frame = camera_frame(shown, room, scene, preset.optics, [visitor], 1)
        inward, outward = (
            model_view(
                frame,
                gaze,
                cal,
                size,
                preset.normalise,
                preset.inward_zoom,
                preset.inward_rotate_deg,
            )
            for gaze in (Gaze.INWARD, Gaze.OUTWARD)
        )
        for x, image, w in zip(xs, [frame, inward, outward], widths, strict=True):
            sheet.paste(image.resize((w, thumb), Image.Resampling.LANCZOS), (x, y))
    return sheet
