"""Contact sheets and summaries over a directory of runs."""

from pathlib import Path
from typing import Literal

import polars as pl
from PIL import Image, ImageDraw, ImageFont

from vector_buddha.camera import CameraParams, mount, simulate
from vector_buddha.loop import RunSpec
from vector_buddha.metrics import similarity

type Layer = Literal["render", "input"]

_LABEL_W = 260
_CAPTION_H = 20
_PAD = 4
_BG = (250, 250, 248)
_INK = (30, 30, 30)
_FAIL = (200, 60, 60)


def run_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/run.json"))


def load_metrics(run_dir: Path) -> pl.DataFrame:
    path = run_dir / "metrics.csv"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_csv(path, infer_schema_length=None)


def summary(root: Path) -> pl.DataFrame:
    """One row per run: how far it got and how it ended."""
    rows = []
    for run_dir in run_dirs(root):
        spec = RunSpec.model_validate_json((run_dir / "run.json").read_text())
        metrics = load_metrics(run_dir)
        ok = metrics.filter(pl.col("status") == "ok") if metrics.height else metrics
        last = metrics.row(-1, named=True) if metrics.height else {}
        rows.append(
            {
                "run": spec.name,
                "steps": metrics.height,
                "planned": spec.iterations,
                "final_status": last.get("status"),
                "final_sim_prev": last.get("sim_prev"),
                "final_sim_seed": last.get("sim_seed"),
                "mean_tokens": ok["completion_tokens"].mean() if ok.height else None,
                "mean_tok_s": ok["tokens_per_s"].mean() if ok.height else None,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def _thumb(path: Path, size: int) -> Image.Image | None:
    if not path.exists():
        return None
    with Image.open(path) as image:
        return image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def contact_sheet(
    root: Path, layer: Layer = "render", thumb: int = 160, every: int = 1
) -> Image.Image:
    """Rows are runs; columns are the seed then every `every`th iteration.

    Captions give SSIM to the previous render, so a row reading 0.99, 0.99, ...
    has settled and one falling towards 0 is dissolving.
    """
    dirs = run_dirs(root)
    if not dirs:
        raise FileNotFoundError(f"no runs (*/run.json) under {root}")
    specs = [RunSpec.model_validate_json((d / "run.json").read_text()) for d in dirs]
    columns = list(range(every, max(s.iterations for s in specs) + 1, every))
    cell_w, cell_h = thumb + _PAD, thumb + _CAPTION_H + _PAD
    sheet = Image.new(
        "RGB",
        (_LABEL_W + cell_w * (len(columns) + 1), cell_h * len(dirs) + _CAPTION_H),
        _BG,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)

    draw.text((_LABEL_W, 2), "seed", fill=_INK, font=font)
    for c, i in enumerate(columns, start=1):
        draw.text((_LABEL_W + c * cell_w, 2), f"iter {i}", fill=_INK, font=font)

    for r, (run_dir, spec) in enumerate(zip(dirs, specs, strict=True)):
        y = _CAPTION_H + r * cell_h
        draw.multiline_text(
            (_PAD, y + _PAD),
            f"{spec.preset}\n{spec.seed}\nT={spec.temperature:g}",
            fill=_INK,
            font=font,
        )
        if (seed := _thumb(run_dir / "seed.png", thumb)) is not None:
            sheet.paste(seed, (_LABEL_W, y))
        metrics = {
            row["iteration"]: row for row in load_metrics(run_dir).iter_rows(named=True)
        }
        for c, i in enumerate(columns, start=1):
            x = _LABEL_W + c * cell_w
            image = _thumb(run_dir / f"iter-{i:03d}" / f"{layer}.png", thumb)
            if image is not None:
                sheet.paste(image, (x, y))
            row = metrics.get(i)
            if row is None:
                continue
            if row["status"] != "ok":
                draw.text((x, y + thumb + 2), row["status"], fill=_FAIL, font=font)
            elif row["sim_prev"] is not None:
                draw.text(
                    (x, y + thumb + 2), f"{row['sim_prev']:.2f}", fill=_INK, font=font
                )
    return sheet


def camera_preview(
    seed: Image.Image,
    presets: dict[str, CameraParams],
    passes: tuple[int, ...] = (1, 2, 4, 8),
    thumb: int = 200,
    mount_seed: int = 0,
) -> Image.Image:
    """Each preset's camera applied repeatedly to its own output, with no model.

    This is the loop as if the model copied perfectly: the drift the camera alone
    would cause, for tuning presets before spending GPU time.
    """
    cell_w, cell_h = thumb + _PAD, thumb + _CAPTION_H + _PAD
    sheet = Image.new(
        "RGB",
        (_LABEL_W + cell_w * len(passes), cell_h * len(presets) + _CAPTION_H),
        _BG,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for c, n in enumerate(passes):
        draw.text(
            (_LABEL_W + c * cell_w, 2),
            f"{n} pass{'es' if n > 1 else ''}",
            fill=_INK,
            font=font,
        )
    for r, (name, params) in enumerate(presets.items()):
        y = _CAPTION_H + r * cell_h
        draw.text((_PAD, y + _PAD), name, fill=_INK, font=font)
        offsets = mount(params, mount_seed)
        frame = seed
        for n in range(1, max(passes) + 1):
            frame = simulate(frame, seed, params, offsets, noise_seed=n)
            if n in passes:
                x = _LABEL_W + passes.index(n) * cell_w
                sheet.paste(
                    frame.resize((thumb, thumb), Image.Resampling.LANCZOS), (x, y)
                )
                draw.text(
                    (x, y + thumb + 2),
                    f"{similarity(frame, seed):.2f}",
                    fill=_INK,
                    font=font,
                )
    return sheet
