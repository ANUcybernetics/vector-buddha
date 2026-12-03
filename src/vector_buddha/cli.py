"""Command line: benchmark the model, run sweeps, inspect results, calibrate."""

import asyncio
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from loguru import logger
from PIL import Image

from vector_buddha.calibration import (
    Calibration,
    check_image,
    detect,
    full_region,
    pattern,
    rectify,
    square_region,
)
from vector_buddha.imaging import load_seed, square
from vector_buddha.model import ModelSettings, client, generate
from vector_buddha.sheet import Layer, camera_preview, contact_sheet, summary
from vector_buddha.svgtext import count_elements, extract_svg
from vector_buddha.sweep import load_config, sweep

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def bench(
    image: Path,
    server: str = ModelSettings().server,
    temperature: float = 0.0,
    repeat: int = 1,
    out: Annotated[Path | None, typer.Option(help="write the last SVG here")] = None,
) -> None:
    """Time one or more generations of IMAGE (time to first token, tokens, tok/s)."""
    settings = ModelSettings(server=server)
    with Image.open(image) as source:
        frame = square(source, 2048)

    async def go() -> None:
        async with client(settings) as http:
            for n in range(1, repeat + 1):
                g = await generate(http, frame, settings, temperature)
                svg = extract_svg(g.raw)
                typer.echo(
                    f"run {n}: ttft={g.ttft_s or 0:.2f}s total={g.total_s:.1f}s "
                    f"tokens={g.completion_tokens} tok/s={g.tokens_per_s or 0:.0f} "
                    f"elements={count_elements(svg) if svg else 'incomplete'}"
                )
                if out is not None and svg is not None:
                    out.write_text(svg)

    asyncio.run(go())


@app.command("sweep")
def sweep_command(
    config: Path,
    out: Annotated[
        Path | None, typer.Option(help="default: runs/<config name>")
    ] = None,
) -> None:
    """Run every seed x preset x temperature in CONFIG; reruns skip finished runs."""
    target = out or Path("runs") / config.stem
    target.mkdir(parents=True, exist_ok=True)
    logger.add(target / "sweep.log")
    asyncio.run(sweep(load_config(config), target))


@app.command()
def sheet(
    runs: Path,
    layer: Annotated[
        str, typer.Option(help="render (model output) or input (camera frame)")
    ] = "render",
    every: int = 1,
    thumb: int = 160,
    out: Annotated[
        Path | None, typer.Option(help="default: RUNS/sheet-<layer>.png")
    ] = None,
) -> None:
    """Contact sheet of every run under RUNS."""
    if layer not in ("render", "input"):
        raise typer.BadParameter("layer must be render or input")
    chosen: Layer = "render" if layer == "render" else "input"
    target = out or runs / f"sheet-{layer}.png"
    contact_sheet(runs, chosen, thumb, every).save(target)
    typer.echo(target)


@app.command("summary")
def summary_command(runs: Path) -> None:
    """Per-run outcome table for every run under RUNS."""
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        typer.echo(summary(runs))


@app.command()
def preview(
    config: Path,
    seed: Annotated[
        str | None, typer.Option(help="default: the config's first seed")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="default: runs/<config name>/preview.png")
    ] = None,
) -> None:
    """Show each preset's camera applied to its own output, with no model."""
    settings = load_config(config)
    image = load_seed(seed or settings.seeds[0], settings.work_size)
    target = out or Path("runs") / config.stem / "preview.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    camera_preview(image, settings.presets, mount_seed=settings.mount_seed).save(target)
    typer.echo(target)


def _size(text: str) -> tuple[int, int]:
    width, _, height = text.lower().partition("x")
    if not (width.isdigit() and height.isdigit()):
        raise typer.BadParameter(f"expected WIDTHxHEIGHT, got {text!r}")
    return int(width), int(height)


ScreenOption = Annotated[
    str, typer.Option(help="the display's resolution, WIDTHxHEIGHT")
]


@app.command("pattern")
def pattern_command(
    screen: ScreenOption = "1920x1080",
    out: Path = Path("calibration-pattern.png"),
) -> None:
    """Write the calibration image to show full screen on the display."""
    pattern(*_size(screen)).save(out)
    typer.echo(out)


@app.command()
def calibrate(
    photo: Path,
    screen: ScreenOption = "1920x1080",
    out: Path = Path("calibration.json"),
) -> None:
    """Find the screen in PHOTO (a camera frame of the pattern) and save the fit.

    Also writes <out>-check.png: the photo with the screen outlined, beside the
    camera's view cropped and squared to the screen.
    """
    with Image.open(photo) as image:
        frame = image.convert("RGB")
    cal = detect(frame, *_size(screen))
    cal.save(out)
    check = out.with_name(f"{out.stem}-check.png")
    check_image(frame, cal).save(check)
    typer.echo(
        f"markers {cal.markers_found}, mean residual {cal.error_px:.1f}px -> {out}, {check}"
    )


@app.command("rectify")
def rectify_command(
    photo: Path,
    calibration: Path,
    size: int = 1024,
    full: Annotated[
        bool, typer.Option(help="whole screen instead of the centred square")
    ] = False,
    out: Path = Path("rectified.png"),
) -> None:
    """Crop a camera frame to the drawing area (or whole screen) using a calibration."""
    cal = Calibration.load(calibration)
    region = full_region(cal) if full else square_region(cal)
    width = size if not full else round(size * cal.screen_width / cal.screen_height)
    with Image.open(photo) as image:
        rectify(image.convert("RGB"), cal, region, (width, size)).save(out)
    typer.echo(out)
