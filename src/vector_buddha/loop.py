"""One run of the installation, simulated: look, draw, project, repeat.

The screen starts dark. Each step the gaze policy picks inward (the camera
frame cropped to the screen, through the real calibration code) or outward
(the whole camera view). Either is letterboxed into the model's square input;
the model's square drawing is cut back to the screen's shape and projected
full screen. A failed generation leaves the current drawing up and the run
carries on, as the installation would.
"""

import json
from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path

import polars as pl
from loguru import logger
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from vector_buddha.calibration import (
    Calibration,
    check_image,
    detect,
    full_region,
    pattern,
    rectify,
)
from vector_buddha.gaze import Attention, Gaze, next_gaze
from vector_buddha.imaging import band, letterbox, load_image, render_svg
from vector_buddha.metrics import coverage, similarity
from vector_buddha.model import Generation
from vector_buddha.scene import (
    Optics,
    Scene,
    Visitor,
    Visitors,
    camera_frame,
    normalise,
    screen_image,
    visitor_schedule,
)
from vector_buddha.svgtext import count_elements, extract_svg

type Generate = Callable[[Image.Image], Awaitable[Generation]]


class Status(StrEnum):
    OK = "ok"
    INCOMPLETE = "incomplete"  # no closed, well-formed <svg> (often the token limit)
    UNRENDERABLE = "unrenderable"
    # Renders as a near-uniform field. Never the piece: often the model redrawing
    # the letterbox bands as a black slab over everything.
    BLANK = "blank"


# Below this `coverage`, a drawing counts as blank. Set from every render in the
# first sweeps: slabs and empty fields scored 0.012 or less, sparse line art 0.018+.
BLANK_COVERAGE = 0.015


class RunSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    preset: str
    scene: Scene
    optics: Optics
    visitors: Visitors
    attention: Attention
    temperature: float
    retries: int = Field(
        1, ge=0, description="extra attempts after a failed generation"
    )
    normalise: bool = True
    inward_zoom: float = 1.0
    inward_rotate_deg: float = 0.0
    iterations: int
    work_size: int
    seed: int = 0


class Step(BaseModel):
    iteration: int
    gaze: Gaze
    reason: str
    visitors: int
    attempts: int
    status: Status
    completion_tokens: int | None
    ttft_s: float | None
    total_s: float
    tokens_per_s: float | None
    svg_chars: int | None
    elements: int | None
    sim_prev: float | None

    @property
    def ok(self) -> bool:
        return self.status is Status.OK


def model_view(
    frame: Image.Image,
    gaze: Gaze,
    cal: Calibration,
    size: int,
    normalised: bool = True,
    zoom: float = 1.0,
    rotate_deg: float = 0.0,
) -> Image.Image:
    """What the model sees: the screen (inward) or the whole camera frame
    (outward), contrast-normalised, then letterboxed into a square."""
    aspect = cal.screen_width / cal.screen_height
    seen = (
        rectify(
            frame, cal, full_region(cal), (size, round(size / aspect)), zoom, rotate_deg
        )
        if gaze is Gaze.INWARD
        else frame
    )
    if normalised:  # before letterboxing, so the black bands don't skew it
        seen = normalise(seen)
    return letterbox(seen, size)


def is_done(run_dir: Path) -> bool:
    return (run_dir / "done").exists()


def _write_metrics(run_dir: Path, steps: list[Step]) -> None:
    frame = pl.DataFrame(
        [step.model_dump(mode="json") for step in steps], infer_schema_length=None
    )
    frame.write_csv(run_dir / "metrics.csv")


async def _draw(
    view: Image.Image,
    generate: Generate,
    attempts: int,
    size: int,
    aspect: float,
    step_dir: Path,
) -> tuple[Generation, int, float, Status, str | None, Image.Image | None]:
    """Generate until a usable drawing renders or attempts run out.

    Returns the last generation, attempts used, total seconds, the outcome,
    the last SVG (if any) and the drawing (only when the outcome is OK).
    """
    elapsed = 0.0
    status = Status.INCOMPLETE
    svg = None
    for attempt in range(1, attempts + 1):
        generation = await generate(view)
        elapsed += generation.total_s
        (step_dir / f"raw-{attempt}.txt").write_text(generation.raw)
        svg = extract_svg(generation.raw)
        if svg is None:
            status = Status.INCOMPLETE
            continue
        try:
            drawing = band(render_svg(svg, size), aspect)
        except ValueError as error:
            logger.warning("{}: resvg failed: {}", step_dir, error)
            status = Status.UNRENDERABLE
            continue
        if coverage(drawing) < BLANK_COVERAGE:
            status = Status.BLANK
            continue
        return generation, attempt, elapsed, Status.OK, svg, drawing
    return generation, attempts, elapsed, status, svg, None


async def run(spec: RunSpec, generate: Generate, run_dir: Path) -> list[Step]:
    """Run the installation for `spec.iterations` steps.

    Writes `calibration.json` and its check image, `seed.png` (the camera's
    view of the dark screen), and per step `iter-NNN/` holding `camera.png`
    (the whole view), `input.png` (what the model saw), `raw-*.txt` per
    attempt, `out.svg` and `render.png`. Metrics are rewritten every step.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(spec.model_dump_json(indent=2))
    room = load_image(spec.scene.room)
    size = spec.work_size
    aspect = spec.scene.screen_size[0] / spec.scene.screen_size[1]

    def look(
        drawing: Image.Image | None, visitors: list[Visitor], noise_seed: int
    ) -> Image.Image:
        return camera_frame(
            screen_image(drawing, spec.scene),
            room,
            spec.scene,
            spec.optics,
            visitors,
            noise_seed,
        )

    shot = camera_frame(
        pattern(*spec.scene.screen_size), room, spec.scene, spec.optics, [], spec.seed
    )
    cal = detect(shot, *spec.scene.screen_size)
    cal.save(run_dir / "calibration.json")
    check_image(shot, cal).save(run_dir / "calibration-check.png")
    look(None, [], spec.seed).save(run_dir / "seed.png")

    schedule = visitor_schedule(spec.iterations, spec.visitors, spec.seed)
    displayed: Image.Image | None = None
    steps: list[Step] = []
    for i in range(1, spec.iterations + 1):
        step_dir = run_dir / f"iter-{i:03d}"
        step_dir.mkdir(exist_ok=True)
        gaze, reason = next_gaze(steps, spec.attention)
        frame = look(displayed, schedule[i - 1], spec.seed * 100_000 + i)
        view = model_view(
            frame,
            gaze,
            cal,
            size,
            spec.normalise,
            spec.inward_zoom,
            spec.inward_rotate_deg,
        )
        frame.save(step_dir / "camera.png")
        view.save(step_dir / "input.png")

        generation, attempts, elapsed, status, svg, render = await _draw(
            view, generate, spec.retries + 1, size, aspect, step_dir
        )
        if svg is not None:
            (step_dir / "out.svg").write_text(svg)
        if render is not None:
            render.save(step_dir / "render.png")
        steps.append(
            Step(
                iteration=i,
                gaze=gaze,
                reason=reason,
                visitors=len(schedule[i - 1]),
                attempts=attempts,
                status=status,
                completion_tokens=generation.completion_tokens,
                ttft_s=generation.ttft_s,
                total_s=elapsed,
                tokens_per_s=generation.tokens_per_s,
                svg_chars=len(svg) if svg else None,
                elements=count_elements(svg) if svg else None,
                sim_prev=(
                    similarity(render, displayed)
                    if render is not None and displayed is not None
                    else None
                ),
            )
        )
        _write_metrics(run_dir, steps)
        last = steps[-1]
        logger.info(
            "{} {}/{} {} ({}) {} tokens={} elements={} sim_prev={}",
            spec.name,
            i,
            spec.iterations,
            gaze,
            reason,
            last.status,
            last.completion_tokens,
            last.elements,
            f"{last.sim_prev:.3f}" if last.sim_prev is not None else "-",
        )
        if render is not None:
            displayed = render

    (run_dir / "done").write_text(json.dumps({"steps": len(steps)}))
    return steps
