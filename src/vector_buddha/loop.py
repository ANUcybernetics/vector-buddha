"""One feedback run: generate an SVG, project it, photograph it, repeat."""

import json
from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path

import polars as pl
from loguru import logger
from PIL import Image
from pydantic import BaseModel

from vector_buddha.camera import CameraParams, mount, simulate
from vector_buddha.imaging import render_svg
from vector_buddha.metrics import similarity
from vector_buddha.model import Generation
from vector_buddha.svgtext import count_elements, extract_svg

type Generate = Callable[[Image.Image], Awaitable[Generation]]


class Status(StrEnum):
    OK = "ok"
    INCOMPLETE = "incomplete"  # no closed, well-formed <svg> (often the token limit)
    UNRENDERABLE = "unrenderable"


class RunSpec(BaseModel):
    name: str
    seed: str
    preset: str
    camera: CameraParams
    temperature: float
    iterations: int
    work_size: int
    mount_seed: int


class Step(BaseModel):
    iteration: int
    status: Status
    completion_tokens: int | None
    ttft_s: float | None
    total_s: float
    tokens_per_s: float | None
    svg_chars: int | None
    elements: int | None
    sim_prev: float | None
    sim_seed: float | None


def is_done(run_dir: Path) -> bool:
    return (run_dir / "done").exists()


def _write_metrics(run_dir: Path, steps: list[Step]) -> None:
    frame = pl.DataFrame(
        [step.model_dump(mode="json") for step in steps], infer_schema_length=None
    )
    frame.write_csv(run_dir / "metrics.csv")


async def run(
    spec: RunSpec, seed: Image.Image, generate: Generate, run_dir: Path
) -> list[Step]:
    """Run the loop for `spec.iterations` steps, or until the SVG breaks.

    Iteration i writes `iter-NNN/` holding the frame the model saw (`input.png`),
    its raw output, the SVG and its render. Metrics are rewritten after every
    step so a run in progress can be inspected.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(spec.model_dump_json(indent=2))
    seed.save(run_dir / "seed.png")
    offsets = mount(spec.camera, spec.mount_seed)

    frame = seed
    previous: Image.Image | None = None
    steps: list[Step] = []
    for i in range(1, spec.iterations + 1):
        step_dir = run_dir / f"iter-{i:03d}"
        step_dir.mkdir(exist_ok=True)
        frame.save(step_dir / "input.png")

        generation = await generate(frame)
        (step_dir / "raw.txt").write_text(generation.raw)
        svg = extract_svg(generation.raw)
        render = None
        if svg is not None:
            (step_dir / "out.svg").write_text(svg)
            try:
                render = render_svg(svg, spec.work_size)
            except ValueError as error:
                logger.warning("{} iter {}: resvg failed: {}", spec.name, i, error)
        status = (
            Status.INCOMPLETE
            if svg is None
            else Status.UNRENDERABLE
            if render is None
            else Status.OK
        )
        if render is not None:
            render.save(step_dir / "render.png")

        steps.append(
            Step(
                iteration=i,
                status=status,
                completion_tokens=generation.completion_tokens,
                ttft_s=generation.ttft_s,
                total_s=generation.total_s,
                tokens_per_s=generation.tokens_per_s,
                svg_chars=len(svg) if svg else None,
                elements=count_elements(svg) if svg else None,
                sim_prev=similarity(render, previous)
                if render is not None and previous is not None
                else None,
                sim_seed=similarity(render, seed) if render is not None else None,
            )
        )
        _write_metrics(run_dir, steps)
        logger.info(
            "{} iter {}/{}: {} tokens={} tok/s={} sim_prev={}",
            spec.name,
            i,
            spec.iterations,
            status,
            generation.completion_tokens,
            f"{generation.tokens_per_s:.0f}" if generation.tokens_per_s else "-",
            f"{steps[-1].sim_prev:.3f}" if steps[-1].sim_prev is not None else "-",
        )
        if render is None:
            break
        previous = render
        frame = simulate(render, seed, spec.camera, offsets, noise_seed=i)

    (run_dir / "done").write_text(json.dumps({"steps": len(steps)}))
    return steps
