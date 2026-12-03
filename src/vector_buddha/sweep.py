"""A sweep: every preset in every room, run concurrently."""

import asyncio
import re
import tomllib
from itertools import product
from pathlib import Path

import httpx
from loguru import logger
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from vector_buddha import loop
from vector_buddha.gaze import Attention
from vector_buddha.imaging import Framing
from vector_buddha.model import Generation, ModelSettings, client, generate
from vector_buddha.scene import Optics, Scene, Visitors


class Preset(BaseModel):
    """One way of running the installation."""

    model_config = ConfigDict(extra="forbid")

    optics: Optics = Optics()
    visitors: Visitors = Visitors()
    attention: Attention = Attention()
    temperature: float = 0.6
    normalise: bool = True
    inward_zoom: float = 1.0
    inward_rotate_deg: float = 0.0
    outward_view: Framing = "whole"


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelSettings = ModelSettings()
    iterations: int = Field(60, ge=1)
    work_size: int = Field(
        1024, ge=64, description="drawing and model-input resolution"
    )
    concurrency: int = Field(4, ge=1, description="match the server's MAX_NUM_SEQS")
    retries: int = Field(1, ge=0)
    seed: int = 0
    scene: Scene = Scene()
    rooms: list[str] = Field(default_factory=lambda: [Scene().room], min_length=1)
    presets: dict[str, Preset] = Field(min_length=1)


def load_config(path: Path) -> SweepConfig:
    return SweepConfig.model_validate(tomllib.loads(path.read_text()))


def _slug(ref: str) -> str:
    stem = Path(ref.removeprefix("skimage:")).stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-")


def plan(config: SweepConfig) -> list[loop.RunSpec]:
    """Every run the sweep makes, in a stable order."""
    return [
        loop.RunSpec(
            name=f"{name}--{_slug(room)}",
            preset=name,
            scene=config.scene.model_copy(update={"room": room}),
            optics=preset.optics,
            visitors=preset.visitors,
            attention=preset.attention,
            temperature=preset.temperature,
            retries=config.retries,
            normalise=preset.normalise,
            inward_zoom=preset.inward_zoom,
            inward_rotate_deg=preset.inward_rotate_deg,
            outward_view=preset.outward_view,
            iterations=config.iterations,
            work_size=config.work_size,
            seed=config.seed,
        )
        for (name, preset), room in product(config.presets.items(), config.rooms)
    ]


async def sweep(
    config: SweepConfig,
    out: Path,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Run every planned run under `out/<run name>/`, skipping finished ones."""
    specs = [spec for spec in plan(config) if not loop.is_done(out / spec.name)]
    logger.info("{} runs to do in {}", len(specs), out)
    gate = asyncio.Semaphore(config.concurrency)

    async with client(config.model, transport) as http:

        async def one(spec: loop.RunSpec) -> None:
            async def gen(image: Image.Image) -> Generation:
                return await generate(http, image, config.model, spec.temperature)

            async with gate:
                await loop.run(spec, gen, out / spec.name)

        async with asyncio.TaskGroup() as group:
            for spec in specs:
                group.create_task(one(spec))
