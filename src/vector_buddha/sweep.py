"""A sweep: every seed x camera preset x temperature, run concurrently."""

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
from vector_buddha.camera import CameraParams
from vector_buddha.imaging import load_seed
from vector_buddha.model import Generation, ModelSettings, client, generate


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelSettings = ModelSettings()
    iterations: int = Field(20, ge=1)
    work_size: int = Field(1024, ge=64, description="render and camera resolution")
    concurrency: int = Field(4, ge=1, description="match the server's MAX_NUM_SEQS")
    mount_seed: int = 0
    temperatures: list[float] = [0.0]
    seeds: list[str] = Field(min_length=1)
    presets: dict[str, CameraParams] = Field(min_length=1)


def load_config(path: Path) -> SweepConfig:
    return SweepConfig.model_validate(tomllib.loads(path.read_text()))


def _slug(ref: str) -> str:
    return re.sub(
        r"[^a-z0-9]+", "-", Path(ref).stem.removeprefix("skimage:").lower()
    ).strip("-")


def plan(config: SweepConfig) -> list[loop.RunSpec]:
    """Every run the sweep makes, in a stable order."""
    return [
        loop.RunSpec(
            name=f"{preset}--{_slug(seed)}--t{temperature:.2f}",
            seed=seed,
            preset=preset,
            camera=camera,
            temperature=temperature,
            iterations=config.iterations,
            work_size=config.work_size,
            mount_seed=config.mount_seed,
        )
        for (preset, camera), seed, temperature in product(
            config.presets.items(), config.seeds, config.temperatures
        )
    ]


async def sweep(
    config: SweepConfig,
    out: Path,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Run every planned run under `out/<run name>/`, skipping finished ones."""
    specs = [spec for spec in plan(config) if not loop.is_done(out / spec.name)]
    logger.info("{} runs to do in {}", len(specs), out)
    seeds = {ref: load_seed(ref, config.work_size) for ref in config.seeds}
    gate = asyncio.Semaphore(config.concurrency)

    async with client(config.model, transport) as http:

        async def one(spec: loop.RunSpec) -> None:
            async def gen(image: Image.Image) -> Generation:
                return await generate(http, image, config.model, spec.temperature)

            async with gate:
                await loop.run(spec, seeds[spec.seed], gen, out / spec.name)

        async with asyncio.TaskGroup() as group:
            for spec in specs:
                group.create_task(one(spec))
