"""End-to-end: a sweep against the fake server, then the sheet and summary."""

import asyncio
from pathlib import Path

import polars as pl
from fakes import fake_vllm, svg_for
from PIL import Image
from typer.testing import CliRunner

from vector_buddha.camera import CameraParams
from vector_buddha.cli import app
from vector_buddha.sweep import SweepConfig, plan, sweep


def _config(**overrides: object) -> SweepConfig:
    base: dict[str, object] = {
        "iterations": 3,
        "work_size": 256,
        "concurrency": 2,
        "temperatures": [0.0, 0.5],
        "seeds": ["skimage:astronaut"],
        "presets": {
            "clean": CameraParams(),
            "murky": CameraParams(
                blur_px=3, noise=0.05, keystone=0.03, jpeg_quality=50
            ),
        },
    }
    return SweepConfig.model_validate(base | overrides)


def test_sweep_writes_every_run_and_iteration(tmp_path: Path, transport) -> None:
    config = _config()
    asyncio.run(sweep(config, tmp_path, transport))

    names = sorted(spec.name for spec in plan(config))
    assert names == sorted(p.name for p in tmp_path.iterdir())
    assert len(names) == 4
    for name in names:
        run_dir = tmp_path / name
        assert (run_dir / "done").exists()
        for i in (1, 2, 3):
            step = run_dir / f"iter-{i:03d}"
            for file in ("input.png", "raw.txt", "out.svg", "render.png"):
                assert (step / file).exists(), step / file
            assert Image.open(step / "render.png").size == (256, 256)
        metrics = pl.read_csv(run_dir / "metrics.csv")
        assert metrics["status"].to_list() == ["ok"] * 3
        assert metrics["elements"].to_list() == [5] * 3
        assert metrics["sim_prev"][0] is None
        assert all(-1 <= s <= 1 for s in metrics["sim_prev"][1:])


def test_clean_loop_reaches_a_fixed_point(tmp_path: Path, transport) -> None:
    config = _config(
        presets={"clean": CameraParams()}, temperatures=[0.0], iterations=4
    )
    asyncio.run(sweep(config, tmp_path, transport))
    metrics = pl.read_csv(next(tmp_path.iterdir()) / "metrics.csv")
    assert metrics["sim_prev"][-1] > 0.99


def test_rerun_skips_finished_runs(tmp_path: Path) -> None:
    calls: list[int] = []

    def counting(image: Image.Image) -> str:
        calls.append(1)
        return svg_for(image)

    config = _config()
    asyncio.run(sweep(config, tmp_path, fake_vllm(counting)))
    first = len(calls)
    asyncio.run(sweep(config, tmp_path, fake_vllm(counting)))
    assert first == 12
    assert len(calls) == first


def test_truncated_svg_ends_the_run(tmp_path: Path) -> None:
    config = _config(presets={"clean": CameraParams()}, temperatures=[0.0])
    truncated = fake_vllm(lambda image: svg_for(image)[:-20])
    asyncio.run(sweep(config, tmp_path, truncated))

    run_dir = next(tmp_path.iterdir())
    metrics = pl.read_csv(run_dir / "metrics.csv")
    assert metrics["status"].to_list() == ["incomplete"]
    assert not (run_dir / "iter-002").exists()


def test_sheet_and_summary_commands(tmp_path: Path, transport) -> None:
    asyncio.run(sweep(_config(), tmp_path, transport))
    runner = CliRunner()

    result = runner.invoke(
        app, ["sheet", str(tmp_path), "--layer", "input", "--thumb", "64"]
    )
    assert result.exit_code == 0, result.output
    sheet = Image.open(tmp_path / "sheet-input.png")
    assert sheet.height > 4 * 64

    result = runner.invoke(app, ["summary", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "murky--astronaut--t0.50" in result.output
