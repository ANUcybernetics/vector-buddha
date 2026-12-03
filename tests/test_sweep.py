"""End-to-end: sweeps against the fake server, then the sheet, summary and preview."""

import asyncio
from pathlib import Path

import polars as pl
from fakes import fake_vllm, svg_for
from PIL import Image
from typer.testing import CliRunner

from vector_buddha.cli import app
from vector_buddha.sweep import SweepConfig, plan, sweep

LIVELY = {"min_elements": 0}  # the fake model draws 5 elements, which counts as faded


def _config(**overrides: object) -> SweepConfig:
    base: dict[str, object] = {
        "iterations": 3,
        "work_size": 256,
        "concurrency": 2,
        "presets": {
            "alone": {"attention": LIVELY},
            "busy": {"attention": LIVELY, "visitors": {"rate": 1.0, "stay": 2}},
        },
    }
    return SweepConfig.model_validate(base | overrides)


def _metrics(run_dir: Path) -> pl.DataFrame:
    return pl.read_csv(run_dir / "metrics.csv", infer_schema_length=None)


def test_sweep_writes_every_run_and_step(tmp_path: Path, transport) -> None:
    config = _config()
    asyncio.run(sweep(config, tmp_path, transport))

    names = sorted(spec.name for spec in plan(config))
    assert names == ["alone--stereo-motorcycle", "busy--stereo-motorcycle"]
    assert names == sorted(p.name for p in tmp_path.iterdir())
    for name in names:
        run_dir = tmp_path / name
        for file in ("done", "calibration.json", "calibration-check.png", "seed.png"):
            assert (run_dir / file).exists(), run_dir / file
        for i in (1, 2, 3):
            step = run_dir / f"iter-{i:03d}"
            for file in (
                "camera.png",
                "input.png",
                "raw-1.txt",
                "out.svg",
                "render.png",
            ):
                assert (step / file).exists(), step / file
            assert Image.open(step / "render.png").size == (256, 144)  # screen shape
        metrics = _metrics(run_dir)
        assert metrics["status"].to_list() == ["ok"] * 3
        assert metrics["gaze"].to_list() == ["outward", "inward", "inward"]
        assert metrics["reason"][0] == "opening"
        assert metrics["sim_prev"][0] is None
    assert _metrics(tmp_path / names[0])["visitors"].to_list() == [0, 0, 0]
    assert all(_metrics(tmp_path / names[1])["visitors"].to_list())


def test_a_faded_drawing_turns_the_gaze_outward(tmp_path: Path, transport) -> None:
    config = _config(presets={"alone": {}})  # default attention: 5 elements is faded
    asyncio.run(sweep(config, tmp_path, transport))
    metrics = _metrics(next(tmp_path.iterdir()))
    assert metrics["gaze"].to_list() == ["outward"] * 3
    assert metrics["reason"].to_list() == ["opening", "faded", "faded"]


def test_rerun_skips_finished_runs(tmp_path: Path) -> None:
    calls: list[int] = []

    def counting(image: Image.Image) -> str:
        calls.append(1)
        return svg_for(image)

    config = _config()
    asyncio.run(sweep(config, tmp_path, fake_vllm(counting)))
    asyncio.run(sweep(config, tmp_path, fake_vllm(counting)))
    assert len(calls) == 2 * 3


def test_failed_drawings_retry_then_carry_on(tmp_path: Path) -> None:
    calls: list[int] = []

    def truncated(image: Image.Image) -> str:
        calls.append(1)
        return svg_for(image)[:-20]

    config = _config(presets={"alone": {"attention": LIVELY}}, retries=1)
    asyncio.run(sweep(config, tmp_path, fake_vllm(truncated)))

    run_dir = next(tmp_path.iterdir())
    metrics = _metrics(run_dir)
    assert metrics["status"].to_list() == ["incomplete"] * 3
    assert metrics["attempts"].to_list() == [2, 2, 2]
    assert metrics["reason"].to_list() == ["opening", "lost", "lost"]
    assert len(calls) == 6
    assert (run_dir / "iter-003" / "raw-2.txt").exists()
    assert not (run_dir / "iter-003" / "render.png").exists()


def test_sheet_summary_and_preview_commands(tmp_path: Path, transport) -> None:
    runs = tmp_path / "runs"
    asyncio.run(sweep(_config(), runs, transport))
    runner = CliRunner()

    for layer in ("render", "camera"):
        result = runner.invoke(
            app, ["sheet", str(runs), "--layer", layer, "--thumb", "64"]
        )
        assert result.exit_code == 0, result.output
        assert Image.open(runs / f"sheet-{layer}.png").height > 2 * 36

    result = runner.invoke(app, ["summary", str(runs)])
    assert result.exit_code == 0, result.output
    assert "busy--stereo-motorcycle" in result.output

    config = tmp_path / "c.toml"
    config.write_text("[presets.a]\n[presets.b]\ninward_zoom = 1.05\n")
    out = tmp_path / "preview.png"
    result = runner.invoke(app, ["preview", str(config), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert Image.open(out).width > 500


def test_model_input_is_letterboxed_both_ways(tmp_path: Path, transport) -> None:
    config = _config(presets={"alone": {"attention": LIVELY}}, iterations=2)
    asyncio.run(sweep(config, tmp_path, transport))
    run_dir = next(tmp_path.iterdir())
    for step in ("iter-001", "iter-002"):  # outward, then inward
        seen = Image.open(run_dir / step / "input.png")
        assert seen.size == (256, 256)
        assert seen.getpixel((128, 2)) == (0, 0, 0)  # band above the 16:9 view
        assert seen.getpixel((128, 128)) != (0, 0, 0)


def test_a_blank_drawing_counts_as_failed(tmp_path: Path) -> None:
    slab = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">'
        + "".join(
            f'<rect x="{i}" width="1" height="1" fill="#111"/>' for i in range(60)
        )
        + '<rect width="2048" height="2048" fill="#000"/></svg>'
    )
    config = _config(presets={"alone": {"attention": LIVELY}}, iterations=2, retries=1)
    asyncio.run(sweep(config, tmp_path, fake_vllm(lambda image: slab)))

    run_dir = next(tmp_path.iterdir())
    metrics = _metrics(run_dir)
    assert metrics["status"].to_list() == ["blank", "blank"]
    assert metrics["attempts"].to_list() == [2, 2]
    assert metrics["reason"].to_list() == ["opening", "lost"]
    assert not (run_dir / "iter-001" / "render.png").exists()
