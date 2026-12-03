# Vector Buddha

Study of image -> SVG -> projector/camera -> image feedback loops through the
Unlimited-SVG model. `README.md` covers setup, commands and output layout.

- two Python environments: the package (Python 3.15, root `pyproject.toml`) and
  the vLLM server (`server/`, Python 3.12, exact pins copied from upstream's
  README). Don't merge them: vLLM's torch pins would constrain the package
- the package talks to the server only over HTTP (`model.py`), so everything
  except `bench`, `sweep` and `mise run serve` works without a GPU
- `mise run check` must pass before committing. Tests run the full loop against
  `tests/fakes.py`, a fake vLLM SSE stream; add behaviour tests there rather
  than mocking internals
- `runs/` holds sweep output and is gitignored
- camera simulation is `simulate()` in `camera.py`, a pure function of the
  projected image, world image, params, mount offsets and noise seed. Keep it
  pure so runs are reproducible
- the installation stays simple: projector, camera and the loop. The feedback
  is the piece; people affect it only by stepping into the frame. Don't add a
  motion- or sound-reactive animation layer
