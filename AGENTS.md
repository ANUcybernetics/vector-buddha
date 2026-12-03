# Vector Buddha

An installation of image -> SVG -> projector/camera -> image feedback loops
through the Unlimited-SVG model. `README.md` covers setup, commands and output
layout.

- two Python environments: the package (Python 3.15, root `pyproject.toml`) and
  the vLLM server (`server/`, Python 3.12, exact pins copied from upstream's
  README). Don't merge them: vLLM's torch pins would constrain the package
- the package talks to the server only over HTTP (`model.py`), so everything
  except `bench`, `sweep` and `mise run serve` works without a GPU
- `mise run check` must pass before committing. Tests run the full loop against
  `tests/fakes.py`, a fake vLLM SSE stream; add behaviour tests there rather
  than mocking internals
- `runs/` holds sweep output and is gitignored
- the simulation in `scene.py` and the gaze policy in `gaze.py` are pure
  functions of their arguments (noise and visitors are seeded). Keep them pure
  so runs are reproducible
- the feedback loop is the piece, and the experience stays simple. A responsive
  layer (motion, sound, palette changes on the displayed SVG) is welcome between
  generations, because anything it changes is projected and feeds the next
  drawing
