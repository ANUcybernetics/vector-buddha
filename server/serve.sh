#!/usr/bin/env bash
# Serve baidu/Unlimited-SVG with vLLM on 127.0.0.1:${PORT:-10000}, following
# upstream's recipe (github.com/baidu/Unlimited-SVG README, "vLLM").
#
# vLLM's DeepSeek-OCR processor hardcodes 1024 base / 640 tiles with cropping;
# the model wants a single 2048 x 2048 view, so this rewrites those constants in
# the server venv before every launch (idempotent; survives `uv sync`).
#
# MAX_NUM_SEQS (default 4) caps concurrent generations; the sweep's
# `concurrency` should match it. Upstream uses 1.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
uv sync --frozen --quiet
python=.venv/bin/python

"$python" - <<'PY'
import re
import sysconfig
from pathlib import Path

path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
source = path.read_text()
for name, value in {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}.items():
    source, count = re.subn(rf"^{name} = .+$", f"{name} = {value}", source, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Cannot configure {name} in {path}")
temporary = path.with_suffix(".py.tmp")
temporary.write_text(source)
temporary.replace(path)
PY

cudnn="$here/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$cudnn${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_USE_V2_MODEL_RUNNER=0
export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1

exec .venv/bin/vllm serve baidu/Unlimited-SVG \
    --served-model-name Unlimited-SVG --trust-remote-code \
    --no-enable-prefix-caching --mm-processor-cache-gb 0 \
    --limit-mm-per-prompt '{"image":1}' --max-model-len 32768 \
    --max-num-seqs "${MAX_NUM_SEQS:-4}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.8}" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
    --host 127.0.0.1 --port "${PORT:-10000}"
