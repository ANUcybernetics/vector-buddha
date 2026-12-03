"""A fake vLLM server: streams an SVG derived from the image it was sent."""

import base64
import json
from collections.abc import Callable
from io import BytesIO

import httpx
import numpy as np
from PIL import Image

type Responder = Callable[[Image.Image], str]


def svg_for(image: Image.Image) -> str:
    """A small SVG echoing the image's quadrant colours, as a stand-in model."""
    pixels = np.asarray(image.convert("RGB").resize((2, 2), Image.Resampling.BOX))
    rects = "".join(
        f'<rect x="{x * 1024}" y="{y * 1024}" width="1024" height="1024" '
        f'fill="rgb({r},{g},{b})"/>'
        for y in range(2)
        for x in range(2)
        for r, g, b in [pixels[y, x]]
    )
    circle = '<circle cx="1024" cy="1024" r="400" fill="none" stroke="#000" stroke-width="40"/>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048">{rects}{circle}</svg>'


def _decode_image(request: httpx.Request) -> Image.Image:
    body = json.loads(request.content)
    content = body["messages"][0]["content"]
    url = next(
        part["image_url"]["url"] for part in content if part["type"] == "image_url"
    )
    return Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1])))


def fake_vllm(respond: Responder = svg_for) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        image = _decode_image(request)
        assert image.size == (2048, 2048)
        text = respond(image)
        chunks = [text[i : i + 50] for i in range(0, len(text), 50)]
        events = [
            {"choices": [{"index": 0, "delta": {"content": c}}]} for c in chunks
        ] + [{"choices": [], "usage": {"completion_tokens": len(chunks)}}]
        body = (
            "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, content=body.encode(), headers={"content-type": "text/event-stream"}
        )

    return httpx.MockTransport(handler)
