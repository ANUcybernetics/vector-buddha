"""Streaming client for Unlimited-SVG behind vLLM's OpenAI-compatible API."""

import json
import time

import httpx
from PIL import Image
from pydantic import BaseModel

from vector_buddha.imaging import model_input, png_data_url

PROMPT = "<image> SVG:"


class ModelSettings(BaseModel):
    server: str = "http://127.0.0.1:10000/v1"
    model: str = "Unlimited-SVG"
    max_tokens: int = 30000


class Generation(BaseModel):
    raw: str
    completion_tokens: int | None
    ttft_s: float | None
    total_s: float

    @property
    def tokens_per_s(self) -> float | None:
        if self.completion_tokens is None or self.ttft_s is None:
            return None
        decode_s = self.total_s - self.ttft_s
        return self.completion_tokens / decode_s if decode_s > 0 else None


def client(
    settings: ModelSettings, transport: httpx.AsyncBaseTransport | None = None
) -> httpx.AsyncClient:
    # Long generations stream for minutes; the read timeout is per chunk.
    return httpx.AsyncClient(
        base_url=settings.server,
        timeout=httpx.Timeout(300.0, connect=10.0),
        transport=transport,
    )


def request_body(
    image: Image.Image, settings: ModelSettings, temperature: float
) -> dict:
    return {
        "model": settings.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": png_data_url(model_input(image))},
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
        "temperature": temperature,
        "top_p": 1,
        "top_k": 0,
        "repetition_penalty": 1,
        "max_tokens": settings.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def generate(
    http: httpx.AsyncClient,
    image: Image.Image,
    settings: ModelSettings,
    temperature: float,
) -> Generation:
    start = time.perf_counter()
    first: float | None = None
    parts: list[str] = []
    tokens: int | None = None
    body = request_body(image, settings, temperature)
    async with http.stream("POST", "/chat/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if usage := chunk.get("usage"):
                tokens = usage["completion_tokens"]
            for choice in chunk.get("choices", []):
                if text := choice["delta"].get("content"):
                    if first is None:
                        first = time.perf_counter() - start
                    parts.append(text)
    return Generation(
        raw="".join(parts),
        completion_tokens=tokens,
        ttft_s=first,
        total_s=time.perf_counter() - start,
    )
