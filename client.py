#!/usr/bin/env python3
"""HTTP client for a llama.cpp server exposing /v1/embeddings."""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request

DEFAULT_BASE = "http://127.0.0.1:9931"
USER_AGENT = "embeddinggemma2-bench/1.0"


class EmbedError(RuntimeError):
    pass


def video_input(raw: bytes) -> dict:
    """One embedding input holding a single MP4.

    Same nesting rule as images. ``input_video`` is the llama.cpp content type.
    """
    encoded = base64.b64encode(raw).decode("ascii")
    return {
        "content": [
            {
                "type": "input_video",
                "input_video": {"url": f"data:video/mp4;base64,{encoded}"},
            }
        ]
    }


def image_input(raw: bytes) -> dict:
    """One OpenAI-style embedding input holding a single image.

    llama.cpp expects the typed parts nested under ``content``. Putting the
    image part directly in ``input`` is rejected, and the image is then ignored.
    """
    if raw.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    elif raw.startswith(b"\x89PNG"):
        mime = "image/png"
    elif raw.startswith(b"GIF"):
        mime = "image/gif"
    elif raw.startswith(b"RIFF"):
        mime = "image/webp"
    else:
        mime = "image/jpeg"
    encoded = base64.b64encode(raw).decode("ascii")
    return {
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        ]
    }


class Client:
    def __init__(self, base: str = DEFAULT_BASE, timeout: float = 180.0, model: str | None = None):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.model = model

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"User-Agent": USER_AGENT}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:800]
            raise EmbedError(f"HTTP {exc.code} {path}: {body}") from exc

    def health(self) -> dict:
        return self._request("/health", timeout=10)

    def props(self) -> dict:
        return self._request("/props", timeout=15)

    def models(self) -> dict:
        return self._request("/v1/models", timeout=15)

    def embed(self, inputs: list) -> tuple[list[list[float]], dict]:
        payload: dict = {"input": inputs}
        if self.model:
            payload["model"] = self.model
        timeout = max(self.timeout, 30.0 + 15.0 * len(inputs))
        last: Exception | None = None
        data = None
        for attempt in range(3):
            try:
                data = self._request("/v1/embeddings", payload, timeout=timeout)
                break
            except (EmbedError, TimeoutError, urllib.error.URLError) as exc:
                last = exc
                time.sleep(0.4 * (attempt + 1))
        if data is None:
            raise EmbedError(f"embedding request failed: {last}") from last
        rows = sorted(data["data"], key=lambda row: row["index"])
        vectors = [row["embedding"] for row in rows]
        if len(vectors) != len(inputs):
            raise EmbedError(f"expected {len(inputs)} embeddings, got {len(vectors)}")
        return vectors, data.get("usage") or {}

    def embed_texts(self, texts: list[str], batch: int = 16) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), batch):
            vectors, _usage = self.embed(texts[start : start + batch])
            out.extend(vectors)
        return out

    def embed_images(self, blobs: list[bytes], batch: int = 4) -> list[list[float]]:
        items = [image_input(blob) for blob in blobs]
        out: list[list[float]] = []
        for start in range(0, len(items), batch):
            chunk = items[start : start + batch]
            try:
                vectors, _usage = self.embed(chunk)
            except EmbedError:
                vectors = []
                for one in chunk:
                    single, _usage = self.embed([one])
                    vectors.extend(single)
            out.extend(vectors)
        return out
