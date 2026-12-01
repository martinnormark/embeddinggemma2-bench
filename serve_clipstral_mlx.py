#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "mlx-vlm==0.8.2",
#     "opencv-python>=4.12.0.88",
#     "pillow>=10.3",
#     "numpy",
#     "huggingface_hub",
# ]
# ///
"""Local /v1/embeddings server for Mistral Multimodal Embed 1B (Clipstral) on MLX.

The model code is mlx-vlm's native ``mistral_contrastive`` port, called through
its Python API. mlx-vlm ships its own server, but that one takes image parts at
the top level of each input and has no video route, so client.py cannot use it.
This server speaks the same slice of the llama.cpp HTTP API as
serve_clipstral.py (``/health``, ``/props``, ``/v1/models``, ``/v1/embeddings``
with strings, ``image_url`` and ``input_video`` parts) and makes the same input
choices, so the two can be read side by side.

Run it with uv, which builds an isolated environment from the header above:

    uv run serve_clipstral_mlx.py        # http://127.0.0.1:9933, 8bit

Weights are the nativ-community MLX conversions, loaded with
``trust_remote_code=False``: no Python from the weights repository runs. In the
quantized variants only the text tower is quantized. Both vision towers and the
projections stay BF16.

Every MLX call runs on one worker thread, the one that loaded the model.

``usage.prompt_tokens`` counts text tokens, and for media the merged vision
tokens that reach the pooling step (per frame for video).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_vlm import load
from mlx_vlm.models.mistral_contrastive.processing_mistral_contrastive import MistralContrastiveImageProcessor
from PIL import Image

REPO = "nativ-community/Mistral-Multimodal-Embed-1B-{quant}"
# Repository commits on 1 Dec 2026. Pinned so a re-run loads the same weights.
REVISIONS = {
    "bf16": "625384b8f5ea38fa937235ec1c544a48dfec9566",
    "8bit": "46dbff6e7ba5a1559e7459b50bf732db850a7828",
    "6bit": "6952e17dc84587d779cd9ab73b4c0bfb9eec44a6",
    "5bit": "82758847853cee05fc5212e26448fceabcf7ed35",
    "4bit": "c7cbea8bbb872f6482fe8c5822e0f6568107db47",
    "mxfp8": "38a246a305e7685db1225251cf045e8f3644c785",
    "mxfp4": "557d2b277858e516c45b507616d5e1a8c250937b",
    "nvfp4": "5a6fd74162077627e30ef926c60fbad79e488737",
}
GRID_UNIT = 28  # patch 14, 2x2 merge: one pooled token per 28x28 pixels
MAX_BODY = 256 * 1024 * 1024


class BadRequest(ValueError):
    pass


def data_url_bytes(part: dict, key: str) -> bytes:
    holder = part.get(key)
    url = holder.get("url") if isinstance(holder, dict) else holder
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        raise BadRequest(f"{key} must be a base64 data: URL; this server does not fetch remote URLs")
    try:
        return base64.b64decode(url.split(";base64,", 1)[1], validate=True)
    except ValueError as exc:
        raise BadRequest(f"{key} is not valid base64") from exc


def classify(item) -> tuple[str, object]:
    """Map one ``input`` entry to (kind, payload). Kinds: text, image, video."""
    if isinstance(item, str):
        return "text", item
    if not isinstance(item, dict) or "content" not in item:
        raise BadRequest("each input must be a string or an object with 'content'")
    content = item["content"]
    if isinstance(content, str):
        return "text", content
    if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
        raise BadRequest("content must hold exactly one part; this model does not encode mixed inputs jointly")
    part = content[0]
    kind = part.get("type")
    if kind == "text":
        if not isinstance(part.get("text"), str):
            raise BadRequest("text part needs a 'text' string")
        return "text", part["text"]
    if kind == "image_url":
        return "image", data_url_bytes(part, "image_url")
    if kind in ("input_video", "video_url"):
        return "video", data_url_bytes(part, kind)
    raise BadRequest(f"unsupported content type {kind!r}")


def sample_frames(raw: bytes, count: int) -> list[Image.Image]:
    """Evenly spaced frames across the whole clip, in order."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as handle:
        handle.write(raw)
        handle.flush()
        capture = cv2.VideoCapture(handle.name)
        try:
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                raise BadRequest("video has no decodable frames")
            wanted = set(np.unique(np.linspace(0, total - 1, count).round().astype(int)).tolist())
            frames = []
            # Decode in order. Seeking by frame index is not exact for every codec.
            for index in range(max(wanted) + 1):
                if not capture.grab():
                    break
                if index in wanted:
                    ok, frame = capture.retrieve()
                    if ok:
                        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        finally:
            capture.release()
    if not frames:
        raise BadRequest("could not decode any video frame")
    return frames


def describe_weights(config: dict) -> tuple[str, str]:
    """(short name, sentence fragment) for the precision recorded in config.json."""
    quant = config.get("quantization")
    if not quant:
        return "bf16", "BF16 MLX safetensors, not quantized"
    mode, bits = quant.get("mode", "affine"), quant.get("bits")
    # The non-affine mode names (mxfp4, mxfp8, nvfp4) already carry the width.
    name, kind = (f"{bits}bit", f"{bits}-bit affine") if mode == "affine" else (mode, mode)
    return name, f"text tower {kind} (group {quant.get('group_size')}), vision towers and projections BF16"


class Engine:
    def __init__(self, args: argparse.Namespace):
        if args.model_dir:
            self.folder = Path(args.model_dir).expanduser().absolute()
            self.source = str(self.folder)
        else:
            repo = REPO.format(quant=args.quant)
            revision = args.revision or REVISIONS[args.quant]
            self.folder = Path(snapshot_download(repo, revision=revision))
            self.source = f"{repo}@{revision[:8]}"
        if not (self.folder / "config.json").exists():
            raise SystemExit(f"no config.json in {self.folder}")
        self.config = json.loads((self.folder / "config.json").read_text())
        if self.config.get("model_type") != "mistral_contrastive":
            raise SystemExit(f"{self.folder} is a {self.config.get('model_type')!r} model, expected mistral_contrastive")
        self.ftype, self.weights_note = describe_weights(self.config)
        self.weight_bytes = sum(path.stat().st_size for path in self.folder.glob("*.safetensors"))
        self.video_frames = args.video_frames
        self.max_text_tokens = args.max_text_tokens
        self.image_size = args.image_size
        self.video_size = args.video_size
        self.cache_bytes = args.cache_mb * 1024 * 1024
        self.model_id = f"Mistral-Multimodal-Embed-1B-{self.ftype}-mlx"
        # MLX work stays on this one thread, from load onward.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        started = time.perf_counter()
        self.worker.submit(self._load).result()
        self.load_seconds = time.perf_counter() - started

    def _load(self) -> None:
        self.model, processor = load(str(self.folder), trust_remote_code=False)
        self.tokenizer = processor.tokenizer
        self.tokenizer.padding_side = "right"
        base = processor.image_processor
        # Two processors, so a photo request never sees the video size or the reverse.
        self.image_processor = MistralContrastiveImageProcessor(self.image_size, base.transform, base.use_cv2_resize)
        self.video_processor = MistralContrastiveImageProcessor(self.video_size, base.transform, base.use_cv2_resize)
        self.resize = f"{base.transform}, {'OpenCV INTER_AREA' if base.use_cv2_resize else 'bicubic'}"

    def _text(self, texts: list[str]) -> tuple[mx.array, int]:
        options = {"padding": True, "return_tensors": "np"}
        if self.max_text_tokens:
            options |= {"truncation": True, "max_length": self.max_text_tokens}
        batch = self.tokenizer(texts, **options)
        ids, mask = np.array(batch["input_ids"]), np.array(batch["attention_mask"])
        lengths = mask.sum(axis=-1)
        # The embedding is read at the end-of-sequence token, which truncation can cut off.
        ids[np.arange(len(texts)), lengths - 1] = self.tokenizer.eos_token_id
        vectors = self.model.get_text_features(mx.array(ids), mx.array(mask))
        return vectors, int(lengths.sum())

    def _images(self, blobs: list[bytes]) -> tuple[mx.array, int]:
        images = []
        for blob in blobs:
            try:
                images.append(Image.open(io.BytesIO(blob)).convert("RGB"))
            except Exception as exc:  # PIL raises several unrelated types here
                raise BadRequest(f"could not decode image: {exc}") from exc
        pixels = self.image_processor(images, return_tensors="mlx")["pixel_values"]
        tokens = sum((p.shape[-2] // GRID_UNIT) * (p.shape[-1] // GRID_UNIT) for p in pixels)
        return self.model.get_image_features(list(pixels)), tokens

    def _video(self, blob: bytes) -> tuple[mx.array, int]:
        frames = sample_frames(blob, self.video_frames)
        clip = np.stack(self.video_processor(frames, return_tensors="np")["pixel_values"])
        tokens = clip.shape[0] * (clip.shape[-2] // GRID_UNIT) * (clip.shape[-1] // GRID_UNIT)
        return self.model.get_video_features([mx.array(clip)]), tokens

    def _trim_cache(self) -> None:
        """Release MLX's freed buffers once they pile up.

        MLX keeps freed buffers for reuse, and inputs of many shapes leave
        buffers that are never reused. mlx-vlm's own server clears the cache
        after every embeddings request. Small requests are left alone here.
        """
        if self.cache_bytes >= 0 and mx.get_cache_memory() > self.cache_bytes:
            mx.clear_cache()

    def _embed(self, inputs: list) -> tuple[list[list[float]], int]:
        items = [classify(item) for item in inputs]
        out: list[list[float] | None] = [None] * len(items)
        tokens = 0

        def place(indices: list[int], vectors: mx.array, used: int) -> None:
            nonlocal tokens
            tokens += used
            rows = np.asarray(vectors.astype(mx.float32)).tolist()  # evaluates the graph
            for index, row in zip(indices, rows, strict=True):
                out[index] = row

        try:
            for kind, runner, chunk in (("text", self._text, 64), ("image", self._images, 16)):
                indices = [i for i, (k, _) in enumerate(items) if k == kind]
                for start in range(0, len(indices), chunk):
                    part = indices[start : start + chunk]
                    place(part, *runner([items[i][1] for i in part]))
            for index, (kind, payload) in enumerate(items):
                if kind == "video":
                    place([index], *self._video(payload))
        finally:
            self._trim_cache()
        return out, tokens  # type: ignore[return-value]

    def embed(self, inputs: list) -> tuple[list[list[float]], int]:
        return self.worker.submit(self._embed, inputs).result()

    def _display_path(self) -> str:
        """The weights folder with the home directory written as ~, so reports carry no user name."""
        try:
            return "~/" + self.folder.relative_to(Path.home()).as_posix()
        except ValueError:
            return str(self.folder)

    def props(self) -> dict:
        runtime = f"mlx-vlm {version('mlx-vlm')} on MLX {version('mlx')}"
        return {
            "modalities": {"vision": True, "audio": False, "video": True},
            "total_slots": 1,
            "build_info": f"clipstral-mlx-shim mlx-vlm-{version('mlx-vlm')} mlx-{version('mlx')}",
            "model_path": self._display_path(),
            "shim": {
                "script": "serve_clipstral_mlx.py",
                "runtime": runtime,
                "device": str(mx.default_device()),
                "source": self.source,
                "weights": self.weights_note,
                "resize": self.resize,
                "image_size": self.image_size,
                "video_size": self.video_size,
                "video_frames": self.video_frames,
                "max_text_tokens": self.max_text_tokens or None,
                "load_seconds": round(self.load_seconds, 2),
            },
        }

    def models(self) -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "owned_by": "clipstral-mlx-shim",
                    "meta": {
                        "n_embd": self.config["projection_dim"],
                        # Not counted: quantized layers store packed words, not one value per weight.
                        "n_params": None,
                        "n_ctx": None,
                        "ftype": self.ftype,
                        "size": self.weight_bytes,
                        "format": "MLX safetensors",
                    },
                }
            ],
        }


def make_handler(engine: Engine, verbose: bool):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            if verbose:
                super().log_message(fmt, *args)

        def reply(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def fail(self, status: int, message: str) -> None:
            kind = "invalid_request_error" if status < 500 else "server_error"
            self.reply(status, {"error": {"code": status, "message": message, "type": kind}})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("/health", "/v1/health"):
                self.reply(200, {"status": "ok"})
            elif path == "/props":
                self.reply(200, engine.props())
            elif path in ("/v1/models", "/models"):
                self.reply(200, engine.models())
            else:
                self.fail(404, f"no route for GET {path}")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in ("/v1/embeddings", "/embeddings"):
                self.close_connection = True
                self.fail(404, f"no route for POST {path}")
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY:
                self.close_connection = True
                self.fail(400, "missing or oversized request body")
                return
            raw = self.rfile.read(length)
            try:
                try:
                    payload = json.loads(raw)
                except ValueError as exc:
                    raise BadRequest(f"body is not JSON: {exc}") from exc
                inputs = payload.get("input") if isinstance(payload, dict) else None
                if isinstance(inputs, (str, dict)):
                    inputs = [inputs]
                if not isinstance(inputs, list) or not inputs:
                    raise BadRequest("'input' must be a non-empty string, object, or list")
                vectors, tokens = engine.embed(inputs)
            except BadRequest as exc:
                self.fail(400, str(exc))
                return
            except Exception as exc:  # report the failure to the client instead of dropping the socket
                print(f"embedding failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self.fail(500, f"{type(exc).__name__}: {exc}")
                return
            self.reply(
                200,
                {
                    "object": "list",
                    "model": engine.model_id,
                    "data": [
                        {"object": "embedding", "index": index, "embedding": vector}
                        for index, vector in enumerate(vectors)
                    ],
                    "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                },
            )

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9933)
    parser.add_argument("--quant", default="8bit", choices=sorted(REVISIONS))
    parser.add_argument("--revision", help="weights repository commit (default: the pinned one for --quant)")
    parser.add_argument("--model-dir", help="local folder holding an mlx-vlm conversion; skips the download")
    parser.add_argument("--image-size", type=int, default=448, help="longer image side in pixels")
    parser.add_argument("--video-size", type=int, default=224, help="longer frame side in pixels")
    parser.add_argument("--video-frames", type=int, default=16, help="frames sampled evenly from each clip")
    parser.add_argument("--max-text-tokens", type=int, default=0, help="truncate text to this many tokens (0: no limit)")
    parser.add_argument(
        "--cache-mb",
        type=int,
        default=1024,
        help="release MLX's freed buffers after a request once they exceed this many MB (-1: never)",
    )
    parser.add_argument("--verbose", action="store_true", help="log every request")
    args = parser.parse_args()

    engine = Engine(args)
    vectors, _tokens = engine.embed(["warm up"])
    norm = float(np.linalg.norm(vectors[0]))
    if len(vectors[0]) != engine.config["projection_dim"] or abs(norm - 1.0) > 1e-3:
        raise SystemExit(f"warm-up embedding is wrong: dim {len(vectors[0])}, norm {norm:.4f}")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.verbose))
    server.daemon_threads = True
    print(
        f"{engine.model_id} on {mx.default_device()}, loaded in {engine.load_seconds:.1f}s, "
        f"{engine.config['projection_dim']}-d. listening on http://{args.host}:{args.port}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
