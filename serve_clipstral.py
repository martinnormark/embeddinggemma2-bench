#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.9.1",
#     "torchvision==0.24.1",
#     "transformers==5.17.0",
#     "gguf==0.19.0",
#     "pillow>=10",
#     "numpy<2",
#     "opencv-python-headless==4.11.0.86",
#     "huggingface_hub",
# ]
# ///
"""Local /v1/embeddings server for Mistral Multimodal Embed 1B (Clipstral) GGUF.

llama.cpp cannot load this file: its architecture is ``mistral_contrastive``,
which llama.cpp does not implement. This server stands in for it. It speaks the
same slice of the llama.cpp HTTP API that client.py uses (``/health``,
``/props``, ``/v1/models``, ``/v1/embeddings`` with strings, ``image_url`` and
``input_video`` parts), so the bench scripts run against it unchanged.

Run it with uv, which builds an isolated environment from the header above:

    uv run serve_clipstral.py            # http://127.0.0.1:9932, Q8_0

The model code is the Python shipped in the GGUF repository, loaded with
``trust_remote_code``. The repository revision is pinned to the commit whose
code was read before first use; review the new code before changing it.

Weights are decoded from the GGUF blocks to FP32 once at startup. The
repository's own loader decodes the same blocks at every matmul, which gives
the same values and is far slower.

``usage.prompt_tokens`` counts text tokens, and for media the merged vision
tokens that reach the pooling step (per frame for video).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# The text tower calls torch._assert_async, which has no Metal kernel. This lets
# that one check run on the CPU. It must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import gguf
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer

REPO = "AtomicChat/Mistral-Multimodal-Embed-1B-GGUF"
REVISION = "8fc43c4cf293a58aeaabc7c481f222487c3e8026"
GGUF_NAME = "Mistral-Multimodal-Embed-1B-{quant}.gguf"
SUPPORT_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "configuration_mistral_contrastive.py",
    "modeling_mistral_contrastive.py",
    "image_processing_mistral_contrastive.py",
    "image_transforms.py",
)
GRID_UNIT = 28  # patch 14, 2x2 merge: one pooled token per 28x28 pixels
MAX_BODY = 256 * 1024 * 1024


class BadRequest(ValueError):
    pass


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    reader = gguf.GGUFReader(path)
    arch = reader.get_field("general.architecture").contents()
    if arch != "mistral_contrastive":
        raise SystemExit(f"{path.name} is a {arch!r} GGUF, expected mistral_contrastive")
    config = AutoConfig.from_pretrained(path.parent, trust_remote_code=True, local_files_only=True)
    with torch.device("meta"):
        model = AutoModel.from_config(config, trust_remote_code=True)
    expected = {name: tuple(param.shape) for name, param in model.named_parameters()}
    weights = {}
    types: Counter[str] = Counter()
    for tensor in reader.tensors:
        value = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        value = np.array(value, dtype=np.float32, copy=True)
        if expected.get(tensor.name) != value.shape:
            raise SystemExit(f"{tensor.name}: GGUF shape {value.shape}, model wants {expected.get(tensor.name)}")
        weights[tensor.name] = torch.from_numpy(value).to(device)
        types[tensor.tensor_type.name] += 1
    if weights.keys() != expected.keys():
        raise SystemExit(f"GGUF and model parameter names differ: {sorted(weights.keys() ^ expected.keys())[:8]}")
    model.load_state_dict(weights, strict=True, assign=True)
    info = {
        "n_params": sum(int(np.prod(shape)) for shape in expected.values()),
        "tensor_types": dict(types),
        "n_embd": config.projection_dim,
    }
    return model.eval(), info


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


class Engine:
    def __init__(self, args: argparse.Namespace):
        if args.gguf:
            # Not resolve(): a Hugging Face cache path is a symlink into blobs/, away from the config files.
            self.path = Path(args.gguf).expanduser().absolute()
        else:
            name = GGUF_NAME.format(quant=args.quant)
            folder = snapshot_download(REPO, revision=args.revision, allow_patterns=[name, *SUPPORT_FILES])
            self.path = Path(folder).resolve() / name
        if not self.path.exists():
            raise SystemExit(f"no GGUF at {self.path}")
        folder = self.path.parent
        self.device = pick_device(args.device)
        self.video_frames = args.video_frames
        self.max_text_tokens = args.max_text_tokens
        self.image_size = args.image_size
        self.video_size = args.video_size
        started = time.perf_counter()
        self.model, self.info = load_model(self.path, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
        self.tokenizer.padding_side = "right"
        self.image_processor = AutoImageProcessor.from_pretrained(
            folder, trust_remote_code=True, local_files_only=True, size=args.image_size
        )
        self.video_processor = AutoImageProcessor.from_pretrained(
            folder, trust_remote_code=True, local_files_only=True, size=args.video_size
        )
        self.load_seconds = time.perf_counter() - started
        self.lock = threading.Lock()
        self.model_id = self.path.stem
        self.mps_cache_bytes = args.mps_cache_mb * 1024 * 1024

    def _text(self, texts: list[str]) -> tuple[torch.Tensor, int]:
        options = {"padding": True, "return_tensors": "pt"}
        if self.max_text_tokens:
            options |= {"truncation": True, "max_length": self.max_text_tokens}
        batch = self.tokenizer(texts, **options)
        ids, mask = batch["input_ids"], batch["attention_mask"]
        lengths = mask.sum(dim=-1)
        # The embedding is read at the end-of-sequence token, which truncation can cut off.
        ids[torch.arange(len(texts)), lengths - 1] = self.tokenizer.eos_token_id
        vectors = self.model.get_text_features(ids.to(self.device), mask.to(self.device))
        return vectors, int(lengths.sum())

    def _images(self, blobs: list[bytes]) -> tuple[torch.Tensor, int]:
        images = []
        for blob in blobs:
            try:
                images.append(Image.open(io.BytesIO(blob)).convert("RGB"))
            except Exception as exc:  # PIL raises several unrelated types here
                raise BadRequest(f"could not decode image: {exc}") from exc
        pixels = self.image_processor(images)["pixel_values"]
        tokens = sum((p.shape[-2] // GRID_UNIT) * (p.shape[-1] // GRID_UNIT) for p in pixels)
        vectors = self.model.get_image_features([p.to(self.device) for p in pixels])
        return vectors, tokens

    def _video(self, blob: bytes) -> tuple[torch.Tensor, int]:
        frames = sample_frames(blob, self.video_frames)
        clip = torch.stack(self.video_processor(frames)["pixel_values"])
        tokens = clip.shape[0] * (clip.shape[-2] // GRID_UNIT) * (clip.shape[-1] // GRID_UNIT)
        return self.model.get_video_features([clip.to(self.device)]), tokens

    def _trim_cache(self) -> None:
        """Release Metal's freed buffers once they pile up.

        Metal keeps a buffer for every shape it has seen. Next to 5 GB of FP32
        weights that cache reached 3 GB here and pushed a 16 GB machine into
        swap. Releasing costs about 80 ms, so small requests are left alone.
        """
        if self.device.type != "mps" or self.mps_cache_bytes < 0:
            return
        cached = torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory()
        if cached > self.mps_cache_bytes:
            torch.mps.empty_cache()

    @torch.inference_mode()
    def embed(self, inputs: list) -> tuple[list[list[float]], int]:
        items = [classify(item) for item in inputs]
        out: list[list[float] | None] = [None] * len(items)
        tokens = 0

        def place(indices: list[int], vectors: torch.Tensor, used: int) -> None:
            nonlocal tokens
            tokens += used
            for index, row in zip(indices, vectors.float().cpu().tolist(), strict=True):
                out[index] = row

        with self.lock:
            for kind, runner, chunk in (("text", self._text, 64), ("image", self._images, 16)):
                indices = [i for i, (k, _) in enumerate(items) if k == kind]
                for start in range(0, len(indices), chunk):
                    part = indices[start : start + chunk]
                    place(part, *runner([items[i][1] for i in part]))
            for index, (kind, payload) in enumerate(items):
                if kind == "video":
                    place([index], *self._video(payload))
            self._trim_cache()
        return out, tokens  # type: ignore[return-value]

    def _display_path(self) -> str:
        """The GGUF path with the home directory written as ~, so reports carry no user name."""
        try:
            return "~/" + self.path.relative_to(Path.home()).as_posix()
        except ValueError:
            return str(self.path)

    def props(self) -> dict:
        return {
            "modalities": {"vision": True, "audio": False, "video": True},
            "total_slots": 1,
            "build_info": f"clipstral-shim torch-{torch.__version__} {self.device.type}",
            "model_path": self._display_path(),
            "shim": {
                "device": self.device.type,
                "weights": "GGUF blocks decoded to FP32 at load",
                "tensor_types": self.info["tensor_types"],
                "image_size": self.image_size,
                "video_size": self.video_size,
                "video_frames": self.video_frames,
                "max_text_tokens": self.max_text_tokens or None,
                "load_seconds": round(self.load_seconds, 2),
            },
        }

    def models(self) -> dict:
        types = self.info["tensor_types"]
        quant = max((name for name in types if name != "F32"), key=lambda name: types[name], default="F32")
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "owned_by": "clipstral-shim",
                    "meta": {
                        "n_embd": self.info["n_embd"],
                        "n_params": self.info["n_params"],
                        "n_ctx": None,
                        "ftype": quant,
                        "size": self.path.stat().st_size,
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
    parser.add_argument("--port", type=int, default=9932)
    parser.add_argument("--quant", default="Q8_0", choices=["Q8_0", "Q4_0", "Q3_K", "Q2_K"])
    parser.add_argument("--revision", default=REVISION, help="repository commit; its Python code is executed")
    parser.add_argument("--gguf", help="local GGUF path; its folder must hold the repository's config and .py files")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu")
    parser.add_argument("--image-size", type=int, default=448, help="longer image side in pixels")
    parser.add_argument("--video-size", type=int, default=224, help="longer frame side in pixels")
    parser.add_argument("--video-frames", type=int, default=16, help="frames sampled evenly from each clip")
    parser.add_argument("--max-text-tokens", type=int, default=0, help="truncate text to this many tokens (0: no limit)")
    parser.add_argument(
        "--mps-cache-mb",
        type=int,
        default=1024,
        help="release Metal's freed buffers after a request once they exceed this many MB (-1: never)",
    )
    parser.add_argument("--verbose", action="store_true", help="log every request")
    args = parser.parse_args()

    engine = Engine(args)
    vectors, _tokens = engine.embed(["warm up"])
    norm = float(np.linalg.norm(vectors[0]))
    if len(vectors[0]) != engine.info["n_embd"] or abs(norm - 1.0) > 1e-3:
        raise SystemExit(f"warm-up embedding is wrong: dim {len(vectors[0])}, norm {norm:.4f}")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.verbose))
    server.daemon_threads = True
    print(
        f"{engine.model_id} on {engine.device.type}, loaded in {engine.load_seconds:.1f}s, "
        f"{engine.info['n_embd']}-d. listening on http://{args.host}:{args.port}",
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
