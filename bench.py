#!/usr/bin/env python3
"""Throughput envelope for a local embedding server.

Times text, image, and video embeddings across length, batch size, and
client concurrency. Reports a short sustained run so the rate is not just
a single warm call. Does not restart or reconfigure the server.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from client import USER_AGENT, Client, EmbedError, image_input, video_input
from models import add_model_arguments, get_profile
from video_align import probe_duration, time_compress

ROOT = Path(__file__).resolve().parent


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = (len(ordered) - 1) * p
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    weight = index - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def latency_stats(seconds: list[float], units: int, wall: float, tokens: int) -> dict:
    return {
        "calls": len(seconds),
        "units": units,
        "wall_seconds": wall,
        "units_per_second": units / wall if wall else 0.0,
        "tokens": tokens,
        "tokens_per_second": tokens / wall if wall else 0.0,
        "latency_ms_mean": 1000 * statistics.fmean(seconds) if seconds else 0.0,
        "latency_ms_p50": 1000 * percentile(seconds, 0.50),
        "latency_ms_p95": 1000 * percentile(seconds, 0.95),
        "latency_ms_min": 1000 * min(seconds) if seconds else 0.0,
        "latency_ms_max": 1000 * max(seconds) if seconds else 0.0,
    }


def read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def find_amdgpu() -> Path | None:
    for uevent in Path("/sys/class/drm").glob("card*/device/uevent"):
        text = read_text(uevent) or ""
        if "PCI_ID=1002:1900" in text:
            return uevent.parent
    for uevent in Path("/sys/class/drm").glob("card*/device/uevent"):
        text = read_text(uevent) or ""
        if "DRIVER=amdgpu" in text:
            return uevent.parent
    return None


def temperatures() -> dict[str, float]:
    found = {}
    for sensor in Path("/sys/class/hwmon").glob("hwmon*/temp1_input"):
        name = read_text(sensor.parent / "name") or sensor.parent.name
        raw = read_text(sensor)
        if raw and raw.isdigit():
            found[name] = int(raw) / 1000.0
    return found


def cpu_mhz() -> float | None:
    values = []
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        raw = read_text(path)
        if raw and raw.isdigit():
            values.append(int(raw) / 1000.0)
    if not values:
        return None
    return statistics.fmean(values)


class Sampler:
    """Sample GPU busy percent and clocks while a timed section runs."""

    def __init__(self, device: Path | None):
        self.device = device
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "Sampler":
        if self.device is None:
            return self
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)

    def _loop(self) -> None:
        assert self.device is not None
        while not self._stop.is_set():
            busy = read_text(self.device / "gpu_busy_percent")
            vram = read_text(self.device / "mem_info_vram_used")
            self.samples.append(
                {
                    "busy": int(busy) if busy and busy.isdigit() else None,
                    "vram_used": int(vram) if vram and vram.isdigit() else None,
                    "cpu_mhz": cpu_mhz(),
                    "temp": temperatures(),
                }
            )
            self._stop.wait(0.25)

    def summary(self) -> dict:
        busy = [sample["busy"] for sample in self.samples if sample["busy"] is not None]
        vram = [sample["vram_used"] for sample in self.samples if sample["vram_used"] is not None]
        clocks = [sample["cpu_mhz"] for sample in self.samples if sample["cpu_mhz"] is not None]
        return {
            "samples": len(self.samples),
            "gpu_busy_mean": statistics.fmean(busy) if busy else None,
            "gpu_busy_max": max(busy) if busy else None,
            "vram_used_max": max(vram) if vram else None,
            "cpu_mhz_mean": statistics.fmean(clocks) if clocks else None,
            "temp_last": self.samples[-1]["temp"] if self.samples else temperatures(),
        }


def listener_pid_lsof(port: int) -> int | None:
    try:
        output = subprocess.check_output(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], text=True, stderr=subprocess.DEVNULL
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    first = output.split()[0] if output.split() else ""
    return int(first) if first.isdigit() else None


def listener_pid(port: int) -> int | None:
    try:
        output = subprocess.check_output(["ss", "-ltnp"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return listener_pid_lsof(port)
    needle = f":{port}"
    for line in output.splitlines():
        if needle not in line or "llama" not in line:
            continue
        marker = "pid="
        start = line.find(marker)
        if start < 0:
            continue
        digits = []
        for char in line[start + len(marker) :]:
            if char.isdigit():
                digits.append(char)
            else:
                break
        if digits:
            return int("".join(digits))
    return None


def process_uses_vulkan(pid: int | None) -> bool:
    if pid is None:
        return False
    maps = Path(f"/proc/{pid}/maps")
    try:
        text = maps.read_text(errors="replace")
    except OSError:
        return False
    return "libvulkan" in text


def sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def hardware_macos(pid: int | None) -> dict:
    mem = sysctl("hw.memsize")
    chip = sysctl("machdep.cpu.brand_string")
    return {
        "platform": "Darwin",
        "cpu": chip,
        "logical_cpus": os.cpu_count(),
        "mem_bytes": int(mem) if mem and mem.isdigit() else None,
        # Apple Silicon has one integrated GPU that shares system memory.
        "gpu": {"name": chip if platform.machine() == "arm64" else None, "driver": "Metal"},
        "llama_pid": pid,
        "llama_maps_vulkan": False,
        "temps": {},
    }


def hardware(device: Path | None, pid: int | None) -> dict:
    if platform.system() == "Darwin":
        return hardware_macos(pid)
    cpu = None
    for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    mem_kb = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            mem_kb = int(line.split()[1])
            break
    gpu = {"device": None}
    if device is not None:
        uevent = read_text(device / "uevent") or ""
        fields = dict(part.split("=", 1) for part in uevent.splitlines() if "=" in part)
        vram = read_text(device / "mem_info_vram_total")
        gtt = read_text(device / "mem_info_gtt_total")
        gpu = {
            "pci": fields.get("PCI_ID"),
            "slot": fields.get("PCI_SLOT_NAME"),
            "driver": fields.get("DRIVER"),
            "name": "AMD Radeon 780M (Hawk Point)" if fields.get("PCI_ID") == "1002:1900" else fields.get("PCI_ID"),
            "vram_bytes": int(vram) if vram and vram.isdigit() else None,
            "gtt_bytes": int(gtt) if gtt and gtt.isdigit() else None,
        }
    return {
        "cpu": cpu,
        "logical_cpus": len(list(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"))),
        "mem_bytes": mem_kb * 1024 if mem_kb else None,
        "gpu": gpu,
        "llama_pid": pid,
        "llama_maps_vulkan": process_uses_vulkan(pid),
        "temps": temperatures(),
    }


def server_info(client: Client) -> dict:
    models = client.models()
    props = client.props()
    meta = models["data"][0].get("meta") or {}
    return {
        "shim": props.get("shim"),
        "model": models["data"][0]["id"],
        "n_embd_meta": meta.get("n_embd"),
        "n_params": meta.get("n_params"),
        "n_ctx": meta.get("n_ctx"),
        "ftype": meta.get("ftype"),
        "gguf_bytes": meta.get("size"),
        "weights_format": meta.get("format"),
        "modalities": props.get("modalities"),
        "total_slots": props.get("total_slots"),
        "build_info": props.get("build_info"),
        "model_path": props.get("model_path"),
    }


def resize_jpeg(source: Path, dest: Path, edge: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            "magick",
            str(source),
            "-resize",
            f"{edge}x{edge}",
            "-quality",
            "85",
            str(dest),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def ensure_photo(cache_dir: Path) -> Path:
    """A real Flickr30k jpeg, downloaded once, used as the resize source."""
    cached = cache_dir / "source.jpg"
    if cached.exists() and cached.stat().st_size > 500:
        return cached
    manifest = ROOT / "data" / "manifest.json"
    if manifest.exists():
        pairs = json.loads(manifest.read_text()).get("pairs") or []
        if pairs:
            source = ROOT / pairs[0]["file"]
            if source.exists():
                cached.write_bytes(source.read_bytes())
                return cached
    url = (
        "https://datasets-server.huggingface.co/rows"
        "?dataset=nlphuji/flickr30k&config=TEST&split=test&offset=100&length=1"
    )
    last: Exception | None = None
    payload = None
    for attempt in range(5):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(0.8 * (attempt + 1))
    if payload is None:
        raise RuntimeError(f"could not fetch a bench photo: {last}")
    image_url = payload["rows"][0]["row"]["image"]["src"]
    for attempt in range(5):
        request = urllib.request.Request(image_url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                cached.write_bytes(response.read())
            return cached
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"could not download a bench photo: {last}")


def timed_call(fn) -> tuple[float, dict, int]:
    started = time.perf_counter()
    _vectors, usage = fn()
    return time.perf_counter() - started, usage, usage.get("prompt_tokens") or 0


def repeat_sequential(fn, repeats: int) -> tuple[list[float], int, float]:
    # one warmup call is discarded
    timed_call(fn)
    latencies = []
    tokens = 0
    wall_start = time.perf_counter()
    for _ in range(repeats):
        elapsed, _usage, used = timed_call(fn)
        latencies.append(elapsed)
        tokens += used
    return latencies, tokens, time.perf_counter() - wall_start


def repeat_concurrent(fn, requests_n: int, workers: int) -> tuple[list[float], int, float]:
    timed_call(fn)
    latencies = []
    tokens = 0
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(timed_call, fn) for _ in range(requests_n)]
        for future in as_completed(futures):
            elapsed, _usage, used = future.result()
            latencies.append(elapsed)
            tokens += used
    return latencies, tokens, time.perf_counter() - wall_start


def sustain(fn, seconds: float, units_per_call: int, sampler: Sampler) -> dict:
    timed_call(fn)
    latencies = []
    tokens = 0
    calls = 0
    with sampler:
        wall_start = time.perf_counter()
        while time.perf_counter() - wall_start < seconds:
            elapsed, _usage, used = timed_call(fn)
            latencies.append(elapsed)
            tokens += used
            calls += 1
        wall = time.perf_counter() - wall_start
    stats = latency_stats(latencies, calls * units_per_call, wall, tokens)
    stats["sustained_seconds"] = seconds
    stats["monitor"] = sampler.summary()
    return stats


def sustain_pool(fn, seconds: float, workers: int, units_per_call: int, sampler: Sampler) -> dict:
    """Keep ``workers`` requests in flight for about ``seconds``."""
    timed_call(fn)
    latencies: list[float] = []
    tokens = 0
    lock = threading.Lock()
    stop = threading.Event()

    def worker() -> None:
        nonlocal tokens
        local: list[float] = []
        local_tokens = 0
        while not stop.is_set():
            elapsed, _usage, used = timed_call(fn)
            local.append(elapsed)
            local_tokens += used
        with lock:
            latencies.extend(local)
            tokens += local_tokens

    with sampler:
        wall_start = time.perf_counter()
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
        for thread in threads:
            thread.start()
        stop.wait(seconds)
        stop.set()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - wall_start
    stats = latency_stats(latencies, len(latencies) * units_per_call, wall, tokens)
    stats["sustained_seconds"] = seconds
    stats["workers"] = workers
    stats["monitor"] = sampler.summary()
    return stats


def fmt_rate(stats: dict, unit: str) -> str:
    return (
        f"{stats['units_per_second']:8.2f} {unit}/s  "
        f"p50 {stats['latency_ms_p50']:7.1f} ms  "
        f"p95 {stats['latency_ms_p95']:7.1f} ms  "
        f"tok/s {stats['tokens_per_second']:7.0f}"
    )


def render(report: dict) -> str:
    profile = get_profile(report.get("profile"))
    limited = report["physical_batch_tokens"] is not None
    whole = profile.video_clip == "whole"
    hw = report["hardware"]
    srv = report["server"]
    gpu = hw["gpu"]
    lines = []
    lines.append(f"{profile.title} local throughput")
    mem_txt = f"{hw['mem_bytes'] / (1024 ** 3):.1f} GiB" if hw.get("mem_bytes") else "unknown"
    lines.append(f"CPU: {hw['cpu']} ({hw['logical_cpus']} threads), RAM {mem_txt}")
    if hw.get("platform", "Linux") == "Linux":
        vram = gpu.get("vram_bytes")
        vram_txt = f", carved VRAM {vram / (1024 ** 3):.1f} GiB" if vram else ""
        lines.append(f"GPU: {gpu.get('name')} via {gpu.get('driver')} {gpu.get('pci')}{vram_txt}")
        lines.append(
            f"Server pid {hw['llama_pid']}, vulkan mapped: {hw['llama_maps_vulkan']}, "
            f"build {srv.get('build_info')}, slots {srv.get('total_slots')}, "
            f"weights {srv.get('ftype')} ({(srv.get('gguf_bytes') or 0) / 1e6:.0f} MB text GGUF), "
            f"ctx {srv.get('n_ctx')}"
        )
    else:
        lines.append(f"GPU: {gpu.get('name')} via {gpu.get('driver')}, memory shared with the system")
        lines.append(
            f"Server pid {hw['llama_pid']}, build {srv.get('build_info')}, slots {srv.get('total_slots')}, "
            f"weights {srv.get('ftype')} ({(srv.get('gguf_bytes') or 0) / 1e6:.0f} MB "
            f"{srv.get('weights_format') or 'GGUF'})"
        )
    # Reports written before the width was measured are EmbeddingGemma 2 at 768.
    dim = report.get("embedding_dim", 768)
    vector_line = f"Returned vectors are {dim}-d and L2-normalized."
    if srv.get("n_embd_meta") != dim:
        vector_line += f" GGUF meta n_embd is {srv.get('n_embd_meta')} (text hidden size, not the embedding width)."
    lines.append(vector_line)
    shim = srv.get("shim")
    if shim:
        # Reports from before the MLX server name neither the script nor the runtime.
        runtime = shim.get("runtime") or f"PyTorch on {shim.get('device')}"
        lines.append(
            f"Served by {shim.get('script', 'serve_clipstral.py')} ({runtime}), not llama.cpp: "
            f"{shim.get('weights')}. Photos are resized to {shim.get('image_size')}px on the longer side, "
            f"so every photo size below costs the same. A clip is {shim.get('video_frames')} frames "
            f"at {shim.get('video_size')}px, or every frame if it has fewer."
        )
    if limited:
        lines.append(
            f"Physical batch on this server is {report['physical_batch_tokens']} tokens. "
            "A bigger request returns HTTP 500. Photos up to 512px stay near 80 vision tokens, "
            "so about six fit in one call. A 1024px photo uses several times as many tokens. "
            "Extra concurrency uses the parallel slots."
        )
    else:
        lines.append(
            "This server has no per-request token limit. Requests beyond its slots wait in line. "
            "Media token counts are pooled vision tokens, one per 28x28 pixels, per frame for video."
        )
    lines.append("")
    lines.append("Text, one string per request:")
    for row in report["text_lengths"]:
        lines.append(f"  {row['label']:<16} {row['tokens_each']:>4} tok   {fmt_rate(row, 'emb')}")
    lines.append("")
    if limited:
        lines.append("Text, several strings in one request (kept under the physical batch):")
    else:
        lines.append("Text, several strings in one request:")
    for row in report["text_batches"]:
        lines.append(
            f"  {row['label']:<16} batch {row['batch']:<3} {row['tokens_each']:>4} tok each   {fmt_rate(row, 'emb')}"
        )
    lines.append("")
    lines.append("Text, medium document, concurrent single-string requests:")
    for row in report["text_concurrency"]:
        lines.append(f"  workers {row['workers']:<2} {fmt_rate(row, 'emb')}")
    lines.append("")
    lines.append("Images, one photo per request:")
    for row in report["image_sizes"]:
        lines.append(
            f"  {row['label']:<10} {row['jpeg_bytes'] / 1024:7.1f} KiB  "
            f"{row['tokens_each']:>4} tok   {fmt_rate(row, 'img')}"
        )
    lines.append("")
    lines.append("Images, several copies of the native photo in one request:")
    for row in report["image_batches"]:
        lines.append(f"  batch {row['batch']:<3} {fmt_rate(row, 'img')}")
    lines.append("")
    lines.append("Images, concurrent single-photo requests (native jpeg):")
    for row in report["image_concurrency"]:
        lines.append(f"  workers {row['workers']:<2} {fmt_rate(row, 'img')}")
    lines.append("")
    if whole:
        lines.append(
            "Video, one clip per request. Timed rows are time-compressed MSR-VTT footage, "
            "'whole' is the original clip:"
        )
    else:
        lines.append("Video, one clip per request. Clips are time-compressed MSR-VTT footage:")
    for row in report["video_durations"]:
        lines.append(
            f"  {row['label']:<10} {row.get('output_seconds', 0):4.2f}s  "
            f"{row['tokens_each']:>4} tok   {fmt_rate(row, 'clip')}"
        )
    if report.get("video_still"):
        still = report["video_still"]
        lines.append(
            f"  {'still':<10} {'':>5}  {still['tokens_each']:>4} tok   {fmt_rate(still, 'img')}"
        )
    lines.append("")
    lines.append(f"Video, concurrent single-clip requests ({'whole clips' if whole else '1.0s encodes'}):")
    for row in report["video_concurrency"]:
        lines.append(f"  workers {row['workers']:<2} {fmt_rate(row, 'clip')}")
    lines.append("")
    lines.append(f"Sustained (~{report['sustain_seconds']:.0f}s), best practical batches:")
    for row in report["sustained"]:
        monitor = row.get("monitor") or {}
        busy = monitor.get("gpu_busy_mean")
        busy_txt = f"  gpu busy avg {busy:.0f}%" if busy is not None else ""
        temp = monitor.get("temp_last") or {}
        temp_txt = "  " + " ".join(f"{name} {value:.0f}C" for name, value in sorted(temp.items())) if temp else ""
        lines.append(f"  {row['label']:<22} {fmt_rate(row, row['unit'])}{busy_txt}{temp_txt}")
    extrap = report["extrapolation"]
    lines.append("")
    lines.append(
        f"At the sustained rates, 10,000 photos would take about {extrap['hours_for_10k_images']:.2f} h "
        f"and 10,000 {'whole' if whole else 'one-second'} clips about {extrap['hours_for_10k_videos']:.2f} h. "
        f"100,000 short queries would take about {extrap['minutes_for_100k_queries']:.1f} min, "
        f"and 100,000 medium documents about {extrap['minutes_for_100k_docs']:.1f} min. "
        "That pace is from a short run, so a long indexing job can still slow down if the machine heats up."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--sustain", type=float, default=20.0, help="seconds for each sustained case")
    args = parser.parse_args()
    profile = get_profile(args.model)
    args.base = args.base or profile.base

    client = Client(args.base, timeout=300.0)
    try:
        client.health()
    except (EmbedError, urllib.error.URLError, TimeoutError) as exc:
        print(f"embedding server not reachable at {args.base}: {exc}", file=sys.stderr)
        return 1

    device = find_amdgpu()
    port = int(args.base.rsplit(":", 1)[-1].strip("/"))
    pid = listener_pid(port)
    info = server_info(client)
    client.model = info["model"]
    slots = info.get("total_slots") or 4

    cache = ROOT / "data" / "bench"
    cache.mkdir(parents=True, exist_ok=True)
    print("preparing images", file=sys.stderr)
    source = ensure_photo(cache)
    sizes = {}
    for edge in (64, 256, 512, 1024):
        dest = cache / f"edge_{edge}.jpg"
        resize_jpeg(source, dest, edge)
        sizes[edge] = dest.read_bytes()
    native = source.read_bytes()

    # llama.cpp is started with the default physical batch of 512 tokens.
    # One request must stay under that, across every string or image in the batch.
    # A profile without a limit gets an unbounded budget.
    physical_batch_tokens = profile.physical_batch_tokens
    budget = physical_batch_tokens - 32 if physical_batch_tokens else float("inf")
    sentence = "The quick brown fox jumps over the lazy dog near the river bank."
    short = "a red bicycle"
    medium = " ".join([sentence] * 8)
    short_vectors, short_usage = client.embed([short])
    embedding_dim = len(short_vectors[0])
    _, medium_usage = client.embed([medium])
    short_tokens = short_usage["prompt_tokens"]
    medium_tokens = medium_usage["prompt_tokens"]
    # 32 repeats landed near 450 tokens in a probe, under the 512 physical batch.
    long = " ".join([sentence] * 32)
    _, long_usage = client.embed([long])
    if long_usage["prompt_tokens"] > budget:
        raise SystemExit(f"long prompt is {long_usage['prompt_tokens']} tokens, over the physical batch")
    texts = {"short": short, "medium": medium, "long": long}
    print(
        f"token sizes short={short_tokens} medium={medium_tokens} long={long_usage['prompt_tokens']}",
        file=sys.stderr,
    )

    def text_case(label: str, text: str, batch: int, repeats: int) -> dict:
        payload = [text] * batch

        def call():
            return client.embed(payload)

        latencies, tokens, wall = repeat_sequential(call, repeats)
        row = latency_stats(latencies, repeats * batch, wall, tokens)
        row.update({"label": label, "batch": batch, "tokens_each": tokens // (repeats * batch)})
        print(f"  text {label} batch {batch}: {row['units_per_second']:.1f}/s", file=sys.stderr)
        return row

    print("text lengths", file=sys.stderr)
    text_lengths = [text_case(label, text, 1, 12) for label, text in texts.items()]

    print("text batches", file=sys.stderr)
    text_batches = []
    query_batches = [n for n in (1, 8, 32, 64, 96) if n * short_tokens <= budget]
    for batch in query_batches:
        text_batches.append(text_case("short query", short, batch, 6))
    doc_batches = [n for n in (1, 2, 4) if n * medium_tokens <= budget]
    for batch in doc_batches:
        text_batches.append(text_case("medium doc", medium, batch, 6))

    print("text concurrency", file=sys.stderr)
    text_concurrency = []
    for workers in (1, 2, 4, max(8, slots * 2)):
        def call():
            return client.embed([medium])

        requests_n = max(8, workers * 4)
        latencies, tokens, wall = repeat_concurrent(call, requests_n, workers)
        row = latency_stats(latencies, requests_n, wall, tokens)
        row.update({"workers": workers, "batch": 1, "tokens_each": tokens // requests_n})
        text_concurrency.append(row)
        print(f"  text workers {workers}: {row['units_per_second']:.1f}/s", file=sys.stderr)

    print("image sizes", file=sys.stderr)
    native_item = image_input(native)
    _, native_usage = client.embed([native_item])
    image_tokens = native_usage["prompt_tokens"]
    image_sizes = []
    sized = [(f"{edge}px", blob) for edge, blob in sizes.items()]
    sized.append((f"native", native))
    for label, blob in sized:
        item = image_input(blob)

        def call(item=item):
            return client.embed([item])

        latencies, tokens, wall = repeat_sequential(call, 6)
        row = latency_stats(latencies, 6, wall, tokens)
        row.update({"label": label, "jpeg_bytes": len(blob), "batch": 1, "tokens_each": tokens // 6})
        image_sizes.append(row)
        print(f"  image {label}: {row['units_per_second']:.2f}/s", file=sys.stderr)

    print("image batches", file=sys.stderr)
    image_batches = []
    image_batch_sizes = [n for n in (1, 2, 4, 6) if n * image_tokens <= budget]
    for batch in image_batch_sizes:
        payload = [native_item] * batch

        def call(payload=payload):
            return client.embed(payload)

        latencies, tokens, wall = repeat_sequential(call, 4)
        row = latency_stats(latencies, 4 * batch, wall, tokens)
        row.update({"batch": batch, "jpeg_bytes": len(native), "tokens_each": tokens // (4 * batch)})
        image_batches.append(row)
        print(f"  image batch {batch}: {row['units_per_second']:.2f}/s", file=sys.stderr)

    print("image concurrency", file=sys.stderr)
    image_concurrency = []
    for workers in (1, 2, 4, max(8, slots * 2)):
        def call():
            return client.embed([native_item])

        requests_n = max(6, workers * 3)
        latencies, tokens, wall = repeat_concurrent(call, requests_n, workers)
        row = latency_stats(latencies, requests_n, wall, tokens)
        row.update({"workers": workers, "batch": 1, "tokens_each": tokens // requests_n})
        image_concurrency.append(row)
        print(f"  image workers {workers}: {row['units_per_second']:.2f}/s", file=sys.stderr)

    print("video durations", file=sys.stderr)
    raw_clips = sorted((ROOT / "data" / "msrvtt" / "raw").glob("*.mp4"))
    if not raw_clips:
        raise SystemExit("no MSR-VTT clips in data/msrvtt/raw; run video_align.py first")
    variant_dir = cache / "video"
    variant_dir.mkdir(parents=True, exist_ok=True)
    video_durations = []
    duration_items: dict[float, dict] = {}
    for seconds in (0.5, 1.0, 1.25):
        dest = variant_dir / f"{raw_clips[0].stem}_{seconds:.2f}s.mp4"
        time_compress(raw_clips[0], dest, seconds)
        blob = dest.read_bytes()
        item = video_input(blob)
        try:
            _vectors, usage = client.embed([item])
        except EmbedError as exc:
            if "too large" not in str(exc):
                raise
            print(f"  video {seconds:.2f}s does not fit in the physical batch", file=sys.stderr)
            continue
        tokens_one = usage.get("prompt_tokens") or 0
        if tokens_one <= 0 or tokens_one > budget:
            print(f"  video {seconds:.2f}s is {tokens_one} tokens, skipping", file=sys.stderr)
            continue

        def call(item=item):
            return client.embed([item])

        latencies, tokens, wall = repeat_sequential(call, 6)
        row = latency_stats(latencies, 6, wall, tokens)
        row.update(
            {
                "label": f"{seconds:.2f}s",
                "output_seconds": seconds,
                "source": raw_clips[0].name,
                "mp4_bytes": len(blob),
                "tokens_each": tokens // 6,
            }
        )
        video_durations.append(row)
        duration_items[seconds] = item
        print(f"  video {seconds:.2f}s: {row['units_per_second']:.2f}/s", file=sys.stderr)
    if 1.0 not in duration_items:
        raise SystemExit("the 1.0s video clip did not fit in the physical batch")
    standard_video = duration_items[1.0]
    if profile.video_clip == "whole":
        # The server samples its own frames, so the original clip is the normal input.
        blob = raw_clips[0].read_bytes()
        standard_video = video_input(blob)

        def whole_call():
            return client.embed([standard_video])

        latencies, tokens, wall = repeat_sequential(whole_call, 6)
        row = latency_stats(latencies, 6, wall, tokens)
        row.update(
            {
                "label": "whole",
                "output_seconds": probe_duration(raw_clips[0]),
                "source": raw_clips[0].name,
                "mp4_bytes": len(blob),
                "tokens_each": tokens // 6,
            }
        )
        video_durations.append(row)
        print(f"  video whole clip: {row['units_per_second']:.2f}/s", file=sys.stderr)

    frame_path = ROOT / "data" / "msrvtt" / "frames" / f"{raw_clips[0].stem}.jpg"
    video_still = None
    if frame_path.exists():
        still_item = image_input(frame_path.read_bytes())

        def still_call():
            return client.embed([still_item])

        latencies, tokens, wall = repeat_sequential(still_call, 6)
        video_still = latency_stats(latencies, 6, wall, tokens)
        video_still.update({"label": "middle frame", "tokens_each": tokens // 6, "jpeg_bytes": frame_path.stat().st_size})
        print(f"  same-clip still: {video_still['units_per_second']:.2f}/s", file=sys.stderr)

    print("video concurrency", file=sys.stderr)
    video_concurrency = []
    for workers in (1, 2, 4, max(8, slots * 2)):
        def call():
            return client.embed([standard_video])

        requests_n = max(4, workers * 2)
        latencies, tokens, wall = repeat_concurrent(call, requests_n, workers)
        row = latency_stats(latencies, requests_n, wall, tokens)
        row.update({"workers": workers, "batch": 1, "tokens_each": tokens // requests_n})
        video_concurrency.append(row)
        print(f"  video workers {workers}: {row['units_per_second']:.2f}/s", file=sys.stderr)

    print("sustained", file=sys.stderr)
    query_batch = max(query_batches)
    doc_batch = max(doc_batches)
    image_batch = max(image_batch_sizes)

    def sustain_queries():
        return client.embed([short] * query_batch)

    def sustain_docs():
        return client.embed([medium] * doc_batch)

    def sustain_images():
        return client.embed([native_item] * image_batch)

    sustained_queries = sustain(sustain_queries, args.sustain, query_batch, Sampler(device))
    sustained_queries.update({"label": f"short query x{query_batch}", "unit": "emb"})
    sustained_docs = sustain(sustain_docs, args.sustain, doc_batch, Sampler(device))
    sustained_docs.update({"label": f"medium doc x{doc_batch}", "unit": "emb"})
    sustained_images = sustain(sustain_images, args.sustain, image_batch, Sampler(device))
    sustained_images.update({"label": f"native jpeg x{image_batch}", "unit": "img", "jpeg_bytes": len(native)})

    def sustain_video():
        return client.embed([standard_video])

    video_workers = min(4, slots) if isinstance(slots, int) else 4
    sustained_video = sustain_pool(sustain_video, args.sustain, video_workers, 1, Sampler(device))
    video_label = "video whole" if profile.video_clip == "whole" else "video 1.0s"
    sustained_video.update({"label": f"{video_label} x{video_workers}", "unit": "clip"})

    image_rate = sustained_images["units_per_second"]
    query_rate = sustained_queries["units_per_second"]
    doc_rate = sustained_docs["units_per_second"]
    video_rate = sustained_video["units_per_second"]
    report = {
        "profile": profile.key,
        "hardware": hardware(device, pid),
        "server": info,
        "embedding_dim": embedding_dim,
        "physical_batch_tokens": physical_batch_tokens,
        "native_jpeg_bytes": len(native),
        "text_lengths": text_lengths,
        "text_batches": text_batches,
        "text_concurrency": text_concurrency,
        "image_sizes": image_sizes,
        "image_batches": image_batches,
        "image_concurrency": image_concurrency,
        "video_durations": video_durations,
        "video_still": video_still,
        "video_concurrency": video_concurrency,
        "sustain_seconds": args.sustain,
        "sustained": [sustained_queries, sustained_docs, sustained_images, sustained_video],
        "extrapolation": {
            "image_rate_per_second": image_rate,
            "query_rate_per_second": query_rate,
            "doc_rate_per_second": doc_rate,
            "video_rate_per_second": video_rate,
            "hours_for_10k_images": 10000 / image_rate / 3600 if image_rate else None,
            "hours_for_10k_videos": 10000 / video_rate / 3600 if video_rate else None,
            "minutes_for_100k_queries": 100000 / query_rate / 60 if query_rate else None,
            "minutes_for_100k_docs": 100000 / doc_rate / 60 if doc_rate else None,
        },
    }
    out = profile.results
    out.mkdir(parents=True, exist_ok=True)
    text = render(report)
    (out / "bench.txt").write_text(text)
    (out / "bench.json").write_text(json.dumps(report, indent=2) + "\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
