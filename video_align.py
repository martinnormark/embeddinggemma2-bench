#!/usr/bin/env python3
"""Cross-modal alignment of a local embedding server on MSR-VTT clips.

Captions come from the pinned 1k test JSON. Clip bytes come from the pinned
MSRVTT_Videos.zip via HTTP range requests, so a run does not download the
2.2 GB archive. Selection is an even stride over video id order.

The EmbeddingGemma 2 server's physical batch is 512 tokens, and a second of
video costs a few hundred of them. Each clip is time-compressed to one second
before embedding, which keeps frames from across the original clip inside that
budget. A profile with ``video_clip="whole"`` sends the original clip instead
and leaves frame sampling to the server.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from align import (
    evaluate,
    mean,
    truncate,
)
from client import USER_AGENT, Client, EmbedError, image_input, video_input
from models import add_model_arguments, get_profile, truncation_widths

ROOT = Path(__file__).resolve().parent
REPO = "friedrichor/MSR-VTT"
REVISION = "c1af215a96934854f42683c19c51391aaee6f962"
ZIP_NAME = "MSRVTT_Videos.zip"
# Central directory of that exact zip. Re-check if the revision changes.
CD_OFFSET = 2188104011
CD_SIZE = 888966
CAPTION_NAME = "msrvtt_test_1k.json"
TARGET_SECONDS = 1.0


def resolve_url(name: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"


def http_bytes(url: str, start: int | None = None, end: int | None = None) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    last: Exception | None = None
    for attempt in range(5):
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"GET failed: {last}")


def load_catalog(refresh: bool) -> tuple[list[dict], dict[str, dict]]:
    cache = ROOT / "data" / "msrvtt"
    cache.mkdir(parents=True, exist_ok=True)
    caption_path = cache / CAPTION_NAME
    cd_path = cache / "central_directory.bin"
    if refresh or not caption_path.exists():
        print("downloading MSR-VTT test captions", file=sys.stderr)
        caption_path.write_bytes(http_bytes(resolve_url(CAPTION_NAME)))
    if refresh or not cd_path.exists() or cd_path.stat().st_size != CD_SIZE:
        print("downloading zip central directory", file=sys.stderr)
        cd_path.write_bytes(http_bytes(resolve_url(ZIP_NAME), CD_OFFSET, CD_OFFSET + CD_SIZE - 1))
    captions = json.loads(caption_path.read_text())
    catalog = parse_central_directory(cd_path.read_bytes())
    return captions, catalog


def parse_central_directory(data: bytes) -> dict[str, dict]:
    if len(data) != CD_SIZE or not data.startswith(b"PK\x01\x02"):
        raise RuntimeError("central directory does not match the pinned MSR-VTT zip")
    offset = 0
    catalog = {}
    while offset + 46 <= len(data) and data[offset : offset + 4] == b"PK\x01\x02":
        fields = struct.unpack_from("<IHHHHHHIIIHHHHHII", data, offset)
        name_len, extra_len, comment_len = fields[10], fields[11], fields[12]
        name = data[offset + 46 : offset + 46 + name_len].decode("utf-8")
        catalog[name] = {
            "method": fields[4],
            "csize": fields[8],
            "usize": fields[9],
            "local": fields[16],
        }
        offset += 46 + name_len + extra_len + comment_len
    if len(catalog) < 10000:
        raise RuntimeError(f"expected about 10000 zip entries, parsed {len(catalog)}")
    return catalog


def extract_member(zip_url: str, entry: dict, dest: Path) -> None:
    if entry["method"] != 8:
        raise RuntimeError(f"unsupported zip method {entry['method']}")
    header = http_bytes(zip_url, entry["local"], entry["local"] + 29)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError("zip local header missing")
    fields = struct.unpack_from("<IHHHHHIIIHH", header)
    name_len, extra_len = fields[9], fields[10]
    data_start = entry["local"] + 30 + name_len + extra_len
    compressed = http_bytes(zip_url, data_start, data_start + entry["csize"] - 1)
    raw = zlib.decompress(compressed, -15)
    if len(raw) != entry["usize"]:
        raise RuntimeError(f"inflated {len(raw)} bytes, zip says {entry['usize']}")
    dest.write_bytes(raw)


def ffmpeg(args: list[str]) -> None:
    subprocess.check_call(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def probe_duration(path: Path) -> float:
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    ).strip()
    return float(output)


def time_compress(src: Path, dest: Path, seconds: float) -> float:
    """Pack the whole clip into ``seconds`` of output so a short embed still sees it."""
    duration = probe_duration(src)
    if duration <= 0:
        raise RuntimeError(f"no duration for {src}")
    factor = seconds / duration
    ffmpeg(
        [
            "-i",
            str(src),
            "-vf",
            f"setpts=PTS*{factor:.8f},scale=224:-2",
            "-t",
            f"{seconds:.3f}",
            "-an",
            "-r",
            "8",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            str(dest),
        ]
    )
    return duration


def middle_frame(src: Path, dest: Path, duration: float) -> None:
    ffmpeg(
        [
            "-i",
            str(src),
            "-ss",
            f"{duration / 2:.3f}",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(dest),
        ]
    )


def choose(captions: list[dict], n: int) -> list[dict]:
    ordered = sorted(captions, key=lambda row: int(row["id"]))
    if n > len(ordered):
        raise SystemExit(f"only {len(ordered)} test clips are available")
    step = len(ordered) / n
    return [ordered[int(i * step)] for i in range(n)]


def public_metrics(name: str, metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if key != "ranks"} | {"format": name}


def render(report: dict) -> str:
    profile = get_profile(report.get("profile"))
    adjective = profile.primary_adjective
    if profile.video_clip == "compressed":
        prepared_as = f"time-compressed to {TARGET_SECONDS:.1f}s"
        clip_note = (
            "Each original clip is sped up so the whole action fits in one second. "
            f"Mean embed size was {report['sample']['mean_video_tokens']:.0f} tokens "
            f"(server physical batch is {profile.physical_batch_tokens})."
        )
    else:
        frames = report["server"].get("video_frames")
        sampled = f"{frames} evenly spaced frames" if frames else "frames"
        prepared_as = "sent whole"
        clip_note = (
            f"Each original clip is sent as it is and the server samples {sampled} from it. "
            f"Mean embed size was {report['sample']['mean_video_tokens']:.0f} pooled vision tokens."
        )
    lines = [
        f"{profile.title} video alignment (MSR-VTT 1k test)",
        f"server: {report['server']['base']}  model: {report['server']['model']}",
        (
            f"sample: {report['sample']['n_videos']} clips, revision {REVISION}, "
            f"{prepared_as}, embedding dim {report['sample']['dim']}"
        ),
        clip_note,
        "",
        "Text-to-video. Chance R@1 is 1/N.",
        f"{'format':<22} {'R@1':>7} {'R@5':>7} {'MRR':>7} {'med rank':>9} {'own cos':>8} {'other cos':>10} {'gap':>7}",
    ]
    for row in report["text_to_video"]:
        lines.append(
            f"{row['format']:<22} {row['recall_at_1']:7.3f} {row['recall_at_5']:7.3f} "
            f"{row['mrr']:7.3f} {row['median_rank']:9.1f} {row['best_matched_cosine_mean']:8.3f} "
            f"{row['unmatched_cosine_mean']:10.3f} {row['gap']:7.3f}"
        )
    lines.append("")
    lines.append("Video-to-text, one caption per clip.")
    lines.append(
        f"{'format':<22} {'R@1':>7} {'R@5':>7} {'MRR':>7} {'med rank':>9} {'own cos':>8} {'other cos':>10} {'gap':>7}"
    )
    for row in report["video_to_text"]:
        lines.append(
            f"{row['format']:<22} {row['recall_at_1']:7.3f} {row['recall_at_5']:7.3f} "
            f"{row['mrr']:7.3f} {row['median_rank']:9.1f} {row['best_matched_cosine_mean']:8.3f} "
            f"{row['unmatched_cosine_mean']:10.3f} {row['gap']:7.3f}"
        )
    frame = report["middle_frame_text_to_image"]
    lines.append("")
    lines.append(
        f"Middle-frame still, {adjective} text-to-image: R@1 {frame['recall_at_1']:.3f}  "
        f"MRR {frame['mrr']:.3f}  gap {frame['gap']:.3f}"
    )
    control = report["shuffle_control"]
    lines.append(
        f"Shuffle control: mean R@1 over {control['trials']} permutations is "
        f"{control['recall_at_1_mean']:.3f}, chance {control['chance_recall_at_1']:.3f}."
    )
    lines.append("")
    lines.append(f"{profile.truncation_label}, {adjective} text-to-video:")
    lines.append(f"{'dim':>6} {'R@1':>7} {'MRR':>7} {'gap':>7}")
    for row in report["matryoshka"]:
        lines.append(f"{row['dim']:6d} {row['recall_at_1']:7.3f} {row['mrr']:7.3f} {row['gap']:7.3f}")
    lines.append("")
    lines.append(f"Nearest captions for a few clips ({adjective} text):")
    for example in report["examples"]:
        lines.append(
            f"- {example['video_id']}  own rank {example['own_rank']}  "
            f"cos {example['own_cosine']:.3f}  original {example['duration_seconds']:.1f}s"
        )
        lines.append(f"    own: {example['caption']}")
        for hit in example["top"]:
            mark = "same" if hit["same"] else "other"
            lines.append(f"    #{hit['rank']} {hit['cosine']:.3f} ({mark}) {hit['caption']}")
    return "\n".join(lines) + "\n"


def embed_one(client: Client, item: dict) -> tuple[list[float], dict]:
    vectors, usage = client.embed([item])
    return vectors[0], usage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--n", type=int, default=20, help="number of test clips")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    profile = get_profile(args.model)
    args.base = args.base or profile.base
    primary = profile.primary_format
    whole = profile.video_clip == "whole"

    client = Client(args.base, timeout=180)
    try:
        client.health()
        model_id = client.models()["data"][0]["id"]
        shim = client.props().get("shim") or {}
    except (EmbedError, OSError, TimeoutError) as exc:
        print(f"embedding server not reachable at {args.base}: {exc}", file=sys.stderr)
        return 1
    client.model = model_id

    started = time.perf_counter()
    captions, catalog = load_catalog(args.refresh)
    selected = choose(captions, args.n)
    zip_url = resolve_url(ZIP_NAME)
    raw_dir = ROOT / "data" / "msrvtt" / "raw"
    clip_dir = ROOT / "data" / "msrvtt" / "clips"
    frame_dir = ROOT / "data" / "msrvtt" / "frames"
    for directory in (raw_dir, clip_dir, frame_dir):
        directory.mkdir(parents=True, exist_ok=True)

    def fetch(row: dict) -> dict:
        name = f"video/{row['video']}"
        entry = catalog.get(name)
        if entry is None:
            raise RuntimeError(f"{name} is not in the pinned zip")
        dest = raw_dir / row["video"]
        if args.refresh or not dest.exists() or dest.stat().st_size != entry["usize"]:
            extract_member(zip_url, entry, dest)
        print(f"  fetched {row['video']}", file=sys.stderr)
        return row

    print(f"fetching {args.n} MSR-VTT test clips", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, selected))

    print("preparing clips and grabbing a middle frame", file=sys.stderr)
    prepared = []
    for row in selected:
        src = raw_dir / row["video"]
        frame = frame_dir / f"{Path(row['video']).stem}.jpg"
        if whole:
            clip = src
            duration = probe_duration(src)
        else:
            clip = clip_dir / row["video"]
            duration = time_compress(src, clip, TARGET_SECONDS)
        middle_frame(src, frame, duration)
        prepared.append(
            {
                "video_id": row["video_id"],
                "file": row["video"],
                "caption": row["caption"],
                "category": row["category"],
                "duration_seconds": duration,
                "clip": str(clip.relative_to(ROOT)),
                "frame": str(frame.relative_to(ROOT)),
            }
        )

    print("embedding videos", file=sys.stderr)
    video_vecs = []
    token_counts = []
    embed_started = time.perf_counter()
    for item in prepared:
        vector, usage = embed_one(client, video_input((ROOT / item["clip"]).read_bytes()))
        video_vecs.append(vector)
        token_counts.append(usage.get("prompt_tokens") or 0)
        item["video_tokens"] = token_counts[-1]
    video_seconds = time.perf_counter() - embed_started

    print("embedding middle frames", file=sys.stderr)
    frame_vecs = client.embed_images([(ROOT / item["frame"]).read_bytes() for item in prepared], batch=4)

    records = [{"text": item["caption"], "index": index} for index, item in enumerate(prepared)]
    relevant = [{index} for index in range(len(prepared))]
    print("embedding captions", file=sys.stderr)
    text_by_format = {}
    for name, formatter in profile.text_formats:
        text_by_format[name] = client.embed_texts([formatter(record["text"]) for record in records], batch=16)

    text_to_video = []
    video_to_text = []
    search_metrics = None
    for name, _formatter in profile.text_formats:
        text_vecs = text_by_format[name]
        to_video = evaluate(text_vecs, video_vecs, relevant)
        to_text = evaluate(video_vecs, text_vecs, relevant)
        text_to_video.append(public_metrics(name, to_video))
        video_to_text.append(public_metrics(name, to_text))
        if name == primary:
            search_metrics = to_video
    assert search_metrics is not None

    frame_metrics = evaluate(text_by_format[primary], frame_vecs, relevant)

    rng = random.Random(0)
    shuffle_scores = []
    for _ in range(30):
        permutation = list(range(len(prepared)))
        rng.shuffle(permutation)
        shuffled = [{permutation[index]} for index in range(len(prepared))]
        shuffle_scores.append(evaluate(text_by_format[primary], video_vecs, shuffled)["recall_at_1"])

    dim = len(video_vecs[0])
    matryoshka = []
    for width in truncation_widths(dim):
        metrics = evaluate(
            truncate(text_by_format[primary], width),
            truncate(video_vecs, width),
            relevant,
        )
        matryoshka.append(public_metrics(f"{primary}@{width}", metrics) | {"dim": width})

    examples = []
    step = max(1, len(prepared) // 4)
    text_vecs = text_by_format[primary]
    for index in range(0, len(prepared), step):
        if len(examples) >= 4:
            break
        scores = [sum(a * b for a, b in zip(video_vecs[index], text)) for text in text_vecs]
        order = sorted(range(len(scores)), key=lambda item: scores[item], reverse=True)
        examples.append(
            {
                "video_id": prepared[index]["video_id"],
                "caption": prepared[index]["caption"],
                "duration_seconds": prepared[index]["duration_seconds"],
                "own_rank": order.index(index) + 1,
                "own_cosine": scores[index],
                "top": [
                    {
                        "rank": rank,
                        "cosine": scores[caption_index],
                        "same": caption_index == index,
                        "caption": prepared[caption_index]["caption"],
                    }
                    for rank, caption_index in enumerate(order[:3], start=1)
                ],
            }
        )

    report = {
        "profile": profile.key,
        "server": {"base": args.base, "model": model_id, "video_frames": shim.get("video_frames")},
        "source": {
            "repo": REPO,
            "revision": REVISION,
            "captions": CAPTION_NAME,
            "zip": ZIP_NAME,
            "zip_member_prefix": "video/",
            "time_compress_seconds": None if whole else TARGET_SECONDS,
        },
        "sample": {
            "n_videos": len(prepared),
            "dim": dim,
            "mean_video_tokens": mean([float(count) for count in token_counts]),
            "max_video_tokens": max(token_counts),
            "video_embed_seconds": video_seconds,
            "videos_per_second": len(prepared) / video_seconds,
            "clips": prepared,
        },
        "text_to_video": text_to_video,
        "video_to_text": video_to_text,
        "middle_frame_text_to_image": public_metrics(primary, frame_metrics),
        "shuffle_control": {
            "trials": len(shuffle_scores),
            "recall_at_1_mean": mean(shuffle_scores),
            "chance_recall_at_1": 1 / len(prepared),
        },
        "matryoshka": matryoshka,
        "examples": examples,
        "elapsed_seconds": time.perf_counter() - started,
    }
    out = profile.results
    out.mkdir(parents=True, exist_ok=True)
    text = render(report)
    (out / "video_alignment.txt").write_text(text)
    (out / "video_alignment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
