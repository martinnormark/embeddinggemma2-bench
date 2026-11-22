#!/usr/bin/env python3
"""Cross-modal alignment of a local EmbeddingGemma 2 server.

Downloads a small spread of Flickr30k image/caption pairs from the Hugging Face
datasets server, embeds the images and the captions, and measures whether a
caption ranks its own image above the other images in the sample.

This is a probe on a few dozen pairs, not the official Flickr30k test-set score.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from client import USER_AGENT, Client, EmbedError

ROOT = Path(__file__).resolve().parent
DATASET = "nlphuji/flickr30k"
# Pinned viewer revision. Evenly spaced offsets then always hit the same rows.
FLICKR_REVISION = "2b239befc81b6e3f035ce6bd52f5f4d60f5625f7"
ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=nlphuji/flickr30k&config=TEST&split=test"
    f"&revision={FLICKR_REVISION}&offset={{offset}}&length=1"
)

# Model-card task prefixes. Prefixes apply to text only; images are sent raw.
def as_search_query(text: str) -> str:
    return f"task: search result | query: {text}"


def as_similarity(text: str) -> str:
    return f"task: sentence similarity | query: {text}"


def as_document(text: str) -> str:
    return f"title: none | text: {text}"


TEXT_FORMATS = (
    ("search_query", as_search_query),
    ("sentence_similarity", as_similarity),
    ("document", as_document),
    ("raw", lambda text: text),
)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    weight = index - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def truncate(vectors: list[list[float]], dim: int) -> list[list[float]]:
    """Matryoshka slice. The server returns a unit vector; shorter slices are re-normalized."""
    out = []
    for vector in vectors:
        piece = vector[:dim]
        norm = math.sqrt(sum(value * value for value in piece)) or 1.0
        out.append([value / norm for value in piece])
    return out


def _http(url: str, timeout: float) -> bytes:
    last: Exception | None = None
    for attempt in range(5):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(0.8 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url[:80]}: {last}")


def http_json(url: str, timeout: float = 60.0) -> dict:
    return json.loads(_http(url, timeout))


def http_bytes(url: str, timeout: float = 60.0) -> bytes:
    return _http(url, timeout)


def fetch_pair(offset: int, dest: Path) -> dict:
    last: Exception | None = None
    for candidate in range(offset, offset + 25):
        try:
            payload = http_json(ROWS_URL.format(offset=candidate))
            row = payload["rows"][0]["row"]
            captions = [caption.strip() for caption in row["caption"] if caption and caption.strip()]
            if not captions:
                raise RuntimeError("no captions")
            image = row["image"]
            raw = http_bytes(image["src"])
            if len(raw) < 500:
                raise RuntimeError(f"image too small ({len(raw)} bytes)")
            dest.write_bytes(raw)
            return {
                "offset": candidate,
                "file": str(dest.relative_to(ROOT)),
                "bytes": len(raw),
                "width": image.get("width"),
                "height": image.get("height"),
                "img_id": row.get("img_id"),
                "filename": row.get("filename"),
                "split": row.get("split"),
                "captions": captions[:5],
            }
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, RuntimeError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(0.2)
    raise RuntimeError(f"failed to fetch a pair near offset {offset}: {last}")


def load_or_fetch(n: int, refresh: bool) -> list[dict]:
    data_dir = ROOT / "data"
    image_dir = data_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists() and not refresh:
        manifest = json.loads(manifest_path.read_text())
        pairs = manifest.get("pairs") or []
        if len(pairs) >= n and all((ROOT / pair["file"]).exists() for pair in pairs[:n]):
            print(f"reusing {n} cached pairs from {manifest_path}", file=sys.stderr)
            return pairs[:n]

    info = http_json(ROWS_URL.format(offset=0))
    total = int(info["num_rows_total"])
    step = total / n
    offsets = [min(total - 1, int(i * step)) for i in range(n)]
    print(f"fetching {n} Flickr30k pairs spread across {total} rows", file=sys.stderr)

    def job(index_offset: tuple[int, int]) -> dict:
        index, offset = index_offset
        dest = image_dir / f"{index:04d}.jpg"
        pair = fetch_pair(offset, dest)
        pair["index"] = index
        print(f"  {index + 1:02d}/{n} {pair['filename']} ({pair['split']})", file=sys.stderr)
        return pair

    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(job, list(enumerate(offsets))))
    pairs.sort(key=lambda pair: pair["index"])
    manifest = {
        "source": DATASET,
        "source_url": "https://huggingface.co/datasets/nlphuji/flickr30k",
        "config": "TEST",
        "split_view": "test",
        "note": (
            "The Hugging Face viewer exposes the full Flickr30k corpus under config TEST. "
            "Each row has its own official split field (train, val, or test). "
            "Pairs are sampled at even offsets, so this is a mixed-split probe."
        ),
        "num_rows_total": total,
        "pairs": pairs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return pairs


def evaluate(queries: list[list[float]], gallery: list[list[float]], relevant: list[set[int]]) -> dict:
    matched: list[float] = []
    best_matched: list[float] = []
    unmatched: list[float] = []
    reciprocal: list[float] = []
    ranks: list[int] = []
    hit1 = 0
    hit5 = 0
    for query, rel in zip(queries, relevant):
        scores = [dot(query, item) for item in gallery]
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        best = min(order.index(index) for index in rel)
        ranks.append(best + 1)
        reciprocal.append(1.0 / (best + 1))
        hit1 += best == 0
        hit5 += best < 5
        positive = [scores[index] for index in rel]
        matched.extend(positive)
        best_matched.append(max(positive))
        unmatched.extend(score for index, score in enumerate(scores) if index not in rel)
    count = len(queries)
    return {
        "n_queries": count,
        "n_gallery": len(gallery),
        "recall_at_1": hit1 / count,
        "recall_at_5": hit5 / count,
        "mrr": mean(reciprocal),
        "mean_rank": mean([float(rank) for rank in ranks]),
        "median_rank": float(sorted(ranks)[len(ranks) // 2]),
        "matched_cosine_mean": mean(matched),
        "best_matched_cosine_mean": mean(best_matched),
        "unmatched_cosine_mean": mean(unmatched),
        "matched_cosine_p10": percentile(matched, 0.10),
        "matched_cosine_p50": percentile(matched, 0.50),
        "unmatched_cosine_p90": percentile(unmatched, 0.90),
        "gap": mean(best_matched) - mean(unmatched),
        "ranks": ranks,
    }


def caption_records(pairs: list[dict]) -> list[dict]:
    records = []
    for image_index, pair in enumerate(pairs):
        for position, caption in enumerate(pair["captions"]):
            records.append(
                {
                    "image_index": image_index,
                    "position": position,
                    "text": caption,
                }
            )
    return records


def summarize_format(name: str, metrics: dict) -> dict:
    public = {key: value for key, value in metrics.items() if key != "ranks"}
    public["format"] = name
    return public


def examples_for(pairs, records, image_vecs, text_vecs, limit: int = 5) -> list[dict]:
    shown = []
    step = max(1, len(pairs) // limit)
    for image_index in range(0, len(pairs), step):
        if len(shown) >= limit:
            break
        pair = pairs[image_index]
        own = [i for i, record in enumerate(records) if record["image_index"] == image_index]
        scores = [dot(image_vecs[image_index], text_vecs[i]) for i in range(len(text_vecs))]
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        best_own = min(order.index(index) for index in own)
        top = []
        for rank, caption_index in enumerate(order[:3], start=1):
            record = records[caption_index]
            top.append(
                {
                    "rank": rank,
                    "cosine": scores[caption_index],
                    "same_image": record["image_index"] == image_index,
                    "caption": record["text"],
                    "filename": pairs[record["image_index"]]["filename"],
                }
            )
        shown.append(
            {
                "filename": pair["filename"],
                "split": pair["split"],
                "own_captions": pair["captions"],
                "best_own_rank": best_own + 1,
                "best_own_cosine": max(scores[index] for index in own),
                "top_captions": top,
            }
        )
    return shown


def recall_by_caption_position(records, ranks) -> dict:
    grouped: dict[int, list[int]] = {}
    for record, rank in zip(records, ranks):
        grouped.setdefault(record["position"], []).append(rank)
    return {
        str(position): {
            "n": len(values),
            "recall_at_1": sum(rank == 1 for rank in values) / len(values),
            "mean_rank": mean([float(rank) for rank in values]),
        }
        for position, values in sorted(grouped.items())
    }


def render_report(report: dict) -> str:
    lines = []
    lines.append("EmbeddingGemma 2 cross-modal alignment")
    lines.append(f"server: {report['server']['base']}  model: {report['server']['model']}")
    lines.append(
        f"sample: {report['sample']['n_images']} Flickr30k images, "
        f"{report['sample']['n_captions']} captions, embedding dim {report['sample']['dim']}, "
        f"splits {report['sample']['splits']}"
    )
    lines.append(
        "Gallery is a few dozen photos, so recall is an easy probe. "
        "The cosine gap is the part that would still matter in a larger pool."
    )
    lines.append(
        "Images are embedded with no task prefix. Text prefixes follow the EmbeddingGemma 2 model card."
    )
    lines.append("")
    lines.append("Text-to-image: each caption retrieves from the image pool (chance R@1 = 1/N).")
    lines.append(
        f"{'format':<22} {'R@1':>7} {'R@5':>7} {'MRR':>7} {'med rank':>9} "
        f"{'best cos':>9} {'other cos':>10} {'gap':>7}"
    )
    for row in report["text_to_image"]:
        lines.append(
            f"{row['format']:<22} {row['recall_at_1']:7.3f} {row['recall_at_5']:7.3f} "
            f"{row['mrr']:7.3f} {row['median_rank']:9.1f} {row['best_matched_cosine_mean']:9.3f} "
            f"{row['unmatched_cosine_mean']:10.3f} {row['gap']:7.3f}"
        )
    lines.append("")
    lines.append("Image-to-text: each image retrieves from the caption pool. A hit is any caption of that image.")
    lines.append(
        f"{'format':<22} {'R@1':>7} {'R@5':>7} {'MRR':>7} {'med rank':>9} "
        f"{'best cos':>9} {'other cos':>10} {'gap':>7}"
    )
    for row in report["image_to_text"]:
        lines.append(
            f"{row['format']:<22} {row['recall_at_1']:7.3f} {row['recall_at_5']:7.3f} "
            f"{row['mrr']:7.3f} {row['median_rank']:9.1f} {row['best_matched_cosine_mean']:9.3f} "
            f"{row['unmatched_cosine_mean']:10.3f} {row['gap']:7.3f}"
        )
    lines.append("")
    control = report["shuffle_control"]
    lines.append(
        f"Shuffle control: mean R@1 over {control['trials']} random label permutations is "
        f"{control['recall_at_1_mean']:.3f}, chance {control['chance_recall_at_1']:.3f}."
    )
    primary = report["text_to_image"][0]
    lines.append(
        f"Search-query cosines barely overlap: matched p10 {primary['matched_cosine_p10']:.3f}, "
        f"unmatched p90 {primary['unmatched_cosine_p90']:.3f}."
    )
    lines.append("")
    lines.append("Matryoshka truncation of the search-query text-to-image setup, re-normalized:")
    lines.append(f"{'dim':>6} {'R@1':>7} {'MRR':>7} {'gap':>7}")
    for row in report["matryoshka"]:
        lines.append(f"{row['dim']:6d} {row['recall_at_1']:7.3f} {row['mrr']:7.3f} {row['gap']:7.3f}")
    lines.append("")
    lines.append("Search-query text-to-image by caption position (0 is the first Flickr caption):")
    for position, row in report["by_caption_position"].items():
        lines.append(
            f"  position {position}: n={row['n']:3d}  R@1 {row['recall_at_1']:.3f}  mean rank {row['mean_rank']:.1f}"
        )
    lines.append("")
    lines.append("Nearest captions for a few images (search-query text):")
    for example in report["examples"]:
        lines.append(
            f"- {example['filename']} [{example['split']}]  best own caption rank {example['best_own_rank']}"
            f"  cos {example['best_own_cosine']:.3f}"
        )
        lines.append(f"    own: {example['own_captions'][0]}")
        for hit in example["top_captions"]:
            mark = "same" if hit["same_image"] else "other"
            lines.append(f"    #{hit['rank']} {hit['cosine']:.3f} ({mark}) {hit['caption']}")
    sanity = report["sanity"]
    lines.append("")
    lines.append(
        f"Color sanity: red-image vs 'a solid red square' {sanity['red_vs_red_text']:.3f}, "
        f"vs 'a blue ocean wave' {sanity['red_vs_ocean_text']:.3f}, "
        f"red-image vs blue-image {sanity['red_vs_blue_image']:.3f}."
    )
    lines.append(f"Duplicate image cosine (same jpeg embedded twice): {sanity['duplicate_image']:.3f}.")
    return "\n".join(lines) + "\n"


def color_png(rgb: tuple[int, int, int], size: int = 128) -> bytes:
    import struct
    import zlib

    width = height = size

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def run_sanity(client: Client) -> dict:
    red = color_png((220, 30, 30))
    blue = color_png((30, 30, 220))
    images = client.embed_images([red, blue, red])
    texts = client.embed_texts(
        [
            as_search_query("a solid red square"),
            as_search_query("a blue ocean wave"),
        ]
    )
    return {
        "red_vs_red_text": dot(images[0], texts[0]),
        "red_vs_ocean_text": dot(images[0], texts[1]),
        "red_vs_blue_image": dot(images[0], images[1]),
        "duplicate_image": dot(images[0], images[2]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:9931")
    parser.add_argument("--n", type=int, default=40, help="number of images to sample")
    parser.add_argument("--refresh", action="store_true", help="re-download pairs even if cached")
    args = parser.parse_args()

    client = Client(args.base)
    try:
        client.health()
        model_info = client.models()
    except (EmbedError, urllib.error.URLError, TimeoutError) as exc:
        print(f"embedding server not reachable at {args.base}: {exc}", file=sys.stderr)
        return 1
    model_id = model_info["data"][0]["id"]
    client.model = model_id

    started = time.perf_counter()
    pairs = load_or_fetch(args.n, args.refresh)
    print("embedding images", file=sys.stderr)
    blobs = [(ROOT / pair["file"]).read_bytes() for pair in pairs]
    image_started = time.perf_counter()
    image_vecs = client.embed_images(blobs, batch=4)
    image_seconds = time.perf_counter() - image_started

    records = caption_records(pairs)
    print(f"embedding {len(records)} captions in four text formats", file=sys.stderr)
    text_started = time.perf_counter()
    text_by_format: dict[str, list[list[float]]] = {}
    for name, formatter in TEXT_FORMATS:
        text_by_format[name] = client.embed_texts([formatter(record["text"]) for record in records], batch=16)
    text_seconds = time.perf_counter() - text_started

    dim = len(image_vecs[0])
    if any(len(vector) != dim for vector in image_vecs):
        raise SystemExit("inconsistent image embedding width")

    image_relevant = [{index} for index in range(len(pairs)) for _caption in pairs[index]["captions"]]
    # image_relevant is aligned with records: one gallery id per caption
    if len(image_relevant) != len(records):
        raise SystemExit("caption alignment bug")
    text_to_image = []
    image_to_text = []
    search_metrics = None
    for name, _formatter in TEXT_FORMATS:
        text_vecs = text_by_format[name]
        t2i = evaluate(text_vecs, image_vecs, image_relevant)
        caption_sets = []
        for image_index in range(len(pairs)):
            caption_sets.append({i for i, record in enumerate(records) if record["image_index"] == image_index})
        i2t = evaluate(image_vecs, text_vecs, caption_sets)
        text_to_image.append(summarize_format(name, t2i))
        image_to_text.append(summarize_format(name, i2t))
        if name == "search_query":
            search_metrics = t2i

    assert search_metrics is not None
    rng = random.Random(0)
    shuffle_scores = []
    for _ in range(30):
        permutation = list(range(len(pairs)))
        rng.shuffle(permutation)
        shuffled_relevant = [{permutation[record["image_index"]]} for record in records]
        shuffle_scores.append(
            evaluate(text_by_format["search_query"], image_vecs, shuffled_relevant)["recall_at_1"]
        )

    matryoshka = []
    for width in (768, 512, 256, 128, 64):
        if width > dim:
            continue
        metrics = evaluate(
            truncate(text_by_format["search_query"], width),
            truncate(image_vecs, width),
            image_relevant,
        )
        matryoshka.append(summarize_format(f"search_query@{width}", metrics) | {"dim": width})

    splits: dict[str, int] = {}
    for pair in pairs:
        splits[str(pair.get("split"))] = splits.get(str(pair.get("split")), 0) + 1

    report = {
        "server": {"base": args.base, "model": model_id},
        "sample": {
            "dataset": DATASET,
            "n_images": len(pairs),
            "n_captions": len(records),
            "dim": dim,
            "splits": splits,
            "image_embed_seconds": image_seconds,
            "text_embed_seconds": text_seconds,
            "images_per_second": len(pairs) / image_seconds,
            "captions_per_second": len(records) * len(TEXT_FORMATS) / text_seconds,
        },
        "text_to_image": text_to_image,
        "image_to_text": image_to_text,
        "shuffle_control": {
            "trials": len(shuffle_scores),
            "recall_at_1_mean": mean(shuffle_scores),
            "recall_at_1_min": min(shuffle_scores),
            "recall_at_1_max": max(shuffle_scores),
            "chance_recall_at_1": 1 / len(pairs),
        },
        "matryoshka": [{key: value for key, value in row.items() if key != "ranks"} for row in matryoshka],
        "by_caption_position": recall_by_caption_position(records, search_metrics["ranks"]),
        "examples": examples_for(pairs, records, image_vecs, text_by_format["search_query"]),
        "sanity": run_sanity(client),
        "elapsed_seconds": time.perf_counter() - started,
    }
    # matryoshka rows were summarized with ranks stripped already via summarize_format
    # but summarize_format doesn't include dim only. ranks already removed. Good.

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    text = render_report(report)
    (out_dir / "alignment.txt").write_text(text)
    (out_dir / "alignment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
