#!/usr/bin/env python3
"""Per-model settings for the bench scripts.

A profile holds what differs between the embedding models under test: where the
server listens, where results go, how text is formatted, and what a request may
contain. The first text format of a profile is its primary one, used for the
truncation table, the shuffle control, and the examples.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent

TextFormat = tuple[str, Callable[[str], str]]


def as_search_query(text: str) -> str:
    return f"task: search result | query: {text}"


def as_similarity(text: str) -> str:
    return f"task: sentence similarity | query: {text}"


def as_document(text: str) -> str:
    return f"title: none | text: {text}"


def as_raw(text: str) -> str:
    return text


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    base: str
    results: Path
    text_formats: tuple[TextFormat, ...]
    # Adjective for the primary text format, as it reads in a report sentence.
    primary_adjective: str
    prefix_note: str
    truncation_label: str
    # Token limit of one request, or None when the server has none.
    physical_batch_tokens: int | None
    # "compressed": clips are sped up to fit the token limit before embedding.
    # "whole": the original clip is sent and the server samples frames from it.
    video_clip: str

    @property
    def primary_format(self) -> str:
        return self.text_formats[0][0]

    @property
    def primary_formatter(self) -> Callable[[str], str]:
        return self.text_formats[0][1]


EMBEDDINGGEMMA2 = Profile(
    key="embeddinggemma2",
    title="EmbeddingGemma 2",
    base="http://127.0.0.1:9931",
    results=ROOT / "results",
    # Model-card task prefixes. Prefixes apply to text only; media is sent raw.
    text_formats=(
        ("search_query", as_search_query),
        ("sentence_similarity", as_similarity),
        ("document", as_document),
        ("raw", as_raw),
    ),
    primary_adjective="search-query",
    prefix_note="Images are embedded with no task prefix. Text prefixes follow the EmbeddingGemma 2 model card.",
    truncation_label="Matryoshka truncation",
    physical_batch_tokens=512,
    video_clip="compressed",
)

MISTRAL_EMBED = Profile(
    key="mistral-embed",
    title="Mistral Multimodal Embed 1B",
    base="http://127.0.0.1:9932",
    results=ROOT / "results" / "mistral-embed",
    # The model card defines no task prefixes.
    text_formats=(("raw", as_raw),),
    primary_adjective="raw-caption",
    prefix_note="Images and captions are embedded as they are. The model card defines no task prefixes.",
    truncation_label="First-N-dimension truncation (the model card claims no Matryoshka training)",
    physical_batch_tokens=None,
    video_clip="whole",
)

# The same model and inputs, served by mlx-vlm's native port instead of PyTorch.
MISTRAL_EMBED_MLX = replace(
    MISTRAL_EMBED,
    key="mistral-embed-mlx",
    title="Mistral Multimodal Embed 1B (MLX)",
    base="http://127.0.0.1:9933",
    results=ROOT / "results" / "mistral-embed-mlx",
)

PROFILES = {profile.key: profile for profile in (EMBEDDINGGEMMA2, MISTRAL_EMBED, MISTRAL_EMBED_MLX)}
DEFAULT = EMBEDDINGGEMMA2.key


def get_profile(key: str | None) -> Profile:
    """Reports written before profiles existed carry no key and are EmbeddingGemma 2."""
    return PROFILES[key or DEFAULT]


def add_model_arguments(parser) -> None:
    parser.add_argument("--model", choices=sorted(PROFILES), default=DEFAULT, help="model profile to test")
    parser.add_argument("--base", default=None, help="server URL (default: the profile's own)")


def truncation_widths(dim: int) -> list[int]:
    return [dim] + [width for width in (768, 512, 256, 128, 64) if width < dim]
