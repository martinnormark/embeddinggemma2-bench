# EmbeddingGemma 2 bench

Local probes for EmbeddingGemma 2 on llama.cpp (`http://127.0.0.1:9931`). Figures below are from this machine: **Ryzen 7 8745HS**, **Radeon 780M** (Vulkan), **27 GB RAM**, server build `b12607`, **BF16**, **4 slots**, physical batch **512 tokens**. Measured 22 Nov 2026. Raw logs: [`results/bench.txt`](results/bench.txt), [`results/alignment.txt`](results/alignment.txt), [`results/video_alignment.txt`](results/video_alignment.txt).

```bash
python3 align.py          # Flickr30k images and captions
python3 video_align.py    # MSR-VTT clips and captions
python3 bench.py          # text, image, and video throughput
```

Run `video_align.py` before `bench.py`. The speed test reuses those clips. `ffmpeg` and `ffprobe` are required. Python stays on the standard library. Downloaded media is in `data/` and is gitignored.

## At a glance

Sustained throughput, GPU already busy (89–98%). One client’s wait for a single item is the p50 column.

```
time to embed 1,000 items
short queries    7 s    █
medium docs     29 s    ███
photos           3 min  ██████████
1 s video clips 11.5 min ████████████████████████████████████████
```

| Work | Sustained rate | One item, alone | 10,000 items |
|---|---:|---:|---:|
| Short queries, 96 per request | 134 /s | 11 ms | 1.2 min |
| Medium paragraphs, 4 per request | 34 /s | 58 ms | 4.9 min |
| Flickr-size photo, 6 per request | 5.8 /s | 212 ms | 29 min |
| 1.0 s video clip, 4 clients | 1.45 /s | 909 ms | 1.9 h |

A 1-second clip is about four times a still of the same frame (909 ms vs 234 ms) and about four times a photo. Packing text is cheap. Video is the thing this GPU cannot chew through quickly: four clients move the clip rate from 1.10/s to 1.45/s, and the GPU sits at 98%.

```
search-prefix recall @ 1
photos   text → image   98.5%   ████████████████████
video    text → video   90%     ██████████████████
         middle frame   70%     ██████████████
         video → text   55%     ███████████
```

Photo recall is on a 40-image gallery (chance 2.5%), so it looks easy. The video gallery is 20 clips (chance 5%). The search prefix is the text format that ranks best for video.

## Speed

Same run as the scoreboard. p50 is the single request inside that case. Full p95, token rates, and temperatures are in [`results/bench.txt`](results/bench.txt).

### Text

| Input | Batch | Rate | p50 |
|---|---:|---:|---:|
| Short query, 5 tokens | 1 | 89 /s | 11 ms |
| Short query | 8 | 142 /s | 56 ms |
| Short query | 32 | 134 /s | 234 ms |
| Short query | 64 | 132 /s | 485 ms |
| Short query | 96 | 135 /s | 726 ms |
| Medium doc, 114 tokens | 1 | 17 /s | 58 ms |
| Medium doc | 2 | 29 /s | 69 ms |
| Medium doc | 4 | 35 /s | 116 ms |
| Long doc, 450 tokens | 1 | 8.8 /s | 113 ms |

Concurrent medium documents, one each: 1 client 17/s, 2 clients 29/s, 4 clients 26/s, 8 clients 34/s. A batch of 4 in one request matches the 8-client rate. The sustained packed-query run was 134/s at 89% GPU, 59°C.

### Images

| Photo | Tokens | Rate | p50 |
|---|---:|---:|---:|
| 64 px | 81 | 4.4 /s | 227 ms |
| 256 px | 81 | 4.4 /s | 228 ms |
| 512 px | 81 | 4.4 /s | 230 ms |
| Native Flickr jpeg | 74 | 4.8 /s | 212 ms |
| 1024 px | 251 | 1.6 /s | 651 ms |

Copies of the native photo in one request: batch 1 → 5.0/s, batch 2 → 5.4/s, batch 4 → 5.7/s, batch 6 → 5.6/s. Concurrent single photos peak at 5.7/s with 8 clients. Sustained batch of 6: **5.8/s**, 95% GPU, 71°C. Anything through 512 px costs about the same. 1024 px costs about three times as many tokens.

### Video

Clips are MSR-VTT footage sped up so the whole action fits in the output length. One clip per request. Two 1-second clips are ~700 tokens and do not fit in the 512-token batch.

| Output | Tokens | Rate | p50 |
|---|---:|---:|---:|
| 0.50 s | 185 | 1.89 /s | 534 ms |
| 1.00 s | 357 | 1.10 /s | 909 ms |
| 1.25 s | 443 | 0.92 /s | 1.09 s |
| Middle frame of that clip | 84 | 4.29 /s | 234 ms |

Concurrent 1.0 s clips: 1 client 1.10/s, 2 clients 1.23/s, 4 clients 1.28/s, 8 clients 1.28/s. Sustained with 4 clients: **1.45/s**, 98% GPU, 75°C. Token rate stays near 400–500/s across those lengths, so a longer clip is slower in real time because it is more tokens, not because the file is heavier.

## Alignment

Embeddings are 768-d and unit-length. The score is a dot product. Media is sent with no task prefix. Text formats follow the model card.

### Flickr30k photos

40 images, 200 captions. Splits in the sample: 35 train, 2 val, 3 test. Chance R@1 is 2.5%. A shuffled-label control scores 2.3%.

| Text format | Text → image R@1 | MRR | Own cosine | Other cosine | Gap |
|---|---:|---:|---:|---:|---:|
| Search query | 0.985 | 0.992 | 0.756 | 0.574 | 0.182 |
| Sentence similarity | 0.985 | 0.990 | 0.755 | 0.628 | 0.127 |
| Document (`title: none`) | 0.980 | 0.989 | 0.757 | 0.606 | 0.151 |
| Raw caption | 0.985 | 0.993 | 0.719 | 0.529 | 0.190 |

Image → text R@1 is 1.0 for every format. Search-query cosines barely overlap: matched p10 is 0.719, unmatched p90 is 0.619.

Keeping the first N dimensions and re-normalizing (search query, text → image):

| Dim | R@1 | MRR | Gap |
|---:|---:|---:|---:|
| 768 | 0.985 | 0.992 | 0.182 |
| 512 | 0.980 | 0.989 | 0.182 |
| 256 | 0.985 | 0.992 | 0.180 |
| 128 | 0.975 | 0.983 | 0.118 |
| 64 | 0.895 | 0.939 | 0.171 |

### MSR-VTT clips

20 test clips, one caption each, each clip time-compressed to 1.0 s (mean 352 tokens). Chance R@1 is 5%. A shuffled-label control scores 7.5%.

| Text format | Text → video R@1 | MRR | Own cosine | Other cosine | Gap |
|---|---:|---:|---:|---:|---:|
| Search query | 0.900 | 0.935 | 0.686 | 0.608 | 0.078 |
| Sentence similarity | 0.800 | 0.852 | 0.692 | 0.634 | 0.058 |
| Document (`title: none`) | 0.750 | 0.843 | 0.708 | 0.638 | 0.070 |
| Raw caption | 0.750 | 0.832 | 0.646 | 0.572 | 0.074 |

Video → text with the search prefix: R@1 0.55, R@5 0.85, MRR 0.66. Several captions are generic, so the clip’s nearest caption is often a different talking-head line.

A middle frame of the original clip, same search prefix: R@1 0.70, MRR 0.80, gap 0.101. The time-compressed video ranks the right clip more often than the still does.

| Dim | Text → video R@1 | MRR | Gap |
|---:|---:|---:|---:|
| 768 | 0.900 | 0.935 | 0.078 |
| 512 | 0.700 | 0.827 | 0.079 |
| 256 | 0.800 | 0.871 | 0.083 |
| 128 | 0.550 | 0.726 | 0.054 |
| 64 | 0.450 | 0.589 | 0.074 |

## Data

| Probe | Remote source | Pin |
|---|---|---|
| Images | `nlphuji/flickr30k`, viewer config `TEST` | revision `2b239befc81b6e3f035ce6bd52f5f4d60f5625f7` |
| Video captions | `friedrichor/MSR-VTT` file `msrvtt_test_1k.json` | commit `c1af215a96934854f42683c19c51391aaee6f962` |
| Video bytes | `video/<id>.mp4` inside `MSRVTT_Videos.zip` | same commit |

Image rows are an even stride across 31,014 viewer rows, so the sample mixes official splits. Video rows are an even stride across the 1,000 test clips, sorted by id. The zip is 2.2 GB. The script downloads the central directory (~870 KB) and range-requests only the chosen members.

`--n` changes the count. `--refresh` downloads again. The stride stays fixed.

Requests over 512 tokens return HTTP 500. Photos through 512 px are ~80 tokens, so about six fit in one call. A second of video is a few hundred tokens, so each speed-test clip is time-compressed and sent alone. Audio is dropped.
