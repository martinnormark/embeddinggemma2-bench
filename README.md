# EmbeddingGemma 2 bench

Local probes for EmbeddingGemma 2 on llama.cpp (`http://127.0.0.1:9931`). Figures below are from this machine: **Ryzen 7 8745HS**, **Radeon 780M** (Vulkan), **27 GB RAM**, server build `b12607`, **BF16**, **4 slots**, physical batch **512 tokens**. Measured 22 Nov 2026. Raw logs: [`results/bench.txt`](results/bench.txt), [`results/alignment.txt`](results/alignment.txt), [`results/video_alignment.txt`](results/video_alignment.txt).

```bash
python3 align.py          # Flickr30k images and captions
python3 video_align.py    # MSR-VTT clips and captions
python3 bench.py          # text, image, and video throughput
```

Run `video_align.py` before `bench.py`. The speed test reuses those clips. `ffmpeg`, `ffprobe`, and ImageMagick (`magick`) are required. The bench scripts stay on the standard library. Downloaded media is in `data/` and is gitignored.

Each script takes `--model`. The default, `embeddinggemma2`, is everything below up to [Mistral Multimodal Embed 1B](#mistral-multimodal-embed-1b), which covers `--model mistral-embed` and, on MLX, `--model mistral-embed-mlx`. Profiles live in [`models.py`](models.py).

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

## Mistral Multimodal Embed 1B

The same three probes on [`AtomicChat/Mistral-Multimodal-Embed-1B-GGUF`](https://huggingface.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF) (Clipstral), **Q8_0**. Measured 30 Nov 2026 on a different machine from the figures above: **Apple M1**, **16 GB**, macOS 27. Raw logs: [`results/mistral-embed/`](results/mistral-embed/).

```bash
uv run serve_clipstral.py                  # serves http://127.0.0.1:9932
python3 align.py --model mistral-embed
python3 video_align.py --model mistral-embed
python3 bench.py --model mistral-embed
```

### Not llama.cpp

llama.cpp cannot load this file. `llama serve -hf AtomicChat/Mistral-Multimodal-Embed-1B-GGUF:Q8_0 --embedding` stops with `unknown model architecture: 'mistral_contrastive'` on 0.8.0 (b11960), and the architecture was not in llama.cpp `master` on the measurement date. The model card says the same: native llama.cpp inference is unverified.

[`serve_clipstral.py`](serve_clipstral.py) stands in. It is a small HTTP server with the same `/v1/embeddings` request shapes as llama.cpp, so `client.py` talks to it unchanged.

- **Isolation.** `uv run` builds a private environment from the dependency block at the top of the script (Python 3.12, `torch==2.9.1`, `transformers==5.17.0`, `gguf==0.19.0`, the pins from the model card). [`serve_clipstral.py.lock`](serve_clipstral.py.lock) fixes all 62 packages. Nothing is installed into the system Python.
- **It runs the repository's Python.** The model class and image processor are the `.py` files shipped next to the GGUF, loaded with `trust_remote_code`. The script pins repository commit `8fc43c4c`, whose code was read first: no network, subprocess, or file writes. Read the new code before changing `--revision`.
- **Weights.** The GGUF's Q8_0 blocks are decoded to FP32 once at startup and run on Metal. The repository's own loader decodes them at every matmul on the CPU. The two agree to cosine 1.000000 on text, image, and video (largest element difference 2e-6).
- **Inputs.** Text has no task prefix, because the model card defines none. A photo is resized to 448 px on the longer side. A clip is sent whole and the server takes 16 evenly spaced frames at 224 px. Only base64 `data:` URLs are accepted. The server binds to 127.0.0.1 and has one slot.
- **Memory.** 6 to 8 GB, of which 5 GB is the FP32 weights. `--quant Q4_0`, `Q3_K`, and `Q2_K` download less but decode to the same FP32 size.

### Alignment

Same Flickr30k and MSR-VTT samples as above, so these rows can be read against the EmbeddingGemma 2 tables. Embeddings are 1024-d and unit-length. Cosines sit much lower than EmbeddingGemma 2's (0.25 matched, 0.02 unmatched), which is this model's contrastive scale, not a weaker match. Rankings and the gap are what compare.

| Probe | Mistral Embed 1B, raw text | EmbeddingGemma 2, search prefix | EmbeddingGemma 2, raw text |
|---|---:|---:|---:|
| Photos, text → image R@1 | 0.990 | 0.985 | 0.985 |
| Photos, image → text R@1 | 1.000 | 1.000 | 1.000 |
| Photos, gap | 0.238 | 0.182 | 0.190 |
| Video, text → video R@1 | 0.800 | 0.900 | 0.750 |
| Video, text → video MRR | 0.874 | 0.935 | 0.832 |
| Video, video → text R@1 | 0.750 | 0.550 | 0.500 |
| Video, middle frame R@1 | 0.600 | 0.700 | — |

The video gallery is 20 clips, so one clip is 5 points of R@1 and none of the video differences is settled by this sample. The two models also see different video: EmbeddingGemma 2 gets each clip sped up to one second to fit its 512-token batch, and this model gets the original clip. Shuffled-label controls score 2.3% on photos and 7.5% on video.

Keeping the first N dimensions and re-normalizing. The model card does not claim Matryoshka training, and recall falls faster than EmbeddingGemma 2's below 512:

| Dim | Photos R@1 | Photos MRR | Video R@1 | Video MRR |
|---:|---:|---:|---:|---:|
| 1024 | 0.990 | 0.994 | 0.800 | 0.874 |
| 768 | 0.970 | 0.984 | 0.750 | 0.839 |
| 512 | 0.975 | 0.985 | 0.750 | 0.860 |
| 256 | 0.935 | 0.957 | 0.700 | 0.829 |
| 128 | 0.815 | 0.881 | 0.600 | 0.717 |
| 64 | 0.515 | 0.655 | 0.400 | 0.586 |

### Speed

These are PyTorch-on-Metal numbers from an M1, not llama.cpp numbers, and not comparable with the Ryzen figures above. The machine was also swapping during the run: within it, 96-string requests measured 169/s in the batch sweep and 109/s sustained. Read them as rough.

| Work | Sustained rate | One item, alone | 10,000 items |
|---|---:|---:|---:|
| Short queries, 96 per request | 109 /s | 67–106 ms | 1.5 min |
| Medium paragraphs, 4 per request | 8.5 /s | 142 ms | 20 min |
| Flickr-size photo, 6 per request | 1.6 /s | 566 ms | 1.75 h |
| Whole video clip, 16 frames | 0.41 /s | 2.27 s | 6.7 h |

Packing helps short text only: 15/s one at a time, 178/s at 64 per request. Paragraphs, photos, and clips gain nothing from batching or from extra clients, because one request already fills the GPU and the server has one slot. Every photo size costs the same 176 tokens after the resize to 448 px. Video cost follows frame count at about 335 tokens/s: 4 frames 0.57 s, 8 frames 1.14 s, 16 frames 2.27 s.

### On MLX

The same model through [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm)'s native port, which shipped in 0.8.2 ([#2859](https://github.com/Neywa-Labs/mlx-vlm/pull/2859)). Measured 1 Dec 2026 on the same M1. Raw logs: [`results/mistral-embed-mlx/`](results/mistral-embed-mlx/).

```bash
uv run serve_clipstral_mlx.py              # serves http://127.0.0.1:9933
python3 align.py --model mistral-embed-mlx
python3 video_align.py --model mistral-embed-mlx
python3 bench.py --model mistral-embed-mlx
```

[`serve_clipstral_mlx.py`](serve_clipstral_mlx.py) is a second stand-in server. It calls mlx-vlm's model code through the Python API and keeps the request shapes and input choices of `serve_clipstral.py`: 448 px photos, 16 frames at 224 px, no task prefix. The HTTP layer is copied from that script, so the measured PyTorch script stays as it was.

- **Not mlx-vlm's server.** `mlx_vlm.server` 0.8.2 embedded a string and an image part placed at the top level of an input. It answered HTTP 400 to the `content`-nested image that `client.py` sends and to video in either shape, and it has no `/props`. Video is in mlx-vlm's Python API only.
- **Isolation.** Python 3.12, `mlx-vlm==0.8.2`, MLX 0.32.5, no PyTorch. [`serve_clipstral_mlx.py.lock`](serve_clipstral_mlx.py.lock) fixes all 71 packages.
- **No repository Python.** Weights load with `trust_remote_code=False`. The model class is the one inside mlx-vlm.
- **Weights.** [`nativ-community/Mistral-Multimodal-Embed-1B-8bit`](https://huggingface.co/nativ-community/Mistral-Multimodal-Embed-1B-8bit) at commit `46dbff6e`, 1.75 GB. Only the text tower is 8-bit. Both vision towers and the projections are BF16. The PyTorch run used Q8_0 on every tensor, decoded to FP32, so the two runs do not hold the same numbers. `--quant` selects `bf16`, `6bit`, `5bit`, `4bit`, `mxfp8`, `mxfp4`, or `nvfp4`; only `8bit` was run.
- **Memory.** 2.7 GB after the full bench, 3.5 GB at peak (`footprint`), against 6 to 8 GB for the PyTorch server. Load took 2.0 s against 8.3 s.

Retrieval results match the PyTorch run on the same samples. Every row of the alignment table above is the same to three decimals: photos 0.990 and 1.000 R@1 with a 0.238 gap, video 0.800 text → video R@1 (MRR 0.874), 0.750 video → text, 0.600 on the middle frame. The cosines in the listed examples differ by less than 0.003, and pooled token counts are identical (176 per photo, 768 per whole clip). Truncated widths move by up to three captions in 200: photos R@1 is 0.970 at 512, 0.830 at 128, and 0.520 at 64. The two servers' vectors were not compared directly. That needs the PyTorch server loaded again (6 to 8 GB), and the machine had 10 of 11 GB of swap in use and under 7 GiB of disk free.

| Work | MLX, sustained | PyTorch, sustained | MLX, one item alone | PyTorch, one item alone |
|---|---:|---:|---:|---:|
| Short queries, 96 per request | 160 /s | 109 /s | 17–18 ms | 67–106 ms |
| Medium paragraphs, 4 per request | 8.6 /s | 8.5 /s | 121–147 ms | 142–146 ms |
| Flickr-size photo, 6 per request | 2.2 /s | 1.6 /s | 429 ms | 566 ms |
| Whole video clip, 16 frames | 0.45 /s | 0.41 /s | 1.99 s | 2.27 s |

MLX was ahead on single short queries, photos, and clips, and level on paragraphs. This is not a clean runtime ratio. The runs are a day apart, the weights differ as above, frames are decoded and resized by OpenCV 5.1 here against 4.11 there, and the machine was swapping both times: 10 of 11 GB of swap was in use before the MLX run started. Batching behaves as it does on PyTorch: short text gains (56/s one at a time, 182/s at 64 per request), and photos, clips, and extra clients do not. Video costs about 400 tokens/s: 4 frames 0.48 s, 8 frames 0.96 s, 16 frames 1.99 s.
