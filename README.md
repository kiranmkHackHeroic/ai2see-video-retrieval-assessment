# Semantic video retrieval — Stage 1

**Status: implementation draft; real model inference and checkpoint submission are pending.** The current runtime could not download the CLIP model, so no real retrieval results or performance claims are included.

The baseline samples at one-second intervals (a speed/storage trade-off that can miss short events), encodes frames with OpenAI CLIP ViT-B/32, and stores normalized vectors and video IDs with times in a reusable disk index. Search embeds each input query, ranks every sampled frame by cosine similarity, and emits exactly one frame per query. Scores are similarities, not calibrated probabilities. Whole-frame CLIP does not reliably understand event order or tiny objects. OpenCV frame number / reported FPS gives clip-relative timestamps; variable-frame-rate clips may require a presentation-timestamp decoder for accurate timing.

## Setup and use

Python 3, dependencies in `requirements.txt`; first run needs access to Hugging Face to download `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Model weights are not included. Supply your own local video files and query JSON.

```sh
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python contact_sheet.py --videos videos --answers answers.json --out contact_sheet.jpg
```

Indexing reports device, count, elapsed seconds and index bytes. Search reports warm batch time and average per query, excluding model loading; batch amortization means this is not single-query latency. The index embeds model name and revision for consistent search. CUDA or Apple MPS is used if available, otherwise CPU. Optional `--interval` and `--batch-size` adjust indexing. Contact sheets contain derived stills; original footage must remain private.

## Verification and limitations

`python -m pytest -q test_pipeline.py` tests persistence, sampling and output contract using a synthetic video and a mocked encoder. It does **not** test actual CLIP inference, retrieval quality, the real clips, GPU behavior or contact sheet content. Real-video answers, inspection, indexing and warm-query timings remain to be recorded before submission. Frames with small objects and queries involving before/after relations are expected failure cases and must be checked rather than assumed correct. No code is copied from the CLIP paper; implementation uses Hugging Face Transformers and OpenCV APIs. Dataset attribution is in CREDIT.txt.

## Agent log

- Instruction: build a reusable frame index and query interface without committing videos.
- Check: a three-second generated AVI with a mocked encoder produced samples at 0, 1 and 2 seconds and a valid search result; pytest passed.
- Decision: keep the storage and search implementation, but mark real retrieval and timing unverified because pretrained weights were unavailable in this runtime.
