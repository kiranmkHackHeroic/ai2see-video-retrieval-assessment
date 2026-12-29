# Semantic video retrieval

A reproducible baseline and Stage 2–4 experiments for searching locally supplied videos with natural language. The original clips and model weights are not committed. Dataset credits are in CREDIT.txt and CREDIT_STAGE2.txt.

## Setup

Install Python 3 and dependencies: `python -m pip install -r requirements.txt`. The first model load needs access to Hugging Face for `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. If the model files already exist locally, add `--model /path/to/model` to the index command; the path is stored in the index and must remain accessible during search. Supply your own video directory and queries JSON.

```sh
python main.py index --videos videos --out index
python main.py search --index index --queries stage4_queries.json --out answers.json
python contact_sheet.py --videos videos --answers answers.json --out contact_sheet.jpg
python -m pytest -q test_pipeline.py
```

Input is a JSON list of objects with `id` and `text`; output has one ranked frame per query. Video IDs come from file stems. Results are saved separately from the on-disk index. The default interval is one second, adjustable via `--interval`, with `--batch-size` controlling frames per inference batch. The index and search work in separate processes. Timestamps are frame number / reported FPS, which can be inaccurate for variable-frame-rate video.

Stage 2 encodes one full frame and four overlapping crops. Ranking is `0.5 * cosine(full, text) + 0.5 * max(cosine(crop, text))`; the score is not a calibrated probability. Cropping can surface detail but cannot guarantee object identity, relationships or event order. Stage 4 supports simple English before/after clause splitting and uses best matching context from the same video on the required side of the target time. This is a heuristic, not event tracking; it cannot reliably handle negation, direction, identity or causal relationships. Stage 3 returns NOT_FOUND when the best score is below a configurable threshold (default 0.25); it still accepts some absent near-matches and rejects some real matches. See [STAGE3_EXPERIMENT.md](STAGE3_EXPERIMENT.md). See [STAGE2_EXPERIMENT.md](STAGE2_EXPERIMENT.md) for measured comparison, failure analysis and costs. Both best-frame contact sheets and both answer sets are included. `baseline_main.py` preserves the submitted Stage 1 pipeline. To reproduce it, substitute that filename in the index and search commands and use a fresh index directory.

See [STAGE4_REPORT.md](STAGE4_REPORT.md) for timing, temporal failure analysis, benchmark commands, and limitations. `stage3_main.py` preserves the Stage 3 implementation. The bounded LRU embedding cache exists in a single Python process; independent CLI invocations reload the model and do not share it.
