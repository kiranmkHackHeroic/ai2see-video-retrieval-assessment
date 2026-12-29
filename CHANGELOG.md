# Changelog

## Stage 4 experiment
- Added a simple same-video before/after scoring heuristic and bounded text embedding cache.
- Benchmarked cached and uncached individual searches on the same 24 queries, and recorded temporal failures and reproducible outputs.

## Stage 3 experiment
- Saved Stage 2 rankings for all 20 queries, added a configurable rejection threshold, tested it and documented provisional calibration and held-out outcomes.

## Stage 2 experiment
- Ran the frozen Stage 1 pipeline on the four clips and saved its 13 results and contact sheet before editing.
- Added four overlapping crops per frame, combined with full-frame scores, and preserved baseline index compatibility.
- Saved the comparison and crop results, documented observed misses and costs, and added a crop coverage test.

## Stage 1
- Added the initial CLIP frame index, search, contact sheet generator, and a synthetic pipeline test.
- Submitted a partial checkpoint before pretrained weights became available.
