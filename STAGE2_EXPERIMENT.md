# Stage 2 experiment

Frozen baseline from commit db611b0a6bda497e0d560dae6b91d9db7938cead was run on all four videos before editing. Both contact sheets contain the first-ranked frame for each identical query. Visually inspect the sheets; scores are ranking signals, not probabilities, and cannot establish correctness.

## Before/after top-ranked evidence

| Query | Baseline (video, seconds, score) | Crops (video, seconds, score) |
|---|---|---|
| Q01 | V1 54.00, 0.2872 | V1 37.00, 0.2865 |
| Q02 | V2 18.00, 0.2936 | V2 18.00, 0.2908 |
| Q03 | V2 34.00, 0.2886 | V2 34.00, 0.2951 |
| Q04 | V1 11.00, 0.2635 | V1 11.00, 0.2717 |
| Q05 | V2 21.00, 0.2220 | V2 19.00, 0.2206 |
| Q06 | V1 57.00, 0.2188 | V1 54.00, 0.2425 |
| Q07 | V2 55.00, 0.2389 | V2 55.00, 0.2371 |
| Q08 | V4 20.00, 0.2535 | V4 38.00, 0.2681 |
| Q09 | V4 21.00, 0.2875 | V4 19.00, 0.2932 |
| Q10 | V3 0.00, 0.3076 | V3 4.00, 0.3124 |
| Q11 | V1 4.00, 0.2796 | V1 58.00, 0.2776 |
| Q12 | V3 7.00, 0.2816 | V3 7.00, 0.2946 |
| Q13 | V4 58.00, 0.2921 | V4 51.00, 0.2871 |

## Investigation

Q08 baseline returns V4 at 20 s, which shows a hallway table near lockers rather than the requested gym bleachers. In the V3 footage the gym table is a small region in a wide surveillance view. Hypothesis: full-frame image encoding emphasizes larger scene features, while generic table/drink context in V4 can dominate fine details. Before testing, the predicted effect was that overlapping crops would increase the visibility of the dispensers and improve selection of V3. The crop result instead returns V4 at 38 s: the hypothesis did not produce the desired correction. A more targeted detector or crop selection informed by scene context is a future experiment, not a verified improvement.

Earlier queries: Q01 changes from V1 54 s to V1 37 s, both showing the waiting room. Q02, Q03 and Q04 remain on their original frames. Q05 remains a clear miss: both selected frames contain the bus despite the query requesting a time after it is gone. Cropping alone cannot establish event order. Q06 and Q11 select different times; this experiment does not claim improvement without independently annotated action ground truth. Q07 remains at the same time; visibility of the small hydrant requires closer review.

## Cost and reproducibility

Machine: MacBook Air M1, CPU, Python 3.14, torch 2.9.1, transformers 4.57.1, OpenCV 5.0.0. OpenAI CLIP ViT-B/32 weights from the supplied local copy, repository revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268. Both runs sampled the same 240 frames at 1 second. The baseline index was 505,735 bytes and took 25.092 s; the five-view index was 2,471,839 bytes and took 40.027 s, including model load. Warm 13-query batch: baseline 55.036 ms, crops 56.008 ms (one observation each; includes text encoding and matrix scoring, excludes model loading). Baseline batch size was 16; crop run used 4 frames (20 views) per batch. These are not controlled repeated benchmarks or peak memory measurements.

Tests: `python -m pytest -q test_pipeline.py` passed two tests; a synthetic frame with a detail at the lower right verifies that the crop grid includes it. The test does not prove recognition of real objects. Original videos, model weights and local indexes are excluded from this repository.

## Agent log

- Instruction: inspect a baseline miss and test an approach for small objects.
- Check: after indexing four clips, compared Q08 and all earlier queries in side-by-side contact sheets and measured index costs.
- Decision: retain the crop experiment with explicit limitations: Q08 did not improve and Q05 still needs temporal reasoning. Do not claim accuracy gains from this small sample.
