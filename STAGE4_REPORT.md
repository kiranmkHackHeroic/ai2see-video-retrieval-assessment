# Stage 4 — temporal search and repeated-query cost

## Method and outputs

`answers.json` contains all 24 public queries. `stage4_baseline_answers.json` preserves the Stage 3 outputs before the temporal change. The original two-command interface remains in `README.md`. Search recognizes common English `before`/`after` forms, separates target and context clauses, and scores the target alongside the highest-scoring context frame in the same video strictly earlier/later as required. The returned timestamp is the target, not the context. This is a text-matching heuristic; it does not track people, reliably identify actions, infer negation or guarantee that the selected frames actually contain either event. The previously calibrated 0.25 threshold is retained and remains weak; more general grammar is unsupported.

## Measured bottleneck and trade-off

The optimization caches up to 256 normalized text embeddings using LRU replacement. Baseline and optimized timings below use the same Stage 4 search engine and index, same CPU, all 24 queries, same 1-second sampling and five views per frame, same threshold and temporal heuristic. The only changed variable is cache capacity 0 versus 256. `benchmark.py` warms up once on the full list, measures each query individually over three additional full passes (72 measurements per method), and checks that outputs are identical. Timings include text feature extraction on misses, similarity scoring, and temporal scoring; there is no separate visual verifier. Cached results are only for repeated exact text strings within the same process. New queries remain model-bound; repeated separate CLI processes do not share a cache.

| Measurement | No embedding cache | LRU cache |
|---|---:|---:|
| Warm median, per query | 17.368 ms | 0.126 ms |
| Warm p95, per query | 36.077 ms | 1.566 ms |
| Model/index load plus first query, existing Python process | 0.870 s | 0.537 s |

Cold figures above are single sequential observations, include model loading and first query but exclude Python interpreter startup, and the second benefits from OS file cache. A separate fresh CLI process for the first public query took 5.800 s wall-clock including Python startup and imports; OS disk caches were already warm. No claim is made for fully cold disk or general traffic. Each embedding is 512 float32 values (~2 KiB); at most ~512 KiB of vector payload for 256 entries, plus Python overhead. Cached and uncached results were exactly equal for the public list, so this optimization introduced no observed evidence change; the small cache's eviction rate on real usage is unknown.

The shared five-view index held 240 sampled frames, built in 40.027 s including model load, and occupied 2,471,839 bytes. This is the Stage 2 index reused unchanged; machine was a MacBook Air M1, CPU, Python 3.14, torch 2.9.1, transformers 4.57.1 and OpenCV 5.0.0. Reproduce the query benchmark with `python benchmark.py --index index --queries stage4_queries.json --out benchmark_results.json` after indexing the same videos. Saved measurements are in `stage4_benchmark.json`.

## Timestamped failure analysis

- **Q22:** The output is NOT_FOUND, although V2 at 18 s visibly shows the white bus crossing near the orange lift and a cyclist appears around 34 s. The hard rejection threshold and imperfect clause embeddings suppress a plausible positive; the heuristic should not be interpreted as proof of absence.
- **Q15:** The system returns V4 at 27 s, a hallway snack table, although a freestanding sign is visible beside the pale waiting-room wall in V1 at 57 s. The scene and small-object details are not reliably checked by the CLIP score.
- **Q24:** V3 at 53 s has a dark-clothed person on the gym floor and a person in light blue near the table. The frame alone cannot prove the specified arrival order or direction; no stronger claim is made. Negative near-matches Q14, Q16 and Q18 also remain accepted.

## Verification and AI log

Four automated tests pass, including threshold boundary and strict same-video temporal ordering; these test mechanics, not visual understanding. Agent suggestion: add overlapping crops for small objects. Accepted as an experiment but not as a demonstrated fix: Q08 still matched the wrong hallway, as documented in `STAGE2_EXPERIMENT.md`. Another suggestion was a simple threshold; retained as a clearly documented partial baseline despite held-out false positives and lost positives. Model weights, original footage and credentials are excluded from the repository.
