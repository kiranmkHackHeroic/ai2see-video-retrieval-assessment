# Stage 3 — rejection experiment

## Method and calibration

The Stage 2 snapshot was run on all 20 queries before editing, and its outputs and best-frame contact sheet are stored as stage3_baseline_answers.json and stage3_baseline_contact.jpg. It always returns FOUND. Stage 3 retains the same ranking and returns NOT_FOUND when the best multi-view score is strictly less than 0.25; otherwise it returns the same best frame. `--min-score` permits changing this cutoff. Scores are not calibrated probabilities.

The calibration subset was Q02 and Q03 (positive: their returned frames visibly contain the bus and cyclist), plus Q16 and Q20 (provisional negatives: a yellow school bus and red bicycle beside the indoor pink bench were not seen in sampled views). Scores: Q02 0.290825, Q03 0.295065, Q16 0.267338, Q20 0.242450. The round 0.25 cutoff was chosen to reject Q20 while retaining both positives; it accepts Q16, so it gets 3 of 4 provisional presence decisions right on calibration. It is deliberately simple and chosen on only four examples, not a statistically reliable classifier.

Held-out presence checks: Q01, Q04, Q05, Q06, Q15, Q17 are provisionally positive; Q14 and Q18 are provisionally negative. Q05 has a pedestrian after the bus and bicycle in sampled V2 images; Q06 has a camouflage backpack on a black bench; Q15 has a sign near the wall in V1; Q17 has a light handbag next to a seated person. The new rule accepts 4/6 positives (Q01, Q04, Q15, Q17) and rejects 0/2 negatives (Q14, Q18). Q05 and Q06 are genuine matches lost. **Acceptance does not imply correct localization:** Q15 still selects the hallway, and the Stage 2 Q05 frame incorrectly shows the bus. The other queries are not treated as independent labeled test examples; their detailed attributes/actions need closer review. Absence labels are provisional, based on sampled five-second overview frames and retrieved full-size evidence, not exhaustive frame-by-frame annotation.

## All query outcomes

| Query | Stage 2 top frame | Top score | Stage 3 | Review |
|---|---|---:|---|---|
| Q01 | V1 37.00s | 0.286474 | FOUND | held-out positive retained |
| Q02 | V2 18.00s | 0.290825 | FOUND | calibration positive retained |
| Q03 | V2 34.00s | 0.295065 | FOUND | calibration positive retained |
| Q04 | V1 11.00s | 0.271716 | FOUND | held-out positive retained |
| Q05 | V2 19.00s | 0.220599 | NOT_FOUND | held-out positive lost; baseline frame also wrong |
| Q06 | V1 54.00s | 0.242497 | NOT_FOUND | held-out positive lost |
| Q07 | V2 55.00s | 0.237141 | NOT_FOUND | rejected; presence unverified |
| Q08 | V4 38.00s | 0.268120 | FOUND | retained; baseline frame wrong scene |
| Q09 | V4 19.00s | 0.293247 | FOUND | retained; detail unverified |
| Q10 | V3 4.00s | 0.312378 | FOUND | retained; action/location needs review |
| Q11 | V1 58.00s | 0.277607 | FOUND | retained; attributes need review |
| Q12 | V3 7.00s | 0.294553 | FOUND | retained; action needs review |
| Q13 | V4 51.00s | 0.287071 | FOUND | retained; action needs review |
| Q14 | V3 46.00s | 0.277747 | FOUND | held-out provisional negative accepted |
| Q15 | V4 27.00s | 0.258162 | FOUND | held-out positive accepted; wrong scene |
| Q16 | V2 39.00s | 0.267338 | FOUND | calibration provisional negative accepted |
| Q17 | V1 39.00s | 0.265700 | FOUND | held-out positive retained |
| Q18 | V4 56.00s | 0.295398 | FOUND | held-out provisional negative accepted |
| Q19 | V4 10.00s | 0.244050 | NOT_FOUND | rejected; interaction and sunglasses unverified |
| Q20 | V1 11.00s | 0.242450 | NOT_FOUND | calibration provisional negative rejected |

## Interpretation and next steps

The single rejection of Q20 does not prove robustness. Near-miss Q16 and held-out Q14/Q18 have higher scores than some real queries; visual similarity is insufficient for compositional validation or exhaustive absence claims. The threshold also loses genuine low-scoring evidence. A separate, representative calibration dataset and independent held-out labels are needed before deployment. A stronger object-attribute verifier could be evaluated as a separate experiment; no such model is claimed here.

## Agent log

- Instruction: compare rejection against the frozen Stage 2 system on all 20 queries.
- Check: reviewed retrieved frames and sampled all four clips at five-second intervals; compared the stored outputs and ran three automated tests including the threshold boundary.
- Decision: use and disclose a simple configurable threshold, record its false positives and false negatives, and mark incomplete absence labels as provisional.
