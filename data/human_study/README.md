# Human preference study (anonymised release)

55 Prolific participants, each with 180 scored pairwise judgments over 120 PARA images (9,900 responses, 9,072 decisive,
828 Tie/Unsure). Participants are identified only by an arbitrary index 0–54; no Prolific IDs or timestamps are included.
Practice, instructed-check and side-swapped repeat trials are excluded (Supp. S4.1).

| File | Content |
|---|---|
| `study_labels.csv` | `rater, pair, item_a, item_b, outcome, y, tie, side, arm` — canonical pair (`item_a < item_b`); **`y` is 0 for ties in this export** |
| `label_row_details.csv` | same row order: `source_item_i, source_item_j, source_label (i/j/tie), source_y (1/0/.5), source_side (±1), response_time_ms` — use this for fitting |
| `item_index.csv` | item index → original PARA image file name |
| `clip_pca16_features.csv` | 120 × 16 CLIP-PCA features (`z0…z15`) |
| `reliability_weights.csv` | per-rater reliability diagnostics and effective weight `w_n` for each outer-training fold (see main README) |

`arm` records which live acquisition arm collected the response (Bayesian-CJ, deployed Mixed-Effects HodgeRank, ODySE);
all estimators in the paper are fit on the pooled responses and ignore the arm.
