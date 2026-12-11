# Tile vs whole-image vs 94 nm inference (2026-12-01)

**Why.** Andreas Kist (DeepD3 author) recommended whole-image inference (`predictWholeImage`)
over tile-based inference (`predictInset`), which our whole pipeline used. The paper says the
`_94nm` models were trained on stacks resampled to 94 nm xy. The plain models were trained on a
mix of resolutions (23–124 nm/px), and the paper reports them as more robust across
resolutions. Our data is 145 nm/px in xy and 1 µm in z.

**Script.** `deepd3/inference/inference_modes.py`. All variants use DeepD3 32F with identical
cleaning and ROI settings: `cleanSpines` (dendrite > 0.7, 11 dilations), flood fill (peak 0.8,
δ 0.3), 0.1–8 µm³, 2–9 planes.

| Variant | Inference |
|---|---|
| tile_32F | `predictInset`, 128 px tiles / 96 px inset; each tile's z-column scaled to its own min–max |
| whole_32F | whole plane, scaled to the plane's min–max. Checked against DeepD3's `predictWholeImage` on a test crop: maximum difference 4e-5. |
| whole_32F_94nm | `DeepD3_32F_94nm.h5`; planes upsampled 145→94 nm (×1.54, bilinear), probabilities resampled back |

**Scoring.**
- Scored on your 389 spot-check samples (verdict y or n), weighted to each stack like
  `spot_check.py`. No new labels were needed.
- A labelled ROI counts as detected if the variant has an ROI voxel within 0.5 µm xy / 1 µm z.
- Recall is relative to the real spines found by tile 16F or tile 32F.
- **False kept** is the share of the labelled not-spines that the variant still detects
  (lower is better).
- Paired bootstrap: the same resampled samples are used for every variant.
- tile_32F reproduces the spot-check recall exactly (0.866), which confirms the scoring.

Precision of the new variants is not estimated. Their ROIs differ from the labelled tile ROIs
(splits, merges, new ROIs). A first version tried to estimate it from strata; an independent
code review showed that estimate was biased, so it was dropped.

## Results (3 scored stacks, pooled)

| Variant | ROIs | Near no tile ROI | Recall (95% CI) | Δ recall vs tile | False kept (95% CI) | Δ false kept vs tile |
|---|---|---|---|---|---|---|
| tile_32F | 8266 | – | 0.866 (0.84–0.89) | – | 0.744 (0.62–0.82) | – |
| whole_32F | 8320 | 8% | 0.847 (0.82–0.88) | −0.019 (−0.045 to +0.005) | 0.706 (0.56–0.79) | −0.038 (−0.10 to +0.01) |
| whole_32F_94nm | 5742 | 21% | 0.483 (0.37–0.60) | −0.38 (−0.49 to −0.27) | 0.352 (0.18–0.52) | −0.39 (−0.58 to −0.19) |

Per stack (recall / false kept):

| Stack | tile_32F | whole_32F | whole_32F_94nm |
|---|---|---|---|
| m34 d1 | 0.89 / 0.70 | 0.87 / 0.76 | 0.54 / 0.33 |
| m34 d3 | 0.83 / 0.78 | 0.83 / 0.68 | 0.41 / 0.37 |
| m38 d2 | 0.91 / 0.79 | 0.68 / 0.26 | 0.33 / 0.36 |

Labelled samples detected, by spot-check group:

| Group | tile_32F real / not | whole_32F real / not | 94 nm real / not |
|---|---|---|---|
| only_16F (76 real / 47 not) | 0 / 0 | 18 / 8 | 27 / 17 |
| only_32F (100 / 48) | 100 / 48 | 68 / 26 | 18 / 9 |
| both_32F (48 / 10) | 48 / 10 | 45 / 8 | 25 / 5 |
| both_16F (55 / 5) | 55 / 5 | 51 / 1 | 28 / 0 |

Peak spine probability inside the labelled real spines:
- tile and whole: median 0.96.
- 94 nm: median 0.61–0.69, and only 35–41% reach 0.8.

Even at a threshold of 0.4, only 61–71% of the real spines would be reached by the 94 nm model.
So its low recall is not just a threshold problem. Peak probability separates real spines from
not-spines poorly in every variant (weighted AUC 0.58 tile, 0.62 whole, 0.58 94 nm; differences
not significant), because all labelled ROIs already had high peaks.

## Conclusions

1. **94 nm model: not suitable for our data.** It assigns low probabilities to most real spines
   and loses about 40% recall. This matches the paper, where the mixed-resolution model is more
   robust. Upsampling our 145 nm data by 1.54× gives blurrier spines than the 94 nm training
   data.
2. **Whole-image vs tile 32F: no clear overall difference at the current settings.** Pooled,
   recall is −2 points and false kept −4 points, and both intervals include 0. It finds a
   *different* set of spines:
   - It loses about a third of the real spines only tile 32F found.
   - It gains about a quarter of the real spines only 16F found.
   - It drops many tile-only false detections.
3. **The sparse stack m38 d2 changes most** (recall 0.91→0.68, false kept 0.79→0.26).
   Whole-plane scaling depends on the brightest structure in each plane, so in a sparse stack
   dim spines end up with low contrast. Tile scaling did the opposite: it boosted noise in empty
   tiles.
4. **Built-in bias against whole_32F.** The labelled universe comes from tile ROIs, so the 8% of
   whole_32F ROIs near no tile ROI cannot help its recall here, although some may be real spines
   both tile models missed.

**Open question / next step.** Is whole_32F better overall? Answering that needs its own blinded
spot check: a random sample of whole_32F ROIs per stack, with the "new" ROIs oversampled. That
gives its precision directly, and its recall on spines the tile models missed. The thresholds
(peak, δ) and the filter were tuned on tile maps; if whole-image inference is adopted, they need
re-checking on whole-image maps.

## Files

- `results/inference_modes/modes_summary.csv`: per stack and pooled metrics, with intervals and
  differences.
- `results/inference_modes/modes_by_group.csv`: detections per spot-check group.
- `results/inference_modes/labels_<variant>_<stack>.npz`: ROI label images of the new variants.
- `results/inference_modes/run_log.txt`: run log.
- `predictions/modes/`: cached probability maps (about 2 GB per stack and variant), with a
  settings record.

## Update 2026-12-02: second spot check done

The blinded spot check of whole_32F ROIs was scored. See `results/spot_check_whole/SPOT_CHECK_WHOLE_LOG.md`.
- Precision: whole 0.817 vs tile 0.796 (difference −0.09 to +0.15).
- Recall: +0.033 once its real new ROIs are counted. This is fragile, and m38 is −0.13.
- 62% of the ROIs near no tile ROI are real.

Decision: keep tile 32F + spine filter. Whole-image inference is not shown to be better on our data.
