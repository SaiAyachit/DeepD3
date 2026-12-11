# Whole-image vs tile inference: second spot check (scored 2026-12-02)

**Why.** Andreas Kist (DeepD3 author) recommended whole-image inference (`predictWholeImage`).
On the first spot-check labels (`results/inference_modes/MODES_LOG.md`), whole 32F had about the
same recall as tile 32F (0.847 vs 0.866). Its precision was unknown, and so was whether the 8% of
its ROIs that lie near no tile ROI are real spines.

**Design.** `deepd3/inference/spot_check_whole.py`. Per scored stack, 60 blinded crops, shuffled:

| Group | n | Pool (m34 d1 / m34 d3 / m38 d2) |
|---|---|---|
| whole_near: whole-32F ROI near a tile 16F/32F ROI (0.5 µm xy / 1 µm z) | 30 | 4448 / 3065 / 145 |
| whole_new: whole-32F ROI near no tile ROI | 20 | 394 / 244 / 24 |
| tile_control: tile-32F ROI | 10 | 4697 / 3360 / 209 |

- Same cleaning and ROI settings as the pipeline: peak 0.8, δ 0.3, 0.1–8 µm³, 2–9 planes.
- 180 crops scored: 132 y, 42 n, 6 ? (the ? verdicts are excluded).

**Estimates.**
- **Whole-32F precision:** stratified, near + new weighted by pool sizes.
- **Tile-32F precision:** from the first spot check, which has many more samples. The 10
  controls per stack only check scorer consistency.
- **Relative recall:** the universe is the real spines found by tile 16F or 32F (first spot
  check) plus the real whole_new ROIs.
- **Intervals:** bootstrap 95%, resampling both spot checks within their groups.
- **Check:** tile precision and old-universe recall reproduce the earlier results exactly
  (0.796 and 0.866).

## Results

Fraction real per sampled group:

| Stack | whole_near | whole_new | tile_control | First spot check, tile 32F |
|---|---|---|---|---|
| m34 d1 | 27/29 (0.93) | 13/19 (0.68) | 6/10 | 0.84 |
| m34 d3 | 20/29 (0.69) | 9/18 (0.50) | 7/10 | 0.73 |
| m38 d2 | 28/30 (0.93) | 14/20 (0.70) | 8/9 | 0.77 |

Pooled over the stacks (weighted by ROI counts):

| | Whole 32F | Tile 32F | Difference | Tile 32F + filter (held out) |
|---|---|---|---|---|
| Precision | 0.817 (0.73–0.89) | 0.796 (0.70–0.88) | +0.02 (−0.09 to +0.15) | 0.879 |
| Recall, old universe | 0.847 (0.81–0.88) | 0.866 (0.84–0.89) | −0.02 | 0.840 |
| Recall, universe incl. whole_new | 0.855 (0.82–0.88) | 0.822 (0.80–0.85) | +0.033 (+0.006 to +0.059) | ≈0.80 |
| Real spines, whole / tile | 1.03 (0.90–1.21) | | | |
| Fraction of whole_new ROIs that are real | 0.62 (0.46–0.76) | | | |

Per stack (precision whole / tile; recall whole / tile, universe incl. whole_new):

| Stack | Precision | Recall |
|---|---|---|
| m34 d1 | 0.91 / 0.84 | 0.87 / 0.84 |
| m34 d3 | 0.68 / 0.73 | 0.84 / 0.80 |
| m38 d2 | 0.90 / 0.77 | 0.70 / 0.83 (diff −0.13, −0.27 to −0.01) |

Splits (y verdicts with the note "split"): whole 14/111 (13%), tile 34/169 (20%), Fisher p = 0.11.
This hints that whole-image inference fragments spines less often; it is not significant.

## Independent review (3 reviewers: statistics, code, interpretation; each finding checked by a separate agent)

- **Code:** no bugs found. All numbers reproduce. The first-detection cache now invalidates
  itself when the sheet or the labels change.
- **Recall gain is fragile.** It comes entirely from real whole_new ROIs. On the spines tile
  already found, whole is slightly behind (−0.02).
  - Two whole_new "y, split" samples in m34 d1 weigh about 41 ROIs. They lie 1.6–1.8 µm from a
    tile-16F ROI, so they may be fragments of spines already counted.
  - Removing them: diff +0.028 (≈0.00 to +0.054).
  - Read as "about equal or slightly better", not a clear gain.
- **Precision difference not resolved.**
  - The interval spans ±0.1. Detecting 5 points would need about 1000 scored ROIs per method;
    a paired design would need fewer.
  - Comparing across sessions is a caveat. Today's tile controls came out at 0.65 vs 0.80. That
    is mostly m34 d1 (6/10, P = 0.06); unweighted it is 21/29 vs 22.7 expected (P = 0.29), and
    the 3 ROIs scored in both sessions got the same verdict.
  - Any drift would have been stricter today, which biases against whole.
- **Whole-image sensitivity depends on stack brightness and density.**
  - m38 is dim and sparse: median plane maximum 12.9k vs about 65k (saturated) in m34.
  - Spines that whole missed are dimmer and smaller in every stack. Per-plane min–max scaling
    to a few bright outliers compresses dim spines.
  - For a longitudinal comparison this is a confound: detection sensitivity would change with
    each day's imaging brightness.
- **The fair baseline is the pipeline we use: tile 32F + spine filter.**
  - It has higher precision (0.879 vs 0.817; not significant) at matching old-universe recall
    (0.840 vs 0.847).
  - The filter cannot be reused on whole ROIs: its features include tile spine probabilities.
- **Untested:** whether whole and tile give the same spine size and brightness.

## Conclusion

Whole-image inference is **not shown to be better** for our data at the current settings.
- On the dense m34 stacks it is about equal: slightly higher recall, precision within noise.
- On the dim m38 stack it loses 13 points of recall.
- It finds some real spines the tile models miss (about 62% of its "new" ROIs).
- It may split spines less often.

**Decision: keep tile 32F + spine filter, fixed across all days**, as the primary pipeline.
Andreas Kist's general recommendation does not hold clearly for 145 nm, 1 µm-z in-vivo stacks
with very different brightness between animals. That is worth telling him.

Whole-image inference would only be worth revisiting if:
1. thresholds (peak, δ) were re-tuned and the filter retrained on whole maps; or
2. plane normalisation were made robust, e.g. percentile instead of min–max scaling, which
   would address the m38 problem.

Either needs new scoring.

## Files

- `whole_scores.csv`: per-group fractions; per-stack and pooled estimates with intervals.
- `score_log.txt`: output of `--score`.
- `first_detections_<stack>.csv`: whether tile / whole 32F detects each first-spot-check sample.
- Review transcripts: the session's workflow `wf_0267b84b-61a`.
