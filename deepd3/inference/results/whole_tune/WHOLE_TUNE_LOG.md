# Whole-image inference: retuned settings, retrained filter, and DeepD3's cleanup (2026-12-02)

**Questions.**
1. With settings and the spine filter retuned for whole-image maps (instead of borrowed from the
   tile pipeline), is whole-image inference better?
2. Does DeepD3's own cleanup (`batch.py`: `cleanDendrite3D`, then `cleanSpines`) on whole-image
   maps do as well as our filter?

**Script.** `deepd3/inference/whole_tune.py`. Steps: `infer`, `sweep`, `filter`, `fixed`. The
script's docstring has the full method.

## Method in short

- **Inference.** DeepD3 32F on the whole plane, with 3 per-plane normalisations:
  - minmax: DeepD3's own.
  - p99.99 and p99.9: percentile scaling, so that a few bright pixels don't set the scale.
  - The minmax maps reproduce the earlier whole-image maps: maximum difference 0.0002.
- **Cleaning.** cleanSpines at dendrite > 0.7 / 0.5 / 0.3, or none; or DeepD3's batch.py cleanup
  (`dend3d0.7`).
  - batch.py cleanup: `cleanDendrite3D` deletes dendrite pieces under 100 voxels, then
    `cleanSpines` runs on the cleaned dendrite.
  - On real maps, our implementation is bit-identical to DeepD3's own two methods.
- **ROI settings.** Peak 0.5–0.9 × δ 0.1–0.4. Size limits 0.1–8 µm³ and 2–9 planes are unchanged.
  - The sweep covered 300 whole-image settings per stack, plus tile 32F.
- **Labels.** Both blinded spot checks, scored by location, so any setting can be scored:
  - A sample counts as detected if an ROI lies within 0.5 µm xy / 1 µm z of it.
  - Estimates use a frame that covers every candidate location once: the first check's
    only_16F, only_32F and both_32F groups, plus the second check's whole_new group.
  - Each sample is weighted by its group size.
- **Metrics.**
  - Recall.
  - Precision proxy, per location.
  - A conservative precision bound that counts ROIs near no labelled location as false.
  - ROIs per real spine, which measures splitting.
- **Filter.** The spine_filter.py features and random forest, retrained on each setting's ROIs.
  Every labelled sample labels the ROI it overlaps most. Tile 32F went through the identical
  retraining path, so the comparison is fair.
- **Independent reviews.** Two code reviews ran before the long steps. Fixes made before any
  results:
  - The shortlist was leaking into the nested estimate.
  - Splitting was invisible.
  - The labelled universe didn't cover every ROI.
  - m38 carried only about 3% of the weight.
  - The tile and whole filters were not trained the same way.
  - The bootstrap ignored selection.
  - Two crash paths.
  - Cache validation.

## Results

### 1. The settings sweep (unfiltered)

- **Low peak thresholds raise recall by splitting.** Peak 0.5 reaches recall 0.92–0.95 with
  2–10 ROIs per real spine. That would inflate spine counts, so a split guard excludes those
  settings: at most tile 32F's ROIs per spine + 0.05.
- **Within the guard, whole-image settings land in the same place as tile 32F.** Recall is
  0.80–0.87 and the precision proxy 0.78–0.81.
- **Percentile normalisation puts more ROIs where no label is.** With p99.99 or p99.9, 14–30% of
  ROIs lie near no labelled location. Their precision there is unknown, and the conservative
  bound for m38 drops to 0.63.

### 2. Retuning by search does not validate with 3 stacks

The nested choice of setting + filter was made on 2 stacks and tested on the third. It was
unstable.
- For m34 d3 it picked peak 0.9 / δ 0.1, and recall on that stack fell to 0.50.
- Pooled, held out: recall 0.63, F1 0.72. That is worse than every fixed pipeline below.

Plain leave-one-stack-out also gives the best candidates: F1 0.852 for minmax, dend0.5, peak 0.7,
δ 0.3. That figure is optimistic, because the candidates were shortlisted on all stacks, and it
is no better than the untuned baseline (0.847). **Retuning the settings brings no gain we can
show.**

### 3. Fixed settings, no search: the honest comparison (`fixed_comparison.csv`, `fixed_pairs.csv`)

Every pipeline uses settings fixed in advance. Filters are trained on the other two stacks with
retain 0.95. Pooled held-out values, 95% bootstrap intervals:

| Pipeline | Recall | Precision proxy | F1 | ROIs |
|---|---|---|---|---|
| tile 32F | 0.822 (0.80–0.85) | 0.796 (0.70–0.88) | 0.809 | 8266 |
| **tile 32F + our filter (deployed)** | 0.797 (0.77–0.83) | **0.879** (0.79–0.95) | 0.836 | 6772 |
| tile 32F + our filter (retrained like whole) | 0.802 | 0.856 | 0.828 | 7168 |
| whole 32F (our cleaning) | 0.855 (0.83–0.88) | 0.787 (0.69–0.86) | 0.819 | 8320 |
| whole 32F + DeepD3 cleanup (batch.py) | 0.833 (0.80–0.86) | 0.790 (0.69–0.87) | 0.811 | 7891 |
| **whole 32F + our filter** | **0.841** (0.81–0.87) | 0.854 (0.76–0.93) | **0.847** | 7318 |
| whole 32F + DeepD3 cleanup + our filter | 0.808 | 0.847 | 0.827 | 7019 |

Paired differences (95% intervals):

| Comparison | Recall | Precision | F1 |
|---|---|---|---|
| **whole + our filter − whole + DeepD3 cleanup** | +0.007 (−0.01 to +0.02) | **+0.063 (+0.03 to +0.11)** | **+0.036 (+0.02 to +0.06)** |
| whole + DeepD3 cleanup − whole, our cleaning | **−0.022 (−0.04 to −0.01)** | +0.004 (−0.00 to +0.01) | −0.008 |
| whole + cleanup + filter − whole + filter | **−0.032 (−0.05 to −0.02)** | −0.006 | **−0.020 (−0.03 to −0.01)** |
| whole + our filter − tile + our filter (deployed) | **+0.043 (+0.02 to +0.07)** | −0.025 (−0.08 to +0.01) | +0.011 (−0.02 to +0.03) |
| whole + our filter − tile + filter (retrained the same way) | **+0.038 (+0.01 to +0.07)** | −0.003 | **+0.019 (+0.00 to +0.04)** |

Per stack, whole + our filter vs tile + our filter (deployed), recall / precision proxy:

| Stack | whole + our filter | tile + our filter (deployed) |
|---|---|---|
| m34 d1 | 0.86 / 0.89 | 0.80 / 0.94 |
| m34 d3 | 0.82 / 0.80 | 0.79 / 0.80 |
| m38 d2 | **0.64** / 0.94 | 0.78 / 0.82 |

## Conclusions

1. **DeepD3's cleanup (batch.py) does not replace our filter on whole-image maps either.**
   - Our filter beats it: precision +6 points at the same recall, F1 +0.036, interval above 0.
   - The cleanup itself only removes real spines: recall −2 points, precision unchanged.
   - Before our filter it costs another 3 points of recall.
   - This matches the tile result (`results/batch_32F/COMPARISON_LOG.md`).
2. **Retuning settings by search cannot be validated with 3 scored stacks.** The selection is
   noisy enough to choose badly, and the best candidates do not beat the untuned settings.
3. **Whole-image + our filter ≈ tile + our filter overall, with a trade-off.**
   - Recall is about 4 points higher (significant), precision about 2.5 points lower than the
     deployed filter, and F1 is equal within noise.
   - On the dim, sparse m38 it loses 14 points of recall. This is the stack-brightness
     dependence again, which is a confound for comparisons across days.
4. **Recommendation:** keep tile 32F + our filter for now. Whole-image + our filter (minmax,
   cleaning at dendrite 0.7, peak 0.8, δ 0.3, filter retrained on whole maps) is a reasonable
   alternative if recall matters more, but not on dim stacks like m38.
5. **What would decide it:** scoring m34 day6 and m38 d4 (more stacks, and a second dim stack),
   and checking whether spine size and brightness agree between the two pipelines.

## Caveats

- The precision proxy counts locations, not ROIs. ROIs per real spine (1.01–1.06 for every
  pipeline above) is reported separately.
- The whole_new labels come from the second scoring session (possible scorer drift; see
  `results/spot_check_whole/SPOT_CHECK_WHOLE_LOG.md`).
- The intervals hold the trained forests fixed.
- The normalisation and cleaning options were added after seeing the m38 result.

## Files (`results/whole_tune/`)

- **Sweep:** `sweep.csv`, `sweep_summary.csv`.
- **Filter and selection:** `candidates_loso.csv`, `nested.csv`, `comparison.csv`,
  `comparison_pairs.csv`.
- **Fixed-settings comparison:** `fixed_comparison.csv`, `fixed_pairs.csv`.
- **Figure:** `whole_tune.png`.
- **Logs:** `*_log.txt`.
- **Features and cached sample assignments:** `features/`.
- **Probability maps:** `predictions/whole_tune/`, float16 uncleaned dendrite and spine maps for
  3 normalisations × 3 stacks, about 9 GB.
