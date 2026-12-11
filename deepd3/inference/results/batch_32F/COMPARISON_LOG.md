# DeepD3 batch.py vs our pipeline + spine filter (2026-11-30)

**Question.** DeepD3 ships its own command-line pipeline, `batch.py`. Unlike our pipeline, it
runs `cleanDendrite3D`, which removes dendrite pieces under 100 voxels before spine cleaning.
Does that label-free cleaning remove the same false spines that our trained spine filter
(`spine_filter.py`) rejects? Could it replace the filter or add to it?

**Answer.** No. Of the labelled spines that `batch.py` removes, half are real (12 real, 12 not).
It loses recall without raising precision. Run before the filter, it adds nothing to the
filter's precision and costs another 2 points of recall. Keep our pipeline (no
`cleanDendrite3D`) plus the filter.

## 1. Making batch.py run on our data

The original `deepd3/inference/batch.py` could not run on our stacks. Fixes:

| Problem | Effect | Fix |
|---|---|---|
| `cleanDendrite3D` result discarded; then `S.prediction[...,0] = d` with `d` undefined | `NameError` on the default options (`--clean_dendrite_3d` is always on) | `d = S.cleanDendrite3D(...)` |
| `args.method` (the option is `--roi_method`) | `AttributeError` when building 3D ROIs | `args.roi_method` |
| No voxel size passed to `Stack` / `ROI3D_Creator` | defaults xy 0.094 µm, z 0.5 µm, so the 10 µm distance-to-seed limit is wrong for our 0.145 / 1 µm data | new `--xy`, `--z` options, passed as `dimensions` |
| `args.max_dendrite_displacement` undefined | crash with `--build_rois_2d --clean_rois` | new option (default 30 px, as in the GUI) |
| `--clean_dendrite_3d`, `--clean_spines` always True | cannot be switched off | `--no-...` switches (`BooleanOptionalAction`) |
| `--dendrite_dilation` typed float | it is an iteration count | `int` |
| `--watershed` ignored for 3D | silently unused | passed to `create()` |

Added: `--output_dir`, and `--save_tiff` (8-bit dendrite and spine probabilities plus the
uint16 ROI label map, for Fiji).

An independent code review of these changes found two bugs in `deepd3/core/analysis.py`. The
fixed default path reaches them, because `cleanDendrite3D` now actually runs:

| Bug | Effect | Fix |
|---|---|---|
| `getROIsizes`: `np.zeros(np.max(labels), dtype=uint16)` | (a) the highest label is written one past the end of the array (numba does not bounds-check), so it is never size-filtered and memory is corrupted; (b) counts wrap at 65,535, so a long dendrite of e.g. 65,600 voxels is counted as 64 and deleted, and `cleanSpines` then deletes every spine along it | `np.zeros(max+1, dtype=int64)` |
| `cleanLabels`: `(rois_to_delete == l).sum()` for every voxel | O(voxels × deleted labels); very slow with thousands of dendrite fragments | boolean lookup table |

Both fixes were checked against `np.bincount` and against the old `cleanLabels` (identical
output on 1,159 labels). Our existing pipeline also calls `cleanLabels`, so its results do not
change.

The review also confirmed, but we did not change:
- the GUI cleans dendrites differently from `batch.py` (3 closing iterations first, dilation 21
  instead of 11);
- `--watershed` with 3D ignores the voxel size;
- 2D `clean()` gives every kept ROI label 1;
- `--average` needs about 25 GB of RAM for a 250×1024×1024 stack.

## 2. Run

```
python -m deepd3.inference.batch <stack> deepd3/inference/pretrained_models/DeepD3_32F.h5 \
  --xy 0.145 --z 1 --build_rois_3d --roi_peakThreshold 0.8 --roi_seedDelta 0.3 \
  --roi_areaThreshold 0.25 --roi_distanceToSeed 10 --min_roi_size 5 --max_roi_size 380 \
  --min_planes 2 --save_tiff --output_dir deepd3/inference/results/batch_32F
```

- 5–380 voxels ≈ 0.1–8 µm³ (1 voxel = 0.021 µm³).
- `batch.py` has no maximum-planes rule; ours keeps 2–9 planes.
- About 4 minutes per stack on an Apple M4.
- The network output is identical to our cached 32F predictions (maximum absolute
  difference 0.0 on m34 d1), so every difference below comes from the cleaning and ROI steps.
- 3D dendrite cleaning removed 1.2% of dendrite voxels above 0.7 and 5% of spine voxels
  above 0.8 (m34 d1).

## 3. Comparison (`compare_batch.py`)

Every 32F ROI of our pipeline was matched to `batch.py`'s ROI map by voxel overlap:
- **same:** identical voxels;
- **changed:** overlaps, but the flood fill changed;
- **removed:** no overlap.

Labelled spines were scored with the spot-check verdicts and weights, exactly as in
`spine_filter.py evaluate`. That gives precision and relative recall (real spines found by
32F or 16F), with 95% bootstrap intervals.

- `batch.py` is untrained, so it is scored on all labels.
- The filter is scored **held out**: retrained on the other scored stacks, as in
  `evaluate`. Its numbers reproduce `filter_loso.csv` exactly.
- The final filter's `keep` column is not used on labelled rows, because it was trained on
  them; that gave an inflated 0.94 in a first pass.

### Counts

| Stack | Ours 32F | batch.py | Same | Changed | Removed by batch.py | …also rejected by filter | Filter rejects overall | batch.py only (>9 planes) |
|---|---|---|---|---|---|---|---|---|
| m34 d1 | 4697 | 4521 | 4244 | 224 | 229 (4.9%) | 102 (45%) | 16% | 49 (33) |
| m34 d3 | 3360 | 3169 | 2974 | 154 | 232 (6.9%) | 98 (42%) | 16% | 40 (31) |
| m34 day6 | 4038 | 3793 | 3558 | 208 | 272 (6.7%) | 119 (44%) | 14% | 23 (18) |
| m38 d2 | 209 | 192 | 182 | 10 | 17 (8.1%) | 6 (35%) | 14% | 0 |
| m38 d4 | 184 | 162 | 157 | 5 | 22 (12%) | 10 (45%) | 12% | 0 |

The spines `batch.py` removes are enriched for the filter's rejects: 42–45% of them are
rejected, against a base rate of 12–16%. Their mean `p_real` is 0.51, against 0.78 for the
rest. But more than half are spines the filter keeps.

Most `batch.py`-only ROIs span more than 9 planes, which our plane rule removes.

### Accuracy on the spot-check labels (3 scored stacks)

| Method | m34 d1 P / R | m34 d3 P / R | m38 d2 P / R | **Pooled P / R** |
|---|---|---|---|---|
| 32F unfiltered | 0.84 / 0.89 | 0.73 / 0.83 | 0.77 / 0.91 | **0.80 / 0.87** |
| batch.py (3D dendrite cleaning) | 0.84 / 0.86 | 0.75 / 0.82 | 0.79 / 0.85 | **0.80 / 0.84** |
| our filter (held out) | 0.94 / 0.85 | 0.80 / 0.83 | 0.82 / 0.86 | **0.88 / 0.84** |
| batch.py then filter (held out) | 0.94 / 0.82 | 0.80 / 0.81 | 0.83 / 0.81 | **0.88 / 0.82** |
| 16F (reference) | 0.89 / 0.80 | 0.88 / 0.83 | 0.80 / 0.76 | 0.88 / 0.81 |

- **Labelled spines removed by `batch.py`:** 12 real and 12 not.
  - m34 d1: 6 real, 0 not.
  - m34 d3: 2 real, 5 not.
  - m38 d2: 4 real, 7 not.
- The held-out filter would also have rejected 11 of these 24.

Per-stack 95% intervals are in `compare/compare_metrics.csv` (for example, `batch.py` precision
on m34 d3 is 0.61–0.87). Only 24 labelled spines were removed, so the comparison of `batch.py`
with unfiltered 32F rests on few samples.

### Conclusions

1. **`cleanDendrite3D` on its own** costs about 2.5 points of recall for no measurable gain
   in precision. Small dendrite fragments do flag doubtful detections, but half of the spines
   next to them are real, for example spines on dendrites that are faint or cut by the field
   of view.
2. **On top of the filter** it adds nothing. The filter already uses the size of the attached
   dendrite piece (`dend_comp_um3`) as one graded feature among many, instead of a hard
   100-voxel cut.
3. **Decision:** keep our pipeline (no `cleanDendrite3D`, 2–9 planes) plus the random-forest
   filter. The weak spot is still precision on m34 d3 (0.80, against 0.88 for 16F).

## Files

- `deepd3/inference/batch.py`: fixed DeepD3 command-line pipeline.
- `deepd3/core/analysis.py`: `getROIsizes` and `cleanLabels` fixes.
- `deepd3/inference/compare_batch.py`: this comparison.
  - `python deepd3/inference/compare_batch.py` reuses the cached matching.
  - `--recompute` redoes it.
- `results/batch_32F/<stack>.prediction` / `.rois`: `batch.py` output (DeepD3 GUI).
- `results/batch_32F/<stack>_{spines,dendrites,rois}.tif`: Fiji views, about 5 GB in total;
  safe to delete.
- `results/batch_32F/batch_log.txt`: run log.
- `results/batch_32F/compare/`:
  - `batch_match_<stack>.csv`: every 32F ROI with `batch_status`, `batch_id`,
    `overlap_frac`, `keep`, `p_real` and verdict.
  - `batch_only_<stack>.csv`: `batch.py` ROIs that match none of ours, with their plane span.
  - `compare_counts.csv`, `compare_metrics.csv`.
