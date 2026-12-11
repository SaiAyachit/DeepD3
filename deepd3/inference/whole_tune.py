"""
whole_tune.py — retune the ROI settings and the spine filter for whole-image inference
(predictWholeImage, recommended by the DeepD3 authors), and compare it with the tile pipeline
(tile 32F + spine filter) on equal terms. The first comparison (spot_check_whole.py) used the
settings tuned on tile maps.

What is tuned (DeepD3 32F, whole plane at once):
  normalisation   per plane, scaled to [-1, 1] from
                    minmax   min / max (DeepD3's predictWholeImage)
                    p99.99   0.01th / 99.99th percentile, clipped
                    p99.9    0.1th / 99.9th percentile, clipped
                  (with minmax a few very bright pixels set the scale; in the dim, sparse m38 stack
                  that pushes dim spines down — the cause of its recall loss)
  cleaning        cleanSpines: spine probability kept only within 11 voxel steps of dendrite
                  > 0.7 / 0.5 / 0.3, or no cleaning (none); 10% of m38's real spines were zeroed
                  by the 0.7 cleaning; dend3d0.7 = DeepD3 batch.py's cleanup: cleanDendrite3D (dendrite
                  pieces < 100 voxels removed) before cleanSpines
  ROI             flood fill peak 0.5-0.9 x seed delta 0.1-0.4 (size 0.1-8 µm³, 2-9 planes fixed)
  filter          spine_filter.py features + random forest, retrained on each setting's ROIs;
                  threshold keeping >= 90% or 95% of the real spines (chosen like the setting)
The normalisation and cleaning options were added after seeing the second spot check (m38).

Labels: both blinded spot checks, scored by location so any setting can be scored without new
labels. Every scored sample (y / n) keeps its own ROI mask; a setting detects it if one of its
(kept) ROIs has a voxel within 0.5 µm xy / 1 µm z (as in inference_modes.py). Estimates use the
samples of a frame that covers every candidate location once:
  only_16F, only_32F, both_32F   first spot check: every tile 16F / 32F ROI
  whole_new                      second spot check: baseline whole-32F ROIs near no tile ROI
each sample weighted by (ROIs in its group / scored samples of its group). Per setting:
  recall              detected real locations / real locations of the frame
  precision_proxy     detected real / detected (real + not-spine) locations
  precision_lb        the same with every (kept) ROI near no frame ROI counted as false: a
                      conservative bound (those ROIs carry no label)
  rois_per_real       (kept) ROIs touching a detected real location, per location: > 1 = splits,
                      which inflate spine counts; split_rate = share of detected real locations
                      covered by more than one ROI
  frac_outside        share of (kept) ROIs near no frame ROI
The proxies count locations, not ROIs. Everything is computed the same way for tile 32F.

Filters: tile 32F and every whole setting get the same treatment. Each scored sample (both checks,
all groups) labels the setting's ROI it overlaps most (own mask first, then the tolerance); ROIs
with conflicting verdicts are left out. Training: every labelled ROI the same weight, each stack the
same total. Threshold: on out-of-fold training predictions, the highest that keeps the retain
target of the real frame locations (frame weights). The deployed tile filter (spine_filter.py:
first-check 32F labels, 95%) is reported as a further reference.

Selection without peeking (3 scored stacks), stacks weighted equally (m38 would otherwise count
~3%), and no setting may split more than tile 32F (+ SPLIT_SLACK ROIs per real location; filtered
pipelines are held to tile 32F + its retrained filter, unfiltered ones to unfiltered tile 32F):
  shortlist  from the unfiltered sweep of the training stacks: mean frac_outside <= 15%; per
             normalisation the 2 highest-recall and the highest-F1 settings; plus the baseline
  nested     for each held-out stack: shortlist on the other two, choose setting + retain target
             by mean F1 on them (train on one, test on the other, both ways), train on both, test on
             the held-out stack. Tile 32F gets the same retain choice.
  cleanup    whole image + DeepD3's batch.py cleanup, no filter: at our ROI settings, and with peak /
             delta chosen the same nested way (stack-mean F1 on the other two stacks)
  bootstrap  95% intervals resample the frame samples within stack and group and REPEAT the inner
             choice in every draw (selection variance included; trained forests are held fixed)

Run from the repo root:
  python deepd3/inference/whole_tune.py infer     # whole-image maps per normalisation (cached)
  python deepd3/inference/whole_tune.py sweep     # all settings, unfiltered (resumable)
  python deepd3/inference/whole_tune.py filter    # features, filters, nested selection, comparison
  python deepd3/inference/whole_tune.py fixed     # pipelines at fixed settings, no search (honest LOSO)
  python deepd3/inference/whole_tune.py all
Outputs (results/whole_tune/):
  sweep.csv               per stack and setting: ROIs, outside, weighted detection sums
  sweep_summary.csv       per setting: stack-mean and pooled rates
  features/               features and sample-to-ROI assignment per candidate setting and stack
  candidates_loso.csv     every candidate + filter, plain leave-one-stack-out (descriptive only:
                          not selection-honest)
  nested.csv              per held-out stack: fold shortlist, chosen setting, held-out metrics
  comparison.csv          pooled held-out metrics, 95% intervals, paired differences vs tile + filter
  comparison_pairs.csv    paired differences: our filter vs DeepD3's cleanup on whole-image maps
  whole_tune.png          precision proxy vs recall
"""
#python deepd3/inference/whole_tune.py all

import argparse
import hashlib
import json
import sys
import time
from itertools import product
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spot_check as sc
import spine_filter as sf
import inference_modes as im
import spot_check_whole as scw
from compare_models import MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM, segment_stack, dilate
from example_crops import scored, scored_stems
from inspect_plane import load_settings, load_prediction, resolve_stack

OUT = pt.OUT_DIR / "whole_tune"
CACHE = pt.CACHE_DIR / "whole_tune"
NORMS = {"minmax": None, "p99.99": 99.99, "p99.9": 99.9}
# name: (dendrite threshold, cleanDendrite3D first); dend3d0.7 = DeepD3 batch.py's default cleanup
CLEANS = {"dend0.7": (0.7, False), "dend0.5": (0.5, False), "dend0.3": (0.3, False), "none": (None, False),
          "dend3d0.7": (0.7, True)}
PEAKS = [0.5, 0.6, 0.7, 0.8, 0.9]
DELTAS = [0.1, 0.2, 0.3, 0.4]
BASELINE = ("minmax", "dend0.7", 0.8, 0.3)       # the settings of the first whole-image comparison
TILE = ("tile", "dend0.7", 0.8, 0.3)             # the tile pipeline (stable settings)
BATCH = ("minmax", "dend3d0.7", 0.8, 0.3)        # whole image + batch.py cleanup, our ROI settings
FRAME = ("only_16F", "only_32F", "both_32F", "whole_new")
RETAINS = (0.90, 0.95)
MAX_OUTSIDE = 0.15
SPLIT_SLACK = 0.05
KIND = "forest"
N_BOOT = 1000
SETTING = ["norm", "clean", "peak", "delta"]
SUMS = ["real", "real_det", "false", "false_det", "real_rois", "real_split", "n_out"]


def cid(norm, clean, peak, delta):
    return f"{norm}_{clean}_p{peak}_d{delta}"


def as_cand(row):
    n, c, p, d = row
    return (n, c, float(p), float(d))


# ── inference ──
def normalise(plane, pct):
    lo, hi = (plane.min(), plane.max()) if pct is None else np.percentile(plane, [100 - pct, pct])
    return np.clip((plane - lo) / max(hi - lo, 1e-6), 0, 1) * 2 - 1


def predict(model, raw, pct):
    """Stack.predictWholeImage plane by plane (reflect-padded to a multiple of 32), with the
    chosen normalisation. Uncleaned maps."""
    dend = np.zeros(raw.shape, np.float32)
    spine = np.zeros(raw.shape, np.float32)
    for z in range(raw.shape[0]):
        plane = normalise(raw[z].astype(np.float32), pct)
        h, w = plane.shape
        plane = np.pad(plane, ((0, -h % 32), (0, -w % 32)), mode="reflect")
        d, s = model.predict(plane[None, ..., None], verbose=0)
        dend[z], spine[z] = d.squeeze()[:h, :w], s.squeeze()[:h, :w]
    return dend, spine


def get_maps(stack_path, norm):
    """(dendrite, uncleaned spine) probabilities, cached as float16. norm 'tile': the pipeline's
    tile maps (spine already cleaned)."""
    if norm == "tile":
        return tuple(np.asarray(a, dtype=np.float32) for a in load_prediction("DeepD3_32F", stack_path))
    stem = Path(stack_path).stem
    fns = [CACHE / f"{stem}__{norm}__{k}.npy" for k in ("dend", "spine")]
    pfn = CACHE / f"{stem}__{norm}__params.json"
    params = {"model": Path(pt.model_paths["DeepD3_32F"]).name, "percentile": NORMS[norm], "pad": "reflect32"}
    if all(f.exists() for f in fns) and pfn.exists() and json.loads(pfn.read_text()) == params:
        return tuple(np.load(f).astype(np.float32) for f in fns)
    from tensorflow.keras.models import load_model
    t0 = time.time()
    dend, spine = predict(load_model(pt.model_paths["DeepD3_32F"], compile=False), pt.load_raw(stack_path), NORMS[norm])
    CACHE.mkdir(parents=True, exist_ok=True)
    for f, a in zip(fns, (dend, spine)):
        pt._save_atomic(f, a.astype(np.float16))
    pfn.write_text(json.dumps(params))
    print(f"  {stem[:14]} {norm}: inference {time.time() - t0:.0f} s (cached)", flush=True)
    return tuple(np.load(f).astype(np.float32) for f in fns)


def clean(dend, spine, opt):
    """(dendrite, spine) after cleaning. opt = (threshold, dend3d):
    dend3d    cleanDendrite3D as in DeepD3 batch.py: dendrite p < threshold set to 0, then 3D pieces
              (26-connected) of p > threshold smaller than 100 voxels removed; the cleaned dendrite
              replaces the dendrite map (as batch.py does)
    then cleanSpines as in the pipeline: spine p kept within 11 dilation steps (3D) of dendrite >
    threshold. threshold None: no cleaning."""
    thr, d3 = opt
    if thr is None:
        return dend, spine
    if d3:
        d = np.where(dend < thr, 0, dend).astype(np.float32)
        lab = cc3d.connected_components(d > thr, connectivity=26)
        small = np.bincount(lab.ravel()) < pt.DEND_MIN_SIZE
        small[0] = True
        dend = d * ~small[lab]
        del lab, d
    keep = ndimage.binary_dilation(dend > thr, iterations=pt.DEND_DILATION)
    return dend, np.where(keep, spine, 0).astype(np.float32)


def cleaned(stack_path, cand):
    dend, spine = get_maps(stack_path, cand[0])
    return (dend, spine) if cand[0] == "tile" else clean(dend, spine, CLEANS[cand[1]])


def infer(stems):
    for stem in stems:
        sp = resolve_stack(stem, None)
        for norm in NORMS:
            d, s = get_maps(sp, norm)
            if norm == "minmax":
                # must reproduce inference_modes' whole_32F; float16 storage can flip the cleaning
                # mask where dendrite p is within ~1e-4 of the threshold, so count those separately
                ref = im.get_prediction("whole_32F", sp)[1]
                c = clean(d, s, CLEANS["dend0.7"])[1]
                both = (c > 0) & (ref > 0)
                diff = float(np.abs(c - ref)[both].max())
                flips = int(((c > 0) != (ref > 0)).sum())
                print(f"  {stem[:14]} minmax vs inference_modes whole_32F: max diff {diff:.5f}, "
                      f"{flips} voxels cleaned differently", flush=True)
                if diff > 1e-3 or flips > 1e-5 * c.size:
                    raise SystemExit("minmax maps do not reproduce whole_32F")
                del c, ref, both
            del d, s


# ── labelled samples ──
def usable_stems():
    """Stacks scored in both spot checks."""
    return [s for s in scored_stems() if (scw.OUT / f"spotcheck_whole_{s}_key.csv").exists()
            and scw.load_scored(s) is not None]


def labelled_samples(stem, stack_path, per_model):
    """Scored samples (y / n) of both spot checks with their own ROI mask (box, own, dilated),
    group, verdict and frame weight (NaN outside the frame); the mask of voxels near any frame ROI
    (tile 16F, tile 32F or baseline whole 32F); and the tile-32F labels."""
    labs = {m: segment_stack(np.asarray(load_prediction(m, stack_path)[1]), per_model[m])[0]
            for m in ("DeepD3_16F", "DeepD3_32F")}
    labs["whole_32F"] = scw.whole_labels(stem, stack_path, per_model["DeepD3_32F"])
    labs["tile_32F"] = labs["DeepD3_32F"]
    cols = ["sample_id", "model", "spine_id", "group", "verdict", "volume_um3"]
    t1 = scored(stem)
    t1 = t1.loc[t1["verdict"].isin(["y", "n"]), cols].assign(check="first")
    t2 = scw.load_scored(stem)
    t2 = t2.loc[t2["verdict"].isin(["y", "n"]), cols].assign(check="second")
    t = pd.concat([t1, t2], ignore_index=True)
    sizes = sc.group_sizes(json.loads((sc.SPOT_DIR / f"spotcheck_{stem}_counts.json").read_text()))
    sizes["whole_new"] = json.loads((scw.OUT / f"spotcheck_whole_{stem}_counts.json").read_text())["n_whole_new"]
    n_scored = t.groupby("group").size()
    t["weight"] = [sizes[g] / n_scored[g] if g in FRAME else np.nan for g in t["group"]]

    rz = int(MATCH_DILATION_Z_UM // pt.DIMENSIONS["z"])
    ry = int(MATCH_DILATION_XY_UM // pt.DIMENSIONS["xy"])
    objs = {m: ndimage.find_objects(labs[m]) for m in ("DeepD3_16F", "DeepD3_32F", "whole_32F")}
    objs["tile_32F"] = objs["DeepD3_32F"]
    boxes = []
    for _, r in t.iterrows():
        lab, i = labs[r["model"]], int(r["spine_id"])
        if not np.isclose((lab[objs[r["model"]][i - 1]] == i).sum() * pt.VOXEL_UM3, r["volume_um3"]):
            raise SystemExit(f"{stem}: sample {r['check']} #{r['sample_id']} does not match its segmentation")
        box = tuple(slice(max(s.start - p, 0), min(s.stop + p, n))
                    for s, p, n in zip(objs[r["model"]][i - 1], (rz, ry, ry), lab.shape))
        own = lab[box] == i
        boxes.append((box, own, dilate(own, MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)))
    near = dilate((labs["DeepD3_16F"] > 0) | (labs["DeepD3_32F"] > 0) | (labs["whole_32F"] > 0),
                  MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)
    t = t.drop(columns=["volume_um3"]).reset_index(drop=True)
    return t, boxes, near, labs["DeepD3_32F"]


def label_key(t):
    """Fingerprint of the labels: caches made with other verdicts / samples are not reused."""
    return "k" + hashlib.sha1(t[["check", "sample_id", "group", "verdict", "weight"]].to_csv(index=False).encode()).hexdigest()[:16]


def touching(lab, boxes):
    """Per sample: the ROI ids within the matching tolerance, and the ROI it overlaps most
    (own mask first, then the tolerance; 0 = none)."""
    ids, best = [], []
    for box, own, dil in boxes:
        sub = lab[box]
        near = sub[dil]
        ids.append(np.unique(near[near > 0]))
        b = 0
        for m in (own, dil):
            v = sub[m]
            v = v[v > 0]
            if len(v):
                b = int(np.bincount(v).argmax())
                break
        best.append(b)
    return ids, np.array(best)


def obj_col(arrays):
    """Object column holding one array per row (pandas would try to stack equal-length arrays)."""
    col = np.empty(len(arrays), object)
    for k, a in enumerate(arrays):
        col[k] = a
    return col


# ── metrics (frame samples only) ──
def frame(t):
    f = t["weight"].notna().to_numpy()
    g = t["group"].to_numpy()[f]
    return {"mask": f, "w": t["weight"].to_numpy()[f], "y": (t["verdict"] == "y").to_numpy()[f],
            "groups": [np.flatnonzero(g == x) for x in np.unique(g)]}


def frame_sums(fr, n, n_out=0, idx=None):
    """Weighted sums over the frame samples; n = (kept) ROIs within tolerance of each sample (all
    samples, in t's order); n_out = (kept) ROIs near no frame ROI."""
    n = np.asarray(n)[fr["mask"]]
    w, y = fr["w"], fr["y"]
    if idx is not None:
        n, w, y = n[idx], w[idx], y[idx]
    d = n > 0
    return {"real": (w * y).sum(), "real_det": (w * y * d).sum(), "false": (w * ~y).sum(),
            "false_det": (w * ~y * d).sum(), "real_rois": (w * y * n).sum(),
            "real_split": (w * y * (n > 1)).sum(), "n_out": float(n_out)}


def rates(s):
    div = lambda a, b: a / b if b else np.nan
    rec = div(s["real_det"], s["real"])
    prec = div(s["real_det"], s["real_det"] + s["false_det"])
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and np.isfinite(prec * rec) else 0.0
    return {"recall": rec, "precision_proxy": prec, "f1": f1,
            "precision_lb": div(s["real_det"], s["real_det"] + s["false_det"] + s["n_out"]),
            "false_kept": div(s["false_det"], s["false"]), "rois_per_real": div(s["real_rois"], s["real_det"]),
            "split_rate": div(s["real_split"], s["real_det"])}


def pooled(sums):
    """Population-weighted: sum the stacks' totals, then the rates (for reporting)."""
    return rates({k: sum(s[k] for s in sums) for k in SUMS})


def macro(sums):
    """Each stack weighted equally: mean of the per-stack rates (for selection)."""
    return pd.DataFrame([rates(s) for s in sums]).mean().to_dict()


# ── sweep ──
def sweep(stems):
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / "sweep.csv"
    done = pd.read_csv(fn, keep_default_na=False) if fn.exists() else pd.DataFrame(columns=["stack", *SETTING, "labels"])
    rows = done.to_dict("records")
    per_model, _ = load_settings("stable")
    base = per_model["DeepD3_32F"]
    for stem in stems:
        sp = resolve_stack(stem, None)
        t, boxes, near, lab_t = labelled_samples(stem, sp, per_model)
        key, fr = label_key(t), frame(t)
        stale = [r for r in rows if r["stack"] == stem and r["labels"] != key]
        if stale:
            print(f"  {stem[:14]}: verdicts changed — {len(stale)} sweep rows recomputed")
            rows = [r for r in rows if not (r["stack"] == stem and r["labels"] != key)]
        have = {(r["norm"], r["clean"], str(r["peak"]), str(r["delta"])) for r in rows if r["stack"] == stem}

        def add(cand, lab, n, secs):
            ids, _ = touching(lab, boxes)
            n_out = n - len(np.unique(lab[near & (lab > 0)]))
            s = frame_sums(fr, [len(i) for i in ids], n_out)
            rows.append({"stack": stem, **dict(zip(SETTING, cand)), "n_rois": n, "seconds": secs, "labels": key, **s})
            r = rates(s)
            print(f"  {stem[:14]} {cid(*cand):26s} {n:6d} ROIs ({n_out / max(n, 1):.0%} outside) R {r['recall']:.3f} "
                  f"P~ {r['precision_proxy']:.3f} ROIs/real {r['rois_per_real']:.2f} [{secs:.0f} s]", flush=True)
            pd.DataFrame(rows).to_csv(fn, index=False)

        if (TILE[0], TILE[1], str(TILE[2]), str(TILE[3])) not in have:
            add(TILE, lab_t, int(lab_t.max()), 0)
        del lab_t
        for norm in NORMS:
            todo = [(c, p, d) for c, p, d in product(CLEANS, PEAKS, DELTAS) if (norm, c, str(p), str(d)) not in have]
            if not todo:
                continue
            dend, raw_spine = get_maps(sp, norm)
            for c in dict.fromkeys(x[0] for x in todo):
                spine = clean(dend, raw_spine, CLEANS[c])[1]
                for _, p, d in [x for x in todo if x[0] == c]:
                    t0 = time.time()
                    lab, n = segment_stack(spine, dict(base, peak_threshold=p, seed_delta=d))
                    add((norm, c, p, d), lab, n, round(time.time() - t0, 1))
                    del lab
                del spine
            del dend, raw_spine
    pd.DataFrame(rows).to_csv(fn, index=False)
    return summarise_sweep(stems)


def sweep_rates(stems):
    """Per (setting, stack) rates and frac_outside from sweep.csv."""
    s = pd.read_csv(OUT / "sweep.csv", keep_default_na=False)
    s = s[s["stack"].isin(stems)].copy()
    s[["peak", "delta"]] = s[["peak", "delta"]].astype(float)
    r = pd.DataFrame([rates(x) for x in s[SUMS].to_dict("records")], index=s.index)
    return pd.concat([s, r], axis=1).assign(frac_outside=lambda x: x["n_out"] / x["n_rois"].clip(lower=1))


def shortlist(stems):
    """Pre-specified shortlist from the unfiltered sweep of `stems` (stack means)."""
    m = sweep_rates(stems).groupby(SETTING, as_index=False)[
        ["recall", "f1", "frac_outside", "rois_per_real"]].mean()
    tile = m[m["norm"] == "tile"].iloc[0]
    ok = (m["norm"] != "tile") & (m["frac_outside"] <= MAX_OUTSIDE) & (m["rois_per_real"] <= tile["rois_per_real"] + SPLIT_SLACK)
    pick = set()
    for norm in NORMS:
        sub = m[ok & (m["norm"] == norm)]
        pick |= set(sub.nlargest(2, "recall").index) | set(sub.nlargest(1, "f1").index)
    out = [as_cand(r) for r in m.loc[sorted(pick), SETTING].itertuples(index=False)]
    return out + ([BASELINE] if BASELINE not in out else [])


def summarise_sweep(stems):
    s = sweep_rates(stems)
    mean = s.groupby(SETTING, as_index=False)[["recall", "precision_proxy", "precision_lb", "f1", "frac_outside",
                                               "rois_per_real", "split_rate"]].mean()
    tot = s.groupby(SETTING, as_index=False)[["n_rois", *SUMS]].sum()
    pool = pd.DataFrame([rates(x) for x in tot[SUMS].to_dict("records")]).add_prefix("pooled_")
    g = mean.merge(pd.concat([tot[SETTING + ["n_rois"]], pool], axis=1), on=SETTING)
    sl = shortlist(stems)
    g["shortlist_all_stacks"] = [as_cand(r) in sl for r in g[SETTING].itertuples(index=False)]
    g = g.sort_values("f1", ascending=False)
    g.to_csv(OUT / "sweep_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        show = [*SETTING, "n_rois", "frac_outside", "recall", "precision_proxy", "f1", "rois_per_real",
                "pooled_recall", "pooled_precision_proxy", "shortlist_all_stacks"]
        print("Top settings by stack-mean F1 (unfiltered):")
        print(g[show].head(20).round(3).to_string(index=False))
        print(g.loc[g["shortlist_all_stacks"] | (g["norm"] == "tile"), show].round(3).to_string(index=False))
    return g


# ── filter ──
def candidate_data(stem, sp, cand, samples):
    """Features of every ROI of one setting, labels from the samples, per sample the ROI ids within
    tolerance; cached and reused only for the same labels."""
    t, boxes, near = samples
    key = label_key(t)
    fdir = OUT / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    ffn, sfn = fdir / f"{cid(*cand)}__{stem}.csv", fdir / f"{cid(*cand)}__{stem}__samples.csv"
    kfn = fdir / f"{cid(*cand)}__{stem}__labels.txt"
    if ffn.exists() and sfn.exists() and kfn.exists() and kfn.read_text() == key:
        f = pd.read_csv(ffn, keep_default_na=False, na_values=[""])
        f["inside"] = f["inside"].astype(str).eq("True")
        s = pd.read_csv(sfn, keep_default_na=False)
        s["ids"] = obj_col([np.array([int(x) for x in str(v).split(";") if x != ""], int) for v in s["ids"]])
        return f, s
    t0 = time.time()
    per_model, _ = load_settings("stable")
    cfg = dict(per_model["DeepD3_32F"], peak_threshold=cand[2], seed_delta=cand[3])
    dend, spine = cleaned(sp, cand)
    base, lab = pt.spine_table(sp, cfg, cid(*cand), return_labels=True, maps=(dend, spine))
    raw = pt.load_raw(sp).astype(np.float32)
    bg = pt._plane_background(raw, dend)
    dend_cc = cc3d.connected_components(dend > pt.DEND_THRESHOLD, connectivity=26)
    comp_um3 = np.bincount(dend_cc.ravel()) * pt.VOXEL_UM3
    extra = sf.roi_features(lab, dend, spine, raw, bg, dend_cc, comp_um3)
    del raw, dend_cc, dend, spine
    f = base.merge(extra, on="spine_id", validate="one_to_one")
    if len(f) != lab.max() or not (f["spine_id"].to_numpy() == np.arange(1, len(f) + 1)).all():
        raise SystemExit(f"{stem} {cid(*cand)}: feature rows do not match the label image")
    f["inside"] = np.isin(f["spine_id"], np.unique(lab[near & (lab > 0)]))
    ids, best = touching(lab, boxes)
    del lab
    s = t[["check", "sample_id", "group", "verdict"]].assign(best_roi=best, ids=[";".join(map(str, i)) for i in ids])
    # label each ROI from the samples assigned to it; conflicting verdicts → unlabelled
    a = s[s["best_roi"] > 0].groupby("best_roi")["verdict"].agg(lambda v: v.iloc[0] if v.nunique() == 1 else "conflict")
    f["verdict"] = f["spine_id"].map(a).fillna("")
    f.loc[f["verdict"] == "conflict", "verdict"] = ""
    f.to_csv(ffn, index=False)
    s.to_csv(sfn, index=False)
    kfn.write_text(key)
    print(f"  {stem[:14]} {cid(*cand)}: {len(f)} ROIs, {f['verdict'].isin(['y', 'n']).sum()} labelled "
          f"({(a == 'conflict').sum()} conflicting), features {time.time() - t0:.0f} s", flush=True)
    s["ids"] = obj_col(ids)
    return f, s


def training_rows(f, s, t, stem):
    lab = f[f["verdict"].isin(["y", "n"])].copy()
    lab["stack"] = stem
    fw = pd.Series(t["weight"].to_numpy(), index=s.index)
    fw = fw[fw.notna() & (s["best_roi"] > 0)].groupby(s["best_roi"]).sum()
    lab["frame_weight"] = lab["spine_id"].map(fw).fillna(0.0)
    return lab


def oof_thresholds(train):
    """Per retain target: out-of-fold threshold within the training ROIs keeping >= target of the
    real frame locations they carry (frame weights, each stack the same total)."""
    y = (train["verdict"] == "y").astype(int).to_numpy()
    p = np.zeros(len(train))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(train, y):
        p[te] = sf.fit(KIND, train.iloc[tr]).predict_proba(sf.design(train.iloc[te]))[:, 1]
    return {r: sf.retain_threshold(p, y, train["frame_weight"].to_numpy(), r) for r in RETAINS}


class Evaluator:
    """Held-out detections of one candidate setting for any (training stacks → test stack),
    cached."""

    def __init__(self, data, frame_t):
        self.data, self.frame_t, self.cache = data, frame_t, {}

    def __call__(self, train_stems, test):
        key = (tuple(sorted(train_stems)), test)
        if key not in self.cache:
            tr = pd.concat([training_rows(*self.data[s], self.frame_t[s], s) for s in train_stems], ignore_index=True)
            tr["train_weight"] = 1.0 / tr.groupby("stack")["stack"].transform("size")
            tr["frame_weight"] = tr["frame_weight"] / tr.groupby("stack")["frame_weight"].transform("sum")
            model = sf.fit(KIND, tr)
            f, s = self.data[test]
            p = model.predict_proba(sf.design(f))[:, 1]
            out = {}
            for r, th in oof_thresholds(tr).items():
                keep = np.zeros(len(f) + 1, bool)
                keep[f["spine_id"].to_numpy()] = p >= th
                n = np.array([int(keep[i].sum()) for i in s["ids"]])
                out[r] = {"n": n, "threshold": th, "n_kept": int(keep.sum()),
                          "n_out": int(((p >= th) & ~f["inside"].astype(bool).to_numpy()).sum())}
            self.cache[key] = out
        return self.cache[key]


def deployed_tile_filter(stem, boxes, lab_t):
    """Tile 32F + the deployed spine filter (spine_filter.py: forest on first-check 32F labels of the
    other stacks, 95% retain)."""
    labelled = sf.load_labelled()
    train = labelled[labelled["stack"] != stem].copy()
    train["train_weight"] = sf.train_weights(train)
    f = pd.read_csv(sf.OUT / f"features_{stem}.csv")
    if len(f) != lab_t.max():
        raise SystemExit(f"{stem}: tile filter features do not match the tile segmentation")
    p = sf.fit(KIND, train).predict_proba(sf.design(f))[:, 1]
    keep = np.zeros(len(f) + 1, bool)
    keep[f["spine_id"].to_numpy()] = p >= sf.oof_threshold(KIND, train)
    ids, _ = touching(lab_t, boxes)
    return np.array([int(keep[i].sum()) for i in ids]), int(keep.sum())


def choose(evals, options, tr, fr, idx=None):
    """Inner choice on the two training stacks (train on one, test on the other, both ways):
    highest stack-mean F1 among options not splitting more than tile 32F (+ slack)."""
    def inner(c, r):
        out = []
        for a, b in (tr, tr[::-1]):
            e = evals[c]([b], a)[r]
            out.append(frame_sums(fr[a], e["n"], e["n_out"], None if idx is None else idx[a]))
        return macro(out)
    scores = {(c, r): inner(c, r) for c, r in product(options, RETAINS)}
    limit = max(inner(TILE, r)["rois_per_real"] for r in RETAINS) + SPLIT_SLACK
    ok = [k for k, v in scores.items() if v["rois_per_real"] <= limit]
    best = max(ok or scores, key=lambda k: scores[k]["f1"])
    return best, scores[best]["f1"]


def unfiltered_counts(stem, sp, cands, samples):
    """Per candidate, unfiltered: ROIs within tolerance of each sample, ROIs near no frame ROI and
    all ROIs (cached per stack, reused only for the same labels)."""
    t, boxes, near = samples
    key = label_key(t)
    fn = OUT / "features" / f"unfiltered__{stem}.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(fn.read_text()) if fn.exists() else {}
    if cache.get("labels") != key:
        cache = {"labels": key}
    base = load_settings("stable")[0]["DeepD3_32F"]
    todo = [c for c in cands if cid(*c) not in cache]
    for norm, cl in dict.fromkeys((c[0], c[1]) for c in todo):
        _, spine = cleaned(sp, (norm, cl, 0, 0))
        for c in [x for x in todo if (x[0], x[1]) == (norm, cl)]:
            lab, n = segment_stack(spine, dict(base, peak_threshold=c[2], seed_delta=c[3]))
            ids, _ = touching(lab, boxes)
            cache[cid(*c)] = {"n": [len(i) for i in ids], "n_out": int(n - len(np.unique(lab[near & (lab > 0)]))),
                              "n_rois": int(n)}
            del lab
        del spine
        fn.write_text(json.dumps(cache))
    return {c: cache[cid(*c)] for c in cands}


def filter_step(stems):
    per_model, _ = load_settings("stable")
    folds = {h: [s for s in stems if s != h] for h in stems}
    fold_short = {h: shortlist(tr) for h, tr in folds.items()}
    final_short = shortlist(stems)
    cands = list(dict.fromkeys([TILE, BATCH, *[c for v in fold_short.values() for c in v], *final_short]))
    # whole image + DeepD3's cleanup (batch.py: predictWholeImage = minmax, cleanDendrite3D +
    # cleanSpines), no filter; its ROI settings get the same nested choice as the filter pipeline
    cleanup = [("minmax", "dend3d0.7", float(p), float(d)) for p, d in product(PEAKS, DELTAS)]
    print(f"Candidates ({len(cands)}): " + ", ".join(cid(*c) for c in cands), flush=True)
    for h in stems:
        print(f"  shortlist without {h[:14]}: " + ", ".join(cid(*c) for c in fold_short[h]))
    data, frame_t, fr, deployed, n_tile, ucnt = {c: {} for c in cands}, {}, {}, {}, {}, {}
    for stem in stems:
        sp = resolve_stack(stem, None)
        t, boxes, near, lab_t = labelled_samples(stem, sp, per_model)
        frame_t[stem], fr[stem] = t, frame(t)
        deployed[stem] = deployed_tile_filter(stem, boxes, lab_t)
        n_tile[stem] = int(lab_t.max())
        del lab_t
        for c in cands:
            data[c][stem] = candidate_data(stem, sp, c, (t, boxes, near))
        ucnt[stem] = unfiltered_counts(stem, sp, cleanup, (t, boxes, near))
        del near
    evals = {c: Evaluator(data[c], frame_t) for c in cands}

    def unfiltered(c, h):
        f, s = data[c][h]
        return [len(i) for i in s["ids"]], int((~f["inside"].astype(bool)).sum())

    # plain leave-one-stack-out per candidate (descriptive: candidates were shortlisted on all stacks)
    rows = []
    for c, r in product(cands, RETAINS):
        sums = [frame_sums(fr[h], evals[c](folds[h], h)[r]["n"], evals[c](folds[h], h)[r]["n_out"]) for h in stems]
        unf = pooled([frame_sums(fr[h], *unfiltered(c, h)) for h in stems])
        rows.append({"setting": cid(*c), "retain": r, "n_rois": sum(len(data[c][h][0]) for h in stems),
                     "n_kept": sum(evals[c](folds[h], h)[r]["n_kept"] for h in stems), **pooled(sums),
                     **{f"mean_{k}": v for k, v in macro(sums).items() if k in ("recall", "precision_proxy", "f1")},
                     **{f"unfiltered_{k}": v for k, v in unf.items()}})
    rows.append({"setting": "tile_32F + deployed filter", "retain": 0.95,
                 "n_kept": sum(deployed[h][1] for h in stems), **pooled([frame_sums(fr[h], deployed[h][0]) for h in stems])})
    loso = pd.DataFrame(rows).sort_values("f1", ascending=False)
    loso.to_csv(OUT / "candidates_loso.csv", index=False)

    # nested selection
    tile_unf = {h: unfiltered(TILE, h) for h in stems}

    def choose_cleanup(tr, idx=None):
        """Unfiltered cleanup pipeline: ROI setting with the highest stack-mean F1 on the training
        stacks (same outside and split limits as the shortlist)."""
        ix = (lambda a: None) if idx is None else (lambda a: idx[a])
        limit = macro([frame_sums(fr[a], *tile_unf[a], idx=ix(a)) for a in tr])["rois_per_real"] + SPLIT_SLACK
        scores = {}
        for c in cleanup:
            m = macro([frame_sums(fr[a], ucnt[a][c]["n"], ucnt[a][c]["n_out"], ix(a)) for a in tr])
            scores[c] = (np.mean([ucnt[a][c]["n_out"] / max(ucnt[a][c]["n_rois"], 1) for a in tr]), m)
        # like choose(): if no setting meets both limits, relax the split limit, then the outside one
        ok = [c for c, (out, m) in scores.items() if out <= MAX_OUTSIDE and m["rois_per_real"] <= limit]
        ok = ok or [c for c, (out, m) in scores.items() if out <= MAX_OUTSIDE] or list(scores)
        best = max(ok, key=lambda c: np.nan_to_num(scores[c][1]["f1"], nan=-1.0))
        return best, scores[best][1]["f1"]

    def nested_dets(idx=None):
        out = {}
        for h, tr in folds.items():
            for name, options in (("whole + filter", fold_short[h]), ("tile + filter", [TILE])):
                (c, r), f1 = choose(evals, options, tr, fr, idx)
                out[(name, h)] = (c, r, f1, evals[c](tr, h)[r])
            c, f1 = choose_cleanup(tr, idx)
            u = ucnt[h][c]
            out[("whole + cleanup", h)] = (c, None, f1, {"n": np.array(u["n"]), "n_out": u["n_out"],
                                                         "threshold": np.nan, "n_kept": u["n_rois"]})
        return out

    nd = nested_dets()
    nested = []
    for (name, h), (c, r, f1, e) in nd.items():
        nested.append({"pipeline": name, "held_out": h,
                       "fold_shortlist": "; ".join(cid(*x) for x in fold_short[h]) if name == "whole + filter" else "",
                       "chosen_setting": cid(*c), "retain": r, "inner_mean_f1": f1, "threshold": e["threshold"],
                       "n_kept": e["n_kept"], "n_outside_kept": e["n_out"],
                       "n_tile_32F": n_tile[h], **rates(frame_sums(fr[h], e["n"], e["n_out"]))})
    for h in stems:
        nested.append({"pipeline": "tile deployed filter", "held_out": h, "chosen_setting": cid(*TILE), "retain": 0.95,
                       "n_kept": deployed[h][1], "n_tile_32F": n_tile[h], **rates(frame_sums(fr[h], deployed[h][0]))})
    nested = pd.DataFrame(nested)
    nested.to_csv(OUT / "nested.csv", index=False)

    # comparison: pooled over the held-out stacks; bootstrap repeats the inner choice in every draw
    base_unf = {h: unfiltered(BASELINE, h) for h in stems}
    batch_unf = {h: (ucnt[h][BATCH]["n"], ucnt[h][BATCH]["n_out"]) for h in stems}
    batch_filt = {h: evals[BATCH](folds[h], h)[0.95] for h in stems}

    def methods(nd, idx=None):
        ix = (lambda h: None) if idx is None else (lambda h: idx[h])
        return {
            "tile_32F": pooled([frame_sums(fr[h], *tile_unf[h], idx=ix(h)) for h in stems]),
            "tile_32F + deployed filter": pooled([frame_sums(fr[h], deployed[h][0], idx=ix(h)) for h in stems]),
            "tile_32F + retrained filter (nested)": pooled([frame_sums(fr[h], nd[("tile + filter", h)][3]["n"], nd[("tile + filter", h)][3]["n_out"], ix(h)) for h in stems]),
            "whole_32F baseline settings": pooled([frame_sums(fr[h], *base_unf[h], idx=ix(h)) for h in stems]),
            "whole_32F + DeepD3 cleanup (batch.py), our ROI settings": pooled([frame_sums(fr[h], *batch_unf[h], idx=ix(h)) for h in stems]),
            "whole_32F + DeepD3 cleanup, ROI settings tuned (nested)": pooled([frame_sums(fr[h], nd[("whole + cleanup", h)][3]["n"], nd[("whole + cleanup", h)][3]["n_out"], ix(h)) for h in stems]),
            "whole_32F + DeepD3 cleanup + our filter": pooled([frame_sums(fr[h], batch_filt[h]["n"], batch_filt[h]["n_out"], ix(h)) for h in stems]),
            "whole_32F retuned + our filter (nested)": pooled([frame_sums(fr[h], nd[("whole + filter", h)][3]["n"], nd[("whole + filter", h)][3]["n_out"], ix(h)) for h in stems]),
        }

    point = methods(nd)
    rng = np.random.default_rng(0)
    boots = []
    for b in range(N_BOOT):
        idx = {h: np.concatenate([rng.choice(g, len(g)) for g in fr[h]["groups"]]) for h in stems}
        boots.append(methods(nested_dets(idx), idx))
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}", flush=True)
    ref_name = "tile_32F + retrained filter (nested)"
    keys = ["recall", "precision_proxy", "precision_lb", "f1", "rois_per_real", "split_rate"]
    comp = []
    for m in point:
        bm = pd.DataFrame([x[m] for x in boots])
        br = pd.DataFrame([x[ref_name] for x in boots])
        row = {"method": m, **point[m]}
        for k in keys:
            row[f"{k}_lo"], row[f"{k}_hi"] = bm[k].quantile(0.025), bm[k].quantile(0.975)
            row[f"{k}_diff_vs_tile_filter"] = point[m][k] - point[ref_name][k]
            dd = bm[k] - br[k]
            row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = dd.quantile(0.025), dd.quantile(0.975)
        comp.append(row)
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "comparison.csv", index=False)
    # the pairs asked about: our filter vs DeepD3's cleanup, both on whole-image maps
    pairs = [("whole_32F retuned + our filter (nested)", "whole_32F + DeepD3 cleanup, ROI settings tuned (nested)"),
             ("whole_32F retuned + our filter (nested)", "whole_32F + DeepD3 cleanup (batch.py), our ROI settings"),
             ("whole_32F + DeepD3 cleanup + our filter", "whole_32F + DeepD3 cleanup (batch.py), our ROI settings"),
             ("whole_32F retuned + our filter (nested)", "tile_32F + deployed filter")]
    prow = []
    for a, b in pairs:
        row = {"method": a, "minus": b}
        for k in keys:
            dd = pd.DataFrame([x[a] for x in boots])[k] - pd.DataFrame([x[b] for x in boots])[k]
            row[k] = point[a][k] - point[b][k]
            row[f"{k}_lo"], row[f"{k}_hi"] = dd.quantile(0.025), dd.quantile(0.975)
        prow.append(row)
    pairs_df = pd.DataFrame(prow)
    pairs_df.to_csv(OUT / "comparison_pairs.csv", index=False)

    # what would be deployed: the all-stack shortlist entry + retain with the best stack-mean
    # held-out F1 (plain leave-one-stack-out), not splitting more than tile + filter
    names = {cid(*c) for c in final_short}
    tile_rpr = loso.loc[loso["setting"] == cid(*TILE), "rois_per_real"].max()
    pick = loso[loso["setting"].isin(names) & (loso["rois_per_real"] <= tile_rpr + SPLIT_SLACK)]
    final = pick.sort_values("mean_f1").iloc[-1] if len(pick) else None
    if final is not None:
        (OUT / "final_choice.json").write_text(json.dumps({"setting": final["setting"], "retain": float(final["retain"]),
                                                           "note": "selected on all scored stacks; its held-out "
                                                                   "estimate is the nested one (nested.csv)"}, indent=2))
        print(f"Would deploy: {final['setting']} retain {final['retain']}")
    plot(summarise_sweep(stems), loso)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(loso.round(3).to_string(index=False))
        print(nested.assign(held_out=nested["held_out"].str[:14]).drop(columns=["fold_shortlist"]).round(3).to_string(index=False))
        for k in ("recall", "precision_proxy", "precision_lb", "f1", "rois_per_real"):
            print(comp[["method", k, f"{k}_lo", f"{k}_hi", f"{k}_diff_vs_tile_filter", f"{k}_diff_lo", f"{k}_diff_hi"]].round(3).to_string(index=False))
        print(pairs_df.round(3).to_string(index=False))
    print(f"Saved → {OUT}")


def fixed_step(stems):
    """Pipelines at fixed, pre-specified settings (no search, retain 0.95), plain leave-one-stack-out:
    held-out estimates without selection noise. Per stack and pooled, paired bootstrap."""
    per_model, _ = load_settings("stable")
    folds = {h: [s for s in stems if s != h] for h in stems}
    cands = [TILE, BASELINE, BATCH]
    data, frame_t, fr, deployed, ucnt = {c: {} for c in cands}, {}, {}, {}, {}
    for stem in stems:
        sp = resolve_stack(stem, None)
        t, boxes, near, lab_t = labelled_samples(stem, sp, per_model)
        frame_t[stem], fr[stem] = t, frame(t)
        deployed[stem] = deployed_tile_filter(stem, boxes, lab_t)
        del lab_t
        for c in cands:
            data[c][stem] = candidate_data(stem, sp, c, (t, boxes, near))
        ucnt[stem] = unfiltered_counts(stem, sp, [BATCH], (t, boxes, near))
        del near
    evals = {c: Evaluator(data[c], frame_t) for c in cands}

    def unf(c, h):
        f, s = data[c][h]
        return np.array([len(i) for i in s["ids"]]), int((~f["inside"].astype(bool)).sum()), len(f)

    def filt(c, h):
        e = evals[c](folds[h], h)[0.95]
        return e["n"], e["n_out"], e["n_kept"]

    dets = {
        "tile 32F (unfiltered)": {h: unf(TILE, h) for h in stems},
        "tile 32F + our filter (deployed)": {h: (deployed[h][0], 0, deployed[h][1]) for h in stems},
        "tile 32F + our filter (retrained like whole)": {h: filt(TILE, h) for h in stems},
        "whole 32F (unfiltered, our cleaning)": {h: unf(BASELINE, h) for h in stems},
        "whole 32F + DeepD3 cleanup (batch.py)": {h: unf(BATCH, h) for h in stems},
        "whole 32F + our filter": {h: filt(BASELINE, h) for h in stems},
        "whole 32F + DeepD3 cleanup + our filter": {h: filt(BATCH, h) for h in stems},
    }

    def score(idx=None):
        out = {}
        for m, d in dets.items():
            sums = [frame_sums(fr[h], d[h][0], d[h][1], None if idx is None else idx[h]) for h in stems]
            out[m] = pooled(sums)
        return out

    point = score()
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        idx = {h: np.concatenate([rng.choice(g, len(g)) for g in fr[h]["groups"]]) for h in stems}
        boots.append(score(idx))
    keys = ["recall", "precision_proxy", "precision_lb", "f1", "rois_per_real"]
    rows = []
    for m in dets:
        b = pd.DataFrame([x[m] for x in boots])
        row = {"stack": "ALL (pooled)", "method": m, "n_rois": sum(dets[m][h][2] for h in stems), **point[m]}
        for k in keys:
            row[f"{k}_lo"], row[f"{k}_hi"] = b[k].quantile(0.025), b[k].quantile(0.975)
        rows.append(row)
        for h in stems:
            rows.append({"stack": h, "method": m, "n_rois": dets[m][h][2],
                         **rates(frame_sums(fr[h], dets[m][h][0], dets[m][h][1]))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fixed_comparison.csv", index=False)
    pairs = [("whole 32F + our filter", "whole 32F + DeepD3 cleanup (batch.py)"),
             ("whole 32F + DeepD3 cleanup + our filter", "whole 32F + DeepD3 cleanup (batch.py)"),
             ("whole 32F + our filter", "whole 32F + DeepD3 cleanup + our filter"),
             ("whole 32F + DeepD3 cleanup (batch.py)", "whole 32F (unfiltered, our cleaning)"),
             ("whole 32F + our filter", "tile 32F + our filter (deployed)"),
             ("whole 32F + our filter", "tile 32F + our filter (retrained like whole)")]
    prow = []
    for a, b in pairs:
        row = {"method": a, "minus": b}
        for k in keys:
            dd = pd.DataFrame([x[a] for x in boots])[k] - pd.DataFrame([x[b] for x in boots])[k]
            row[k] = point[a][k] - point[b][k]
            row[f"{k}_lo"], row[f"{k}_hi"] = dd.quantile(0.025), dd.quantile(0.975)
        prow.append(row)
    pr = pd.DataFrame(prow)
    pr.to_csv(OUT / "fixed_pairs.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        show = ["stack", "method", "n_rois", "recall", "recall_lo", "recall_hi", "precision_proxy", "precision_proxy_lo",
                "precision_proxy_hi", "precision_lb", "f1", "f1_lo", "f1_hi", "rois_per_real"]
        print(res.assign(stack=res["stack"].str[:14])[show].round(3).to_string(index=False))
        print(pr[["method", "minus", "recall", "recall_lo", "recall_hi", "precision_proxy", "precision_proxy_lo",
                  "precision_proxy_hi", "f1", "f1_lo", "f1_hi"]].round(3).to_string(index=False))


def plot(g, loso):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"minmax": "#4b5563", "p99.99": "#1f6feb", "p99.9": "#c2410c"}
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for norm, col in colours.items():
        s = g[(g["norm"] == norm) & (g["frac_outside"] <= MAX_OUTSIDE)]
        ax.scatter(s["pooled_recall"], s["pooled_precision_proxy"], s=14, color=col, alpha=0.45, lw=0,
                   label=f"whole {norm}, unfiltered (sweep)")
    for _, r in loso[loso["setting"].str.startswith(tuple(colours))].iterrows():
        col = colours[next(n for n in colours if r["setting"].startswith(n + "_"))]
        ax.scatter(r["recall"], r["precision_proxy"], s=55, marker="D", color=col, edgecolor="white", zorder=3)
    ax.scatter([], [], s=55, marker="D", color="#888", edgecolor="white", label="candidate + retrained filter (held out)")
    t = g[g["norm"] == "tile"].iloc[0]
    ax.scatter(t["pooled_recall"], t["pooled_precision_proxy"], s=80, marker="s", color="#111", zorder=4, label="tile 32F")
    for name, mk in ((cid(*TILE), "P"), ("tile_32F + deployed filter", "*")):
        r = loso[loso["setting"] == name].sort_values("f1").iloc[-1]
        ax.scatter(r["recall"], r["precision_proxy"], s=150, marker=mk, color="#111", zorder=4,
                   label="tile 32F + retrained filter (held out)" if mk == "P" else "tile 32F + deployed filter (held out)")
    ax.set(xlabel="Recall (real locations, both spot checks)", ylabel="Precision proxy (per location)",
           title="Whole-image 32F: settings sweep and retrained filter vs tile pipeline")
    ax.grid(color="#e5e7eb", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "whole_tune.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["infer", "sweep", "filter", "fixed", "all"])
    args = ap.parse_args()
    stems = usable_stems()
    if len(stems) < 3:
        raise SystemExit(f"Need 3 stacks scored in both spot checks, have {len(stems)}")
    if args.step in ("infer", "all"):
        infer(stems)
    if args.step in ("sweep", "all"):
        sweep(stems)
    if args.step in ("filter", "all"):
        filter_step(stems)
    if args.step in ("fixed", "all"):
        fixed_step(stems)


if __name__ == "__main__":
    main()
