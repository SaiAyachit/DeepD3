"""
inference_modes.py — does whole-image inference (recommended by the DeepD3 authors) beat the
tile-based inference our pipeline uses? Scored with the existing spot-check
verdicts, no new labelling needed (except for ROIs that only the new variant finds).

Variants (all DeepD3 32F, same cleaning and ROI settings as the pipeline: cleanSpines with
dendrite > 0.7 dilated 11x, flood fill peak 0.8 / delta 0.3, 0.1-8 µm³, 2-9 planes):
  tile_32F         predictInset, 128 px tiles / 96 px inset (the pipeline so far; cached)
  whole_32F        whole plane at once (Stack.predictWholeImage), each plane scaled to [-1, 1]
  (dropped 2026-12-01: whole_32F_94nm, DeepD3_32F_94nm.h5 on planes upsampled 145 -> 94 nm/px;
   pooled recall 0.48 vs 0.87, see results/inference_modes/MODES_LOG.md. predict_whole keeps
   the `scale` option for that case.)

Scoring, per scored stack, from the spot-check samples (verdict y / n), weighted to the stack
like spot_check.py (group size / scored samples of the group):
  detected            a labelled ROI counts as found if the variant has an ROI voxel within the
                      matching tolerance of it (0.5 µm xy, 1 µm z, as in compare_models.py)
  relative recall     real spines found / real spines found by tile 16F or tile 32F
                      (only_16F + only_32F + both_32F real samples, as in spot_check.py)
  false kept          share of the labelled NOT-spines (same groups) the variant still detects
  per group           the same two rates within each spot-check group
  difference          variant minus tile_32F, paired (same resampled samples for every variant)
  95% intervals       bootstrap over the scored samples (within stack and group)
Precision of a new variant is NOT estimated here: its ROIs differ from the labelled tile ROIs
(splits, merges, new ROIs), so it needs its own blinded spot check of a random sample of its ROIs,
once the best variant is chosen. ROI counts and the share of ROIs near no tile ROI ("new") are
reported.

Run from the repo root (inference is cached in predictions/modes/):
  python deepd3/inference/inference_modes.py
Outputs (results/inference_modes/):
  modes_summary.csv         per stack + pooled, per variant: ROIs, recall, false kept, differences
  modes_by_group.csv        detection rate of real / not-spine samples per spot-check group
  labels_<variant>_<stack>.npz  ROI label image of each new variant (for spot checks / Fiji)
"""
#python deepd3/inference/inference_modes.py

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.transform import resize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spot_check as sc
from compare_models import MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM, segment_stack, dilate
from example_crops import scored, scored_stems
from inspect_plane import load_settings, load_prediction, resolve_stack

OUT = pt.OUT_DIR / "inference_modes"
CACHE = pt.CACHE_DIR / "modes"
VARIANTS = {  # name: (model file, xy upsampling factor) ; tile_32F comes from the pipeline cache
    "whole_32F": (pt.model_paths["DeepD3_32F"], 1.0),
}
ALL = ["tile_32F", *VARIANTS]
N_BOOT = 2000


# ── inference ──
def predict_whole(model, stack, scale=1.0):
    """Stack.predictWholeImage, plane by plane (same normalisation and padding), optionally on
    planes upsampled by `scale` with the probabilities resampled back to the original grid."""
    dend = np.zeros(stack.shape, np.float32)
    spine = np.zeros(stack.shape, np.float32)
    h0, w0 = stack.shape[1:]
    for z in range(stack.shape[0]):
        plane = stack[z].astype(np.float32)
        if scale != 1.0:   # resize both ways with the same (pixel-edge aligned) convention
            plane = resize(plane, (round(h0 * scale), round(w0 * scale)), order=1, anti_aliasing=False,
                           preserve_range=True).astype(np.float32)
        plane = (plane - plane.min()) / (plane.max() - plane.min()) * 2 - 1
        h, w = plane.shape
        if h % 32 or w % 32:
            plane = np.pad(plane, ((0, 32 - h % 32 if h % 32 else 0), (0, 32 - w % 32 if w % 32 else 0)),
                           mode="reflect")
        pd_, ps_ = model.predict(plane[None, ..., None], verbose=0)
        d, s = pd_.squeeze()[:h, :w], ps_.squeeze()[:h, :w]
        if scale != 1.0:
            d = resize(d, (h0, w0), order=1, anti_aliasing=True, preserve_range=True)
            s = resize(s, (h0, w0), order=1, anti_aliasing=True, preserve_range=True)
        dend[z], spine[z] = d, s
    return dend, spine


def clean_spines(dend, spine):
    """Stack.cleanSpines with the pipeline's settings (3D dilation, as in the cached tile maps)."""
    keep = ndimage.binary_dilation(dend > pt.DEND_THRESHOLD, iterations=pt.DEND_DILATION)
    return np.where(keep, spine, 0).astype(np.float32)


def cache_params(variant):
    model_fn, scale = VARIANTS[variant]
    return {"model": Path(model_fn).name, "scale": round(scale, 6), "resample": "skimage-resize-v1",
            "dend_threshold": pt.DEND_THRESHOLD, "dend_dilation": pt.DEND_DILATION}


def get_prediction(variant, stack_path):
    if variant == "tile_32F":
        return tuple(np.asarray(a) for a in load_prediction("DeepD3_32F", stack_path))
    stem = Path(stack_path).stem
    dfn, sfn = CACHE / f"{stem}__{variant}__dend.npy", CACHE / f"{stem}__{variant}__spine.npy"
    pfn = CACHE / f"{stem}__{variant}__params.json"
    if dfn.exists() and sfn.exists():
        if not pfn.exists() and VARIANTS[variant][1] == 1.0:   # whole_32F made before params were recorded
            pfn.write_text(json.dumps(cache_params(variant)))
        if pfn.exists() and json.loads(pfn.read_text()) == cache_params(variant):
            return np.load(dfn), np.load(sfn)
        print(f"  {variant}: cached prediction used other settings — recomputing")
    from tensorflow.keras.models import load_model
    model_fn, scale = VARIANTS[variant]
    t0 = time.time()
    dend, spine = predict_whole(load_model(model_fn, compile=False), pt.load_raw(stack_path), scale)
    spine = clean_spines(dend, spine)
    CACHE.mkdir(parents=True, exist_ok=True)
    for fn, arr in ((dfn, dend), (sfn, spine)):
        pt._save_atomic(fn, arr)
    pfn.write_text(json.dumps(cache_params(variant)))
    print(f"  {variant}: inference {time.time() - t0:.0f} s (cached)")
    return dend, spine


# ── scoring ──
def samples_with_masks(stem, labs):
    """Scored spot-check samples (y/n) with a bounding box and their own ROI mask in it,
    enlarged by the matching tolerance so detection can be tested locally."""
    t = scored(stem)
    t = t[t["verdict"].isin(["y", "n"])].reset_index(drop=True)
    rz = int(MATCH_DILATION_Z_UM // pt.DIMENSIONS["z"])
    ry = int(MATCH_DILATION_XY_UM // pt.DIMENSIONS["xy"])
    boxes = []
    objs = {m: ndimage.find_objects(lab) for m, lab in labs.items()}
    for _, r in t.iterrows():
        lab = labs[r["model"]]
        sl = objs[r["model"]][int(r["spine_id"]) - 1]
        box = tuple(slice(max(s.start - p, 0), min(s.stop + p, n))
                    for s, p, n in zip(sl, (rz, ry, ry), lab.shape))
        mask = dilate(lab[box] == r["spine_id"], MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)
        boxes.append((box, mask))
    return t, boxes


def stratum(lab, near32, near16):
    """Per ROI of `lab` (descriptive only): 0 near a tile-32F and a tile-16F ROI, 1 tile-32F only,
    2 tile-16F only, 3 near neither ("new")."""
    n = int(lab.max())
    m32 = np.bincount(lab[near32], minlength=n + 1)[1:] > 0
    m16 = np.bincount(lab[near16], minlength=n + 1)[1:] > 0
    return np.select([m32 & m16, m32, m16], [0, 1, 2], default=3)


UNIVERSE = ("only_16F", "only_32F", "both_32F")   # real spines found by tile 16F or 32F, counted once


def estimates(t, det, sizes, idx=None):
    """Weighted real / not-spine totals and how many the variant detects (one stack);
    idx = bootstrap row indices per group. NaN if a group with ROIs has no scored samples."""
    out = {k: 0.0 for k in ("real", "real_found", "false", "false_found")}
    groups = t["group"].to_numpy()
    for g in UNIVERSE:
        n_g = sizes[g]
        rows = np.flatnonzero(groups == g)
        if n_g == 0:
            continue
        if not len(rows):
            return {k: np.nan for k in out}
        if idx is not None:
            rows = rows[idx[g]]
        y = t["verdict"].to_numpy()[rows] == "y"
        d = det[rows]
        w = n_g / len(rows)
        out["real"] += w * y.sum(); out["real_found"] += w * (y & d).sum()
        out["false"] += w * (~y).sum(); out["false_found"] += w * (~y & d).sum()
    return out


def ratios(e):
    div = lambda a, b: a / b if b else np.nan
    return {"recall": div(e["real_found"], e["real"]), "false_kept": div(e["false_found"], e["false"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", nargs="*", help="stacks (default: all scored)")
    args = ap.parse_args()
    stems = [Path(resolve_stack(s, None)).stem for s in args.stack] if args.stack else scored_stems()
    per_model, _ = load_settings("stable")
    cfg = per_model["DeepD3_32F"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, group_rows, per_stack = [], [], {v: [] for v in ALL}
    boot_data = []
    for stem in stems:
        stack_path = resolve_stack(stem, None)
        counts = json.loads((sc.SPOT_DIR / f"spotcheck_{stem}_counts.json").read_text())
        sizes = sc.group_sizes(counts)
        print(f"{stem}:")
        labs = {}
        for m in ("DeepD3_16F", "DeepD3_32F"):
            lab, _ = segment_stack(np.asarray(load_prediction(m, stack_path)[1]), per_model[m])
            labs[m] = lab
        key = scored(stem)[["model", "spine_id", "volume_um3"]]
        for m, lab in labs.items():
            k = key[key["model"] == m]
            vox = np.bincount(lab.ravel(), minlength=lab.max() + 1)[k["spine_id"].to_numpy()] * pt.VOXEL_UM3
            if not np.allclose(vox, k["volume_um3"].to_numpy()):
                raise SystemExit(f"{stem} {m}: tile segmentation does not match the spot-check key")
        t, boxes = samples_with_masks(stem, labs)
        near32 = dilate(labs["DeepD3_32F"] > 0, MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)
        near16 = dilate(labs["DeepD3_16F"] > 0, MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)
        for v in ALL:
            if v == "tile_32F":
                lab = labs["DeepD3_32F"]
            else:
                lab, _ = segment_stack(get_prediction(v, stack_path)[1], cfg)
                np.savez_compressed(OUT / f"labels_{v}_{stem}.npz", labels=lab)
            det = np.array([(lab[box][mask] > 0).any() for box, mask in boxes])
            st = stratum(lab, near32, near16)
            e = estimates(t, det, sizes)
            per_stack[v].append(e)
            boot_data.append((v, t, det, sizes, stem))
            r = ratios(e)
            n = int(lab.max())
            rows.append({"stack": stem, "variant": v, "n_rois": n, "n_near_both": int((st == 0).sum()),
                         "n_near_32F_only": int((st == 1).sum()), "n_near_16F_only": int((st == 2).sum()),
                         "n_new": int((st == 3).sum()), "frac_new": (st == 3).mean() if n else np.nan, **r})
            for g in ("only_16F", "only_32F", "both_32F", "both_16F"):
                sel = t["group"].to_numpy() == g
                y = t["verdict"].to_numpy() == "y"
                group_rows.append({"stack": stem, "variant": v, "group": g,
                                   "n_real": int((sel & y).sum()), "real_detected": int((sel & y & det).sum()),
                                   "n_false": int((sel & ~y).sum()), "false_detected": int((sel & ~y & det).sum())})
            print(f"  {v:15s} {n:5d} ROIs ({(st == 3).mean():.0%} near no tile ROI) | "
                  f"recall {r['recall']:.3f} | false kept {r['false_kept']:.3f}")
        del labs, near32, near16

    # pooled over stacks (sum totals), paired bootstrap: same resampled samples for every variant
    rng = np.random.default_rng(0)
    boots = {v: [] for v in ALL}
    for _ in range(N_BOOT):
        acc = {v: [] for v in ALL}
        draws = {}
        for v, t, det, sizes, stem in boot_data:
            if stem not in draws:
                draws[stem] = {g: rng.integers(0, n, n) for g, n in t["group"].value_counts().items()}
            acc[v].append(estimates(t, det, sizes, draws[stem]))
        for v in ALL:
            boots[v].append(ratios({k: sum(e[k] for e in acc[v]) for k in acc[v][0]}))
    base = pd.DataFrame(boots["tile_32F"])
    for v in ALL:
        tot = {k: sum(e[k] for e in per_stack[v]) for k in per_stack[v][0]}
        r = ratios(tot)
        b = pd.DataFrame(boots[v])
        row = {"stack": "ALL (pooled)", "variant": v,
               "n_rois": sum(x["n_rois"] for x in rows if x["variant"] == v and x["stack"] != "ALL (pooled)"),
               "n_new": sum(x["n_new"] for x in rows if x["variant"] == v and x["stack"] != "ALL (pooled)"), **r}
        for k in ("recall", "false_kept"):
            row[f"{k}_lo"], row[f"{k}_hi"] = b[k].quantile(0.025), b[k].quantile(0.975)
            diff = b[k] - base[k]
            row[f"{k}_diff"] = r[k] - ratios({kk: sum(e[kk] for e in per_stack["tile_32F"])
                                              for kk in per_stack["tile_32F"][0]})[k]
            row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = diff.quantile(0.025), diff.quantile(0.975)
        row["frac_new"] = row["n_new"] / row["n_rois"]
        rows.append(row)
    pd.DataFrame(group_rows).to_csv(OUT / "modes_by_group.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "modes_summary.csv", index=False)
    show = ["stack", "variant", "n_rois", "frac_new", "recall", "recall_lo", "recall_hi", "recall_diff",
            "recall_diff_lo", "recall_diff_hi", "false_kept", "false_kept_lo", "false_kept_hi",
            "false_kept_diff", "false_kept_diff_lo", "false_kept_diff_hi"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res[[c for c in show if c in res]].assign(stack=res["stack"].str[:16]).round(3).to_string(index=False))
        g = pd.DataFrame(group_rows).groupby(["variant", "group"])[["n_real", "real_detected", "n_false",
                                                                  "false_detected"]].sum()
        print(g.to_string())
    print(f"\nSaved → {OUT / 'modes_summary.csv'}\nSaved → {OUT / 'modes_by_group.csv'}")


if __name__ == "__main__":
    main()
