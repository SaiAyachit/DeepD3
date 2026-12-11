"""
spot_check_whole.py — blinded spot check of DeepD3 32F with whole-image inference
(Stack.predictWholeImage, recommended by the DeepD3 authors), to get its precision and to see
whether the ROIs it finds where the tile-based models found nothing are real spines.

The comparison with the existing labels (inference_modes.py) gave its recall on spines the tile
models found, but not its precision: its ROIs are not the ones you scored. This samples its own
ROIs (same cleaning and ROI settings as the pipeline), per scored stack, from three groups:
  whole_near    whole-image ROI near a tile-32F or tile-16F ROI       (default 30)
  whole_new     whole-image ROI near no tile ROI (0.5 µm xy / 1 µm z)  (default 20)
  tile_control  tile-32F ROI, as in the first spot check               (default 10)
The control is scored blind alongside, so the tile-32F precision of this session can be compared
with the earlier spot check (scorer consistency), and controls that were also sampled before are
compared verdict by verdict.

Step 1 — sample (run from the repo root; needs inference_modes.py output):
  python deepd3/inference/spot_check_whole.py
Writes to results/spot_check_whole/, same layout and Fiji use as the first spot check:
  spotcheck_whole_<stack>.csv        the sheet to fill in (verdict y / n / ?, note e.g. split)
  spotcheck_whole_<stack>.tif        crops: t = sample_id, 11 planes, raw green, ROI magenta
  spotcheck_whole_<stack>_rois.zip   ROI set for the ORIGINAL stack ('<id> crop', '<id> spine')
  spotcheck_whole_<stack>_key.csv    group of each sample — do not open while scoring
  spotcheck_whole_<stack>_counts.json  group sizes for the estimates

Step 2 — score exactly as before (see spot_check.py): Fiji, look through crop_z_first..last,
verdict y = real spine, n = not a spine, ? = can't tell; note "split" / "merged".

Step 3 — results:
  python deepd3/inference/spot_check_whole.py --score
  precision of whole_32F (stratified: near + new, weighted by group sizes) vs tile 32F from the
  first spot check, fraction real of its new ROIs, tile-32F control precision (same session), and
  relative recall of whole and tile 32F with the real spines only whole-image inference finds
  added to the universe. Intervals: bootstrap resampling both spot checks within their groups.
  The first spot check's detections are cached in first_detections_<stack>.csv (redone if the
  sheet or the whole_32F labels change).
  → results/spot_check_whole/whole_scores.csv, SPOT_CHECK_WHOLE_LOG.md (written by hand)
"""
#python deepd3/inference/spot_check_whole.py

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from roifile import roiwrite

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spot_check as sc
from compare_models import MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM, segment_stack, dilate, _lut
from example_crops import scored_stems
from inspect_plane import load_settings, load_prediction, resolve_stack
import inference_modes as im

OUT = pt.OUT_DIR / "spot_check_whole"
VARIANT = "whole_32F"
GROUPS = ("whole_near", "whole_new", "tile_control")
N_BOOT = 4000


def whole_labels(stem, stack_path, cfg):
    fn = im.OUT / f"labels_{VARIANT}_{stem}.npz"
    if fn.exists():
        return np.load(fn)["labels"]
    lab, _ = segment_stack(im.get_prediction(VARIANT, stack_path)[1], cfg)
    return lab


def sample_stack(stack_path, args, rng, per_model):
    stem = Path(stack_path).stem
    sheet_fn = OUT / f"spotcheck_whole_{stem}.csv"
    if sc.sheet_has_verdicts(sheet_fn) and not args.force:
        print(f"{stem}: {sheet_fn.name} already has verdicts — skipped (use --force to overwrite)")
        return
    cfg = per_model["DeepD3_32F"]
    spine_w = im.get_prediction(VARIANT, stack_path)[1]
    lab_w = whole_labels(stem, stack_path, cfg)
    spine_t = np.asarray(load_prediction("DeepD3_32F", stack_path)[1])
    lab_t, n_t = segment_stack(spine_t, cfg)
    lab_16, _ = segment_stack(np.asarray(load_prediction("DeepD3_16F", stack_path)[1]), per_model["DeepD3_16F"])
    near32 = dilate(lab_t > 0, MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)
    near16 = dilate(lab_16 > 0, MATCH_DILATION_XY_UM, MATCH_DILATION_Z_UM)
    st = im.stratum(lab_w, near32, near16)
    del lab_16, near32, near16
    ids_w = np.arange(1, len(st) + 1)
    pools = {"whole_near": ids_w[st < 3], "whole_new": ids_w[st == 3], "tile_control": np.arange(1, n_t + 1)}
    n_want = {"whole_near": args.n_near, "whole_new": args.n_new, "tile_control": args.n_control}

    def pick(pool, n):
        return np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))

    parts = []
    for g in GROUPS:
        sel = pick(pools[g], n_want[g])
        lab, sp, model = (lab_t, spine_t, "tile_32F") if g == "tile_control" else (lab_w, spine_w, VARIANT)
        parts.append(sc.roi_info(lab, sel, sp).assign(group=g, model=model))
    key = pd.concat(parts, ignore_index=True)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key.insert(0, "sample_id", np.arange(1, len(key) + 1))
    if key.empty:
        print(f"{stem}: nothing to sample — skipped")
        return

    raw = pt.load_raw(stack_path)
    labs = {VARIANT: lab_w, "tile_32F": lab_t}
    nz, nxy = args.crop_planes, args.crop_px
    frames = np.zeros((len(key), nz, 2, nxy, nxy), dtype=np.uint16)
    for i, r in key.iterrows():
        frames[i, :, 0] = sc.crop(raw, r.z, r.y, r.x, nz, nxy)
        frames[i, :, 1] = sc.outline(sc.crop(labs[r.model], r.z, r.y, r.x, nz, nxy) == r.spine_id)
    rois = sc.make_rois(key, labs, nxy)
    lo, hi = np.percentile(raw[::4], [1, 99.8])
    del raw, labs, lab_w, lab_t

    OUT.mkdir(parents=True, exist_ok=True)
    tif_fn = OUT / f"spotcheck_whole_{stem}.tif"
    tifffile.imwrite(
        tif_fn, frames, imagej=True,
        resolution=(1 / pt.DIMENSIONS["xy"], 1 / pt.DIMENSIONS["xy"]),
        metadata={"axes": "TZCYX", "mode": "composite", "unit": "um", "spacing": pt.DIMENSIONS["z"],
                  "Ranges": (float(lo), float(hi), 0.0, 1.0), "LUTs": [_lut((0, 1, 0)), _lut((1, 0, 1))]})
    sc.make_sheet(key, nz).to_csv(sheet_fn, index=False)
    key.to_csv(OUT / f"spotcheck_whole_{stem}_key.csv", index=False)
    counts = {"variant": VARIANT, "setting": cfg, "n_whole": int(len(st)), "n_tile_32F": int(n_t),
              **{f"n_{g}": int(len(pools[g])) for g in GROUPS}, "seed": args.seed,
              "dilate_xy_um": MATCH_DILATION_XY_UM, "dilate_z_um": MATCH_DILATION_Z_UM}
    (OUT / f"spotcheck_whole_{stem}_counts.json").write_text(json.dumps(counts, indent=2))
    roi_fn = OUT / f"spotcheck_whole_{stem}_rois.zip"
    roi_fn.unlink(missing_ok=True)
    roiwrite(roi_fn, rois, name=[r.name for r in rois])
    print(f"{stem}: whole_32F {len(st)} ROIs ({len(pools['whole_new'])} near no tile ROI) | tile 32F {n_t} | "
          f"sampled {key['group'].value_counts().to_dict()}\n  Saved → {sheet_fn}\n  Saved → {tif_fn} "
          f"({len(key)} frames)\n  Saved → {roi_fn}")


# ── scoring ──
def load_scored(stem):
    sheet_fn = OUT / f"spotcheck_whole_{stem}.csv"
    if not sc.sheet_has_verdicts(sheet_fn):
        return None
    sheet = sc.read_sheet(sheet_fn)
    key = pd.read_csv(OUT / f"spotcheck_whole_{stem}_key.csv")
    sc.check_sheet(sheet, key, sheet_fn.name)
    sheet["sample_id"] = sheet["sample_id"].astype(int)
    d = key.merge(sheet[["sample_id", "verdict", "note"]], on="sample_id")
    d["verdict"] = d["verdict"].fillna("").astype(str).str.strip().str.lower()
    d["note"] = d["note"].fillna("").astype(str).str.strip().str.lower()
    return d


def first_spot_check(stem):
    """First spot check of this stack: its scored samples (y/n) with whether tile 32F and whole 32F
    detect each one (as in inference_modes.py; cached), group sizes, and the earlier verdicts of
    tile-32F ROIs."""
    counts = json.loads((sc.SPOT_DIR / f"spotcheck_{stem}_counts.json").read_text())
    cache = OUT / f"first_detections_{stem}.csv"
    sources = [sc.SPOT_DIR / f"spotcheck_{stem}.csv", im.OUT / f"labels_{VARIANT}_{stem}.npz"]
    if cache.exists() and all(not f.exists() or f.stat().st_mtime < cache.stat().st_mtime for f in sources):
        t = pd.read_csv(cache, keep_default_na=False)
    else:
        stack_path = resolve_stack(stem, None)
        per_model, _ = load_settings("stable")
        labs = {m: segment_stack(np.asarray(load_prediction(m, stack_path)[1]), per_model[m])[0]
                for m in ("DeepD3_16F", "DeepD3_32F")}
        t, boxes = im.samples_with_masks(stem, labs)
        for name, lab in (("det_tile", labs["DeepD3_32F"]),
                          ("det_whole", whole_labels(stem, stack_path, per_model["DeepD3_32F"]))):
            t[name] = [bool((lab[box][mask] > 0).any()) for box, mask in boxes]
        t = t[["sample_id", "model", "spine_id", "group", "verdict", "det_tile", "det_whole"]]
        t.to_csv(cache, index=False)
        del labs
    old = t[t["model"] == "DeepD3_32F"].set_index("spine_id")["verdict"]
    return {"t": t, "sizes": sc.group_sizes(counts), "old_32F": old}


def first_totals(ref, idx=None):
    """Weighted totals from the first spot check: tile-32F real spines / ROIs (precision), the
    recall universe U (real spines found by tile 16F or 32F) and how many tile / whole 32F find."""
    t, sizes = ref["t"], ref["sizes"]
    e_t = im.estimates(t, t["det_tile"].to_numpy(bool), sizes, idx)
    e_w = im.estimates(t, t["det_whole"].to_numpy(bool), sizes, idx)
    real32 = 0.0
    for g in ("both_32F", "only_32F"):
        rows = np.flatnonzero(t["group"].to_numpy() == g)
        if sizes[g] == 0:
            continue
        if idx is not None:
            rows = rows[idx[g]]
        real32 += sizes[g] * (t["verdict"].to_numpy()[rows] == "y").mean()
    return {"real32": real32, "n32": sizes["both_32F"] + sizes["only_32F"], "U": e_t["real"],
            "found_tile": e_t["real_found"], "found_whole": e_w["real_found"]}


def totals(d, counts, idx=None):
    """Weighted real / all ROIs of whole_32F (near + new) and of the tile control."""
    out = {}
    for g in GROUPS:
        rows = d[(d["group"] == g) & d["verdict"].isin(["y", "n"])]
        y = (rows["verdict"] == "y").to_numpy(float)
        if idx is not None and len(y):
            y = y[idx[g]]
        n_g = counts[f"n_{g}"]
        out[g] = (n_g * y.mean() if len(y) else (0.0 if n_g == 0 else np.nan), n_g, len(y))
    return out


def score(args):
    stems = [s for s in scored_stems() if (OUT / f"spotcheck_whole_{s}_key.csv").exists()]
    rows, per = [], []
    for stem in stems:
        d = load_scored(stem)
        if d is None:
            print(f"{stem}: no verdicts yet — skipped")
            continue
        counts = json.loads((OUT / f"spotcheck_whole_{stem}_counts.json").read_text())
        ref = first_spot_check(stem)
        per.append((stem, d, counts, ref))
        for g in GROUPS:
            s = d[(d["group"] == g)]
            v = s["verdict"]
            k, n = int((v == "y").sum()), int(v.isin(["y", "n"]).sum())
            p, lo, hi = sc.wilson(k, n)
            rows.append({"stack": stem, "row": g, "n_sampled": len(s), "n_scored": n, "n_real": k,
                         "frac_real": p, "ci_low": lo, "ci_high": hi, "n_in_stack": counts[f"n_{g}"],
                         "n_split": int((s["note"].str.contains("split") & (v == "y")).sum())})
        c = d[(d["group"] == "tile_control") & d["verdict"].isin(["y", "n"])]
        again = c[c["spine_id"].isin(ref["old_32F"].index)]
        if len(again):
            same = (again["verdict"].to_numpy() == ref["old_32F"].loc[again["spine_id"]].to_numpy()).sum()
            print(f"{stem}: {len(again)} control ROIs were also scored in the first spot check — "
                  f"{same} same verdict")
    if not per:
        raise SystemExit(f"No scored sheets in {OUT}")

    def estimate(items, idxs=None):
        """Pooled metrics. Tile-32F precision and the recall terms come from the first spot check
        (many more samples than the 10 controls); whole-32F precision and its real new ROIs from
        this one. idxs: per stack, bootstrap indices {'new': {group: idx}, 'first': {group: idx}}."""
        s = dict.fromkeys(("tw", "tn", "tt", "nt", "new_real", "n_new", "real32", "n32", "U", "found_t",
                           "found_w"), 0.0)
        for k, (stem, d, counts, ref) in enumerate(items):
            t = totals(d, counts, idxs[k]["new"] if idxs else None)
            f = first_totals(ref, idxs[k]["first"] if idxs else None)
            s["tw"] += t["whole_near"][0] + t["whole_new"][0]; s["tn"] += t["whole_near"][1] + t["whole_new"][1]
            s["tt"] += t["tile_control"][0]; s["nt"] += t["tile_control"][1]
            s["new_real"] += t["whole_new"][0]; s["n_new"] += t["whole_new"][1]
            s["real32"] += f["real32"]; s["n32"] += f["n32"]
            s["U"] += f["U"]; s["found_t"] += f["found_tile"]; s["found_w"] += f["found_whole"]
        # recall universe: real spines found by tile 16F/32F (U) + real whole ROIs near no tile ROI
        univ = s["U"] + s["new_real"]
        return {"precision_whole": s["tw"] / s["tn"], "precision_tile": s["real32"] / s["n32"],
                "precision_tile_control": s["tt"] / s["nt"],
                "frac_new_real": s["new_real"] / s["n_new"] if s["n_new"] else np.nan,
                "recall_whole": (s["found_w"] + s["new_real"]) / univ, "recall_tile": s["found_t"] / univ,
                "recall_whole_old_universe": s["found_w"] / s["U"], "recall_tile_old_universe": s["found_t"] / s["U"],
                "n_rois_whole": s["tn"], "n_rois_tile": s["n32"],
                "real_spines_whole": s["tw"], "real_spines_tile": s["real32"]}

    def draw(rng, groups, n_of):
        return {g: rng.integers(0, n_of(g), n_of(g)) if n_of(g) else np.array([], int) for g in groups}

    def boot(items):
        # the two spot checks are independent samples, each resampled within its groups
        rng = np.random.default_rng(0)
        out = []
        for _ in range(N_BOOT):
            idxs = []
            for _, d, _, ref in items:
                ok = d[d["verdict"].isin(["y", "n"])]
                ft = ref["t"]
                idxs.append({"new": draw(rng, GROUPS, lambda g: int((ok["group"] == g).sum())),
                             "first": draw(rng, ft["group"].unique(), lambda g: int((ft["group"] == g).sum()))})
            out.append(estimate(items, idxs))
        return pd.DataFrame(out)

    res = []
    for items, name in [([p], p[0]) for p in per] + ([(per, "ALL (pooled)")] if len(per) > 1 else []):
        e, b = estimate(items), boot(items)
        for x in (e, b):
            x["diff_precision"] = x["precision_whole"] - x["precision_tile"]
            x["diff_recall"] = x["recall_whole"] - x["recall_tile"]
            x["ratio_real_spines"] = x["real_spines_whole"] / x["real_spines_tile"]
        row = {"stack": name, **e}
        for k in e:
            row[f"{k}_lo"], row[f"{k}_hi"] = b[k].quantile(0.025), b[k].quantile(0.975)
        res.append(row)
    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(res)], ignore_index=True)
    out.to_csv(OUT / "whole_scores.csv", index=False)
    r = pd.DataFrame(res).assign(stack=lambda x: x["stack"].str[:16])
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(pd.DataFrame(rows).assign(stack=lambda x: x["stack"].str[:16]).round(3).to_string(index=False))
        for keys in (["precision_whole", "precision_tile", "diff_precision", "precision_tile_control"],
                     ["recall_whole", "recall_tile", "diff_recall", "frac_new_real"],
                     ["recall_whole_old_universe", "recall_tile_old_universe", "ratio_real_spines"]):
            cols = ["stack"] + [c for k in keys for c in (k, f"{k}_lo", f"{k}_hi")]
            print(r[cols].round(3).to_string(index=False))
    print(f"\nSaved → {OUT / 'whole_scores.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", nargs="*", help="stacks (default: the stacks of the first spot check)")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--n-near", type=int, default=30)
    ap.add_argument("--n-new", type=int, default=20)
    ap.add_argument("--n-control", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-px", type=int, default=96)
    ap.add_argument("--crop-planes", type=int, default=11)
    ap.add_argument("--force", action="store_true", help="overwrite a sheet that already has verdicts")
    args = ap.parse_args()
    if args.score:
        return score(args)
    per_model, _ = load_settings("stable")
    stacks = [resolve_stack(s, None) for s in args.stack] if args.stack else [resolve_stack(s, None)
                                                                                for s in scored_stems()]
    for stack_path in stacks:
        # seeded per stack, different stream from the first spot check
        rng = np.random.default_rng([args.seed, 2, pt.stack_paths.index(stack_path)])
        sample_stack(stack_path, args, rng, per_model)


if __name__ == "__main__":
    main()
