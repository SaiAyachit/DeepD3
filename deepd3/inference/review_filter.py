"""
review_filter.py — look at what the spine filter (spine_filter.py) keeps and removes.

Two views of one stack (default m34_960_d3, the stack where the filter is weakest):

1. Whole stack, unblinded — browse and get a feel for the rejections:
   review_<stack>.tif        8-bit Fiji composite of the full stack: ch1 raw (green),
                             ch2 outlines of KEPT 32F spines (white), ch3 outlines of REJECTED
                             spines (magenta). Toggle channels in Image > Color > Channels Tool.
   review_<stack>_rejected_rois.zip
                             ImageJ ROI set for the ORIGINAL stack (data/processed/<stack>.tif):
                             every rejected spine on its centre slice, named
                             "<rank> p0.12 id<spine_id>", most confidently rejected first.
                             Clicking one jumps to it; Image > Zoom > To Selection zooms in.

2. Blinded sample — a fair estimate of what the filter gets wrong:
   review_<stack>_gallery.tif  crops like the spot check (t = sample_id, 11 planes, magenta
                               outline), a random mix of 40 rejected and 20 kept spines in random
                               order, none of them spot-check samples
   review_<stack>.csv          sheet to fill: verdict y / n / ? (+ note), as in the spot check
   review_<stack>_key.csv      which samples were kept or rejected, p_real — do not open while
                               scoring
   review_<stack>_rois.zip     ROI set for the original stack ('<id> crop' / '<id> spine')

Then:  python deepd3/inference/review_filter.py --score
       fraction of real spines among the rejected (= real spines the filter throws away) and
       among the kept (= precision after filtering), with 95% intervals, scaled to the stack.

Run from the repo root after spine_filter.py (needs results/spine_filter/spines32F_filtered_*.csv):
  python deepd3/inference/review_filter.py                    # m34_960_d3
  python deepd3/inference/review_filter.py --stack m34_960_d1 --n-rejected 40 --n-kept 20
  python deepd3/inference/review_filter.py --no-full-tiff     # skip the ~0.8 GB whole-stack TIFF
"""
#python deepd3/inference/review_filter.py

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from roifile import roiwrite

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spot_check as sc
import spine_filter as sf
from compare_models import segment_stack, to_uint8, _lut
from inspect_plane import load_prediction, resolve_stack

OUT = sf.OUT / "review"
NZ, NXY = 11, 96          # gallery crop: planes, pixels (as in the spot check)
REJECTED_COLOR = b"\xff\xff\x00\xff"   # ImageJ ARGB magenta


def load_filtered(stem):
    fn = sf.OUT / f"spines32F_filtered_{stem}.csv"
    if not fn.exists():
        raise SystemExit(f"{fn} not found — run spine_filter.py first")
    return pd.read_csv(fn)


def labels_for(stack_path, f):
    """32F label image with the IDs used in the filtered table (checked by volume)."""
    lab, n = segment_stack(np.asarray(load_prediction(sf.MODEL, stack_path)[1]), sf.model_setting())
    vox = np.bincount(lab.ravel(), minlength=n + 1)[1:] * pt.VOXEL_UM3
    if n != len(f) or not np.allclose(vox[f["spine_id"].to_numpy() - 1], f["volume_um3"].to_numpy()):
        raise SystemExit("Segmentation does not match the filtered table — re-run spine_filter.py")
    return lab


def plane_outlines(lab):
    """In-plane boundary pixels of every label (a 4-neighbour in the same plane differs)."""
    b = np.zeros(lab.shape, dtype=bool)
    for axis in (1, 2):
        d = np.diff(lab, axis=axis) != 0
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        b[tuple(lo)] |= d
        b[tuple(hi)] |= d
    return b & (lab > 0)


def write_full_tiff(stem, stack_path, lab, keep_ids):
    keep = np.zeros(lab.max() + 1, dtype=bool)
    keep[keep_ids] = True
    edge = plane_outlines(lab)
    kept = edge & keep[lab]
    rejected = edge & ~keep[lab] & (lab > 0)
    del edge
    data = np.stack([to_uint8(pt.load_raw(stack_path)), kept.astype(np.uint8) * 255,
                     rejected.astype(np.uint8) * 255], axis=1)
    del kept, rejected
    fn = OUT / f"review_{stem}.tif"
    tifffile.imwrite(fn, data, imagej=True,
                     resolution=(1 / pt.DIMENSIONS['xy'], 1 / pt.DIMENSIONS['xy']),
                     metadata={"axes": "ZCYX", "mode": "composite", "unit": "um",
                               "spacing": pt.DIMENSIONS['z'],
                               "LUTs": [_lut((0, 1, 0)), _lut((1, 1, 1)), _lut((1, 0, 1))]})
    print(f"  Saved → {fn} (ch1 raw, ch2 kept outlines, ch3 rejected outlines)")


def write_rejected_rois(stem, lab, f):
    rej = f[~f["keep"]].sort_values("p_real")
    rois = []
    for rank, r in enumerate(rej.itertuples(), start=1):
        z, y, x = (int(round(v)) for v in (r.z_px, r.y_px, r.x_px))
        mask = sc.crop(lab, z, y, x, 1, NXY)[0] == r.spine_id
        if not mask.any():   # centroid plane misses a curved ROI: use its largest plane
            zz = np.argmax((sc.crop(lab, z, y, x, NZ, NXY) == r.spine_id).sum(axis=(1, 2)))
            z = z - NZ // 2 + int(zz)
            mask = sc.crop(lab, z, y, x, 1, NXY)[0] == r.spine_id
        roi = sc.outline_roi(mask, y - NXY // 2, x - NXY // 2, f"{rank:04d} p{r.p_real:.2f} id{r.spine_id}")
        if roi is not None:
            roi.position = z + 1
            roi.stroke_color, roi.stroke_width = REJECTED_COLOR, 1
            rois.append(roi)
    fn = OUT / f"review_{stem}_rejected_rois.zip"
    fn.unlink(missing_ok=True)
    roiwrite(fn, rois, name=[r.name for r in rois])
    print(f"  Saved → {fn} ({len(rois)} rejected spines, most confidently rejected first)")


def write_gallery(stem, stack_path, lab, f, args, rng):
    sheet_fn = OUT / f"review_{stem}.csv"
    if sc.sheet_has_verdicts(sheet_fn) and not args.force:
        print(f"  {sheet_fn.name} already has verdicts — gallery not re-sampled (use --force)")
        return
    pool = f[~f["in_training"].astype(bool)]
    picks = []
    for kept, n in ((False, args.n_rejected), (True, args.n_kept)):
        g = pool[pool["keep"] == kept]
        picks.append(g.iloc[rng.choice(len(g), size=min(n, len(g)), replace=False)])
    key = pd.concat(picks)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key = pd.DataFrame({"sample_id": np.arange(1, len(key) + 1), "spine_id": key["spine_id"],
                        "z": np.rint(key["z_px"]).astype(int), "y": np.rint(key["y_px"]).astype(int),
                        "x": np.rint(key["x_px"]).astype(int), "z_min": key["z_min"], "z_max": key["z_max"],
                        "volume_um3": key["volume_um3"], "p_real": key["p_real"],
                        "stratum": np.where(key["keep"], "kept", "rejected"), "model": sf.MODEL})
    raw = pt.load_raw(stack_path)
    frames = np.zeros((len(key), NZ, 2, NXY, NXY), dtype=np.uint16)
    for i, r in key.iterrows():
        frames[i, :, 0] = sc.crop(raw, r.z, r.y, r.x, NZ, NXY)
        frames[i, :, 1] = sc.outline(sc.crop(lab, r.z, r.y, r.x, NZ, NXY) == r.spine_id)
    lo, hi = np.percentile(raw[::4], [1, 99.8])
    del raw
    tifffile.imwrite(OUT / f"review_{stem}_gallery.tif", frames, imagej=True,
                     resolution=(1 / pt.DIMENSIONS['xy'], 1 / pt.DIMENSIONS['xy']),
                     metadata={"axes": "TZCYX", "mode": "composite", "unit": "um",
                               "spacing": pt.DIMENSIONS['z'], "Ranges": (float(lo), float(hi), 0.0, 1.0),
                               "LUTs": [_lut((0, 1, 0)), _lut((1, 0, 1))]})
    sc.make_sheet(key, NZ).to_csv(sheet_fn, index=False)
    key.to_csv(OUT / f"review_{stem}_key.csv", index=False)
    rois = sc.make_rois(key, {sf.MODEL: lab}, NXY)
    roi_fn = OUT / f"review_{stem}_rois.zip"
    roi_fn.unlink(missing_ok=True)
    roiwrite(roi_fn, rois, name=[r.name for r in rois])
    print(f"  Saved → {OUT / f'review_{stem}_gallery.tif'} ({len(key)} frames: "
          f"{key['stratum'].value_counts().to_dict()})\n  Saved → {sheet_fn}\n  Saved → {roi_fn}")


def score(stem):
    sheet_fn = OUT / f"review_{stem}.csv"
    if not sc.sheet_has_verdicts(sheet_fn):
        raise SystemExit(f"{sheet_fn} has no verdicts yet")
    key = pd.read_csv(OUT / f"review_{stem}_key.csv")
    sheet = sc.read_sheet(sheet_fn)
    sc.check_sheet(sheet, key, sheet_fn.name)
    sheet["sample_id"] = sheet["sample_id"].astype(int)
    d = key.merge(sheet[["sample_id", "verdict", "note"]], on="sample_id")
    d["v"] = d["verdict"].fillna("").astype(str).str.strip().str.lower()
    f = load_filtered(stem)
    pool = f[~f["in_training"].astype(bool)]
    sizes = {"rejected": int((~pool["keep"]).sum()), "kept": int(pool["keep"].sum())}
    rows = []
    for stratum in ("rejected", "kept"):
        s = d[(d["stratum"] == stratum) & d["v"].isin(["y", "n"])]
        p, lo, hi = sc.wilson(int((s["v"] == "y").sum()), len(s))
        rows.append({"stratum": stratum, "n_in_stack": sizes[stratum], "n_scored": len(s),
                     "frac_real": p, "ci_low": lo, "ci_high": hi, "est_real_in_stack": sizes[stratum] * p})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"review_{stem}_scores.csv", index=False)
    print(t.round(3).to_string(index=False))
    r, k = t.set_index("stratum").loc["rejected"], t.set_index("stratum").loc["kept"]
    print(f"\nRejected spines that are real: {r.frac_real:.0%} ({r.ci_low:.0%}-{r.ci_high:.0%}) → about "
          f"{r.est_real_in_stack:.0f} real spines removed of {r.n_in_stack}")
    print(f"Kept spines that are real (precision after filtering): {k.frac_real:.0%} ({k.ci_low:.0%}-{k.ci_high:.0%})")
    print(f"Saved → {OUT / f'review_{stem}_scores.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", default="m34_960_d3", help="index or unique part of the stack name")
    ap.add_argument("--n-rejected", type=int, default=40)
    ap.add_argument("--n-kept", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-full-tiff", action="store_true", help="skip the whole-stack TIFF")
    ap.add_argument("--force", action="store_true", help="re-sample a gallery that already has verdicts")
    ap.add_argument("--score", action="store_true", help="summarise the filled-in review sheet")
    args = ap.parse_args()

    stack_path = resolve_stack(args.stack, None)
    stem = Path(stack_path).stem
    if args.score:
        return score(stem)
    OUT.mkdir(parents=True, exist_ok=True)
    f = load_filtered(stem)
    print(f"{stem}: {int(f['keep'].sum())} kept, {int((~f['keep']).sum())} rejected of {len(f)} 32F spines")
    lab = labels_for(stack_path, f)
    rng = np.random.default_rng([args.seed, pt.stack_paths.index(stack_path)])
    write_gallery(stem, stack_path, lab, f, args, rng)
    write_rejected_rois(stem, lab, f)
    if not args.no_full_tiff:
        write_full_tiff(stem, stack_path, lab, f.loc[f["keep"], "spine_id"].to_numpy())


if __name__ == "__main__":
    main()
