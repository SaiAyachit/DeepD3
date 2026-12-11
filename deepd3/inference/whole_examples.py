"""
whole_examples.py — example regions comparing two whole-image pipelines with the hand verdicts:
  yellow   whole-image 32F + DeepD3's cleanup (batch.py: cleanDendrite3D + cleanSpines), no filter
  green    whole-image 32F + our spine filter (our cleaning; filter trained on the OTHER scored
           stacks, as in whole_tune.py's fixed comparison)
  red, dashed  ROIs whole-image 32F detected (our cleaning, unfiltered) that the pipeline removed
  markers  hand verdicts from both spot checks: circle = real spine (y), cross = not a spine (n)
One row per region: raw image | DeepD3 cleanup | our filter | both pipelines overlaid (blue = kept
by both, i.e. the ROIs share a voxel; yellow = cleanup only; green = our filter only). Each panel is a maximum projection
over the region's planes; ROI outlines are their projection over the same planes.

Regions are picked automatically per scored stack (the window with the most hand-scored samples,
preferring ones where the two pipelines disagree), or given with --region stack:z:y:x.
Needs whole_tune.py output (maps, features).
  python deepd3/inference/whole_examples.py
  python deepd3/inference/whole_examples.py --region m38_960_d2:20:400:600 --size 192 --half_z 3
  python deepd3/inference/whole_examples.py --full m34_960_d1 --slab 25
Output: results/whole_tune/examples_whole.png (+ examples_whole.csv: regions and counts);
  with --full: results/whole_tune/full_<stack>/full_projection.png (all planes), slab_zAAA-BBB.png
  (one page per z-slab) and counts.csv. Outlines there are drawn solid (removed = red).
"""
#python deepd3/inference/whole_examples.py

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spine_filter as sf
import whole_tune as wt
from compare_models import segment_stack
from inspect_plane import load_settings, resolve_stack

YELLOW, GREEN, REMOVED, BOTH = "#ffd21f", "#2ee05a", "#ff5a5a", "#4f8cff"
REAL, NOT = "#22d3ee", "#ff3df2"


def held_out_keep(stem, stems, data, frame_t, f=None):
    """Our filter's keep decision for every ROI of `stem`, trained on the other scored stacks
    (retain 0.95); for an unscored stack (features f given) that is all scored stacks."""
    others = [s for s in stems if s != stem]
    tr = pd.concat([wt.training_rows(*data[s], frame_t[s], s) for s in others], ignore_index=True)
    tr["train_weight"] = 1.0 / tr.groupby("stack")["stack"].transform("size")
    tr["frame_weight"] = tr["frame_weight"] / tr.groupby("stack")["frame_weight"].transform("sum")
    f = data[stem][0] if f is None else f
    p = sf.fit(wt.KIND, tr).predict_proba(sf.design(f))[:, 1]
    keep = np.zeros(len(f) + 1, bool)
    keep[f["spine_id"].to_numpy()] = p >= wt.oof_thresholds(tr)[0.95]
    return keep


def sample_points(t, boxes):
    """Centre (z, y, x) of each hand-scored sample's own ROI."""
    pts = []
    for box, own, _ in boxes:
        c = np.array(np.nonzero(own)).mean(axis=1) + [s.start for s in box]
        pts.append(c)
    return t.assign(z=[p[0] for p in pts], y=[p[1] for p in pts], x=[p[2] for p in pts], row=np.arange(len(t)))


def pick_region(pts, lab_w, keep_f, lab_c, size, half_z, shape):
    """Window with the most scored samples (both verdicts present), plus disagreements."""
    best, best_score = None, -1
    for _, r in pts.iterrows():
        z, y, x = int(round(r.z)), int(round(r.y)), int(round(r.x))
        z0, y0, x0 = max(z - half_z, 0), int(np.clip(y - size // 2, 0, shape[1] - size)), int(np.clip(x - size // 2, 0, shape[2] - size))
        sl = (slice(z0, min(z + half_z + 1, shape[0])), slice(y0, y0 + size), slice(x0, x0 + size))
        inside = pts[(pts.z >= sl[0].start) & (pts.z < sl[0].stop) & (pts.y >= y0) & (pts.y < y0 + size)
                     & (pts.x >= x0) & (pts.x < x0 + size)]
        ids = np.unique(lab_w[sl]); ids = ids[ids > 0]
        cleaned_ids = np.unique(lab_c[sl]); cleaned_ids = cleaned_ids[cleaned_ids > 0]
        disagree = abs(int(keep_f[ids].sum()) - len(cleaned_ids))
        score = 4 * len(inside) + 3 * min((inside.verdict == "y").sum(), (inside.verdict == "n").sum()) + disagree
        if score > best_score:
            best, best_score = sl, score
    return best


def outlines(ax, lab_sl, ids, colour, dashed=False):
    """Contour of each ROI's projection over the region's planes."""
    proj = np.where(np.isin(lab_sl, ids), lab_sl, 0).max(axis=0)
    for i in np.unique(proj[proj > 0]):
        ax.contour(proj == i, levels=[0.5], colors=[colour], linewidths=1.3 if not dashed else 1.1,
                   linestyles="--" if dashed else "-")


def boundary_rgba(lab2d, colour):
    """Outline image of every ROI in a projected label image (fast for thousands of ROIs)."""
    from skimage.segmentation import find_boundaries
    b = find_boundaries(lab2d, mode="inner")
    rgba = np.zeros(b.shape + (4,))
    rgba[b] = matplotlib.colors.to_rgba(colour)
    return rgba


def stack_features(stem, sp, cand):
    """Filter features of every ROI of a stack without hand verdicts (cached)."""
    fn = wt.OUT / "features" / f"{wt.cid(*cand)}__{stem}__unlabelled.csv"
    if fn.exists():
        return pd.read_csv(fn)
    import cc3d
    print(f"  {stem[:14]}: computing filter features ...", flush=True)
    cfg = dict(load_settings("stable")[0]["DeepD3_32F"], peak_threshold=cand[2], seed_delta=cand[3])
    dend, spine = wt.cleaned(sp, cand)
    base, lab = pt.spine_table(sp, cfg, wt.cid(*cand), return_labels=True, maps=(dend, spine))
    raw = pt.load_raw(sp).astype(np.float32)
    bg = pt._plane_background(raw, dend)
    dend_cc = cc3d.connected_components(dend > pt.DEND_THRESHOLD, connectivity=26)
    comp_um3 = np.bincount(dend_cc.ravel()) * pt.VOXEL_UM3
    f = base.merge(sf.roi_features(lab, dend, spine, raw, bg, dend_cc, comp_um3), on="spine_id", validate="one_to_one")
    if len(f) != lab.max() or not (f["spine_id"].to_numpy() == np.arange(1, len(f) + 1)).all():
        raise SystemExit(f"{stem}: feature rows do not match the label image")
    fn.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(fn, index=False)
    return f


def full_stack(stem, sp, pts, boxes, keep_f, lab_w, lab_c, slab, filter_note):
    """The whole field of view of one stack, 2 x 2 panels (raw | cleanup | our filter | overlay):
    one projection over all planes, and one page per z-slab of `slab` planes."""
    out_dir = wt.OUT / f"full_{'_'.join(stem.split('_')[:3])}"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pt.load_raw(sp)
    nz = raw.shape[0]
    w_all = np.arange(1, int(lab_w.max()) + 1)
    kept_f = w_all[keep_f[1:]]
    removed_f = w_all[~keep_f[1:]]
    both_f = np.intersect1d(kept_f, np.unique(lab_w[lab_c > 0]))
    only_f = np.setdiff1d(kept_f, both_f)
    c_all = np.arange(1, int(lab_c.max()) + 1)
    only_c = np.setdiff1d(c_all, np.unique(lab_c[np.isin(lab_w, kept_f)]))
    removed_c = np.setdiff1d(w_all, np.unique(lab_w[lab_c > 0]))
    ids_w, _ = wt.touching(lab_w, boxes)
    ids_c, _ = wt.touching(lab_c, boxes)
    pts = pts.assign(det_f=np.array([bool(keep_f[i].any()) for i in ids_w], bool),
                     det_c=np.array([len(i) > 0 for i in ids_c], bool))
    scored_stack = len(pts) > 0
    name = " ".join(np.array(stem.split("_"))[[0, 2]])
    sets = {"removed_c": removed_c, "c": c_all, "removed_f": removed_f, "f": kept_f,
            "both": both_f, "only_c": only_c, "only_f": only_f}
    slabs = [(0, nz)] + ([(z, min(z + slab, nz)) for z in range(0, nz, slab)] if 0 < slab < nz else [])
    rows = []
    for z0, z1 in slabs:
        lw, lc = lab_w[z0:z1], lab_c[z0:z1]
        img = raw[z0:z1].max(axis=0).astype(np.float32)
        lo, hi = np.percentile(img, [1, 99.8])
        here_w = np.unique(lw); here_w = here_w[here_w > 0]
        here_c = np.unique(lc); here_c = here_c[here_c > 0]
        cnt = {k: len(np.intersect1d(v, here_c if k in ("c", "only_c") else here_w)) for k, v in sets.items()}
        inside = pts[(pts.z >= z0) & (pts.z < z1)]
        yv = (inside.verdict == "y").to_numpy()
        n_y, n_n = int(yv.sum()), int((~yv).sum())

        def tally(col):
            if not scored_stack:
                return "no hand verdicts (stack not scored)"
            d = inside[col].to_numpy()
            return f"hand-scored: {int((d & yv).sum())}/{n_y} real kept, {int((d & ~yv).sum())}/{n_n} not-spines kept"
        titles = [f"{name}, planes {z0}-{z1 - 1} (maximum projection), {raw.shape[2] * pt.DIMENSIONS['xy']:.0f} µm\n"
                  + (f"hand verdicts: {n_y} real, {n_n} not a spine" if scored_stack else "not hand-scored"),
                  f"Whole image + DeepD3 cleanup: {cnt['c']} spines, {cnt['removed_c']} removed\n{tally('det_c')}",
                  f"Whole image + our filter: {cnt['f']} spines, {cnt['removed_f']} removed\n{tally('det_f')}",
                  f"Both overlaid: {cnt['both']} in both (blue)\n{cnt['only_c']} cleanup only (yellow), "
                  f"{cnt['only_f']} our filter only (green)"]
        proj = lambda lab, ids: np.where(np.isin(lab, ids), lab, 0).max(axis=0)
        layers = [[],
                  [(proj(lw, removed_c), REMOVED), (proj(lc, c_all), YELLOW)],
                  [(proj(lw, removed_f), REMOVED), (proj(lw, kept_f), GREEN)],
                  [(proj(lw, both_f), BOTH), (proj(lc, only_c), YELLOW), (proj(lw, only_f), GREEN)]]
        fig, axes = plt.subplots(2, 2, figsize=(20, 21.5))
        for ax, title, layer in zip(axes.ravel(), titles, layers):
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            for lab2d, col in layer:
                ax.imshow(boundary_rgba(lab2d, col), interpolation="nearest")
            for v, mk, col in (("y", "o", REAL), ("n", "x", NOT)):
                q = inside[inside.verdict == v]
                ax.scatter(q.x, q.y, s=60 if mk == "o" else 40, marker=mk, facecolors="none" if mk == "o" else col,
                           edgecolors=col if mk == "o" else None, linewidths=1.2, zorder=5)
            ax.set_title(title, fontsize=12, loc="left")
            ax.set_xticks([]); ax.set_yticks([])
        bar = 20 / pt.DIMENSIONS["xy"]
        axes[0, 0].plot([20, 20 + bar], [raw.shape[1] - 25] * 2, color="white", lw=4)
        axes[0, 0].text(20 + bar / 2, raw.shape[1] - 35, "20 µm", color="white", ha="center", va="bottom", fontsize=11)
        handles = [Line2D([], [], color=YELLOW, lw=2.5, label="whole image + DeepD3 cleanup (batch.py): kept ROI"),
                   Line2D([], [], color=GREEN, lw=2.5, label=f"whole image + our filter: kept ROI ({filter_note})"),
                   Line2D([], [], color=BOTH, lw=2.5, label="kept by both pipelines (overlay panel)"),
                   Line2D([], [], color=REMOVED, lw=2.5, label="detected by whole-image 32F, removed by that pipeline"),
                   Line2D([], [], marker="o", ls="", mfc="none", mec=REAL, mew=1.6, ms=10, label="hand verdict: real spine"),
                   Line2D([], [], marker="x", ls="", color=NOT, mew=1.6, ms=9, label="hand verdict: not a spine")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0))
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        fn = out_dir / ("full_projection.png" if (z0, z1) == (0, nz) and (z0, z1) == slabs[0] else f"slab_z{z0:03d}-{z1 - 1:03d}.png")
        fig.savefig(fn, dpi=200)
        plt.close(fig)
        rows.append({"file": fn.name, "z0": z0, "z1": z1 - 1, **{f"n_{k}": v for k, v in cnt.items()},
                     "hand_real": n_y, "hand_not": n_n,
                     "cleanup_real_kept": int((inside.det_c.to_numpy() & yv).sum()),
                     "cleanup_not_kept": int((inside.det_c.to_numpy() & ~yv).sum()),
                     "filter_real_kept": int((inside.det_f.to_numpy() & yv).sum()),
                     "filter_not_kept": int((inside.det_f.to_numpy() & ~yv).sum())})
        print(f"  {fn.name}: cleanup {cnt['c']} | filter {cnt['f']} | both {cnt['both']} | hand {n_y} y / {n_n} n", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "counts.csv", index=False)
    print(f"Saved → {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", action="append", help="stack:z:y:x (centre); repeat for more rows")
    ap.add_argument("--size", type=int, default=192, help="region side in px (default 192 = 28 µm)")
    ap.add_argument("--half_z", type=int, default=4, help="planes above / below the centre (default 4)")
    ap.add_argument("--full", help="whole field of view of this stack instead of regions (e.g. m34_960_d1, or "
                                   "'all' for every stack in data/processed)")
    ap.add_argument("--slab", type=int, default=25, help="with --full: planes per z-slab page (0 = only the "
                                                         "projection over all planes; default 25)")
    args = ap.parse_args()
    stems = wt.usable_stems()
    per_model, _ = load_settings("stable")
    base = per_model["DeepD3_32F"]

    # filter data for every scored stack (cached features from whole_tune.py)
    info, data, frame_t = {}, {}, {}
    for stem in stems:
        sp = resolve_stack(stem, None)
        t, boxes, near, _ = wt.labelled_samples(stem, sp, per_model)
        data[stem] = wt.candidate_data(stem, sp, wt.BASELINE, (t, boxes, near))
        frame_t[stem] = t
        info[stem] = (sp, sample_points(t, boxes), boxes)
        del near

    if args.full:
        all_stems = [Path(x).stem for x in pt.stack_paths]
        todo = all_stems if args.full == "all" else [s for s in all_stems if s.startswith(args.full)][:1]
        if not todo:
            raise SystemExit(f"No stack matching '{args.full}' in {pt.stack_paths or 'data/processed (run from the repo root)'}")
        for stem in todo:
            print(f"{stem}:", flush=True)
            if stem in info:   # scored: held-out filter decisions and the hand verdicts
                sp, pts, boxes = info[stem]
                f, note = data[stem][0], "filter trained on the other scored stacks"
                keep_f = held_out_keep(stem, stems, data, frame_t)
            else:              # not scored: final filter trained on all scored stacks, no verdicts
                sp = resolve_stack(stem, None)
                pts, boxes = pd.DataFrame(columns=["z", "y", "x", "verdict"]), []
                f, note = stack_features(stem, sp, wt.BASELINE), "filter trained on all 3 scored stacks"
                keep_f = held_out_keep(stem, stems, data, frame_t, f)
            lab_w, _ = segment_stack(wt.cleaned(sp, wt.BASELINE)[1], dict(base, peak_threshold=wt.BASELINE[2], seed_delta=wt.BASELINE[3]))
            lab_c, _ = segment_stack(wt.cleaned(sp, wt.BATCH)[1], dict(base, peak_threshold=wt.BATCH[2], seed_delta=wt.BATCH[3]))
            if len(f) != lab_w.max():
                raise SystemExit(f"{stem}: features do not match the whole-image segmentation")
            full_stack(stem, sp, pts, boxes, keep_f, lab_w, lab_c, args.slab, note)
            del lab_w, lab_c
        return
    if args.region:
        wanted = []
        for r in args.region:
            name, z, y, x = r.split(":")
            stem = next(s for s in stems if s.startswith(name))
            wanted.append((stem, (int(z), int(y), int(x))))
    else:
        wanted = [(s, None) for s in stems]

    rows = []
    fig, axes = plt.subplots(len(wanted), 4, figsize=(18, 5.4 * len(wanted)), squeeze=False)
    for row, (stem, centre) in enumerate(wanted):
        sp, pts, boxes = info[stem]
        keep_f = held_out_keep(stem, stems, data, frame_t)
        dend, spine = wt.cleaned(sp, wt.BASELINE)
        lab_w, _ = segment_stack(spine, dict(base, peak_threshold=wt.BASELINE[2], seed_delta=wt.BASELINE[3]))
        dend, spine = wt.cleaned(sp, wt.BATCH)
        lab_c, _ = segment_stack(spine, dict(base, peak_threshold=wt.BATCH[2], seed_delta=wt.BATCH[3]))
        del dend, spine
        if len(data[stem][0]) != lab_w.max():
            raise SystemExit(f"{stem}: features do not match the whole-image segmentation")
        raw = pt.load_raw(sp)
        if centre is None:
            sl = pick_region(pts, lab_w, keep_f, lab_c, args.size, args.half_z, raw.shape)
        else:
            z, y, x = centre
            y0 = int(np.clip(y - args.size // 2, 0, raw.shape[1] - args.size))
            x0 = int(np.clip(x - args.size // 2, 0, raw.shape[2] - args.size))
            sl = (slice(max(z - args.half_z, 0), min(z + args.half_z + 1, raw.shape[0])),
                  slice(y0, y0 + args.size), slice(x0, x0 + args.size))
        img = raw[sl].max(axis=0).astype(np.float32)
        lo, hi = np.percentile(img, [1, 99.7])
        w_ids = np.unique(lab_w[sl]); w_ids = w_ids[w_ids > 0]
        c_ids = np.unique(lab_c[sl]); c_ids = c_ids[c_ids > 0]
        kept_f = w_ids[keep_f[w_ids]]
        # ROIs whole-image 32F found that the cleanup removed: no overlap with any cleanup ROI
        overlap = np.unique(lab_w[sl][lab_c[sl] > 0])
        removed_c = np.setdiff1d(w_ids, overlap)
        removed_f = w_ids[~keep_f[w_ids]]
        # same spine in both pipelines = the ROIs share a voxel
        both_f = np.intersect1d(kept_f, np.unique(lab_w[sl][lab_c[sl] > 0]))
        only_f = np.setdiff1d(kept_f, both_f)
        only_c = np.setdiff1d(c_ids, np.unique(lab_c[sl][np.isin(lab_w[sl], kept_f)]))
        inside = pts[(pts.z >= sl[0].start) & (pts.z < sl[0].stop) & (pts.y >= sl[1].start) & (pts.y < sl[1].stop)
                     & (pts.x >= sl[2].start) & (pts.x < sl[2].stop)]
        n_y, n_n = int((inside.verdict == "y").sum()), int((inside.verdict == "n").sum())
        # hand-scored samples in the region that each pipeline keeps (an ROI within tolerance)
        ib = [boxes[i] for i in inside["row"]]
        ids_w, _ = wt.touching(lab_w, ib)
        ids_c, _ = wt.touching(lab_c, ib)
        det_f = np.array([bool(keep_f[i].any()) for i in ids_w])
        det_c = np.array([len(i) > 0 for i in ids_c])
        yv = (inside.verdict == "y").to_numpy()

        def tally(det):
            return f"hand-scored: {int((det & yv).sum())}/{n_y} real kept, {int((det & ~yv).sum())}/{n_n} not-spines kept"
        name = " ".join(np.array(stem.split("_"))[[0, 2]])
        um = args.size * pt.DIMENSIONS["xy"]
        titles = [f"{name}  z {sl[0].start}-{sl[0].stop - 1}, {um:.0f} µm\nhand verdicts: {n_y} real, {n_n} not a spine",
                  f"Whole image + DeepD3 cleanup: {len(c_ids)} spines, {len(removed_c)} removed\n{tally(det_c)}",
                  f"Whole image + our filter: {len(kept_f)} spines, {len(removed_f)} removed\n{tally(det_f)}",
                  f"Both overlaid: {len(both_f)} in both (blue)\n{len(only_c)} cleanup only (yellow), {len(only_f)} our filter only (green)"]
        for k, ax in enumerate(axes[row]):
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            if k == 1:
                outlines(ax, lab_w[sl], removed_c, REMOVED, dashed=True)
                outlines(ax, lab_c[sl], c_ids, YELLOW)
            if k == 2:
                outlines(ax, lab_w[sl], removed_f, REMOVED, dashed=True)
                outlines(ax, lab_w[sl], kept_f, GREEN)
            if k == 3:
                outlines(ax, lab_w[sl], both_f, BOTH)
                outlines(ax, lab_c[sl], only_c, YELLOW)
                outlines(ax, lab_w[sl], only_f, GREEN)
            for v, mk, col in (("y", "o", REAL), ("n", "x", NOT)):
                p = inside[inside.verdict == v]
                ax.scatter(p.x - sl[2].start, p.y - sl[1].start, s=150 if mk == "o" else 90, marker=mk,
                           facecolors="none" if mk == "o" else col, edgecolors=col if mk == "o" else None,
                           linewidths=1.6, zorder=5)
            ax.set_title(titles[k], fontsize=9.5, loc="left")
            ax.set_xticks([]); ax.set_yticks([])
        # 5 µm scale bar
        bar = 5 / pt.DIMENSIONS["xy"]
        axes[row, 0].plot([8, 8 + bar], [args.size - 10] * 2, color="white", lw=3)
        axes[row, 0].text(8 + bar / 2, args.size - 14, "5 µm", color="white", ha="center", va="bottom", fontsize=8)
        rows.append({"stack": stem, "z0": sl[0].start, "z1": sl[0].stop - 1, "y0": sl[1].start, "x0": sl[2].start,
                     "size": args.size, "n_cleanup": len(c_ids), "n_cleanup_removed": len(removed_c),
                     "n_filter": len(kept_f), "n_filter_removed": len(removed_f), "hand_real": n_y, "hand_not": n_n,
                     "cleanup_real_kept": int((det_c & yv).sum()), "cleanup_not_kept": int((det_c & ~yv).sum()),
                     "filter_real_kept": int((det_f & yv).sum()), "filter_not_kept": int((det_f & ~yv).sum()),
                     "n_both": len(both_f), "n_cleanup_only": len(only_c), "n_filter_only": len(only_f),
                     "stack_n_cleanup": int(lab_c.max()), "stack_n_filter": int(keep_f.sum()),
                     "stack_n_whole": int(lab_w.max())})
        print(f"{stem[:14]}: region z {sl[0].start}-{sl[0].stop - 1} y {sl[1].start} x {sl[2].start} | "
              f"cleanup {len(c_ids)} | filter {len(kept_f)} | hand {n_y} y / {n_n} n | "
              f"whole stack: cleanup {lab_c.max()}, filter {keep_f.sum()} of {lab_w.max()}", flush=True)
        del raw, lab_w, lab_c

    handles = [Line2D([], [], color=YELLOW, lw=2, label="whole image + DeepD3 cleanup (batch.py): kept ROI"),
               Line2D([], [], color=GREEN, lw=2, label="whole image + our filter: kept ROI (filter trained on the other stacks)"),
               Line2D([], [], color=BOTH, lw=2, label="kept by both pipelines (right panel)"),
               Line2D([], [], color=REMOVED, lw=1.6, ls="--", label="detected by whole-image 32F, removed by that pipeline"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=REAL, mew=1.6, ms=10, label="hand verdict: real spine"),
               Line2D([], [], marker="x", ls="", color=NOT, mew=1.6, ms=9, label="hand verdict: not a spine")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = wt.OUT / "examples_whole.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(wt.OUT / "examples_whole.csv", index=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
