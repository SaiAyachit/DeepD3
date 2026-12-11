"""
compare_batch.py — DeepD3's own batch.py (results/batch_32F/) vs our pipeline + spine filter.

Both use the same 32F network output (checked: identical probabilities) and the same ROI
settings (peak 0.8, delta 0.3, area 0.25, 10 µm, 0.1-8 µm³, >= 2 planes). They differ in:
  batch.py   runs cleanDendrite3D (drops dendrite pieces < 100 voxels) before cleanSpines, and
             has no maximum-planes rule
  ours       skips cleanDendrite3D, keeps ROIs spanning 2-9 planes, then the spine filter
             (spine_filter.py) keeps or rejects each ROI

Question: does batch.py's dendrite cleaning remove the same spines the filter rejects?

Every 32F ROI of our pipeline is matched to batch.py's ROI map by voxel overlap:
  same       a batch ROI with exactly the same voxels
  changed    overlaps batch ROIs, but not identical (flood fill changed by the removed voxels)
  removed    no batch ROI voxel inside it (gone after batch.py's dendrite cleaning)
Batch ROIs that overlap none of our ROIs are counted as batch_only (they were never in the
spot-check sampling frame, so their precision is unknown).

On the scored stacks, "present in batch.py" (same or changed) is scored as a rule with the spot-check
verdicts and weights exactly like spine_filter.py's held-out evaluation (precision, relative
recall vs real spines found by 32F or 16F, 95% bootstrap intervals). batch.py is not trained on
the verdicts, so its numbers are fair on all labelled samples. The filter is scored held out:
for each scored stack it is retrained on the other scored stacks (same model and threshold rule
as spine_filter.py evaluate). The 'keep' column of spines32F_filtered_*.csv must NOT be used on
labelled rows: the final filter was trained on them.

Outputs (results/batch_32F/compare/):
  batch_match_<stack>.csv     every 32F ROI: batch_status, batch_id, overlap_frac, keep, p_real, verdict
  compare_counts.csv          per stack: ROIs, removed by batch, rejected by filter, both, batch_only
  compare_metrics.csv         per scored stack + pooled: precision / recall of each method

Run from the repo root after batch.py (results/batch_32F/*.rois) and spine_filter.py:
  python deepd3/inference/compare_batch.py              # reuses batch_match_*.csv if present
  python deepd3/inference/compare_batch.py --recompute  # redo the ROI matching
"""
#python deepd3/inference/compare_batch.py

import argparse
import sys
from pathlib import Path

import flammkuchen as fl
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spine_filter as sf
from review_filter import load_filtered, labels_for

BATCH_DIR = pt.OUT_DIR / "batch_32F"
OUT = BATCH_DIR / "compare"


def match(lab, bmap):
    """Per our ROI: overlap with batch ROIs, the batch ROI it overlaps most, and whether that
    batch ROI has exactly the same voxels. Also the batch ROIs overlapping none of ours."""
    n_ours, n_b = int(lab.max()), int(bmap.max())
    size_ours = np.bincount(lab.ravel(), minlength=n_ours + 1)
    size_b = np.bincount(bmap.ravel(), minlength=n_b + 1)
    m = (lab > 0) & (bmap > 0)
    pairs = pd.DataFrame({"ours": lab[m], "batch": bmap[m]}).value_counts().rename("n").reset_index()
    best = pairs.sort_values("n", ascending=False).drop_duplicates("ours").set_index("ours")
    ids = np.arange(1, n_ours + 1)
    overlap = np.bincount(lab[m], minlength=n_ours + 1)[1:]
    bid = best["batch"].reindex(ids).fillna(0).astype(int).to_numpy()
    bn = best["n"].reindex(ids).fillna(0).astype(int).to_numpy()
    same = (bid > 0) & (bn == size_ours[1:]) & (bn == size_b[bid])
    status = np.where(overlap == 0, "removed", np.where(same, "same", "changed"))
    t = pd.DataFrame({"spine_id": ids, "batch_status": status, "batch_id": bid,
                      "overlap_frac": overlap / size_ours[1:]})
    hit = np.zeros(n_b + 1, bool)
    hit[pairs["batch"].to_numpy()] = True
    batch_only = np.flatnonzero(~hit[1:]) + 1
    # planes spanned by batch-only ROIs (batch.py has no maximum-planes rule)
    _, planes = pt.label_stats(bmap)
    return t, n_b, batch_only, planes[batch_only]


def score_rule(test, keep, stem, ref):
    y, w = (test["verdict"] == "y").to_numpy(), test["weight"].to_numpy()
    r = sf.held_out_metrics(keep, y, w, ref["miss_32F"])
    r.update(sf.bootstrap(test, lambda d: keep, stem))
    return r


def held_out_keep(labelled, stem, kind="forest"):
    """Filter decisions for one scored stack from a filter trained on the other scored stacks."""
    train = labelled[labelled["stack"] != stem].copy()
    train["train_weight"] = sf.train_weights(train)
    test = labelled[labelled["stack"] == stem]
    p = sf.fit(kind, train).predict_proba(sf.design(test))[:, 1]
    return pd.Series(p >= sf.oof_threshold(kind, train), index=test["spine_id"].to_numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true", help="redo the ROI matching")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    counts, metrics, pooled = [], [], {}
    labelled = sf.load_labelled()
    for stack_path in pt.stack_paths:
        stem = Path(stack_path).stem
        rois_fn = BATCH_DIR / f"{stem}.rois"
        if not rois_fn.exists():
            print(f"{stem}: no batch.py output — skipped")
            continue
        match_fn = OUT / f"batch_match_{stem}.csv"
        bo_fn = OUT / f"batch_only_{stem}.csv"
        if match_fn.exists() and bo_fn.with_suffix(".n_batch").exists() and not args.recompute:
            t = pd.read_csv(match_fn)
            bo = pd.read_csv(bo_fn)
            n_b = int(bo_fn.with_suffix(".n_batch").read_text())
        else:
            f = load_filtered(stem)
            lab = labels_for(stack_path, f)
            bmap = np.asarray(fl.load(str(rois_fn), "/roi_map"))
            t, n_b, batch_only, bo_planes = match(lab, bmap)
            del lab, bmap
            t = f[["spine_id", "n_planes", "volume_um3", "keep", "p_real", "group", "verdict", "weight"]].merge(
                t, on="spine_id", validate="one_to_one")
            t.to_csv(match_fn, index=False)
            bo = pd.DataFrame({"batch_id": batch_only, "n_planes": bo_planes})
            bo.to_csv(bo_fn, index=False)
            bo_fn.with_suffix(".n_batch").write_text(str(n_b))
        batch_only, bo_planes = bo["batch_id"].to_numpy(), bo["n_planes"].to_numpy()

        present = t["batch_status"] != "removed"
        rej = ~t["keep"]
        c = {"stack": stem, "n_ours_32F": len(t), "n_batch": n_b,
             "same": int((t["batch_status"] == "same").sum()),
             "changed": int((t["batch_status"] == "changed").sum()),
             "removed_by_batch": int((~present).sum()),
             "rejected_by_filter": int(rej.sum()),
             "removed_and_rejected": int((~present & rej).sum()),
             "frac_removed_also_rejected": (~present & rej).sum() / max((~present).sum(), 1),
             "frac_rejected_also_removed": (~present & rej).sum() / max(rej.sum(), 1),
             "mean_p_real_removed": t.loc[~present, "p_real"].mean(),
             "mean_p_real_present": t.loc[present, "p_real"].mean(),
             "batch_only": len(batch_only), "batch_only_over_9_planes": int((bo_planes > 9).sum()),
             "n_after_filter": int(t["keep"].sum()), "n_batch_and_filter": int((present & t["keep"]).sum())}
        counts.append(c)
        print(f"{stem}: {c['removed_by_batch']} of {len(t)} 32F ROIs removed by batch.py, "
              f"{c['removed_and_rejected']} of them also rejected by the filter "
              f"({c['frac_removed_also_rejected']:.0%}; filter rejects {rej.mean():.0%} overall); "
              f"{len(batch_only)} batch-only ROIs")

        test = t[t["verdict"].isin(["y", "n"]) & t["group"].isin(sf.LABEL_GROUPS)].reset_index(drop=True)
        if not len(test):
            continue
        ref = sf.stack_reference(stem)
        tp_ = (test["batch_status"] != "removed").to_numpy()
        keep_ho = held_out_keep(labelled, stem).reindex(test["spine_id"]).to_numpy()
        if pd.isna(keep_ho).any():
            raise SystemExit(f"{stem}: labelled rows differ from spine_filter features — re-run spine_filter.py")
        keep_ho = keep_ho.astype(bool)
        rules = {"unfiltered_32F": np.ones(len(test), bool), "batch_py": tp_,
                 "filter_forest (held out)": keep_ho, "batch_py_then_filter (held out)": tp_ & keep_ho}
        for name, keep in rules.items():
            r = {"stack": stem, "method": name, **score_rule(test, keep, stem, ref)}
            if name == "batch_py":
                removed = test[~tp_]
                r["labelled_removed_also_filter_rejected"] = int((~tp_ & ~keep_ho).sum())
                r["labelled_removed_y"] = int((removed["verdict"] == "y").sum())
                r["labelled_removed_n"] = int((removed["verdict"] == "n").sum())
            metrics.append(r)
            y, w = (test["verdict"] == "y").to_numpy(), test["weight"].to_numpy()
            p = pooled.setdefault(name, dict(tp=0.0, kept=0.0, real=0.0, miss=0.0))
            p["tp"] += (w * y * keep).sum(); p["kept"] += (w * keep).sum()
            p["real"] += (w * y).sum(); p["miss"] += ref["miss_32F"]
        metrics.append({"stack": stem, "method": "16F (reference)", "precision": ref["prec_16F"],
                        "recall": ref["rec_16F"]})

    for name, p in pooled.items():
        metrics.append({"stack": "ALL (pooled)", "method": name, "precision": p["tp"] / p["kept"],
                        "recall": p["tp"] / (p["real"] + p["miss"]), "retained": p["tp"] / p["real"]})

    pd.DataFrame(counts).to_csv(OUT / "compare_counts.csv", index=False)
    res = pd.DataFrame(metrics)
    res.to_csv(OUT / "compare_metrics.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(pd.DataFrame(counts).assign(stack=lambda d: d["stack"].str[:16]).round(3).to_string(index=False))
        show = [c for c in ["stack", "method", "precision", "precision_lo", "precision_hi", "recall",
                            "recall_lo", "recall_hi", "retained", "kept_frac",
                            "labelled_removed_y", "labelled_removed_n",
                            "labelled_removed_also_filter_rejected"] if c in res]
        print(res[show].assign(stack=res["stack"].str[:16]).round(3).to_string(index=False))
    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
