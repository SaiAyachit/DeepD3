"""
spine_filter.py — second-stage filter that keeps or rejects each DeepD3_32F spine ROI, trained
on the blinded spot-check verdicts (spot_check.py).

Why: DeepD3 predicts every z-plane on its own (2D network). The filter adds what a human checks
by following a structure through z: does it persist and stay attached to a dendrite? 32F finds
more of the real spines than 16F but has lower precision; the filter targets that precision.

Labels: spot-check samples drawn from 32F ROIs (groups only_32F and both_32F), verdict y = real,
n = not a spine, ? = excluded. Each sample is weighted by (ROIs in its group / scored samples
of its group), so weighted sums estimate the whole stack (the disagreement group is
oversampled in the spot check). For training, each stack's weights are scaled to the same total,
so the small m38 stack is not drowned out by m34.

Features per ROI (on top of parameter_test.spine_table: size, planes, max spine probability,
brightness):
  mean_spine_prob, mean_dend_prob, dend_overlap_frac   probabilities inside the ROI
  dist_to_dend_um            3D distance to the nearest dendrite voxel (dendrite p > 0.7), with
                             the real voxel size (0.145 µm xy, 1 µm z), capped at 3 µm
  min_dist_xy_um             smallest same-plane distance to dendrite over the ROI's planes
  planes_touching_dend, frac_planes_touching_dend
                             ROI planes within 0.5 µm (same plane) of dendrite: attachment
                             that persists through z
  dend_comp_um3              size of the dendrite piece the ROI is nearest to (tiny fragments
                             = noise; replaces the cleanDendrite3D step the pipeline skips)
  z_contrast, z_halfmax_planes
                             raw intensity in the ROI's footprint on the planes above/below its
                             largest plane: a spine head is a compact peak in z; a fibre or
                             shaft running through z is not
  local_contrast, local_snr  ROI vs a 0.6 µm ring around it on its largest plane
  n_rois_within_1um          other 32F ROIs within 1 µm (split fragments come in clusters)
  solidity, eccentricity     shape of the ROI on its largest plane
  dist_xy_edge_um, dist_z_edge_planes  distance to the stack border
  strict_clean_pass          the cleaning DeepD3 intends: a dendrite piece of >= 100 voxels
                             within 11 px = 1.6 µm in the SAME plane (min_dist_xy_big_dend_um). The pipeline's cleanSpines
                             dilates in 3D voxel steps, so it also accepts ROIs up to 11 µm
                             above/below a dendrite; this rule is evaluated as a baseline.

Steps (run from the repo root):
  python deepd3/inference/spine_filter.py features        # all stacks (cached; --recompute)
  python deepd3/inference/spine_filter.py evaluate        # leave-one-stack-out on scored stacks
  python deepd3/inference/spine_filter.py apply           # final filter on every stack
  python deepd3/inference/spine_filter.py all             # the three in order

Models: logistic regression and a small random forest are both evaluated; 'apply' uses --model
(default forest). Threshold: on out-of-fold predictions within the training data, the highest
one that keeps >= --retain (0.95) of the real spines 32F found, i.e. reject as many ROIs as
possible while losing at most 5% of 32F's real spines. evaluate and apply choose it the same way.

Outputs (results/spine_filter/):
  features_<stack>.csv           every 32F ROI with its features (+ spot-check verdict if sampled)
  filter_loso.csv                per held-out stack and method: precision, recall, AUC, CIs
  filter_threshold_sweep.csv     held-out precision / recall for every threshold
  filter_report.png              precision-recall per held-out stack vs 16F and unfiltered 32F;
                                 feature weights
  spine_filter_model.joblib      final model (trained on all scored stacks) + threshold
  spines32F_filtered_<stack>.csv every 32F ROI with p_real and keep (True = passes the filter);
                                 in_training = labelled rows the final model was trained on
  filter_counts.csv              spines per stack before / after the filter

Metrics (estimated for the whole stack from the weighted samples):
  precision        fraction of kept ROIs that are real spines
  recall           kept real spines / real spines found by 32F or 16F (relative recall, as in
                   spot_check.py; 16F-only real spines count as misses)
  retained         kept real spines / real spines 32F found before filtering
"""
#python deepd3/inference/spine_filter.py all

import argparse
import json
import sys
from pathlib import Path

import cc3d
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.measure import regionprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spot_check as sc
from inspect_plane import load_settings, load_prediction, resolve_stack

MODEL = "DeepD3_32F"
OUT = pt.OUT_DIR / "spine_filter"
LABEL_GROUPS = ("only_32F", "both_32F")

WIN_XY_UM, WIN_Z = 3.0, 3      # search window around each ROI; distances beyond are capped
TOUCH_UM = 0.5                 # same-plane distance counted as touching the dendrite
NEIGHBOUR_UM = 1.0             # other ROIs this close count as neighbours (= one plane in z)
PROFILE_HALF = 3               # planes above / below the ROI's largest plane for z_contrast
PROFILE_SLAB = 8               # planes searched above / below for z_halfmax_planes (fixed for every ROI)
RING_PX = 4                    # ring around the ROI for local contrast (4 px = 0.6 µm)
STRICT_DIST_UM = pt.DEND_DILATION * pt.DIMENSIONS['xy']   # cleanSpines' intended in-plane reach
STRICT_MIN_COMP_UM3 = pt.DEND_MIN_SIZE * pt.VOXEL_UM3     # cleanDendrite3D's minimum size
RETAIN_TARGET = 0.95           # threshold: reject as many ROIs as possible while keeping >= 95%
                               # of the real spines 32F found (on out-of-fold training predictions)

LOG_FEATURES = ["volume_um3", "max_area_um2", "dend_comp_um3", "brightness_shaft_um3"]
FEATURES = ["volume_um3", "max_area_um2", "n_planes", "max_spine_prob", "mean_spine_prob",
            "brightness_shaft_um3", "mean_dend_prob", "dend_overlap_frac", "dist_to_dend_um",
            "min_dist_xy_um", "frac_planes_touching_dend", "dend_comp_um3", "z_contrast",
            "z_halfmax_planes", "local_contrast", "local_snr", "n_rois_within_1um", "solidity",
            "eccentricity", "dist_xy_edge_um", "dist_z_edge_planes", "brightness_missing"]
COLORS = {"16F": "#2a78d6", "32F": "#eb6834", "filter": "#1baf7a", "rule": "#555555"}


# ── features ──
def model_setting():
    per_model, _ = load_settings("stable")
    return per_model[MODEL]


def roi_features(lab, dend, spine, raw, bg, dend_cc, comp_um3):
    """3D / dendrite features of every ROI in lab (see module docstring)."""
    sz, sxy = pt.DIMENSIONS['z'], pt.DIMENSIONS['xy']
    rxy = int(round(WIN_XY_UM / sxy))
    dmask = dend > pt.DEND_THRESHOLD
    shape = lab.shape
    cross = ndimage.generate_binary_structure(2, 1)
    rows = []
    for i, o in enumerate(ndimage.find_objects(lab), start=1):
        if o is None:
            continue
        win = tuple(slice(max(s.start - r, 0), min(s.stop + r, n)) for s, r, n in zip(o, (WIN_Z, rxy, rxy), shape))
        w0 = np.array([s.start for s in win])
        L = lab[win]
        m = L == i
        D = dmask[win] & ~m
        other = (L > 0) & ~m
        f = {"spine_id": i}

        f["mean_spine_prob"] = float(spine[win][m].mean())
        dp = dend[win][m]
        f["mean_dend_prob"] = float(dp.mean())
        f["dend_overlap_frac"] = float((dp > pt.DEND_THRESHOLD).mean())

        # 3D distance to dendrite with the real voxel size, and the piece of dendrite it is near
        if D.any():
            dist, idx = ndimage.distance_transform_edt(~D, sampling=(sz, sxy, sxy), return_indices=True)
            k = np.unravel_index(np.argmin(np.where(m, dist, np.inf)), m.shape)
            f["dist_to_dend_um"] = float(min(dist[k], WIN_XY_UM))
            # beyond the cap the nearest dendrite may lie outside the window: no piece size
            f["dend_comp_um3"] = (float(comp_um3[dend_cc[win][tuple(idx[:, k[0], k[1], k[2]])]])
                                  if dist[k] < WIN_XY_UM else 0.0)
            del dist, idx
        else:
            f["dist_to_dend_um"], f["dend_comp_um3"] = WIN_XY_UM, 0.0

        # Same-plane attachment on each ROI plane
        zs = np.flatnonzero(m.any(axis=(1, 2)))
        d2 = np.array([ndimage.distance_transform_edt(~D[z], sampling=(sxy, sxy))[m[z]].min()
                       if D[z].any() else np.inf for z in zs])
        f["min_dist_xy_um"] = float(min(d2.min(), WIN_XY_UM))
        # Same-plane distance to dendrite pieces of >= DEND_MIN_SIZE voxels only (strict cleaning)
        big = D & (comp_um3[dend_cc[win]] >= STRICT_MIN_COMP_UM3)
        d2b = [ndimage.distance_transform_edt(~big[z], sampling=(sxy, sxy))[m[z]].min()
               if big[z].any() else np.inf for z in zs]
        f["min_dist_xy_big_dend_um"] = float(min(min(d2b), WIN_XY_UM))
        f["planes_touching_dend"] = int((d2 <= TOUCH_UM).sum())
        f["frac_planes_touching_dend"] = f["planes_touching_dend"] / len(zs)

        # Neighbouring ROIs
        if other.any():
            dm = ndimage.distance_transform_edt(~m, sampling=(sz, sxy, sxy))
            f["n_rois_within_1um"] = int(len(np.unique(L[other & (dm <= NEIGHBOUR_UM)])))
        else:
            f["n_rois_within_1um"] = 0

        # z intensity profile in the footprint of the ROI's largest plane, over a fixed slab of
        # planes taken from the whole stack (the same reach for every ROI)
        pz = zs[np.argmax(m[zs].sum(axis=(1, 2)))]
        F = m[pz]
        R = raw[win]
        zg = w0[0] + pz
        z0, z1 = max(zg - PROFILE_SLAB, 0), min(zg + PROFILE_SLAB + 1, shape[0])
        prof = raw[z0:z1, win[1], win[2]][:, F].mean(axis=1) - bg[z0:z1]
        c = zg - z0
        i0 = prof[c]
        ends = [prof[z] for z in (c - PROFILE_HALF, c + PROFILE_HALF) if 0 <= z < len(prof)]
        f["z_contrast"] = float((i0 - np.mean(ends)) / i0) if i0 > 0 and ends else np.nan
        n = 1
        for step in (-1, 1):
            z = c + step
            while 0 <= z < len(prof) and i0 > 0 and prof[z] >= 0.5 * i0:
                n += 1
                z += step
        f["z_halfmax_planes"] = n

        # Local contrast against a ring around the ROI (no dendrite, no other ROIs)
        ring = ndimage.binary_dilation(F, structure=cross, iterations=RING_PX) & ~F & ~D[pz] & ~other[pz]
        mean_f = float(R[pz][F].mean())
        if ring.sum() >= 5:
            rv = R[pz][ring]
            f["local_contrast"] = (mean_f - rv.mean()) / max(mean_f - bg[w0[0] + pz], 1e-6)
            f["local_snr"] = (mean_f - rv.mean()) / (rv.std() + 1.0)
        else:
            f["local_contrast"] = f["local_snr"] = np.nan

        rp = regionprops(F.astype(np.uint8))[0]
        f["solidity"], f["eccentricity"] = float(rp.solidity), float(rp.eccentricity)
        f["dist_xy_edge_um"] = min(o[1].start, o[2].start, shape[1] - o[1].stop, shape[2] - o[2].stop) * sxy
        f["dist_z_edge_planes"] = min(o[0].start, shape[0] - o[0].stop)
        rows.append(f)
    return pd.DataFrame(rows)


def attach_labels(t, stem):
    """Spot-check verdicts (32F samples) and their weights, if this stack was scored."""
    t = t.assign(group="", verdict="", weight=np.nan)
    cf = sc.SPOT_DIR / f"spotcheck_{stem}_counts.json"
    sheet_fn = sc.SPOT_DIR / f"spotcheck_{stem}.csv"
    if not cf.exists() or not sc.sheet_has_verdicts(sheet_fn):
        return t
    counts = json.loads(cf.read_text())
    want = {k: model_setting()[k] for k in pt.PARAM_COLS}
    if counts["model_b"] != MODEL or {k: counts["setting_b"][k] for k in pt.PARAM_COLS} != want:
        raise SystemExit(f"{stem}: spot check was sampled with {counts['model_b']} "
                         f"{counts['setting_b']}, not {MODEL} {want}")
    key = pd.read_csv(sc.SPOT_DIR / f"spotcheck_{stem}_key.csv")
    sheet = sc.read_sheet(sheet_fn)
    sc.check_sheet(sheet, key, sheet_fn.name)
    sheet["sample_id"] = sheet["sample_id"].astype(int)
    k = key.merge(sheet[["sample_id", "verdict"]], on="sample_id")
    k = k[k["group"].isin(LABEL_GROUPS) & (k["model"] == MODEL)].copy()
    k["verdict"] = k["verdict"].fillna("").astype(str).str.strip().str.lower()
    sizes = sc.group_sizes(counts)
    scored = k[k["verdict"].isin(["y", "n"])].groupby("group").size()
    k["weight"] = [sizes[g] / scored.get(g, np.nan) if v in ("y", "n") else np.nan
                   for g, v in zip(k["group"], k["verdict"])]
    t = t.set_index("spine_id")
    vol = t.loc[k["spine_id"], "volume_um3"].to_numpy()
    if not np.allclose(vol, k["volume_um3"].to_numpy()):
        raise SystemExit(f"{stem}: spot-check spine IDs do not match this segmentation")
    for col in ("group", "verdict", "weight"):
        t.loc[k["spine_id"], col] = k[col].to_numpy()
    return t.reset_index()


def compute_features(stack_path):
    stem = Path(stack_path).stem
    cfg = model_setting()
    base, lab = pt.spine_table(stack_path, cfg, "32F", return_labels=True)
    dend, spine = (np.asarray(a) for a in load_prediction(MODEL, stack_path))
    raw = pt.load_raw(stack_path).astype(np.float32)
    bg = pt._plane_background(raw, dend)
    dend_cc = cc3d.connected_components(dend > pt.DEND_THRESHOLD, connectivity=26)
    comp_um3 = np.bincount(dend_cc.ravel()) * pt.VOXEL_UM3
    extra = roi_features(lab, dend, spine, raw, bg, dend_cc, comp_um3)
    del lab, dend, spine, raw, dend_cc
    t = base.merge(extra, on="spine_id", validate="one_to_one")
    t["strict_clean_pass"] = t["min_dist_xy_big_dend_um"] <= STRICT_DIST_UM
    for k in pt.PARAM_COLS:
        t[f"setting_{k}"] = cfg[k]
    return attach_labels(t, stem)


def features(stacks, recompute=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for s in stacks:
        stem = Path(s).stem
        fn = OUT / f"features_{stem}.csv"
        cached = pd.read_csv(fn) if fn.exists() and not recompute else None
        cfg = model_setting()
        if cached is not None and all(f"setting_{k}" in cached and (cached[f"setting_{k}"] == cfg[k]).all()
                                      for k in pt.PARAM_COLS) and "min_dist_xy_big_dend_um" in cached:
            # verdicts may have changed since: refresh labels only
            t = attach_labels(cached.drop(columns=["group", "verdict", "weight"]), stem)
        else:
            print(f"{stem}: computing features ...")
            t = compute_features(s)
        t.to_csv(fn, index=False)
        lab = t[t["verdict"].isin(["y", "n"])]
        print(f"{stem}: {len(t)} ROIs, {len(lab)} labelled "
              f"({(lab['verdict'] == 'y').sum()} y / {(lab['verdict'] == 'n').sum()} n) → {fn.name}")


# ── model ──
def design(t):
    t = t.assign(brightness_missing=t["brightness_shaft_um3"].isna().astype(float))
    X = t[FEATURES].astype(float).copy()
    for c in LOG_FEATURES:
        X[c] = np.log10(X[c].clip(lower=1e-3))
    return X


def make_model(kind):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0], cv=5,
                                                  scoring="roc_auc", max_iter=5000))
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=500, max_depth=4, min_samples_leaf=5,
                                                random_state=0, n_jobs=-1))


def fit(kind, t):
    X, y = design(t), (t["verdict"] == "y").astype(int)
    m = make_model(kind)
    step = m.steps[-1][0]
    w = t["train_weight"].to_numpy()
    m.fit(X, y, **{f"{step}__sample_weight": w / w.mean()})   # mean 1: same penalty scale for 2 or 3 stacks
    return m


def train_weights(t):
    """Population weights scaled so every stack has the same total."""
    return t["weight"] / t.groupby("stack")["weight"].transform("sum")


def retain_threshold(p, y, w, target=RETAIN_TARGET):
    """Highest threshold that still keeps >= target of the (weighted) real spines."""
    real = (w * y).sum()
    for th in np.sort(np.unique(np.round(p, 3)))[::-1]:
        if (w * y * (p >= th)).sum() >= target * real:
            return float(th)
    return 0.0


def oof_threshold(kind, t, target=RETAIN_TARGET):
    """Threshold from out-of-fold predictions within the training data (5 folds). Used the
    same way in evaluate (training stacks only) and apply (all scored stacks)."""
    p = np.zeros(len(t))
    y = (t["verdict"] == "y").astype(int).to_numpy()
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(t, y):
        p[te] = fit(kind, t.iloc[tr]).predict_proba(design(t.iloc[te]))[:, 1]
    return retain_threshold(p, y, t["train_weight"].to_numpy(), target)


def stack_reference(stem):
    """16F / unfiltered 32F estimates and real 16F-only spines from the spot check."""
    counts = json.loads((sc.SPOT_DIR / f"spotcheck_{stem}_counts.json").read_text())
    sheet = sc.read_sheet(sc.SPOT_DIR / f"spotcheck_{stem}.csv")
    sheet["sample_id"] = sheet["sample_id"].astype(int)
    key = pd.read_csv(sc.SPOT_DIR / f"spotcheck_{stem}_key.csv")
    table, est = sc.score_one(stem, sheet, key, counts)
    r = table.set_index("row")
    return {"miss_32F": est["only_16F"],
            "prec_16F": r.loc["model_16F", "est_precision"], "rec_16F": r.loc["model_16F", "est_relative_recall"],
            "prec_32F": r.loc["model_32F", "est_precision"], "rec_32F": r.loc["model_32F", "est_relative_recall"]}


def held_out_metrics(keep, y, w, miss):
    tp = (w * y * keep).sum()
    real = (w * y).sum()
    return {"precision": tp / max((w * keep).sum(), 1e-12),
            "recall": tp / max(real + miss, 1e-12),
            "retained": tp / max(real, 1e-12),
            "kept_frac": (w * keep).sum() / w.sum()}


def bootstrap(test, keep_fn, stem, n=2000, seed=0):
    """95% intervals of held-out precision / recall: resample the stack's spot-check samples
    within groups (32F samples and the 16F-only group, which sets the misses)."""
    rng = np.random.default_rng(seed)
    counts = json.loads((sc.SPOT_DIR / f"spotcheck_{stem}_counts.json").read_text())
    sheet = sc.read_sheet(sc.SPOT_DIR / f"spotcheck_{stem}.csv")
    sheet["sample_id"] = sheet["sample_id"].astype(int)
    k16 = pd.read_csv(sc.SPOT_DIR / f"spotcheck_{stem}_key.csv").merge(sheet[["sample_id", "verdict"]], on="sample_id")
    v16 = k16.loc[k16["group"] == "only_16F", "verdict"].fillna("").str.strip().str.lower()
    v16 = v16[v16.isin(["y", "n"])].eq("y").to_numpy()
    keep = keep_fn(test)
    out = []
    groups = [np.flatnonzero(test["group"].to_numpy() == g) for g in LABEL_GROUPS]
    sizes = sc.group_sizes(counts)
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        tt = test.iloc[idx]
        w = np.array([sizes[g] for g in tt["group"]], float) / tt.groupby("group")["group"].transform("size").to_numpy()
        miss = sizes["only_16F"] * (rng.choice(v16, len(v16)).mean() if len(v16) else 0.0)
        mm = held_out_metrics(keep[idx], (tt["verdict"] == "y").to_numpy(), w, miss)
        out.append((mm["precision"], mm["recall"]))
    lo, hi = np.percentile(np.array(out), [2.5, 97.5], axis=0)
    return {"precision_lo": lo[0], "precision_hi": hi[0], "recall_lo": lo[1], "recall_hi": hi[1]}


def load_labelled():
    tabs = []
    for fn in sorted(OUT.glob("features_*.csv")):
        t = pd.read_csv(fn)
        t = t[t["verdict"].isin(["y", "n"])].copy()
        if len(t):
            t["stack"] = fn.stem.replace("features_", "")
            tabs.append(t)
    if len(tabs) < 2:
        raise SystemExit("Need features of at least 2 scored stacks — run the 'features' step first")
    t = pd.concat(tabs, ignore_index=True)
    t["train_weight"] = train_weights(t)
    return t


def evaluate(target):
    t = load_labelled()
    stems = list(dict.fromkeys(t["stack"]))
    rows, sweep, curves = [], [], {}
    for stem in stems:
        train, test = t[t["stack"] != stem].copy(), t[t["stack"] == stem].copy()
        train["train_weight"] = train_weights(train)
        ref = stack_reference(stem)
        y, w = (test["verdict"] == "y").to_numpy(), test["weight"].to_numpy()
        methods = {}
        for kind in ("logreg", "forest"):
            m = fit(kind, train)
            p = m.predict_proba(design(test))[:, 1]
            methods[kind] = (p, oof_threshold(kind, train, target))
            for th in np.round(np.linspace(0, 1, 101), 2):
                sweep.append({"stack": stem, "method": kind, "threshold": th,
                              **held_out_metrics(p >= th, y, w, ref["miss_32F"])})
        curves[stem] = (ref, {k: v[0] for k, v in methods.items()}, y, w)
        methods["strict_cleaning_rule"] = (test["strict_clean_pass"].astype(float).to_numpy(), 0.5)
        methods["unfiltered_32F"] = (np.ones(len(test)), 0.5)
        for name, (p, th) in methods.items():
            r = {"stack": stem, "method": name, "threshold": th,
                 "auc": roc_auc_score(y, p, sample_weight=w) if name in ("logreg", "forest") else np.nan,
                 **held_out_metrics(p >= th, y, w, ref["miss_32F"])}
            r.update(bootstrap(test, lambda d, p=p, th=th: p >= th, stem))
            rows.append(r)
        rows.append({"stack": stem, "method": "16F (reference)", "precision": ref["prec_16F"], "recall": ref["rec_16F"]})
        print(f"{stem}: held out — " + " | ".join(
            f"{r['method']} P {r['precision']:.2f} R {r['recall']:.2f}" for r in rows if r["stack"] == stem))

    res = pd.DataFrame(rows)
    # Pooled over held-out stacks: sum the population-weighted counts (each stack counts by its size)
    for name in ("logreg", "forest", "strict_cleaning_rule", "unfiltered_32F"):
        tp = kept = real = miss = 0.0
        for stem in stems:
            test = t[t["stack"] == stem]
            r = res[(res["stack"] == stem) & (res["method"] == name)].iloc[0]
            y, w = (test["verdict"] == "y").to_numpy(), test["weight"].to_numpy()
            p = (test["strict_clean_pass"].astype(float).to_numpy() if name == "strict_cleaning_rule"
                 else np.ones(len(test)) if name == "unfiltered_32F" else None)
            if p is None:
                p = curves[stem][1][name]
            keep = p >= r["threshold"]
            tp += (w * y * keep).sum(); kept += (w * keep).sum(); real += (w * y).sum()
            miss += stack_reference(stem)["miss_32F"]
        res.loc[len(res)] = {"stack": "ALL (pooled)", "method": name, "precision": tp / kept,
                             "recall": tp / (real + miss), "retained": tp / real}
    res.to_csv(OUT / "filter_loso.csv", index=False)
    pd.DataFrame(sweep).to_csv(OUT / "filter_threshold_sweep.csv", index=False)

    final = fit("logreg", t)
    plot_report(curves, res, final, stems)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        show = ["stack", "method", "threshold", "precision", "precision_lo", "precision_hi",
                "recall", "recall_lo", "recall_hi", "retained", "auc"]
        print(res[show].assign(stack=res["stack"].str[:16]).round(3).to_string(index=False))
    print(f"\nSaved → {OUT / 'filter_loso.csv'}\nSaved → {OUT / 'filter_report.png'}")


def plot_report(curves, res, final, stems):
    fig, axes = plt.subplots(1, len(stems) + 1, figsize=(5.2 * (len(stems) + 1), 5))
    for ax, stem in zip(axes, stems):
        ref, probs, y, w = curves[stem]
        for kind, ls in (("logreg", "-"), ("forest", "--")):
            pts = [held_out_metrics(probs[kind] >= th, y, w, ref["miss_32F"]) for th in np.linspace(0, 1, 101)]
            ax.plot([q["recall"] for q in pts], [q["precision"] for q in pts], ls, color=COLORS["filter"],
                    lw=2 if kind == "logreg" else 1.2, label=f"32F + filter ({kind}), all thresholds")
        r = res[res["stack"] == stem].set_index("method")
        ax.plot(r.loc["forest", "recall"], r.loc["forest", "precision"], "o", ms=10, color=COLORS["filter"],
                markeredgecolor="white", label="32F + filter (forest) at chosen threshold")
        ax.plot(r.loc["logreg", "recall"], r.loc["logreg", "precision"], "o", ms=7, mfc="white",
                color=COLORS["filter"], label="32F + filter (logreg) at chosen threshold")
        ax.plot(ref["rec_32F"], ref["prec_32F"], "s", ms=9, color=COLORS["32F"], markeredgecolor="white", label="32F unfiltered")
        ax.plot(ref["rec_16F"], ref["prec_16F"], "D", ms=8, color=COLORS["16F"], markeredgecolor="white", label="16F")
        ax.plot(r.loc["strict_cleaning_rule", "recall"], r.loc["strict_cleaning_rule", "precision"], "^", ms=9,
                color=COLORS["rule"], markeredgecolor="white", label="strict cleaning rule (same-plane ≤ 1.6 µm)")
        ax.set(xlim=(0.4, 1.0), ylim=(0.4, 1.02), xlabel="Recall (of real spines found by 32F or 16F)",
               ylabel="Precision", title=f"Held out: {stem[:22]}")
        ax.grid(color="#e5e5e5", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, loc="lower left", frameon=False)

    ax = axes[-1]
    coef = final.steps[-1][1].coef_[0]
    order = np.argsort(np.abs(coef))
    names = [f"log {c}" if c in LOG_FEATURES else c for c in FEATURES]
    ax.barh(np.arange(len(coef)), coef[order], color=[COLORS["filter"] if c > 0 else COLORS["rule"] for c in coef[order]])
    ax.set_yticks(np.arange(len(coef)))
    ax.set_yticklabels([names[i] for i in order], fontsize=7)
    ax.axvline(0, color="#888", lw=0.8)
    ax.set(title="Logistic regression weights (all scored stacks)\n> 0 = more likely a real spine",
           xlabel="Coefficient per standard deviation")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "filter_report.png", dpi=130)
    plt.close(fig)


def apply(stacks, kind, target):
    t = load_labelled()
    model = fit(kind, t)
    th = oof_threshold(kind, t, target)   # same rule as in evaluate, now on all scored stacks
    joblib.dump({"model": model, "kind": kind, "threshold": th, "retain_target": target,
                 "features": FEATURES, "log_features": LOG_FEATURES,
                 "setting": model_setting(), "trained_on": sorted(t["stack"].unique())},
                OUT / "spine_filter_model.joblib")
    print(f"Final filter: {kind} on {len(t)} labelled ROIs from {t['stack'].nunique()} stacks, "
          f"threshold {th:.3f} → {OUT / 'spine_filter_model.joblib'}")
    counts = []
    for s in stacks:
        stem = Path(s).stem
        fn = OUT / f"features_{stem}.csv"
        if not fn.exists():
            print(f"{stem}: no features — run the 'features' step first")
            continue
        f = pd.read_csv(fn)
        f["p_real"] = model.predict_proba(design(f))[:, 1]
        f["keep"] = f["p_real"] >= th
        # p_real of these rows is in-sample (they trained the model); held-out numbers: filter_loso.csv
        f["in_training"] = f["verdict"].isin(["y", "n"])
        f.to_csv(OUT / f"spines32F_filtered_{stem}.csv", index=False)
        counts.append({"stack": stem, "n_32F": len(f), "n_kept": int(f["keep"].sum()),
                       "frac_kept": f["keep"].mean(), "n_strict_clean_pass": int(f["strict_clean_pass"].sum())})
        print(f"{stem}: kept {f['keep'].sum()} of {len(f)} 32F ROIs → spines32F_filtered_{stem}.csv")
    if counts:
        pd.DataFrame(counts).to_csv(OUT / "filter_counts.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["features", "evaluate", "apply", "all"])
    ap.add_argument("--stack", help="index or unique part of a stack name (default: all stacks)")
    ap.add_argument("--recompute", action="store_true", help="recompute cached features")
    ap.add_argument("--model", choices=["logreg", "forest"], default="forest",
                    help="model used by 'apply' (both are evaluated)")
    ap.add_argument("--retain", type=float, default=RETAIN_TARGET,
                    help="fraction of 32F's real spines the threshold must keep")
    args = ap.parse_args()
    stacks = pt.stack_paths if args.stack is None else [resolve_stack(args.stack, None)]
    if args.step in ("features", "all"):
        features(stacks, args.recompute)
    if args.step in ("evaluate", "all"):
        evaluate(args.retain)
    if args.step in ("apply", "all"):
        apply(stacks, args.model, args.retain)


if __name__ == "__main__":
    main()
