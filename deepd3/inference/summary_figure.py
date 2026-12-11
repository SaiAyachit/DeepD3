"""
summary_figure.py — one-figure summary of precision and recall for DeepD3 16F, 32F, 32F with
DeepD3's own batch.py cleaning, and 32F with our spine filter (e.g. to attach to an email).

All four are estimated from the same blinded spot-check verdicts (spot_check.py), weighted to
each stack's ROI counts and pooled over the scored stacks exactly like spot_check.py /
spine_filter.py:
  precision         real spines among the method's ROIs
  relative recall   real spines the method finds / real spines found by 16F or 32F
The filter is scored held out (trained on the other scored stacks; compare_batch.held_out_keep).
95% intervals: bootstrap, resampling the scored samples within each stack and spot-check group.

Needs: spot-check sheets, spine_filter.py features, compare_batch.py output (batch_match_*.csv).
  python deepd3/inference/summary_figure.py
Outputs (results/email_examples/): summary_precision_recall.png, summary_precision_recall.csv
"""
#python deepd3/inference/summary_figure.py

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spine_filter as sf
import spot_check as sc
from compare_batch import OUT as MATCH_DIR, held_out_keep
from example_crops import OUT, scored, scored_stems

N_BOOT = 4000
METHODS = [  # key, label
    ("16F", "DeepD3 16F"),
    ("32F", "DeepD3 32F"),
    ("batch", "32F + DeepD3 batch.py\n(3D dendrite cleaning)"),
    ("filter", "32F + our spine filter\n(held out)"),
]
STACK_MARKERS = ["o", "s", "^", "D", "v"]
INK, MUTED, GRID = "#1d2330", "#6b7280", "#e5e7eb"
ACCENT, BASE = "#1f6feb", "#4b5563"


def stack_data(stem, labelled):
    """Per spot-check group: verdicts (1 real / 0 not) and, for 32F samples, whether batch.py and
    the held-out filter keep the ROI."""
    counts = json.loads((sc.SPOT_DIR / f"spotcheck_{stem}_counts.json").read_text())
    sizes = sc.group_sizes(counts)
    t = scored(stem)
    t = t[t["verdict"].isin(["y", "n"])]
    match = pd.read_csv(MATCH_DIR / f"batch_match_{stem}.csv").set_index("spine_id")
    keep_f = held_out_keep(labelled, stem)
    groups = {}
    for g, n_g in sizes.items():
        rows = t[t["group"] == g]
        d = {"n": n_g, "y": (rows["verdict"] == "y").to_numpy(float)}
        if g.endswith("32F"):
            ids = rows["spine_id"].to_numpy()
            d["batch"] = (match.loc[ids, "batch_status"] != "removed").to_numpy(float)
            if keep_f.index.isin(ids).sum() != len(ids):
                raise SystemExit(f"{stem}: spot-check 32F samples missing from the filter features")
            d["filter"] = keep_f.reindex(ids).to_numpy(float)
        groups[g] = d
    return groups


def totals(groups, idx=None):
    """Weighted real spines (tp), ROIs kept and the recall denominator for each method.
    idx: optional per-group resampling indices (bootstrap)."""
    def mean(g, col, mult=None):
        d = groups[g]
        if d["n"] == 0 or len(d["y"]) == 0:
            return 0.0
        i = idx[g] if idx is not None else slice(None)
        v = d["y"][i] if mult is None else d["y"][i] * d[mult][i]
        return d["n"] * v.mean()

    def kept(g, col):
        d = groups[g]
        if d["n"] == 0 or len(d["y"]) == 0:
            return 0.0
        i = idx[g] if idx is not None else slice(None)
        return d["n"] * d[col][i].mean()

    real16 = mean("both_16F", "y") + mean("only_16F", "y")
    real32 = mean("both_32F", "y") + mean("only_32F", "y")
    n16 = groups["both_16F"]["n"] + groups["only_16F"]["n"]
    n32 = groups["both_32F"]["n"] + groups["only_32F"]["n"]
    miss32, miss16 = mean("only_16F", "y"), mean("only_32F", "y")
    out = {"16F": (real16, n16, real16 + miss16), "32F": (real32, n32, real32 + miss32)}
    for m in ("batch", "filter"):
        tp = mean("both_32F", "y", m) + mean("only_32F", "y", m)
        out[m] = (tp, kept("both_32F", m) + kept("only_32F", m), real32 + miss32)
    return out


def metrics(per_stack):
    """Pooled precision / relative recall: sum each stack's totals, then divide."""
    res = {}
    for m, _ in METHODS:
        tp = sum(s[m][0] for s in per_stack)
        kept = sum(s[m][1] for s in per_stack)
        denom = sum(s[m][2] for s in per_stack)
        res[m] = (tp / kept, tp / denom)
    return res


def main():
    labelled = sf.load_labelled()
    stems = [s for s in scored_stems() if (MATCH_DIR / f"batch_match_{s}.csv").exists()]
    data = {s: stack_data(s, labelled) for s in stems}
    point = {s: metrics([totals(d)]) for s, d in data.items()}
    pooled = metrics([totals(d) for d in data.values()])

    rng = np.random.default_rng(0)
    boot = {m: [] for m, _ in METHODS}
    for _ in range(N_BOOT):
        per = []
        for d in data.values():
            idx = {g: rng.integers(0, len(v["y"]), len(v["y"])) for g, v in d.items() if len(v["y"])}
            per.append(totals(d, idx))
        for m, v in metrics(per).items():
            boot[m].append(v)
    rows = []
    for m, label in METHODS:
        b = np.array(boot[m])
        (plo, rlo), (phi, rhi) = np.percentile(b, [2.5, 97.5], axis=0)
        rows.append({"stack": "ALL (pooled)", "method": m, "precision": pooled[m][0], "precision_lo": plo,
                     "precision_hi": phi, "recall": pooled[m][1], "recall_lo": rlo, "recall_hi": rhi})
        for s in stems:
            rows.append({"stack": s, "method": m, "precision": point[s][m][0], "recall": point[s][m][1]})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "summary_precision_recall.csv", index=False)

    # ── figure: dot plot, precision | relative recall, one row per method ──
    n_samples = sum(len(v["y"]) for d in data.values() for v in d.values())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.8, bottom=0.27, wspace=0.14)
    ypos = np.arange(len(METHODS))[::-1]
    stack_names = {s: " ".join(np.array(s.split("_"))[[0, 2]]) for s in stems}
    for ax, (col, title) in zip(axes, [("precision", "Precision\nreal spines among detected ROIs"),
                                       ("recall", "Relative recall\nreal spines found / found by 16F or 32F")]):
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8, length=3)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0.6, 1.0)
        ax.set_xticks(np.arange(0.6, 1.01, 0.1))
        ax.set_xticks(np.arange(0.65, 1.0, 0.1), minor=True)
        ax.tick_params(axis="x", which="minor", length=0)
        ax.grid(axis="x", which="minor", color=GRID, lw=0.5)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        for y, (m, _) in zip(ypos, METHODS):
            colour = ACCENT if m == "filter" else BASE
            r = res[(res["stack"] == "ALL (pooled)") & (res["method"] == m)].iloc[0]
            for k, s in enumerate(stems):
                v = res[(res["stack"] == s) & (res["method"] == m)][col].iloc[0]
                ax.plot(v, y - 0.22, STACK_MARKERS[k], ms=4.5, mfc="white", mec=MUTED, mew=0.9, zorder=2)
            ax.plot([r[f"{col}_lo"], r[f"{col}_hi"]], [y, y], color=colour, lw=2, solid_capstyle="round", zorder=3)
            ax.plot(r[col], y, "o", ms=8, color=colour, mec="white", mew=1.5, zorder=4)
            ax.text(r[col], y + 0.2, f"{r[col]:.2f}", ha="center", va="bottom", fontsize=8,
                    color=INK, fontweight="bold" if m == "filter" else "normal")
        ax.set_ylim(-0.6, len(METHODS) - 0.45)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([lab for _, lab in METHODS], fontsize=8.5, color=INK)
    for lab, (m, _) in zip(axes[0].get_yticklabels(), METHODS):
        if m == "filter":
            lab.set_fontweight("bold")

    handles = [Line2D([], [], marker="o", ls="-", color=BASE, ms=7, mec="white", lw=2,
                      label="all scored stacks, with 95% interval")]
    handles += [Line2D([], [], marker=STACK_MARKERS[k], ls="", ms=4.5, mfc="white", mec=MUTED,
                       label=stack_names[s]) for k, s in enumerate(stems)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.25, 0.985), ncol=len(handles),
               frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=1.2)
    fig.text(0.02, 0.035,
             f"Estimated from {n_samples} blinded, hand-scored ROIs on {len(stems)} in-vivo 2-photon stacks "
             "(0.145 µm xy, 1 µm z), weighted to each stack's ROI counts.\n"
             "All methods use the same 32F/16F network output and ROI settings (peak 0.8, δ 0.3). "
             "The filter was trained on the other stacks' verdicts\n(leave-one-stack-out). "
             "Intervals: bootstrap over the scored ROIs.",
             fontsize=6.8, color=MUTED, va="bottom")
    fig.savefig(OUT / "summary_precision_recall.png", dpi=220)
    plt.close(fig)
    with pd.option_context("display.width", 200):
        print(res[res["stack"] == "ALL (pooled)"].round(3).to_string(index=False))
    print(f"Saved → {OUT / 'summary_precision_recall.png'}\nSaved → {OUT / 'summary_precision_recall.csv'}")


if __name__ == "__main__":
    main()
