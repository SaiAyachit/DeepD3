"""
example_crops.py — figures of spot-check examples (real spines, split spines, merged spines,
false detections), e.g. to attach to an email or a slide.

Every example is an ROI a model (16F or 32F) detected and you scored in the spot check
(results/spot_check/spotcheck_<stack>.csv). Categories from your verdict and note:
  correct   verdict y, no note        a real spine, segmented as one ROI
  split     verdict y, note "split"   a real spine the model cut into several ROIs
  merged    note "merged"             several spines / structures in one ROI
  false     verdict n                 the model's ROI is not a spine (false detection)
  unsure    verdict ?

Each example is shown on 5 planes around the ROI's centre (raw, green, contrast set per
example). Magenta = the model's ROI you scored; cyan = every OTHER ROI of the same model, so a
split spine shows up as one spine head covered by a magenta and one or more cyan outlines.

  python deepd3/inference/example_crops.py picker       # picker.html: browse, tick, copy command
  python deepd3/inference/example_crops.py candidates   # PNG contact sheets per stack and kind
  python deepd3/inference/example_crops.py figure --split m34_960_d1:69 m34_960_d1:97 \
                                                  --false m38_960_d2:91 m34_960_d3:69
          (<stack name part>:<sample_id>, any of --correct --split --merged --false --unsure)
          → email_examples.png + email_examples.csv

Outputs: results/email_examples/
  picker.html                     every scored sample, filter by category / stack / model,
                                  tick examples, copy the 'figure' command (open in a browser)
  candidates_<kind>_<stack>.png   contact sheets, labelled with sample_id
  email_examples.png              chosen examples, one row each, 5 planes
  email_examples.csv              chosen examples with Fiji coordinates (fiji_slice = z + 1)
"""
#python deepd3/inference/example_crops.py candidates

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parameter_test as pt
import spot_check as sc
from compare_models import segment_stack
from inspect_plane import load_settings, load_prediction, resolve_stack

OUT = pt.OUT_DIR / "email_examples"
NXY = 64              # crop size in px (64 x 0.145 = 9.3 µm)
PLANES = (-2, -1, 0, 1, 2)
MAGENTA, CYAN = (1.0, 0.0, 1.0), (0.0, 0.9, 1.0)
# category: (short label, description, hand verdict as shown in the figure)
KINDS = {"correct": ("real spine", "verdict y, no note: a real spine, one ROI", "spine"),
         "split": ("split spine", "verdict y + split: a real spine cut into several ROIs",
                   "spine, split into\nseveral ROIs"),
         "merged": ("merged", "note merged: several structures in one ROI", "merged:\nseveral structures"),
         "false": ("false detection", "verdict n: the model's ROI is not a spine", "not a spine\n(false detection)"),
         "unsure": ("unsure", "verdict ?", "unsure")}


def scored(stem):
    sheet = sc.read_sheet(sc.SPOT_DIR / f"spotcheck_{stem}.csv")
    sheet["sample_id"] = sheet["sample_id"].astype(int)
    key = pd.read_csv(sc.SPOT_DIR / f"spotcheck_{stem}_key.csv")
    t = key.merge(sheet[["sample_id", "verdict", "note"]], on="sample_id")
    t["verdict"] = t["verdict"].fillna("").astype(str).str.strip().str.lower()
    t["note"] = t["note"].fillna("").astype(str).str.strip().str.lower()
    t["kind"] = np.select(
        [t["note"].str.contains("merged"), t["verdict"] == "n", t["verdict"] == "?",
         (t["verdict"] == "y") & t["note"].str.contains("split"), t["verdict"] == "y"],
        ["merged", "false", "unsure", "split", "correct"], default="")
    return t


def scored_stems():
    stems = [f.name[len("spotcheck_"):-len("_key.csv")] for f in sorted(sc.SPOT_DIR.glob("spotcheck_*_key.csv"))]
    return [s for s in stems if sc.sheet_has_verdicts(sc.SPOT_DIR / f"spotcheck_{s}.csv")]


class StackView:
    """Raw stack and the label images of both models, with spine IDs checked against the key."""

    def __init__(self, stack_path, key):
        self.raw = pt.load_raw(stack_path)
        per_model, _ = load_settings("stable")
        self.lab = {}
        for model in key["model"].unique():
            lab, _ = segment_stack(np.asarray(load_prediction(model, stack_path)[1]), per_model[model])
            k = key[key["model"] == model]
            vox = np.bincount(lab.ravel(), minlength=lab.max() + 1)[k["spine_id"].to_numpy()] * pt.VOXEL_UM3
            if not np.allclose(vox, k["volume_um3"].to_numpy()):
                raise SystemExit(f"{model}: segmentation does not match the spot-check key")
            self.lab[model] = lab

    def contrast(self, row):
        """Display range per example (1st-99.5th percentile of its 5-plane crop), so dim and
        bright regions, and sparse stacks, are all shown without saturating."""
        block = sc.crop(self.raw, int(row["z"]), int(row["y"]), int(row["x"]), len(PLANES), NXY)
        lo, hi = np.percentile(block[block > 0] if (block > 0).any() else block, [1, 99.5])
        return float(lo), float(max(hi, lo + 1))

    def tile(self, row, dz, contrast=None):
        """RGB crop on plane z+dz: raw green, scored ROI magenta, other ROIs cyan (outlines)."""
        lo, hi = contrast if contrast else self.contrast(row)
        z = int(row["z"]) + dz
        img = np.zeros((NXY, NXY, 3))
        if not 0 <= z < self.raw.shape[0]:
            return img
        raw = sc.crop(self.raw, z, int(row["y"]), int(row["x"]), 1, NXY)[0].astype(float)
        lab = sc.crop(self.lab[row["model"]], z, int(row["y"]), int(row["x"]), 1, NXY)[0]
        g = np.clip((raw - lo) / (hi - lo), 0, 1)
        img[..., 1] = g
        own = lab == row["spine_id"]
        other = (lab > 0) & ~own
        for mask, colour in ((other, CYAN), (own, MAGENTA)):
            edge = sc.outline(mask[None])[0]
            img[edge] = colour
        return img


def candidates(stems):
    OUT.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        t = scored(stem)
        view = StackView(resolve_stack(stem, None), t)
        for kind in ("split", "merged", "false", "unsure"):
            rows = t[t["kind"] == kind].sort_values("max_prob", ascending=False)
            if not len(rows):
                continue
            n = len(rows)
            ncol = 6
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol * 3, figsize=(ncol * 3 * 1.1, nrow * 1.25), squeeze=False)
            for ax in axes.ravel():
                ax.axis("off")
            for i, (_, r) in enumerate(rows.iterrows()):
                c = view.contrast(r)
                for j, dz in enumerate((-1, 0, 1)):
                    ax = axes[i // ncol, (i % ncol) * 3 + j]
                    ax.imshow(view.tile(r, dz, c))
                    if j == 1:
                        ax.set_title(f"#{r['sample_id']} {sc.short(r['model'])} p{r['max_prob']:.2f}", fontsize=6)
            fig.suptitle(f"{stem[:16]}  {kind}: {n} samples (planes z-1, z, z+1; magenta = scored ROI, "
                         f"cyan = other ROIs)", fontsize=9)
            fig.tight_layout()
            fn = OUT / f"candidates_{kind}_{stem}.png"
            fig.savefig(fn, dpi=130)
            plt.close(fig)
            print(f"Saved → {fn}")
        del view


def parse_picks(items, kind):
    out = []
    for it in items or []:
        name, _, sid = it.rpartition(":")
        if not name or not sid.isdigit():
            raise SystemExit(f"--{kind} {it!r}: give each example as <stack name part>:<sample_id>, "
                             f"e.g. m34_960_d3:51 (sample_id = the # in the candidates_*.png sheets)")
        out.append((Path(resolve_stack(name, None)).stem, int(sid), kind))
    return out


def figure(picks):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for stem in dict.fromkeys(p[0] for p in picks):
        t = scored(stem).set_index("sample_id")
        view = StackView(resolve_stack(stem, None), t.reset_index())
        for s, sid, kind in picks:
            if s != stem:
                continue
            if sid not in t.index:
                raise SystemExit(f"{stem}: no sample #{sid} in the spot-check sheet")
            r = t.loc[sid].copy()
            r["sample_id"] = sid
            if r["kind"] != kind:
                print(f"Warning: {stem[:16]} #{sid} is '{r['kind']}' in your sheet but was given as --{kind}")
            c = view.contrast(r)
            tiles.append((kind, stem, r, [view.tile(r, dz, c) for dz in PLANES]))
            rows.append({"kind": kind, "stack": stem, "sample_id": sid, "model": r["model"],
                         "spine_id": r["spine_id"], "verdict": r["verdict"], "note": r["note"],
                         "x_px": r["x"], "y_px": r["y"], "fiji_slice": r["z"] + 1,
                         "first_slice": r["z_min"] + 1, "last_slice": r["z_max"] + 1,
                         "volume_um3": r["volume_um3"], "max_prob": r["max_prob"]})
        del view
    order = {k: i for i, k in enumerate(dict.fromkeys(p[2] for p in picks))}
    tiles.sort(key=lambda x: order[x[0]])

    # layout in inches: header (legend + column titles), rows of tiles, label column on the left
    tile_in, label_in, header_in = 1.5, 1.45, 0.85
    n = len(tiles)
    w = label_in + len(PLANES) * tile_in * 1.04
    h = header_in + n * tile_in * 1.1 + 0.1
    fig, axes = plt.subplots(n, len(PLANES), figsize=(w, h), squeeze=False)
    fig.subplots_adjust(left=label_in / w, right=0.99, bottom=0.1 / h, top=1 - header_in / h,
                        wspace=0.04, hspace=0.1)
    for i, (kind, stem, r, imgs) in enumerate(tiles):
        for j, (img, dz) in enumerate(zip(imgs, PLANES)):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"z {dz:+d} µm".replace("-", "−") if dz else "centre plane (z 0)", fontsize=8)
        mouse, _, day = stem.split("_")[:3]
        ax0 = axes[i, 0]
        ax0.text(-0.1, 0.62, "Hand verdict:", transform=ax0.transAxes, ha="right", va="center",
                 fontsize=7, color="0.35")
        ax0.text(-0.1, 0.47, KINDS[kind][2], transform=ax0.transAxes, ha="right", va="center",
                 fontsize=8.5, fontweight="bold", linespacing=1.1)
        ax0.text(-0.1, 0.22, f"{mouse} {day} · #{r['sample_id']}\nmodel {sc.short(r['model'])}",
                 transform=ax0.transAxes, ha="right", va="center", fontsize=6.5, color="0.35", linespacing=1.2)
    # scale bar: 2 µm on the last tile
    px = 2 / pt.DIMENSIONS["xy"]
    axes[-1, -1].plot([NXY - 4 - px, NXY - 4], [NXY - 5, NXY - 5], color="white", lw=2)
    axes[-1, -1].text(NXY - 4 - px / 2, NXY - 8, "2 µm", color="white", fontsize=6, ha="center")

    handles = [Patch(facecolor="none", edgecolor=MAGENTA, lw=2,
                     label="ROI detected by the model and scored by hand (verdict on the left)"),
               Patch(facecolor="none", edgecolor=CYAN, lw=2, label="other ROIs detected by the same model"),
               Patch(facecolor=(0, 0.75, 0), edgecolor="none",
                     label="raw fluorescence (contrast set per example)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(label_in / w, 1 - 0.06 / h),
               frameon=False, fontsize=7.5, handlelength=1.6, borderaxespad=0)
    fig.text(0.99, 1 - 0.1 / h, f"{NXY * pt.DIMENSIONS['xy']:.1f} µm crops\nplanes 1 µm apart in z",
             ha="right", va="top", fontsize=7, color="0.35")
    fig.savefig(OUT / "email_examples.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "email_examples.csv", index=False)
    print(f"Saved → {OUT / 'email_examples.png'}\nSaved → {OUT / 'email_examples.csv'}")


def strip_png(view, row):
    """The 5 planes of one example side by side (2 px dark gaps), as base64 PNG."""
    c = view.contrast(row)
    gap = np.full((NXY, 2, 3), 0.15)
    parts = []
    for dz in PLANES:
        parts += [view.tile(row, dz, c), gap]
    buf = io.BytesIO()
    plt.imsave(buf, np.clip(np.concatenate(parts[:-1], axis=1), 0, 1), format="png")
    return base64.b64encode(buf.getvalue()).decode()


def picker(stems):
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for stem in stems:
        t = scored(stem)
        t = t[t["kind"] != ""]
        view = StackView(resolve_stack(stem, None), t)
        short_stack = "_".join(stem.split("_")[:3])          # e.g. m34_960_d1 (unique part)
        for _, r in t.iterrows():
            items.append({"stack": short_stack, "sid": int(r["sample_id"]), "model": sc.short(r["model"]),
                          "p": round(float(r["max_prob"]), 2), "vol": round(float(r["volume_um3"]), 2),
                          "verdict": r["verdict"], "note": r["note"], "kind": r["kind"],
                          "x": int(r["x"]), "y": int(r["y"]), "slice": int(r["z"]) + 1,
                          "img": strip_png(view, r)})
        del view
        print(f"{stem}: {len(t)} samples")
    pre = []
    if (OUT / "email_examples.csv").exists():   # start from the examples in the current figure
        e = pd.read_csv(OUT / "email_examples.csv")
        pre = [["_".join(st.split("_")[:3]) + f":{sid}", k] for st, sid, k in zip(e["stack"], e["sample_id"], e["kind"])]
    html = (PICKER_HTML.replace("__DATA__", json.dumps(items)).replace("__PRESELECT__", json.dumps(pre))
            .replace("__KINDS__", json.dumps({k: v[1] for k, v in KINDS.items()}))
            .replace("__CROP_UM__", f"{NXY * pt.DIMENSIONS['xy']:.1f}"))
    fn = OUT / "picker.html"
    fn.write_text(html, encoding="utf-8")
    print(f"Saved → {fn}  ({fn.stat().st_size / 1e6:.1f} MB) — open it in a browser")


PICKER_HTML = (Path(__file__).resolve().parent / "example_picker_template.html").read_text(encoding="utf-8") \
    if (Path(__file__).resolve().parent / "example_picker_template.html").exists() else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["picker", "candidates", "figure"])
    ap.add_argument("--stack", nargs="*", help="stacks for 'picker' / 'candidates' (default: all scored)")
    for k, (label, desc, _) in KINDS.items():
        ap.add_argument(f"--{k}", nargs="*", help=f"stack:sample_id for 'figure' — {desc}")
    args = ap.parse_args()
    if args.step in ("picker", "candidates"):
        stems = [Path(resolve_stack(s, None)).stem for s in args.stack] if args.stack else scored_stems()
        (picker if args.step == "picker" else candidates)(stems)
    else:
        picks = [p for k in KINDS for p in parse_picks(getattr(args, k), k)]
        if not picks:
            raise SystemExit("Give examples as --split / --false / --correct / --merged / --unsure "
                             "<stack>:<sample_id> ...")
        figure(picks)


if __name__ == "__main__":
    main()
