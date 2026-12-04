"""Main-text panel figures from EXISTING results (no recomputation): PDP or density.

  --kind pdp      (default) Figure 5 layout: SHAP bar on the left, PDP-with-threshold
                  panels in a grid, in SHAP order.
  --kind density  the class-density panels in a grid, in SHAP order; no SHAP bar,
                  the region name is written on the left instead.

Each region is one block; several regions are stacked top to bottom. The saved
per-feature PNGs are used unchanged:
  PDP     03_thresholds/<REGION>_pdp_<feature>_with_thresholds.png
          02_feature_selection/selected_SHAP_feature_importance.png
  density 03_thresholds/<feature>_density_plot.png

Usage (run in the country folder that holds results/):
  python make_main_pdp_figure.py --regions NF                     -> results/Figure_PDP_NF.png
  python make_main_pdp_figure.py --regions NF --kind density      -> results/Figure_density_NF.png
  python make_main_pdp_figure.py --stack A.png B.png --out C.png  stack finished figures (e.g. NF + NNL)
Detrending sensitivity: same commands in that package's folder; its results folder is found
  from config.py and one figure is written per method (SSA / LINEAR / MOVING_AVERAGE).
Options: --ncols N (panels per row, default 3), --top N (only the N highest-ranked
indicators), --shap / --no-shap (override the SHAP-bar default).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
METHODS = ["SSA", "LINEAR", "MOVING_AVERAGE"]


def _open(p: Path) -> Image.Image:
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def _fit(im: Image.Image, w: int, h: int) -> Image.Image:
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def _rename(feature: str) -> str:          # same as rename_feature_for_plot in the pipeline
    f = str(feature)
    if "precip" in f.lower():
        return f.replace("precip", "P")
    if "temp" in f.lower():
        return f.replace("temp", "T")
    return f


def _crop_ylabel(im: Image.Image) -> Image.Image:
    """Remove the rotated y-axis label ("Density") at the left edge of a panel.

    The label is the first narrow run of dark pixel columns, separated from the
    tick labels by a white gap. If that pattern is not found the panel is
    returned unchanged (so tick labels are never cut)."""
    import numpy as np
    a = np.asarray(im.convert("L"))
    ink = (a < 160).sum(axis=0) > 0
    w = len(ink)
    runs, x = [], 0
    while x < w:
        if ink[x]:
            s0 = x
            while x < w and ink[x]:
                x += 1
            runs.append((s0, x))
        else:
            x += 1
    if len(runs) < 2:
        return im
    (a0, a1), (b0, _) = runs[0], runs[1]
    if a1 - a0 > 0.06 * w or b0 - a1 < 3 or a0 > 0.08 * w:
        return im
    return im.crop((max(a1, b0 - 6), 0, im.width, im.height))


def region_block(case_dir: Path, ncols: int, top: Optional[int], gap: int = 20,
                 kind: str = "pdp", with_shap: bool = True) -> Image.Image:
    region = case_dir.name
    if not (case_dir / "02_feature_selection" / "feature_set_selection.xlsx").exists():
        raise SystemExit(f"No results for {region} in {case_dir.parent.resolve()} "
                         f"(missing 02_feature_selection/feature_set_selection.xlsx).")
    feats = pd.read_excel(case_dir / "02_feature_selection" / "feature_set_selection.xlsx",
                          sheet_name="Selected Features").sort_values("Rank")["Feature"].astype(str).tolist()
    if top:
        feats = feats[:top]
    d3 = case_dir / "03_thresholds"
    if kind == "density":
        paths = [d3 / f"{f}_density_plot.png" for f in feats]
    else:
        paths = [d3 / f"{region}_pdp_{_rename(f)}_with_thresholds.png" for f in feats]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"[{region}] missing {kind} panels: {', '.join(missing)}")
    panels = [_open(p) for p in paths]
    if kind == "density":
        # y-axis label only in the first column; panels packed more tightly
        panels = [p if k % ncols == 0 else _crop_ylabel(p) for k, p in enumerate(panels)]
        gap = max(4, gap // 3)
    pw = max(p.width for p in panels)
    ph = max(p.height for p in panels)
    nrows = -(-len(panels) // ncols)
    colw = [max([p.width for k, p in enumerate(panels) if k % ncols == c] or [0]) for c in range(ncols)]
    xs = [sum(colw[:c]) + c * gap for c in range(ncols)]
    grid = Image.new("RGB", (sum(colw) + (ncols - 1) * gap, nrows * ph + (nrows - 1) * gap), "white")
    for k, p in enumerate(panels):
        r, c = divmod(k, ncols)
        grid.paste(p, (xs[c] + colw[c] - p.width, r * (ph + gap) + (ph - p.height) // 2))
    if not with_shap:
        return _label_left(grid, region)
    # SHAP bar: about one panel high, as in the manuscript figure, centred vertically
    shap = _open(case_dir / "02_feature_selection" / "selected_SHAP_feature_importance.png")
    shap = _fit(shap, int(pw * 1.05), int(ph * 1.15))
    H = max(grid.height, shap.height)
    out = Image.new("RGB", (shap.width + 2 * gap + grid.width, H), "white")
    out.paste(shap, (0, (H - shap.height) // 2))
    out.paste(grid, (shap.width + 2 * gap, (H - grid.height) // 2))
    return out


def _font(size: int):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold")), size)
    except Exception:
        return ImageFont.load_default()


def _label_left(im: Image.Image, text: str) -> Image.Image:
    """Region name, rotated, on the left of a block (used when there is no SHAP bar)."""
    strip = max(80, im.width // 30)
    f = _font(int(strip * 0.6))
    tmp = Image.new("RGB", (im.height, strip), "white")
    d = ImageDraw.Draw(tmp)
    tw = d.textlength(text, font=f)
    d.text(((im.height - tw) / 2, strip * 0.15), text, fill="black", font=f)
    out = Image.new("RGB", (im.width + strip, im.height), "white")
    out.paste(tmp.rotate(90, expand=True), (0, 0))
    out.paste(im, (strip, 0))
    return out


def stack(blocks: List[Image.Image], gap: int = 80) -> Image.Image:
    W = max(b.width for b in blocks)
    out = Image.new("RGB", (W, sum(b.height for b in blocks) + gap * (len(blocks) - 1)), "white")
    y = 0
    for b in blocks:
        out.paste(b, (0, y))          # left-aligned so the SHAP bars line up
        y += b.height + gap
    return out


def _save(img: Image.Image, path: Path, dpi: int = 300):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, dpi=(dpi, dpi))
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    try:                                  # results folder of this package (config.RESULTS_DIR)
        import config as _cfg
        default_results = str(_cfg.RESULTS_DIR)
    except Exception:
        default_results = "results"
    ap.add_argument("--results", default=default_results,
                    help="results folder (default: RESULTS_DIR from config.py)")
    ap.add_argument("--regions", nargs="*", default=[])
    ap.add_argument("--ncols", type=int, default=3)
    ap.add_argument("--top", type=int, default=None)
    ap.add_argument("--kind", choices=["pdp", "density"], default="pdp",
                    help="pdp (Figure 5 panels) or density (class-density panels)")
    ap.add_argument("--shap", dest="shap", action="store_true", default=None,
                    help="force the SHAP bar on the left (default: on for pdp, off for density)")
    ap.add_argument("--no-shap", dest="shap", action="store_false", help="leave out the SHAP bar")
    ap.add_argument("--stack", nargs="*", help="stack already built figures (e.g. NF and NNL) into one")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.stack:
        _save(stack([_open(Path(p)) for p in a.stack]), Path(a.out or "Figure_PDP_combined.png"))
        return
    if not a.regions:
        raise SystemExit("Give the regions, e.g. --regions NF NNL")
    root = Path(a.results)
    if not root.is_dir():
        raise SystemExit(f"Results folder not found: {root.resolve()}")
    print(f"Results folder: {root.resolve()}")
    methods = [m for m in METHODS if (root / m).is_dir()]
    tag = "_".join(a.regions)
    prefix = "Figure_PDP" if a.kind == "pdp" else "Figure_density"
    kw = dict(kind=a.kind, with_shap=(a.kind == "pdp") if a.shap is None else a.shap)
    if methods:                                           # detrending sensitivity layout
        for m in methods:
            blocks = [region_block(root / m / r, a.ncols, a.top, **kw) for r in a.regions if (root / m / r).is_dir()]
            if blocks:
                _save(stack(blocks), root / f"{prefix}_{tag}_{m}.png")
            else:
                print(f"[{m}] none of {', '.join(a.regions)} found in {(root / m).resolve()}")
    else:                                                 # Paper-2 layout
        blocks = [region_block(root / r, a.ncols, a.top, **kw) for r in a.regions]
        _save(stack(blocks), Path(a.out) if a.out else root / f"{prefix}_{tag}.png")


if __name__ == "__main__":
    main()
