"""Overall (all-experiment) versions of the per-experiment figures.

The per-experiment PNGs written by the pipeline are assembled as they are
(same styling, fonts and titles; nothing is re-plotted or recomputed):

* single-panel figures (yield classes, feature-set selection, SHAP ranking,
  Spearman heatmap, confusion matrices, ...)  -> all experiments in ONE row;
* figures that are already a row of panels per experiment (PDP thresholds,
  class densities) -> ONE ROW PER EXPERIMENT, rows centred horizontally.

Outputs go to results/overall_figures/. Existing outputs are kept unless
overwrite=True (config.OVERWRITE_EXISTING_FIGURES or --overwrite).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import Image

import config as cfg
from region_order import order_regions

Image.MAX_IMAGE_PIXELS = None   # large montages are expected

# (output name, path template inside results/<CASE>/, layout)
#   layout "row"   : one image per experiment, all experiments side by side
#   layout "stack" : one image per experiment used as a full row, rows centred
FIGURE_SPECS = [
    ("01_detrended_yield_classification", "01_data/{R}_detrended_yield_classification.png", "row"),
    ("02_abs_spearman_heatmap", "02_feature_selection/abs_spearman_heatmap.png", "row"),
    ("02_feature_set_selection", "02_feature_selection/{R}_feature_set_selection.png", "row"),
    ("02_SHAP_feature_ranking", "02_feature_selection/{R}_SHAP_feature_ranking.png", "row"),
    ("02_selected_SHAP_feature_importance", "02_feature_selection/selected_SHAP_feature_importance.png", "row"),
    ("03_PDP_thresholds", "03_thresholds/combined_plots_horizontal_{R}.png", "stack"),
    ("03_density_by_yield_class", "03_thresholds/{R}_distribution_by_yield_class_line.png", "stack"),
    ("04_confusion_matrix_FULL_DATA", "04_evaluation/{R}_confusion_matrix.png", "row"),
]


def _open_rgb(p: Path) -> Image.Image:
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def _scale_to_height(im: Image.Image, h: int) -> Image.Image:
    if im.height == h:
        return im
    return im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)


def _scale_to_width(im: Image.Image, w: int) -> Image.Image:
    if im.width <= w:
        return im
    return im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)


def montage_row(paths: Sequence[Path], gap: int = 40) -> Image.Image:
    """Images side by side, scaled to a common height (the median height)."""
    ims = [_open_rgb(p) for p in paths]
    h = sorted(i.height for i in ims)[len(ims) // 2]
    ims = [_scale_to_height(i, h) for i in ims]
    W = sum(i.width for i in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (W, h), "white")
    x = 0
    for i in ims:
        canvas.paste(i, (x, 0))
        x += i.width + gap
    return canvas


def montage_rows_centered(rows: Sequence[Image.Image], gap: int = 50) -> Image.Image:
    """Stack row images vertically; every row is horizontally centred."""
    W = max(r.width for r in rows)
    H = sum(r.height for r in rows) + gap * (len(rows) - 1)
    canvas = Image.new("RGB", (W, H), "white")
    y = 0
    for r in rows:
        canvas.paste(r, ((W - r.width) // 2, y))
        y += r.height + gap
    return canvas


def montage_stack(paths: Sequence[Path], gap: int = 50) -> Image.Image:
    """One image per row. Rows keep a common scale (median height) so fonts match;
    a row wider than the widest allowed is shrunk, and all rows are centred."""
    ims = [_open_rgb(p) for p in paths]
    h = sorted(i.height for i in ims)[len(ims) // 2]
    ims = [_scale_to_height(i, h) for i in ims]
    return montage_rows_centered(ims, gap)


def montage_grid_centered(paths_by_row: Sequence[Sequence[Path]], gap: int = 40) -> Image.Image:
    """Several rows of single images (e.g. Finland / Netherlands); rows centred."""
    rows = [montage_row(r, gap) for r in paths_by_row if r]
    h = min(r.height for r in rows)
    rows = [_scale_to_height(r, h) for r in rows]
    return montage_rows_centered(rows, gap)


# Code that draws or assembles the overall figures. A change in any of these
# (or in the region order) also triggers a rebuild, not only new input data.
_PLOT_CODE = ["overall_figures.py", "climate_index_timeseries.py", "rf_observed_vs_predicted.py",
              "reporting_manual_style.py", "region_order.py"]


def _code_fingerprint() -> str:
    import hashlib
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for name in _PLOT_CODE:
        f = here / name
        if f.exists():
            h.update(f.read_bytes())
    h.update(repr(getattr(cfg, "REGION_DISPLAY_ORDER", None)).encode())
    for k in sorted(dir(cfg)):
        if k.startswith(("INDEX_TIMESERIES_", "RF_OBS_PRED_", "DENSITY_", "OVERALL_FIGURE")):
            h.update(f"{k}={getattr(cfg, k)!r}".encode())
    return h.hexdigest()


def _sources_signature(inputs: Sequence[Path]) -> list:
    return [["__plot_code__", _code_fingerprint()]] + [
        [str(Path(p).resolve()), round(Path(p).stat().st_mtime, 3)] for p in inputs if Path(p).exists()]


def needs_rebuild(out: Path, inputs: Sequence[Path], overwrite: bool = False) -> bool:
    """An overall figure is rebuilt when it is missing, when overwrite is set, or when
    its inputs changed: an experiment was added/removed or an input PNG/file is newer.
    The inputs used are recorded next to the figure in <name>.sources.json,
    together with a fingerprint of the plotting code and the region order, so a
    change in how the figure is drawn also triggers a rebuild."""
    out = Path(out)
    if overwrite or not out.exists():
        return True
    man = out.with_suffix(".sources.json")
    try:
        return json.loads(man.read_text()) != _sources_signature(inputs)
    except Exception:
        return True


def record_sources(out: Path, inputs: Sequence[Path]) -> None:
    Path(out).with_suffix(".sources.json").write_text(json.dumps(_sources_signature(inputs), indent=1))


def build_overall_figures(results_root: Path, regions: List[str], overwrite: bool = False,
                          rows: Optional[List[List[str]]] = None, specs=FIGURE_SPECS) -> Dict[str, Path]:
    """Assemble every figure type that exists for at least one experiment.

    rows: optional grouping for the "row" layout, e.g. [["NF","CF","SF","WhF"],
          ["NNL","ENL","WNL","SNL","WhNL"]] -> one centred row per group.
          Default: all experiments in one row.
    """
    results_root = Path(results_root)
    regions = order_regions(regions)
    out_dir = results_root / "overall_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(getattr(cfg, "FIGURE_DPI", 300))
    written = {}
    for name, template, layout in specs:
        out = out_dir / f"{name}_all.png"
        found = {r: results_root / r / template.format(R=r) for r in regions}
        found = {r: p for r, p in found.items() if p.exists()}
        if not found:
            continue
        inputs = [found[r] for r in regions if r in found]
        if not needs_rebuild(out, inputs, overwrite):
            print(f"[overall] {out.name} up to date ({len(inputs)} experiments) -> kept", flush=True)
            continue
        try:
            if layout == "stack":
                img = montage_stack([found[r] for r in regions if r in found])
            elif rows:
                img = montage_grid_centered([[found[r] for r in grp if r in found] for grp in rows])
            else:
                img = montage_row([found[r] for r in regions if r in found])
            img.save(out, dpi=(dpi, dpi))
            record_sources(out, inputs)
            written[name] = out
            missing = [r for r in regions if r not in found]
            note = f" (missing: {', '.join(missing)})" if missing else ""
            print(f"[overall] {out}{note}", flush=True)
        except Exception as exc:  # a montage problem must never stop the run
            print(f"[overall] WARNING {name} failed: {exc!r}", flush=True)
    return written
