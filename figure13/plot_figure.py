#!/usr/bin/env python3
"""
Plot A — Single expansion: IAA decompression vs distance calculation.

Shows that offloading decompression to IAA is hardly overlapped by a
single expansion's distance (or full expansion) time.  IAA wait markers
sit well above the green distance/expansion line for most configurations.

Zones (2):
  Green — IAA fully hidden (below dist/expansion line)
  Grey  — IAA NOT hidden   (above dist/expansion line, below LZ4+dist)
  Red   — IAA slower than sync LZ4

Usage (from any working directory):
    python3 plot_figure.py                         # CSVs written by run_all.sh in out/
    python3 plot_figure.py --data-dir DIR --out-dir DIR

The original 16 x 7 cm, 12pt layout defines the physical gaps between panels,
axis titles, and legend. The default 16 x 6 cm, 11pt export preserves those
gaps by resizing the panels. Use --height-cm 7 --font-size 12 for the original.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

# Reference font/style; requested sizes are applied after measuring its gaps.
matplotlib.rcParams.update({
    "font.family":      "Arial",
    "font.size":        12,
    "font.weight":      "bold",
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "axes.labelsize":   12,
    "axes.labelweight": "bold",
    "xtick.labelsize":  12,
    "ytick.labelsize":  12,
    "legend.fontsize":  12,
    "figure.dpi":       150,
})

# ── Config ─────────────────────────────────────────────────────────────────────
DIMS          = [128, 512, 2048]
N_TICKS       = [1, 2, 4, 8, 16, 32]
ENGINE_COUNTS = [1, 2, 4, 8]

IAA_COLORS  = {1: "#B0C8D8", 2: "#89AEC8", 4: "#4878A8", 8: "#2A5A7A"}
IAA_MARKERS = {1: "^",       2: "v",       4: "D",       8: "s"}

COLOR_DIST = "#7BA87B"
COLOR_LZ4  = "#A87070"

COLOR_ABOVE_LZ4  = "#E8C8C8"
COLOR_BETWEEN    = "#E0E0E0"
COLOR_BELOW_DIST = "#C8E0C8"
REGION_ALPHA     = 0.45

LABEL_COLOR_RED   = "#906060"
LABEL_COLOR_GREY  = "#666666"
LABEL_COLOR_GREEN = "#5A8A5A"

FIG_W_CM, FIG_H_CM = 16, 7
FIG_W_IN = FIG_W_CM / 2.54
FIG_H_IN = FIG_H_CM / 2.54

X_FILL_MIN = 1
X_FILL_MAX = 32


def _make_legend(fig, handles, labels, font_size):
    return fig.legend(
        handles, labels, loc="upper center", ncol=(len(handles) + 1) // 2,
        frameon=False, bbox_to_anchor=(0.5, 1.04),
        prop={"family": "Arial", "size": font_size, "weight": "bold"},
        handlelength=1.0, labelspacing=0.1, columnspacing=0.8, handletextpad=0.4,
    )


def _legend_content_bounds(legend, renderer):
    # The legend frame is invisible: measure the actual text and markers.
    from matplotlib.transforms import Bbox
    return Bbox.union([item.get_window_extent(renderer)
                      for item in [*legend.get_texts(), *legend.legend_handles]])


def _layout_measurements(fig, axes, legend, xlabel):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cm_per_pixel = 2.54 / fig.dpi
    panel = axes[0].get_window_extent(renderer)
    legend_box = _legend_content_bounds(legend, renderer)
    return {
        "figure_cm": [float(v * 2.54) for v in fig.get_size_inches()],
        "panel_cm": [panel.width * cm_per_pixel, panel.height * cm_per_pixel],
        "legend_to_panel_cm": (legend_box.ymin - panel.ymax) * cm_per_pixel,
        "panel_to_xlabel_cm": (panel.ymin - xlabel.get_window_extent(renderer).ymax) * cm_per_pixel,
        "panel_to_ylabel_cm": (panel.xmin - axes[0].yaxis.label.get_window_extent(renderer).xmax) * cm_per_pixel,
        "legend_top_margin_cm": (fig.bbox.ymax - legend_box.ymax) * cm_per_pixel,
    }


def _resize_with_fixed_gaps(fig, axes, legend, xlabel, handles, labels, height_cm, font_size):
    reference = _layout_measurements(fig, axes, legend, xlabel)
    renderer = fig.canvas.get_renderer()
    headings = [(ax, text, (ax.bbox.ymax - text.get_window_extent(renderer).ymax) * 2.54 / fig.dpi)
                for ax in axes for text in ax.texts if text.get_text()]
    tick_locations = [(ax.get_yticks(), ax.get_yticks(minor=True)) for ax in axes]

    fig.set_size_inches(FIG_W_IN, height_cm / 2.54)
    xlabel.set_fontsize(font_size)
    from matplotlib.ticker import FixedLocator
    for ax, (major_ticks, minor_ticks) in zip(axes, tick_locations):
        # Keep the reference tick values when the smaller panel would otherwise
        # cause the automatic log locator to select a different tick spacing.
        ax.yaxis.set_major_locator(FixedLocator(major_ticks))
        ax.yaxis.set_minor_locator(FixedLocator(minor_ticks))
        ax.tick_params(axis="both", which="both", labelsize=font_size)
        ax.xaxis.label.set_fontsize(font_size)
        ax.yaxis.label.set_fontsize(font_size)
    for _, text, _ in headings:
        text.set_fontsize(font_size)
    legend.remove()
    legend = _make_legend(fig, handles, labels, font_size)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_cm = fig.dpi / 2.54
    legend_box = _legend_content_bounds(legend, renderer)
    desired_legend_top = fig.bbox.ymax - reference["legend_top_margin_cm"] * pixels_per_cm
    legend_shift = (desired_legend_top - legend_box.ymax) / fig.bbox.height
    legend.set_bbox_to_anchor((0.5, 1.04 + legend_shift))
    fig.canvas.draw()
    legend_box = _legend_content_bounds(legend, renderer)
    top = (legend_box.ymin - reference["legend_to_panel_cm"] * pixels_per_cm) / fig.bbox.height
    bottom = (xlabel.get_window_extent(renderer).ymax + reference["panel_to_xlabel_cm"] * pixels_per_cm) / fig.bbox.height
    if not 0 <= bottom < top <= 1:
        raise ValueError("Requested height cannot accommodate the original physical gaps.")
    fig.subplots_adjust(left=0.09, right=0.99, bottom=bottom, top=top, wspace=0.20)
    for ax, text, inset_cm in headings:
        text.set_y(1 - inset_cm * pixels_per_cm / ax.bbox.height)

    fig.canvas.draw()
    ylabel = axes[0].yaxis.label
    desired_ylabel_right = axes[0].bbox.xmin - reference["panel_to_ylabel_cm"] * pixels_per_cm
    dx = (desired_ylabel_right - ylabel.get_window_extent(renderer).xmax) / axes[0].bbox.width
    x, y = ylabel.get_position()
    ylabel.set_position((x + dx, y))
    return {"reference": reference, "updated": _layout_measurements(fig, axes, legend, xlabel),
            "axis_titles_ticks_legend_font_pt": font_size}


def _fill_regions_single(ax, lz4_x, lz4_y, dist_x, dist_y):
    """Draw three background regions for single-expansion view."""
    BIG  = 1e15
    TINY = 1e-3

    if lz4_y is not None and dist_y is not None:
        merged = pd.merge(
            pd.DataFrame({"n": lz4_x,  "lz4":  lz4_y}),
            pd.DataFrame({"n": dist_x, "dist": dist_y}),
            on="n", how="inner"
        )
        mask = (merged["n"] >= X_FILL_MIN) & (merged["n"] <= X_FILL_MAX)
        merged = merged[mask]
        if not merged.empty:
            rx   = merged["n"].to_numpy()
            rlz4 = merged["lz4"].to_numpy()
            rdst = merged["dist"].to_numpy()

            # Red: above LZ4+dist
            ax.fill_between(rx, rlz4, BIG,  color=COLOR_ABOVE_LZ4,  alpha=REGION_ALPHA, zorder=0, linewidth=0)
            # Grey: between dist and LZ4+dist (NOT hidden)
            ax.fill_between(rx, rdst, rlz4, color=COLOR_BETWEEN,     alpha=REGION_ALPHA, zorder=0, linewidth=0)
            # Green: below dist (hidden)
            ax.fill_between(rx, TINY, rdst, color=COLOR_BELOW_DIST,  alpha=REGION_ALPHA, zorder=0, linewidth=0)

            mid_x = np.sqrt(X_FILL_MIN * X_FILL_MAX)
            mid_idx = len(rx) // 2

            ax.text(mid_x*2, rdst[mid_idx] * 0.2, "",
                    fontsize=7, fontweight="bold", ha="center", va="center",
                    color=LABEL_COLOR_GREEN, alpha=0.85, zorder=1)

            geo_mid_grey = np.sqrt(rdst[mid_idx] * rlz4[mid_idx])
            ax.text(mid_x, geo_mid_grey, "",
                    fontsize=7, fontweight="bold", ha="center", va="center",
                    color=LABEL_COLOR_GREY, alpha=0.85, zorder=1)

            ax.text(mid_x, rlz4[mid_idx] * 2.2, "",
                    fontsize=7, fontweight="bold", ha="center", va="center",
                    color=LABEL_COLOR_RED, alpha=0.85, zorder=1)
            return

    if lz4_y is not None:
        mask = (lz4_x >= X_FILL_MIN) & (lz4_x <= X_FILL_MAX)
        ax.fill_between(lz4_x[mask], lz4_y[mask], 1e15, color=COLOR_ABOVE_LZ4, alpha=REGION_ALPHA, zorder=0, linewidth=0)
        ax.fill_between(lz4_x[mask], 1e-3, lz4_y[mask], color=COLOR_BELOW_DIST, alpha=REGION_ALPHA, zorder=0, linewidth=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(SCRIPT_DIR / "out"),
                        help="CSV directory (default: out/, written by run_all.sh)")
    parser.add_argument("--out-dir",    default=str(SCRIPT_DIR / "out"))
    parser.add_argument("--decomp-csv", default=None)
    parser.add_argument("--dist-csv",   default=None)
    parser.add_argument("--expansion-csv", default=None)
    parser.add_argument("--chunk-128",  type=int, default=40960)
    parser.add_argument("--chunk-512",  type=int, default=40960)
    parser.add_argument("--chunk-2048", type=int, default=40960)
    parser.add_argument("--height-cm", type=float, default=6.0)
    parser.add_argument("--font-size", type=float, default=11.0,
                        help="Axis titles, ticks, panel headings, and legend size in pt")
    parser.add_argument("--engines", default="1,2,4,8",
                        help="Comma-separated engine counts required in the input CSV")
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.height_cm, args.font_size)):
        parser.error("height and font size must be positive finite numbers")

    out_dir  = args.out_dir
    dim_chunk = {128: args.chunk_128, 512: args.chunk_512, 2048: args.chunk_2048}

    try:
        engines = [int(value) for value in args.engines.split(",")]
    except ValueError:
        parser.error("engines must be a comma-separated list of integers")
    if not engines or len(set(engines)) != len(engines) or any(e not in ENGINE_COUNTS for e in engines):
        parser.error("engines must be distinct values from 1,2,4,8")

    csv_path = args.decomp_csv or os.path.join(args.data_dir, "decomp_latency.csv")
    dist_path = args.dist_csv or os.path.join(args.data_dir, "results_dist.csv")
    if not os.path.exists(csv_path):
        parser.error(f"file not found: {csv_path}")
    if not os.path.exists(dist_path):
        parser.error(f"file not found: {dist_path}")
    df = pd.read_csv(csv_path)
    df_dist_all = pd.read_csv(dist_path)
    decomp_columns = {"dim", "engine_count", "chunk_size_bytes", "n_nodes",
                      "iaa_wait_ns_median", "lz4_decompress_ns_median"}
    distance_columns = {"dim", "n_nodes", "latency_ns_median"}
    if not decomp_columns.issubset(df.columns) or not distance_columns.issubset(df_dist_all.columns):
        parser.error("input CSVs do not contain the required measurement columns")
    if df.duplicated(["dim", "engine_count", "chunk_size_bytes", "n_nodes"]).any():
        parser.error("duplicate decompression measurements; use one sweep per input file")
    if df_dist_all.duplicated(["dim", "n_nodes"]).any():
        parser.error("duplicate distance measurements; use one sweep per input file")
    if 0 in df["dim"].unique() and len(df["dim"].unique()) != 1:
        parser.error("cannot mix shared synthetic measurements (dim=0) with dataset-specific rows")
    for dim in DIMS:
        distance = df_dist_all[df_dist_all["dim"] == dim]
        if not set(N_TICKS).issubset(distance["n_nodes"]):
            parser.error(f"incomplete {dim}D distance data; expected batch sizes {N_TICKS}")
        if not np.isfinite(distance["latency_ns_median"]).all() or (distance["latency_ns_median"] <= 0).any():
            parser.error(f"invalid {dim}D distance latency")
        source_dim = 0 if 0 in df["dim"].unique() else dim
        for engine in engines:
            selected = df[(df["dim"] == source_dim) & (df["engine_count"] == engine)
                          & (df["chunk_size_bytes"] == dim_chunk[dim])]
            if not set(N_TICKS).issubset(selected["n_nodes"]):
                parser.error(f"missing batches for {dim}D, engine={engine}, chunk={dim_chunk[dim]}")
            values = selected[["iaa_wait_ns_median", "lz4_decompress_ns_median"]].to_numpy()
            if not np.isfinite(values).all() or (values <= 0).any():
                parser.error("IAA/LZ4 latency must contain finite positive hardware measurements")

    df_expansion_all = None
    if args.expansion_csv and os.path.exists(args.expansion_csv):
        df_expansion_all = pd.read_csv(args.expansion_csv)

    Y_MIN = 1e2
    has_synthetic = 0 in df["dim"].unique()

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_IN, FIG_H_IN))
    legend_handles = []
    legend_labels  = []

    for ax_idx, (ax, dim) in enumerate(zip(axes, DIMS)):
        is_leftmost = (ax_idx == 0)
        chunk_size  = dim_chunk[dim]

        df_dim = df[df["dim"] == 0] if has_synthetic else df[df["dim"] == dim]
        avail_engines = sorted(df_dim["engine_count"].unique())
        engines_to_plot = engines

        df_dist = None
        if df_dist_all is not None:
            df_dist = df_dist_all[df_dist_all["dim"] == dim].sort_values("n_nodes")
            if df_dist.empty:
                df_dist = None

        # LZ4+dist line
        df_lz4_cs = df_dim[
            (df_dim["engine_count"] == engines[0]) &
            (df_dim["chunk_size_bytes"] == chunk_size)
        ].sort_values("n_nodes") if not df_dim.empty else pd.DataFrame()

        lz4_x = lz4_y = None
        lz4_label = "LZ4"
        if not df_lz4_cs.empty and df_dist is not None and not df_dist.empty:
            merged = pd.merge(
                df_lz4_cs[["n_nodes", "lz4_decompress_ns_median"]],
                df_dist[["n_nodes", "latency_ns_median"]],
                on="n_nodes", how="inner"
            )
            if not merged.empty:
                lz4_x = merged["n_nodes"].to_numpy()
                lz4_y = (merged["lz4_decompress_ns_median"] + merged["latency_ns_median"]).to_numpy()
                lz4_label = "Decomp. (CPU) + Dist. Calc."
        elif not df_lz4_cs.empty:
            lz4_x = df_lz4_cs["n_nodes"].to_numpy()
            lz4_y = df_lz4_cs["lz4_decompress_ns_median"].to_numpy()

        # Zone boundary: use expansion if available, else dist
        zone_x = zone_y = None
        zone_label = "Dist. Calc."
        df_exp = None
        if df_expansion_all is not None:
            df_exp = df_expansion_all[df_expansion_all["dim"] == dim].sort_values("n_nodes")
            if df_exp.empty:
                df_exp = None
        if df_exp is not None:
            zone_x = df_exp["n_nodes"].to_numpy()
            zone_y = df_exp["expansion_ns_median"].to_numpy()
            zone_label = "Expansion"
        elif df_dist is not None:
            zone_x = df_dist["n_nodes"].to_numpy()
            zone_y = df_dist["latency_ns_median"].to_numpy()

        # Y-axis range
        df_cs_all = df_dim[df_dim["chunk_size_bytes"] == chunk_size]
        def _vals_at_n(d, col, n):
            row = d[d["n_nodes"] == n][col].dropna()
            return row.tolist() if not row.empty else []

        y_at_1, y_at_32 = [], []
        for col in ["iaa_wait_ns_median", "lz4_decompress_ns_median"]:
            if col in df_cs_all.columns:
                y_at_1  += _vals_at_n(df_cs_all, col, 1)
                y_at_32 += _vals_at_n(df_cs_all, col, 32)
        for xs, ys in [(lz4_x, lz4_y), (zone_x, zone_y)]:
            if xs is None or ys is None:
                continue
            for n, bucket in [(1, y_at_1), (32, y_at_32)]:
                idx = np.where(xs == n)[0]
                if idx.size:
                    bucket.append(float(ys[idx[0]]))

        y_at_1  = [v for v in y_at_1  if v > 0]
        y_at_32 = [v for v in y_at_32 if v > 0]
        PAD = 1.5
        y_min = (min(y_at_1)  / PAD) if y_at_1  else Y_MIN
        y_max = (max(y_at_32) * PAD) if y_at_32 else Y_MIN * 10

        # Shaded zones
        _fill_regions_single(ax, lz4_x, lz4_y, zone_x, zone_y)

        # IAA wait markers
        for eng in engines_to_plot:
            df_cs = df_dim[
                (df_dim["engine_count"] == eng) &
                (df_dim["chunk_size_bytes"] == chunk_size)
            ].sort_values("n_nodes")
            if df_cs.empty:
                continue
            x      = df_cs["n_nodes"].to_numpy()
            y_wait = df_cs["iaa_wait_ns_median"].to_numpy()
            h, = ax.plot(x, y_wait,
                         color=IAA_COLORS[eng], linewidth=0,
                         marker=IAA_MARKERS[eng], markersize=5,
                         linestyle="none", zorder=4)
            if is_leftmost:
                legend_handles.append(h)
                legend_labels.append(f"Decomp. (IAA_{eng})")

        # LZ4+dist line
        if lz4_x is not None and lz4_y is not None:
            h, = ax.plot(lz4_x, lz4_y,
                         color=COLOR_LZ4, linewidth=1.5, marker="o", markersize=5, zorder=5)
            if is_leftmost:
                legend_handles.append(h)
                legend_labels.append(lz4_label)

        # Dist / expansion line
        if zone_x is not None and zone_y is not None:
            h, = ax.plot(zone_x, zone_y,
                         color=COLOR_DIST, linewidth=1.5, marker="P", markersize=5, zorder=5)
            if is_leftmost:
                legend_handles.append(h)
                legend_labels.append(zone_label)

        # Axis formatting
        has_data = not df_cs_all.empty
        if has_data:
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(N_TICKS)
            ax.set_xticklabels([str(n) for n in N_TICKS])
            ax.set_ylim(y_min, y_max)
            ax.set_xlabel("")
            if is_leftmost:
                ax.set_ylabel("Latency (ns)", labelpad=-2)
                ax.yaxis.set_label_coords(-0.23, 0.5)
            else:
                ax.set_ylabel("")
            ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
            ax.tick_params(axis="y", which="minor", length=0)

        ax.text(0.03, 0.97, f"{dim}D",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=12, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.70, edgecolor="none"))
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    legend = _make_legend(fig, legend_handles, legend_labels, 12)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.85, bottom=0.15, wspace=0.20)
    xlabel = fig.text(0.5, 0.0, "Batch size (#node)",
                      ha="center", va="bottom", fontsize=12, fontweight="bold")
    layout_report = _resize_with_fixed_gaps(
        fig, axes, legend, xlabel, legend_handles, legend_labels, args.height_cm, args.font_size)
    layout_report["input_data"] = {"decomp_csv": str(Path(csv_path).resolve()),
                                   "dist_csv": str(Path(dist_path).resolve())}

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "roofline_single_expansion.png")
    fig.savefig(out_path, dpi=150)
    fig.savefig(os.path.join(out_dir, "roofline_single_expansion.pdf"))
    with open(os.path.join(out_dir, "roofline_single_expansion_layout.json"), "w") as stream:
        json.dump(layout_report, stream, indent=2)
        stream.write("\n")
    print(f"Saved: {out_path} + .pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
