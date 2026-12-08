#!/usr/bin/env python3
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterSciNotation

METHOD_LABELS = {
    "navix": r"NAVIX$\dagger$",
    "vbase_hnsw": r"VBASE$\ddagger$",
    "in_search_filter_hnsw": r"HNSWLIB$^{*}$",
    "acorn": r"ACORN$^{*}$",
    "overlay-only": r"Overlay-Only$^{*}$",
    "updated_overlay_sw": r"Overlay-SW$^{*}$",
    "ups_wo_sync": r"UPS (Immediate Sync)$^{*}$",
    "compass_iaa_8": r"UPS$^{*}$",
}

STAGE_LEGEND_KEY = r"$\dagger$: (Pre), $\ddagger$: (Post), $*$: (In-stage)"

METHOD_ORDER = [
    "navix",
    "vbase_hnsw",
    "in_search_filter_hnsw",
    "acorn",
    "overlay-only",
    "updated_overlay_sw",
    "ups_wo_sync",
    "compass_iaa_8",
]

METHOD_COLORS = {
    "vbase_hnsw": "#8c564b",
    "in_search_filter_hnsw": "#9882AC",
    "navix": "#C44E52",
    "acorn": "#7BA87B",
    "overlay-only": "#555555",
    "updated_overlay_sw": "#D4915E",
    "compass_iaa_8": "#4878A8",
    "ups_wo_sync": "#A88917",
}

METHOD_MARKERS = {
    "vbase_hnsw": "D",
    "in_search_filter_hnsw": "s",
    "navix": "X",
    "acorn": "P",
    "overlay-only": "p",
    "updated_overlay_sw": "o",
    "compass_iaa_8": "^",
    "ups_wo_sync": "x",
}

METHOD_LINESTYLES = {
    "ups_wo_sync": "--",
}

# Keep canonical 1%/10% mapping for existing datasets.
SELECTIVITY_CONFIG = [("1", "1%"), ("10", "10%")]

DATASET_LAYOUT = [
    ("sift1m", "SIFT1M"),
    ("sift1b", "SIFT1B"),
    ("laion", "LAION"),
    ("hnm", "H&M"),
    ("arxive", "arXiv"),
]

METHOD_ALIAS = {
    "in_search_filter_hnsw": "in_search_filter_hnsw",
    "hnswlib": "in_search_filter_hnsw",
    "compass_lz4": "compass_lz4",
    "lz4": "compass_lz4",
    "compass_iaa_8": "compass_iaa_8",
    "iaa": "compass_iaa_8",
    "acorn": "acorn",
    "overlay-only": "overlay-only",
    "overlay_only": "overlay-only",
    "OVERLAY-ONLY": "overlay-only",
    "navix": "navix",
    "vbase_hnsw": "vbase_hnsw",
    "msvbase": "vbase_hnsw",
    "updated_overlay_sw": "updated_overlay_sw",
    "updated_lz4": "updated_overlay_sw",
    "Updated-overlay-SW(LZ4)": "updated_overlay_sw",
    "ups_wo_sync": "ups_wo_sync",
    "UPS w/o sync": "ups_wo_sync",
}

FIG_W_CM = 33.0
FIG_H_CM = 14.0
# 254 DPI = 100 px/cm exactly.
SAVE_DPI = 254
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.realpath(SCRIPT_DIR)


def resolve_data_dir(path):
    if not path:
        return ""

    candidate = path if os.path.isabs(path) else os.path.join(SCRIPT_DIR, path)
    resolved = os.path.realpath(candidate)
    try:
        is_within_data_root = os.path.commonpath([DATA_ROOT, resolved]) == DATA_ROOT
    except ValueError:
        is_within_data_root = False

    if not is_within_data_root:
        raise ValueError(
            f"input directory must be under {DATA_ROOT}: {path}"
        )
    return resolved


def is_finite_number(s):
    if s is None or s == "":
        return False
    try:
        v = float(s)
    except ValueError:
        return False
    return math.isfinite(v)


def normalize_selectivity(s):
    if s is None:
        return ""
    try:
        v = float(s)
    except ValueError:
        return ""
    if not math.isfinite(v):
        return ""
    if v == 0:
        return "0"
    text = f"{v:g}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def resolve_method(method):
    if method is None:
        return ""
    return METHOD_ALIAS.get(method.strip(), method.strip())


def resolve_csv_path(out_dir, file_name):
    if not out_dir:
        return None
    candidates = [
        os.path.join(out_dir, file_name),
        os.path.join(out_dir, "filter_method_compare", file_name),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def load_one_csv(csv_path, force_sel=None, accepted_statuses=("OK",)):
    rows = []
    if not csv_path:
        return rows
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"method", "recall", "qps", "status"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"{csv_path}: missing required columns {sorted(missing)}")
        for row in reader:
            if row.get("status", "").strip() not in accepted_statuses:
                continue
            if not is_finite_number(row.get("recall", "")):
                continue
            if not is_finite_number(row.get("qps", "")):
                continue
            recall = float(row["recall"])
            qps = float(row["qps"])
            if qps <= 0.0:
                continue

            sel = force_sel if force_sel is not None else normalize_selectivity(row.get("selectivity_pct", ""))
            if sel == "":
                continue

            rows.append({
                "selectivity_pct": sel,
                "method": resolve_method(row.get("method", "")),
                "recall": recall,
                "qps": qps,
            })
    return rows


def load_navix_rows(dataset_name, out_dir):
    if not out_dir:
        return []

    file_dataset_name = "arxiv" if dataset_name == "arxive" else dataset_name
    selectivities = ("0.1", "0.6") if dataset_name == "arxive" else ("1", "10")
    rows = []

    for sel in selectivities:
        candidates = [
            os.path.join(out_dir, f"results_{file_dataset_name}_{sel}pct_100q.csv"),
            os.path.join(out_dir, f"results_{file_dataset_name}_{sel}pct.csv"),
        ]
        csv_path = next((path for path in candidates if os.path.isfile(path)), None)
        rows.extend(
            load_one_csv(
                csv_path,
                force_sel=sel,
                accepted_statuses=("OK", "BAND_NOT_ACHIEVED"),
            )
        )

    # A BAND_NOT_ACHIEVED result may repeat the same measured closest point
    # for several target recall bands.
    unique_rows = {}
    for row in rows:
        key = (row["selectivity_pct"], row["method"], row["recall"], row["qps"])
        unique_rows[key] = row
    return list(unique_rows.values())


def load_arxive_rows(out_dir):
    """Read all arXiv methods, including NAVIX, from the two condition CSVs."""
    rows = []
    for file_name, selectivity in (("results_EPTCS.csv", "0.1"),
                                   ("results_null.csv", "0.6")):
        rows.extend(load_one_csv(resolve_csv_path(out_dir, file_name),
                                 force_sel=selectivity))
    return rows


def load_dataset_rows(dataset_name, out_dir):
    if dataset_name == "arxive":
        return load_arxive_rows(out_dir)

    rows = []
    p1 = resolve_csv_path(out_dir, "results_1pct.csv")
    p10 = resolve_csv_path(out_dir, "results_10pct.csv")
    rows.extend(load_one_csv(p1, "1"))
    rows.extend(load_one_csv(p10, "10"))
    return rows


def build_series(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        sel = row["selectivity_pct"]
        method = row["method"]
        grouped[sel][method].append((row["recall"], row["qps"]))
    for sel in grouped:
        for method in grouped[sel]:
            grouped[sel][method].sort(key=lambda x: x[0])
    return grouped


def infer_row_selectivities(series_by_sel):
    present = set(series_by_sel.keys())
    ordered = [key for key, _ in SELECTIVITY_CONFIG if key in present]
    if len(ordered) == 2:
        return ordered

    if len(ordered) == 1:
        fallback = sorted((k for k in present), key=lambda k: float(k))
        secondary = fallback[-1] if len(fallback) > 1 else None
        return [ordered[0], secondary]

    if not present:
        return [None, None]

    sorted_keys = sorted(present, key=lambda k: float(k))
    if len(sorted_keys) >= 2:
        return [sorted_keys[0], sorted_keys[1]]
    return [sorted_keys[0], None]


def format_selectivity_label(sel_key, dataset_name=None):
    if sel_key is None:
        return ""
    if dataset_name == "arxive":
        try:
            value = float(sel_key)
            return f"{value:g}%"
        except ValueError:
            return str(sel_key)
    if sel_key in {"1", "10"}:
        return f"{sel_key}%"
    try:
        value = float(sel_key)
        if value <= 1.0:
            return f"{value * 100:g}%"
        return f"{value:g}%"
    except ValueError:
        return str(sel_key)


def apply_axis_style(ax):
    ax.set_facecolor("#ffffff")
    ax.patch.set_alpha(1.0)
    ax.set_yscale("log")
    ax.set_xlim(0.9, 1.0)
    # Keep y-axis on the left only.
    ax.yaxis.set_label_position("left")
    ax.yaxis.tick_left()
    ax.tick_params(axis="y", which="both", left=True, right=False, labelright=False)
    # Consistent ticks: major at every power of 10, minor in between.
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(2, 3, 4, 5, 6, 7, 8, 9), numticks=12))
    ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10.0))
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.9, alpha=0.35, color="#c7c7c7")
    ax.grid(True, which="minor", axis="y", linestyle="--", linewidth=0.6, alpha=0.22, color="#dddddd")


def plot_panel(ax, series_by_sel, sel_key, sel_label, dataset_label=None):
    sel_series = series_by_sel.get(sel_key, {}) if sel_key is not None else {}
    has_data = False
    for method in METHOD_ORDER:
        pts = sel_series.get(method, [])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs,
            ys,
            color=METHOD_COLORS.get(method, "#444444"),
            marker=METHOD_MARKERS.get(method, "o"),
            linestyle=METHOD_LINESTYLES.get(method, "-"),
            linewidth=2.0,
            markersize=6,
            label=METHOD_LABELS.get(method, method),
        )
        has_data = True

    apply_axis_style(ax)
    if sel_label:
        ax.set_title(f"selectivity: {sel_label}", fontweight="bold")

    if dataset_label:
        ax.text(
            0.96,
            0.97,
            dataset_label,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            fontweight="bold",
            clip_on=False,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none"),
        )
    if not has_data:
        ax.text(
            0.5,
            0.5,
            "No data",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )


def add_grid_annotations(fig, axes):
    # Shared X label at the bottom.
    bottom_row_bottom = axes[1][0].get_position().y0
    fig.text(0.5, bottom_row_bottom - 0.065, "Recall", ha="center", va="center", fontweight="bold")


def build_legend(fig, all_series):
    methods_with_data = set()
    for series_by_sel in all_series.values():
        for sel_map in series_by_sel.values():
            methods_with_data.update(sel_map.keys())

    # Reserve Overlay-Only's legend entry until its CSV measurements are added.
    legend_methods = [m for m in METHOD_ORDER
                      if m in methods_with_data or m == "overlay-only"]
    if not methods_with_data:
        legend_methods = METHOD_ORDER

    handles = [
        Line2D(
            [0],
            [0],
            color=METHOD_COLORS.get(m, "#444444"),
            marker=METHOD_MARKERS.get(m, "o"),
            linestyle=METHOD_LINESTYLES.get(m, "-"),
            linewidth=2.0,
            markersize=6,
            label=METHOD_LABELS.get(m, m),
        )
        for m in legend_methods
    ]
    labels = [METHOD_LABELS.get(m, m) for m in legend_methods]
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.968, 0.96, 0.0),
        mode="expand",
        ncol=max(1, len(labels)),
        columnspacing=0.3,
        handlelength=1.4,
        handletextpad=0.5,
        borderaxespad=0,
        borderpad=0.2,
        frameon=False,
    )
    fig.text(
        0.995,
        0.997,
        STAGE_LEGEND_KEY,
        ha="right",
        va="top",
        fontsize=10,
        fontfamily="Arial",
        fontweight="bold",
        gid="stage-legend-key",
    )


def plot_figure(dataset_series_map, output_path):
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 12,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(FIG_W_CM / 2.54, FIG_H_CM / 2.54))
    fig.patch.set_facecolor("#ffffff")

    gs = GridSpec(
        2,
        5,
        figure=fig,
        left=0.05,
        right=0.98,
        top=0.88,
        bottom=0.063,
        wspace=0.25,
        hspace=0.38,
    )
    axes = np.array([[fig.add_subplot(gs[row, col]) for col in range(5)] for row in range(2)])

    for col_idx, (dataset_name, ds_caption) in enumerate(DATASET_LAYOUT):
        series = dataset_series_map.get(dataset_name, {})
        row_selectivities = infer_row_selectivities(series)
        for row_idx, sel_key in enumerate(row_selectivities):
            ax = axes[row_idx][col_idx]
            # Keep dataset caption on every panel as requested.
            plot_panel(
                ax,
                series,
                sel_key,
                format_selectivity_label(sel_key, dataset_name=dataset_name),
                dataset_label=ds_caption,
            )

    # One y-axis label per row (leftmost panel only).
    axes[0][0].set_ylabel("Queries per Second (QPS)", fontweight="bold", fontsize=12, fontfamily="Arial")
    axes[1][0].set_ylabel("Queries per Second (QPS)", fontweight="bold", fontsize=12, fontfamily="Arial")
    for ax in axes.flat:
        ax.set_xlabel("")

    # Shift bottom row upward without changing panel sizes.
    bottom_row_shift = 0.03
    for ax in axes[1]:
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + bottom_row_shift, pos.width, pos.height])

    build_legend(fig, dataset_series_map)
    add_grid_annotations(fig, axes)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output_path, dpi=SAVE_DPI, facecolor="#ffffff", edgecolor="#ffffff")

    base, ext = os.path.splitext(output_path)
    if ext.lower() == ".png":
        fig.savefig(base + ".svg")
    fig.savefig(base + ".pdf", facecolor="#ffffff", edgecolor="#ffffff")


def main():
    parser = argparse.ArgumentParser(description="Plot QPS-recall panels across 5 datasets (2 selectivity rows).")
    parser.add_argument(
        "--sift1m-out",
        default=os.path.join(SCRIPT_DIR, "sift1m", "orig_out"),
        help="SIFT1M out directory",
    )
    parser.add_argument(
        "--sift1b-out",
        default=os.path.join(SCRIPT_DIR, "sift1b", "orig_out"),
        help="SIFT1B out directory",
    )
    parser.add_argument(
        "--laion-out",
        default=os.path.join(SCRIPT_DIR, "laion", "orig_out"),
        help="LAION out directory",
    )
    parser.add_argument(
        "--hnm-out",
        default=os.path.join(SCRIPT_DIR, "hnm", "orig_out"),
        help="H&M out directory",
    )
    parser.add_argument(
        "--arxive-out",
        default=os.path.join(SCRIPT_DIR, "arxive", "orig_out"),
        help="arXiv directory containing results_EPTCS.csv and results_null.csv (including NAVIX)",
    )
    parser.add_argument(
        "--navix-out",
        default="",
        help=(
            "Optional directory containing non-arXiv NAVIX result CSV files "
            "under this Figure directory (disabled by default)"
        ),
    )
    parser.add_argument(
        "--output",
        default="qps_recall_8panel.png",
        help="Output figure path (.png recommended)",
    )
    args = parser.parse_args()

    try:
        dataset_outs = {
            "sift1m": resolve_data_dir(args.sift1m_out.strip()),
            "sift1b": resolve_data_dir(args.sift1b_out.strip()),
            "laion": resolve_data_dir(args.laion_out.strip()),
            "hnm": resolve_data_dir(args.hnm_out.strip()),
            "arxive": resolve_data_dir(args.arxive_out.strip()),
        }
        navix_out = resolve_data_dir(args.navix_out.strip())
    except ValueError as exc:
        parser.error(str(exc))

    dataset_series_map = {}
    for dataset_name, out_dir in dataset_outs.items():
        rows = load_dataset_rows(dataset_name, out_dir)
        if dataset_name != "arxive":
            rows.extend(load_navix_rows(dataset_name, navix_out))
        dataset_series_map[dataset_name] = build_series(rows)

    plot_figure(dataset_series_map, args.output)


if __name__ == "__main__":
    main()
