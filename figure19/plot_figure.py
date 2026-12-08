#!/usr/bin/env python3
"""Plot memory breakdown by method for SIFT1M, SIFT1B, LAION, H&M, and arXiv.

Five dataset groups share a log-scale y-axis, normalized to uncompressed
FID + TB size. Use --height-cm 4 --font-size 11 for the compact version.

Figure 19 artifact copy of plot_memory_breakdown.py. Changes from the original:
the defaults draw the compact (4 cm, 11 pt) paper figure from
reference/fid_tb_compression.csv into out/reference/. Plotting code is unchanged.
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE_CSV = ROOT / "reference/fid_tb_compression.csv"

BYTES_PER_MB = 1024 ** 2

CHUNK_SIZE = {
    "sift1m": 2 * 1024 * 1024,
    "sift1b": 2 * 1024 * 1024,
    "laion":  2 * 1024 * 1024,
    "hnm":    2 * 1024 * 1024,
    "arxiv": 2 * 1024 * 1024,
}

# ── Dataset metadata ───────────────────────────────────────────────────────────
DATASET_ORDER  = ["sift1m", "sift1b", "laion", "hnm", "arxiv"]
DATASET_LABELS = {
    "sift1m": "SIFT1M", "sift1b": "SIFT1B", "laion": "LAION", "hnm": "H&M", "arxiv": "arXiv"
}

# (b) HNSW graph sizes in bytes (measured from file sizes)
HNSW_SIZE = {
    "sift1m": 1_556_071_336,
    "sift1b": 500_186_732_056,
    "laion":  309_201_028,
    "hnm":    970_708_480,
    "arxiv": 0,
}

# ACORN index sizes in bytes (file sizes; SIFT1M estimated as HNSW * 1.30)
ACORN_SIZE = {
    "sift1m": int(1_556_071_336 * 1.30),
    "sift1b": 592_087_660_814,
    "laion":  410_431_614,
    "hnm":    1_157_796_750,
    "arxiv": 0,
}

# ── Colors ─────────────────────────────────────────────────────────────────────
COLOR_COMP_TOTAL = "#888888"   # gray           — Compressed (FID + TB)
COLOR_DECOMP_FID = "#2171b5"   # blue           — Decompressed FID
COLOR_DECOMP_TB  = "#6baed6"   # light blue     — Decompressed TB

BAR_DEFS = [
    ("S1", "lz4"),
    ("S2", "deflate"),
    ("IAA", "iaa"),
]


# ── CSV loader ─────────────────────────────────────────────────────────────────
def canonical_dataset_key(ds: str) -> str:
    ds = ds.strip()
    return "arxiv" if ds.lower() == "arxiv" else ds


def load_csv(path: str) -> dict:
    data: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("dataset"):
                continue
            ds   = canonical_dataset_key(row["dataset"])
            dt   = row["data_type"]
            algo = row["algorithm"]
            data.setdefault(ds, {}).setdefault(dt, {})[algo] = {
                "original_bytes":   int(row["original_bytes"]),
                "compressed_bytes": int(row["compressed_bytes"]),
                "n_elements":       int(row["n_elements"]),
            }
    return data


# ── Decompressed-size helpers ──────────────────────────────────────────────────
def _decomp_tb_lz4(n: int, mult: int, chunk_size: int) -> float:
    """Max decompressed TB buffer = ceil(n/8 / chunk) * chunk, scaled by mult."""
    base = n / 8
    n_chunks = math.ceil(base / chunk_size) if base > 0 else 1
    return max(n_chunks * chunk_size, math.ceil(base)) * mult


def _decomp_fid_lz4(ds: str, n: int) -> float:
    if ds in ("sift1m", "sift1b"):
        return n
    elif ds in ("laion", "arxiv"):
        return n * 4
    elif ds == "hnm":
        return math.ceil(n / 8) * 2
    return n


def _decomp_tb_reap(n: int, mult: int) -> float:
    """Min decompressed TB buffer = n/8 (no rounding to chunk), scaled by mult."""
    return math.ceil(n / 8) * mult


def _decomp_fid_reap(ds: str, n: int) -> float:
    return _decomp_fid_lz4(ds, n) / 8


# ── Bar segment builder ────────────────────────────────────────────────────────
def get_bars(data: dict, ds: str):
    """
    Returns list of 3 items: [lz4_segments, deflate_segments, iaa_segments]
    Each item is a list of (normalized_height, color).
    Normalized to uncompressed FID + TB total.
    Stacking order: Compressed(FID+TB), Decomp. FID, Decomp. TB
    """
    ds_data = data.get(ds, {})
    fid_d   = ds_data.get("fid", {})
    tb_d    = ds_data.get("tb",  {})

    n            = next(iter(fid_d.values()))["n_elements"] if fid_d else 0
    fid_orig     = next(iter(fid_d.values()))["original_bytes"] if fid_d else 0
    tb_orig      = next(iter(tb_d.values()))["original_bytes"]  if tb_d  else 0
    baseline     = fid_orig + tb_orig  # normalization denominator

    comp_fid_lz4 = fid_d.get("LZ4",     {}).get("compressed_bytes", 0)
    comp_tb_lz4  = tb_d.get("LZ4",      {}).get("compressed_bytes", 0)
    comp_fid_def = fid_d.get("Deflate", {}).get("compressed_bytes", 0)
    comp_tb_def  = tb_d.get("Deflate",  {}).get("compressed_bytes", 0)
    comp_fid_iaa = fid_d.get("IAA", {}).get("compressed_bytes", 0)
    comp_tb_iaa  = tb_d.get("IAA",  {}).get("compressed_bytes", 0)
    comp_total_lz4 = comp_fid_lz4 + comp_tb_lz4
    comp_total_def = comp_fid_def + comp_tb_def
    comp_total_iaa = comp_fid_iaa + comp_tb_iaa

    mult = 2 if ds == "hnm" else 1

    d_fid_lz4  = _decomp_fid_lz4(ds, n)
    d_tb_lz4   = _decomp_tb_lz4(n, mult, CHUNK_SIZE.get(ds, 2 * 1024 * 1024))
    d_fid_reap = _decomp_fid_reap(ds, n)
    d_tb_reap  = _decomp_tb_reap(n, mult)

    if baseline <= 0:
        available = ", ".join(sorted(data)) or "<none>"
        raise ValueError(
            f"Missing fid/tb original_bytes for dataset '{ds}' in CSV. "
            f"Available datasets: {available}"
        )

    def norm(x): return x / baseline

    return [
        # CPU (LZ4)
        [(norm(comp_total_lz4), COLOR_COMP_TOTAL),
         (norm(d_fid_lz4),  COLOR_DECOMP_FID),
         (norm(d_tb_lz4),   COLOR_DECOMP_TB)],
        # CPU (Deflate)
        [(norm(comp_total_def), COLOR_COMP_TOTAL),
         (norm(d_fid_lz4),  COLOR_DECOMP_FID),
         (norm(d_tb_lz4),   COLOR_DECOMP_TB)],
        # IAA
        [(norm(comp_total_iaa), COLOR_COMP_TOTAL),
         (norm(d_fid_reap), COLOR_DECOMP_FID),
         (norm(d_tb_reap),  COLOR_DECOMP_TB)],
    ]


# ── Matplotlib plot ────────────────────────────────────────────────────────────
def _try_plot_matplotlib(data: dict, output_path: str,
                         height_cm: float = 5.0, font_size: float = 12.0) -> bool:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ModuleNotFoundError:
        return False

    plt.rcParams.update({
        "font.family": "Arial", "font.size": font_size, "font.weight": "bold",
        "axes.labelweight": "bold", "axes.titleweight": "bold",
    })

    n_datasets = len(DATASET_ORDER)
    n_bars     = len(BAR_DEFS)
    bar_w      = 1
    bar_step   = 1.35
    group_gap  = 0.0

    positions     = []
    group_centers = []
    group_width   = (n_bars - 1) * bar_step
    group_stride  = n_bars * bar_step + group_gap
    for di in range(n_datasets):
        group_start = di * group_stride
        group_centers.append(group_start + group_width / 2.0)
        for bi in range(n_bars):
            positions.append(group_start + bi * bar_step)

    compact = height_cm < 5.0
    fig, ax = plt.subplots(figsize=(16.0 / 2.54, height_cm / 2.54))

    all_totals = []
    for di, ds_key in enumerate(DATASET_ORDER):
        bars = get_bars(data, ds_key)
        for bi, segments in enumerate(bars):
            xi = positions[di * n_bars + bi]
            bottom = 0.0
            for val, color in segments:
                ax.bar(xi, val, width=bar_w, bottom=bottom,
                       color=color, edgecolor="#222", linewidth=0.4)
                bottom += val
            all_totals.append(bottom)

    iaa_bar_index = next(i for i, (_, key) in enumerate(BAR_DEFS) if key == "iaa")
    iaa_tops = [all_totals[di * n_bars + iaa_bar_index] for di in range(n_datasets)]
    iaa_min  = min(iaa_tops)   # 0.0014 (H&M IAA)
    # place iaa_min at 1/3 log height: ymin=v/10, ymax=v*100 → log(v/ymin)/log(ymax/ymin)=1/3
    ymin = iaa_min / 10
    ymax = max(all_totals) * 3.0
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)

    # Show normalized total per bar:
    # (compressed FID + compressed TB + decompressed FID + decompressed TB)
    # / (original FID + original TB)
    for idx, (xi, total) in enumerate(zip(positions, all_totals)):
        y_text = min(total * 1.10, ymax / 1.03)
        text_color = "#CC0000" if (idx % n_bars) == iaa_bar_index else "black"
        ax.text(
            xi,
            y_text,
            f"{total:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            fontfamily="Arial",
            color=text_color,
            clip_on=False,
        )

    # ── X-axis labels ──
    ax.set_xticks([])
    ax.tick_params(axis="x", which="both", length=0)

    for di in range(n_datasets):
        for bi, (label, _) in enumerate(BAR_DEFS):
            xi = positions[di * n_bars + bi]
            ax.text(xi, -0.05, label,
                    ha="center", va="top", fontsize=font_size, fontweight="bold",
                    fontfamily="Arial", multialignment="center",
                    transform=ax.get_xaxis_transform(), clip_on=False)

    for gc, ds_key in zip(group_centers, DATASET_ORDER):
        ax.text(gc, -0.28, DATASET_LABELS[ds_key],
                ha="center", va="top", fontsize=font_size, fontweight="bold",
                fontfamily="Arial", transform=ax.get_xaxis_transform(),
                clip_on=False)

    for tick in ax.get_xticklabels() + ax.get_xticklabels(minor=True) + ax.get_yticklabels():
        tick.set_fontweight("bold")
        tick.set_fontsize(font_size)

    # ── Dividers ──
    left_x  = positions[0]  - bar_step / 2.0
    right_x = positions[-1] + bar_step / 2.0
    divider_bottom = -0.44 if compact else -0.40
    for di in range(n_datasets - 1):
        last_x  = positions[(di + 1) * n_bars - 1]
        first_x = positions[(di + 1) * n_bars]
        div_x   = (last_x + first_x) / 2.0
        ax.axvline(div_x, color="black", linewidth=0.8,
                   ymin=divider_bottom, ymax=-0.0004, clip_on=False)
    ax.axvline(left_x,  color="black", linewidth=0.8,
               ymin=divider_bottom, ymax=-0.0004, clip_on=False)
    ax.axvline(right_x, color="black", linewidth=0.8,
               ymin=divider_bottom, ymax=-0.0004, clip_on=False)
    ax.set_xlim(left_x, right_x)

    ax.set_ylabel("Normalized Size", fontsize=font_size, fontweight="bold",
                  fontfamily="Arial", labelpad=-1)
    ax.grid(axis="y", which="major", linestyle=":", alpha=0.4, linewidth=0.6)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.35, linewidth=0.5)
    ax.set_axisbelow(True)

    handles = [
        mpatches.Patch(color=COLOR_COMP_TOTAL, label="Compressed (FID + TB)"),
        mpatches.Patch(color=COLOR_DECOMP_FID, label="Decompressed FID"),
        mpatches.Patch(color=COLOR_DECOMP_TB,  label="Decompressed TB"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0 if compact else 1.02),
               ncol=3, prop={"family": "Arial", "size": font_size, "weight": "bold"},
               frameon=False, handlelength=1.0, handleheight=1.0, handletextpad=0.35,
               columnspacing=0.8, borderaxespad=0.0, borderpad=0.15 if compact else 0.4)

    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.28 if compact else 0.26, top=0.87)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=200)
    pdf_out = out.with_suffix(".pdf")
    fig.savefig(str(pdf_out))
    print(f"Saved: {out}")
    print(f"Saved: {pdf_out}")
    return True


# ── CLI ────────────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",    default=str(REFERENCE_CSV))
    p.add_argument("--output", default=str(ROOT / "out/reference/memory_breakdown.png"),
                   help="PNG path; the PDF is written next to it")
    p.add_argument("--height-cm", type=float, default=4.0)
    p.add_argument("--font-size", type=float, default=11.0,
                   help="Axis titles, tick/group labels, and legend font size in pt")
    args = p.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.height_cm, args.font_size)):
        p.error("height and font size must be positive finite numbers")

    data = load_csv(args.csv)
    if not _try_plot_matplotlib(data, args.output, args.height_cm, args.font_size):
        print("matplotlib not available.")


if __name__ == "__main__":
    main()
