#!/usr/bin/env python3
"""Plot the Figure 3 profiling logs (per-node latency, log ns axis).

Requires matplotlib. Run from any working directory:
    python3 plot_fig.py
    python3 plot_fig.py --output regenerated.pdf

Inputs and relative output paths are resolved against --input-dir, which defaults
to out/ next to this script (where run_all.sh writes the logs). The default
output is graph_traversal_decompression_bars_v3.png.
"""

import argparse
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter


METRIC_FIELDS = {
    "traversal": "graph_traversal_ns_per_node",
    "distance": "distance_calculation_ns_per_node",
    "candidate": "candidate_update_ns_per_node",
    "lz4": "common_lz4_ns_per_node",
    "deflate": "common_deflate_ns_per_node",
}

# Fill colors of the original Figure 3.
COLORS = {
    "traversal": "#4878A8",
    "distance": "#6AAA6A",
    "candidate": "#E8C890",
    "lz4": "#C8C8C8",
    "deflate": "#606060",
}


def parse_metrics(path: Path) -> dict[str, float]:
    """Read the per-node measurements without converting their ns units."""
    text = path.read_text(encoding="utf-8")
    metrics = {}
    for key, field in METRIC_FIELDS.items():
        matches = re.findall(
            rf"^\s*\(\d+\)\s+{re.escape(field)}:\s*(\S+)\s*$",
            text,
            flags=re.MULTILINE,
        )
        if len(matches) != 1:
            raise ValueError(f"Expected one {field} measurement in {path}")
        value = float(matches[0])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {field} value in {path}: {value}")
        metrics[key] = value
    if (
        metrics["lz4"] <= 0
        or metrics["deflate"] <= 0
        or sum(metrics[key] for key in ("distance", "traversal", "candidate")) <= 0
    ):
        raise ValueError(f"Bar totals must be positive for the log axis: {path}")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    parser.add_argument("--sift1m-log", default="sift1m_profile.log")
    parser.add_argument("--sift1b-log", default="sift1b_profile.log")
    parser.add_argument("--laion-log", default="laion_profile.log")
    parser.add_argument("--hnm-log", default="hnm_profile.log")
    parser.add_argument("--arxiv-log", default="arxiv_profile.log")
    parser.add_argument("--output", type=Path, default=Path("graph_traversal_decompression_bars_v3.png"))
    parser.add_argument("--dpi", type=int, default=300, help="Raster output resolution (default: 300).")
    return parser


def load_benchmarks(args: argparse.Namespace) -> list[tuple[str, dict[str, float]]]:
    inputs = [
        ("SIFT1M", args.sift1m_log),
        ("SIFT1B", args.sift1b_log),
        ("LAION", args.laion_log),
        ("H&M", args.hnm_log),
        ("arXiv", args.arxiv_log),
    ]
    return [(label, parse_metrics(args.input_dir / filename)) for label, filename in inputs]


def create_figure(benchmarks: list[tuple[str, dict[str, float]]]):
    """Draw three bars per dataset; the first stacks distance/traversal/update."""
    labels = [label for label, _ in benchmarks]
    values = {key: [metrics[key] for _, metrics in benchmarks] for key in METRIC_FIELDS}
    totals = [sum(parts) for parts in zip(values["distance"], values["traversal"], values["candidate"])]

    # The reference uses Arial Bold, including the logarithmic tick exponents.
    try:
        font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
        family = "Arial"
    except ValueError:
        family = "DejaVu Sans"
        print("Arial is unavailable; using DejaVu Sans.", file=sys.stderr)

    style = {
        "font.family": family,
        "font.size": 12,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "mathtext.fontset": "custom",
        "mathtext.rm": f"{family}:bold",
        "mathtext.it": f"{family}:italic:bold",
        "mathtext.bf": f"{family}:bold",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(16.0 / 2.54, 4.5 / 2.54))
        x = list(range(len(labels)))
        width = 0.24
        stack_x = [position - width for position in x]
        bar_style = {"width": width, "edgecolor": "#222222", "linewidth": 0.4}

        distance = ax.bar(stack_x, values["distance"], color=COLORS["distance"], label="Dist. Calc.", **bar_style)
        traversal = ax.bar(
            stack_x, values["traversal"], bottom=values["distance"],
            color=COLORS["traversal"], label="Graph Trav.", **bar_style,
        )
        candidate = ax.bar(
            stack_x, values["candidate"],
            bottom=[d + t for d, t in zip(values["distance"], values["traversal"])],
            color=COLORS["candidate"], label="Cand. Update", **bar_style,
        )
        lz4 = ax.bar(x, values["lz4"], color=COLORS["lz4"], label="(D) LZ4", **bar_style)
        deflate = ax.bar(
            [position + width for position in x], values["deflate"],
            color=COLORS["deflate"], label="(D) Deflate", **bar_style,
        )

        all_heights = totals + values["lz4"] + values["deflate"]
        ax.set_yscale("log")
        # Bottom is fixed at 1e4 (lowered if needed) so the lowest stacked segment
        # (e.g. SIFT1M's ~19 us distance bar) is never clipped; the old
        # min(total)*0.5 bound cut it off. Candidate update (~1 us) stays a sliver.
        segments = values["distance"] + values["traversal"] + values["lz4"] + values["deflate"]
        y_bottom = min(1e4, min(v for v in segments if v > 0) * 0.5)
        ax.set_ylim(y_bottom, max(all_heights) * 2.0)
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x, labels)
        ax.set_xlabel("Datasets", labelpad=2)
        ax.set_ylabel("Latency (ns)", labelpad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", which="major", linestyle="-", linewidth=0.6, alpha=0.3)
        ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.4, alpha=0.2)
        ax.tick_params(axis="x", pad=2)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")

        handles = [traversal, distance, candidate, lz4, deflate]
        fig.legend(
            handles, [handle.get_label() for handle in handles],
            loc="upper center", bbox_to_anchor=(0.53, 1.01), ncol=5,
            prop={"family": family, "size": 12, "weight": "bold"},
            frameon=False, handlelength=1.0, handleheight=1.0,
            handletextpad=0.35, columnspacing=0.8, borderaxespad=0.0,
        )
        fig.subplots_adjust(left=0.13, right=0.995, bottom=0.22, top=0.868)
    return fig


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    try:
        benchmarks = load_benchmarks(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output = args.input_dir / args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = create_figure(benchmarks)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
