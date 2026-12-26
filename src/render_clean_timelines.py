#!/usr/bin/env python3
"""Render two crisp, publication-grade full-width 2015-2035 timeline charts with direct labels and zero overlap."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

# Precomputed 2015-2035 4-pillar timeline (built by timeline_4pillar.py from raw snapshots).
# Prefer a freshly generated copy in outputs/, otherwise use the committed copy in data/.
TIMELINE = OUT / "abundance_timeline_4pillar_index.csv"
if not TIMELINE.exists():
    TIMELINE = ROOT / "data" / "abundance_timeline_4pillar_index.csv"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(TIMELINE)
scores = pd.read_csv(OUT / "four_pillar_scores.csv")

# Curated high-contrast palette (distinct hues, legible on white)
PALETTE = [
    "#0B5FFF",  # vivid blue
    "#E65100",  # deep orange
    "#00897B",  # teal
    "#C62828",  # crimson
    "#6A1B9A",  # purple
    "#2E7D32",  # forest green
    "#AD1457",  # magenta
    "#455A64",  # slate
    "#8D6E63",  # warm brown
    "#00838F",  # cyan-teal
]

def resolve_label_positions(y_vals, min_gap=2.2):
    """Adjust y-positions greedily so direct end-labels never overlap."""
    order = np.argsort(y_vals)
    pos = np.array(y_vals, dtype=float)[order]
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < min_gap:
            pos[i] = pos[i - 1] + min_gap
    # Center back slightly if pushed too high
    shift = (np.mean(pos) - np.mean(np.array(y_vals)[order])) * 0.35
    pos -= shift
    # Re-enforce min_gap upward after shift
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < min_gap:
            pos[i] = pos[i - 1] + min_gap
    result = np.zeros_like(pos)
    result[order] = pos
    return result

def render_panel(country_list, title, subtitle, out_path, y_pad_bottom=4.0, min_gap=2.3):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
    })

    fig, ax = plt.subplots(figsize=(13.2, 7.6), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Shade projection window 2025-2035
    ax.axvspan(2025, 2035, color="#F3F6FA", zorder=0)
    ax.axvline(2025, color="#8899AA", linestyle="-", linewidth=1.3, zorder=1)

    end_y = []
    end_labels = []
    colors = []
    all_y = []

    for idx, c in enumerate(country_list):
        sub = df[df["country"] == c].sort_values("year")
        hist = sub[sub["year"] <= 2025]
        proj = sub[sub["year"] >= 2025]

        color = PALETTE[idx % len(PALETTE)]
        lw = 2.8 if idx < 4 else 2.1
        alpha = 0.97 if idx < 4 else 0.85

        ax.plot(
            hist["year"], hist["composite"],
            color=color, linewidth=lw, alpha=alpha, zorder=4 if idx < 4 else 3,
            marker="o", markersize=3.8 if idx < 4 else 2.8,
            path_effects=[pe.Stroke(linewidth=lw + 1.6, foreground="white", alpha=0.85), pe.Normal()],
        )
        ax.plot(
            proj["year"], proj["composite"],
            color=color, linewidth=lw, linestyle="--", alpha=alpha, zorder=4 if idx < 4 else 3,
        )
        # Highlight 2035 endpoint
        y_2035 = float(proj[proj["year"] == 2035]["composite"].iloc[0])
        ax.scatter([2035], [y_2035], color=color, s=36 if idx < 4 else 24, zorder=5, edgecolor="white", linewidth=0.8)

        end_y.append(y_2035)
        end_labels.append(f"#{idx+1} {c} ({y_2035:.1f})")
        colors.append(color)
        all_y.extend(sub["composite"].tolist())

    # Resolve direct label collisions on the right
    y_min = max(0, np.floor((min(all_y) - y_pad_bottom) / 5) * 5)
    y_max = np.ceil((max(all_y) + 5.0) / 5) * 5
    adj_y = resolve_label_positions(end_y, min_gap=min_gap)
    y_max = max(y_max, np.ceil((max(adj_y) + 3.0) / 5) * 5)

    for idx, (orig_y, label_y, text, color) in enumerate(zip(end_y, adj_y, end_labels, colors)):
        # Subtle leader line if label moved
        if abs(label_y - orig_y) > 0.4:
            ax.plot([2035.15, 2035.55], [orig_y, label_y], color=color, linewidth=0.85, alpha=0.55)
        ax.text(
            2035.65, label_y, text,
            color=color, fontsize=10.5, fontweight="bold" if idx < 4 else "semibold",
            va="center", ha="left",
        )

    # Frontier threshold line (lowest 2025 score among these top 10)
    vals_2025 = df[(df["country"].isin(country_list)) & (df["year"] == 2025)]
    frontier_val = float(vals_2025["composite"].min())
    frontier_c = vals_2025.loc[vals_2025["composite"].idxmin(), "country"]
    ax.axhline(frontier_val, color="#667788", linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
    ax.text(
        2015.15, frontier_val + 0.7,
        f"2025 Top-10 Frontier Threshold: {frontier_val:.1f} ({frontier_c})",
        fontsize=9.5, color="#4A5568", style="italic", va="bottom", ha="left",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5),
    )

    # Historical vs Projected banners
    ax.text(2020.0, y_max - 1.4, "HISTORICAL  (2015–2025, solid)", fontsize=10.5, fontweight="bold",
            color="#334155", ha="center", va="top")
    ax.text(2030.0, y_max - 1.4, "PROJECTED TREND  (2026–2035, dashed)", fontsize=10.5, fontweight="bold",
            color="#334155", ha="center", va="top")

    # Axes styling
    ax.set_xlim(2014.7, 2040.8)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([2015, 2017, 2019, 2021, 2023, 2025, 2027, 2029, 2031, 2033, 2035])
    ax.tick_params(axis="x", labelsize=11, colors="#334155", pad=6)
    ax.tick_params(axis="y", labelsize=11, colors="#334155", pad=6)
    ax.set_xlabel("Year", fontsize=12, fontweight="bold", color="#1E293B", labelpad=8)
    ax.set_ylabel("4-Pillar Abundance Readiness Index (0–100 scale)", fontsize=12, fontweight="bold", color="#1E293B", labelpad=10)

    ax.grid(axis="y", linestyle="-", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Title & subtitle
    fig.text(0.065, 0.945, title, fontsize=16.5, fontweight="bold", color="#0F172A", ha="left")
    fig.text(0.065, 0.905, subtitle, fontsize=11.5, color="#475569", ha="left")

    # Footnote
    fig.text(
        0.065, 0.02,
        "Source: World Bank, Our World in Data, ILO & UNDP (22 yearly indicators across Tech/AI, Clean Energy & Institutions, Commodities, and Education & Jobs; equal 25% pillar weights).\n"
        "Right-side labels show 2025 rank (#1–#10) and projected 2035 score. Projections extend each country's 2015–2025 linear trend (no uncertainty band or policy shocks).",
        fontsize=8.8, color="#64748B", ha="left", va="bottom",
    )

    plt.subplots_adjust(left=0.065, right=0.975, top=0.875, bottom=0.13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")

overall_top10 = scores.sort_values("rank_equal_25")["country"].head(10).tolist()
major_top10 = scores[scores["population"] >= 15_000_000].sort_values("major_rank_equal_25")["country"].head(10).tolist()

render_panel(
    overall_top10,
    "Age of Abundance Readiness Timeline: Overall Top 10 (2015–2035)",
    "Equal-weighted 4-pillar composite (Tech & AI, Clean Energy & Institutions, Positive Commodity Security, Education & Jobs)",
    OUT / "timeline_overall_top10_clean.png",
    y_pad_bottom=4.0,
    min_gap=2.2,
)

render_panel(
    major_top10,
    "Age of Abundance Readiness Timeline: Major Economies ≥ 15M (2015–2035)",
    "Top 10 economies with population ≥ 15M on the 4-pillar composite — Australia leads; US & South Korea accelerate",
    OUT / "timeline_major_economies_top10_clean.png",
    y_pad_bottom=4.0,
    min_gap=2.7,
)
