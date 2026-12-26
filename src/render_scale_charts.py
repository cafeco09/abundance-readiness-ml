#!/usr/bin/env python3
"""Render the Scale & Physical-AI quadrant scatter and the Top 15 Dual-Track Combined chart (220 DPI)."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df = pd.read_csv(OUT / "scale_physical_ai_scores.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

QUAD_COLORS = {
    "Dual Abundance Leaders": "#0B5FFF",
    "Per-Capita Pioneers": "#00897B",
    "Scale Powerhouses": "#E65100",
    "Emerging": "#94A3B8",
}

# ---------------------------------------------------------------- chart 1: quadrant scatter
fig, ax = plt.subplots(figsize=(13.6, 9.2), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

mx = float(df["scale_physical_ai_index"].median())
my = float(df["per_capita_readiness"].median())

x_lo, x_hi = -4, 112
y_lo, y_hi = -4, 100
ax.set_xlim(x_lo, x_hi)
ax.set_ylim(y_lo, y_hi)

# quadrant background tints
ax.axvspan(mx, x_hi, ymin=(my - y_lo) / (y_hi - y_lo), ymax=1, color="#0B5FFF", alpha=0.045, zorder=0)
ax.axvspan(x_lo, mx, ymin=(my - y_lo) / (y_hi - y_lo), ymax=1, color="#00897B", alpha=0.05, zorder=0)
ax.axvspan(mx, x_hi, ymin=0, ymax=(my - y_lo) / (y_hi - y_lo), color="#E65100", alpha=0.045, zorder=0)
ax.axvline(mx, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
ax.axhline(my, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)

sizes = 40 + 150 * (df["population"] / df["population"].max()) ** 0.5
for q, c in QUAD_COLORS.items():
    m = df["quadrant"] == q
    ax.scatter(df.loc[m, "scale_physical_ai_index"], df.loc[m, "per_capita_readiness"],
               s=sizes[m], color=c, alpha=0.85, edgecolor="white", linewidth=1.0, zorder=3)

# quadrant titles in corners
kw = dict(fontsize=12.5, fontweight="bold", alpha=0.75, zorder=2)
ax.text(x_hi - 1.5, y_hi - 2.0, "Dual Abundance Leaders", color="#0B5FFF", ha="right", va="top", **kw)
ax.text(x_lo + 1.5, y_hi - 2.0, "Per-Capita Pioneers", color="#00897B", ha="left", va="top", **kw)
ax.text(x_hi - 1.5, y_lo + 1.5, "Scale Powerhouses", color="#E65100", ha="right", va="bottom", **kw)
ax.text(x_lo + 1.5, y_lo + 1.5, "Emerging", color="#64748B", ha="left", va="bottom", **kw)

# labels: top 20 dual-track + key majors
key = ["USA", "CHN", "IND", "NOR", "AUS", "KOR", "DEU", "JPN", "SGP", "GBR", "CAN", "SWE", "DNK", "CHE", "FRA"]
label_iso = set(df.sort_values("dual_track_rank").head(20)["iso3"]) | set(key)
lab = df[df["iso3"].isin(label_iso)].copy()

# candidate offsets (points) in preference order
CANDS = [(7, 5), (7, -9), (-7, 5), (-7, -9), (0, 9), (0, -13), (12, 12), (-12, 12), (12, -15), (-12, -15),
         (0, 16), (0, -20), (18, 0), (-18, 0), (16, 18), (-16, 18), (16, -22), (-16, -22)]

fig.canvas.draw()
trans = ax.transData
pts = trans.transform(df[["scale_physical_ai_index", "per_capita_readiness"]].to_numpy())
radii = np.sqrt(sizes.to_numpy()) / 2 * fig.dpi / 72

placed = []  # (x0, y0, x1, y1) in display pixels
texts = []

def overlaps(a, b, pad=2.0):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])

def hits_points(box):
    for (px, py), r in zip(pts, radii):
        cx = min(max(px, box[0]), box[2])
        cy = min(max(py, box[1]), box[3])
        if (px - cx) ** 2 + (py - cy) ** 2 < (r + 1.5) ** 2:
            return True
    return False

axes_box = ax.get_window_extent()
renderer = fig.canvas.get_renderer()
# label larger / more important countries first
lab = lab.sort_values(["dual_track_rank"])
for _, r in lab.iterrows():
    text = r["country"]
    best = None
    for dx, dy in CANDS:
        ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
        va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
        t = ax.annotate(text, (r["scale_physical_ai_index"], r["per_capita_readiness"]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=9.6, fontweight="bold", color="#0F172A", zorder=5)
        bb = t.get_window_extent(renderer)
        box = (bb.x0, bb.y0, bb.x1, bb.y1)
        inside = box[0] >= axes_box.x0 and box[2] <= axes_box.x1 and box[1] >= axes_box.y0 and box[3] <= axes_box.y1
        if inside and not hits_points(box) and not any(overlaps(box, p) for p in placed):
            best = (t, box)
            break
        t.remove()
    if best is None:
        t = ax.annotate(text, (r["scale_physical_ai_index"], r["per_capita_readiness"]),
                        xytext=(7, 5), textcoords="offset points", ha="left", va="bottom",
                        fontsize=9.6, fontweight="bold", color="#0F172A", zorder=5)
        bb = t.get_window_extent(renderer)
        best = (t, (bb.x0, bb.y0, bb.x1, bb.y1))
        print("fallback label placement:", text)
    placed.append(best[1])

ax.set_xlabel("Scale & Physical-AI Index (0–100)", fontsize=12.5, fontweight="bold", color="#1E293B", labelpad=8)
ax.set_ylabel("Per-Capita Readiness: 4-Pillar Composite 35/20/20/25 (0–100)", fontsize=12.5, fontweight="bold",
              color="#1E293B", labelpad=8)
ax.tick_params(axis="both", labelsize=11, colors="#334155")
ax.grid(True, linestyle="-", linewidth=0.5, color="#E2E8F0", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

handles = [Line2D([0], [0], marker="o", linestyle="", markersize=9, markerfacecolor=c, markeredgecolor="white", label=q)
           for q, c in QUAD_COLORS.items()]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.075), ncol=4, frameon=False, fontsize=10.2,
          handletextpad=0.4, columnspacing=1.4)

fig.text(0.06, 0.955, "Per-Capita Readiness vs. Scale & Physical-AI: 45 Economies", fontsize=17, fontweight="bold",
         color="#0F172A")
fig.text(0.06, 0.02,
         "Dashed lines mark the median Scale index and median Per-Capita Readiness, dividing the four quadrants. Bubble size grows with population.\n"
         "Scale & Physical-AI Index: electricity generation, 5-year generation added, manufacturing value added, high-tech exports, total R&D capital, Global AI Index 2026.\n"
         "Labels shown for the Top 20 Dual-Track Combined countries plus key major economies.",
         fontsize=8.8, color="#64748B", va="bottom")
plt.subplots_adjust(left=0.07, right=0.975, top=0.86, bottom=0.14)
out1 = OUT / "quadrant_readiness_vs_scale_clean.png"
fig.savefig(out1, dpi=220)
plt.close(fig)
print(f"Saved {out1}")

# ---------------------------------------------------------------- chart 2: top 15 dual-track dumbbell
top = df.sort_values("dual_track_rank").head(15).iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(12.8, 8.4), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
y = np.arange(len(top))

for i, r in top.iterrows():
    lo = min(r["per_capita_readiness"], r["scale_physical_ai_index"])
    hi = max(r["per_capita_readiness"], r["scale_physical_ai_index"])
    ax.plot([lo, hi], [i, i], color="#CBD5E1", linewidth=3.4, zorder=1)

ax.scatter(top["per_capita_readiness"], y, s=115, color="#0B5FFF", edgecolor="white", linewidth=1.1,
           label="Per-Capita Readiness (35/20/20/25)", zorder=3)
ax.scatter(top["scale_physical_ai_index"], y, s=115, color="#E65100", edgecolor="white", linewidth=1.1,
           label="Scale & Physical-AI Index", zorder=3)
ax.scatter(top["dual_track_combined_score"], y, s=140, color="#0F172A", marker="D", edgecolor="white", linewidth=1.1,
           label="50/50 Dual-Track Combined Score", zorder=4)

for i, r in top.iterrows():
    hi = max(r["per_capita_readiness"], r["scale_physical_ai_index"], r["dual_track_combined_score"])
    ax.text(hi + 1.6, i, f"{r['dual_track_combined_score']:.1f}", fontsize=10.8, fontweight="bold",
            color="#0F172A", va="center", ha="left")

ax.set_yticks(y)
ax.set_yticklabels([f"#{int(r['dual_track_rank'])}  {r['country']}" for _, r in top.iterrows()],
                   fontsize=11.5, fontweight="bold", color="#1E293B")
ax.set_xlim(0, 110)
ax.set_xticks(range(0, 101, 10))
ax.tick_params(axis="x", labelsize=11, colors="#334155")
ax.set_xlabel("Score (0–100 scale)", fontsize=12, fontweight="bold", color="#1E293B", labelpad=8)
ax.grid(axis="x", linestyle="-", linewidth=0.6, color="#E2E8F0", zorder=0)
ax.grid(axis="y", visible=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.09), ncol=3, frameon=False, fontsize=10, handletextpad=0.4,
          columnspacing=1.3)

fig.text(0.06, 0.95, "Top 15 Dual-Track Combined Abundance", fontsize=17, fontweight="bold", color="#0F172A")
fig.text(0.06, 0.02,
         "Dual-Track Combined = 50% Per-Capita Readiness (35% Tech & AI, 20% Clean Energy & Institutions, 20% Commodities, 25% Education & Jobs)\n"
         "+ 50% Scale & Physical-AI Index. Black diamonds and bold numbers show the combined score; countries ordered by combined rank.",
         fontsize=8.8, color="#64748B", va="bottom")
plt.subplots_adjust(left=0.18, right=0.965, top=0.84, bottom=0.12)
out2 = OUT / "scale_vs_combined_top15_clean.png"
fig.savefig(out2, dpi=220)
plt.close(fig)
print(f"Saved {out2}")
