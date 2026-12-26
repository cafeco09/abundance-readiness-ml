#!/usr/bin/env python3
"""Render a non-technical, executive-friendly quadrant chart: Who Will Reach the Age of Abundance First?"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df = pd.read_csv(OUT / "two_scenario_rankings.csv")
x_col = "scale_physical_ai_index"
y_col = "scenario1_everyday_readiness"

x_med = float(df[x_col].median())
y_med = float(df[y_col].median())

# Quadrant colors (warm, approachable, high-contrast)
C_FRONT = "#1D4ED8"   # rich royal blue
C_READY = "#0F766E"   # deep teal
C_MEGA  = "#EA580C"   # warm orange
C_BUILD = "#94A3B8"   # soft slate

def q_color(row):
    hi_x = row[x_col] >= x_med
    hi_y = row[y_col] >= y_med
    if hi_x and hi_y:
        return C_FRONT
    if (not hi_x) and hi_y:
        return C_READY
    if hi_x and (not hi_y):
        return C_MEGA
    return C_BUILD

df["color"] = df.apply(q_color, axis=1)
# Clean, gentle bubble sizing by log population
pop_log = np.log10(df["population"].clip(lower=1e6))
sizes = 55 + 260 * ((pop_log - pop_log.min()) / (pop_log.max() - pop_log.min())) ** 1.4

# Hand-tuned offsets (dx, dy, ha) for 16 marquee countries so ZERO labels overlap
FEATURED = {
    "United States":  (-0.5,   5.6, "center"),
    "China":          (-0.5,   5.6, "center"),
    "India":          (-3.0,   4.2, "right"),
    "South Korea":    ( 2.4,   2.2, "left"),
    "Japan":          ( 2.6,  -1.8, "left"),
    "France":         ( 2.6,  -3.4, "left"),
    "Germany":        ( 2.5,   2.6, "left"),
    "United Kingdom": (-2.4,  -3.6, "right"),
    "Australia":      ( 2.4,   3.4, "left"),
    "Canada":         ( 2.6,  -2.4, "left"),
    "Norway":         (-3.4,  -5.2, "right"),
    "Sweden":         (-2.4,  -3.0, "right"),
    "Denmark":        (-1.0,   5.4, "center"),
    "Switzerland":    (-2.2,   3.2, "right"),
    "Singapore":      ( 2.4,   4.6, "left"),
    "Brazil":         ( 3.0,  -1.2, "left"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})

fig, ax = plt.subplots(figsize=(13.4, 8.4), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Soft quadrant background tints
ax.axvspan(x_med, 108, ymin=(y_med - (-4)) / (104 - (-4)), ymax=1.0, color="#EFF6FF", alpha=0.85, zorder=0)
ax.axvspan(-4, x_med,  ymin=(y_med - (-4)) / (104 - (-4)), ymax=1.0, color="#F0FDFA", alpha=0.85, zorder=0)
ax.axvspan(x_med, 108, ymin=0.0, ymax=(y_med - (-4)) / (104 - (-4)), color="#FFF7ED", alpha=0.85, zorder=0)
ax.axvspan(-4, x_med,  ymin=0.0, ymax=(y_med - (-4)) / (104 - (-4)), color="#F8FAFC", alpha=0.90, zorder=0)

# Median crosshairs labeled simply "Average"
ax.axvline(x_med, color="#94A3B8", linestyle="--", linewidth=1.2, zorder=1)
ax.axhline(y_med, color="#94A3B8", linestyle="--", linewidth=1.2, zorder=1)
ax.text(x_med + 0.8, -1.8, "45-country average", fontsize=8.8, color="#64748B", style="italic", ha="left", va="bottom")
ax.text(-2.2, y_med + 1.0, "45-country average", fontsize=8.8, color="#64748B", style="italic", ha="left", va="bottom")

# Plot background (non-featured) dots subtly first
mask_feat = df["country"].isin(FEATURED.keys())
ax.scatter(
    df.loc[~mask_feat, x_col], df.loc[~mask_feat, y_col],
    s=sizes[~mask_feat] * 0.72, color=df.loc[~mask_feat, "color"],
    alpha=0.35, edgecolor="white", linewidth=0.8, zorder=2
)

# Plot featured marquee countries prominently
ax.scatter(
    df.loc[mask_feat, x_col], df.loc[mask_feat, y_col],
    s=sizes[mask_feat], color=df.loc[mask_feat, "color"],
    alpha=0.95, edgecolor="white", linewidth=1.4, zorder=4
)

# Country labels with subtle leader lines where offset is larger
for _, row in df[mask_feat].iterrows():
    c = row["country"]
    dx, dy, ha = FEATURED[c]
    x0, y0 = float(row[x_col]), float(row[y_col])
    x1, y1 = x0 + dx, y0 + dy
    if np.hypot(dx, dy) > 3.5:
        ax.plot([x0, x1 - (0.6 if ha == "left" else (-0.6 if ha == "right" else 0.0))],
                [y0, y1 - (0.5 if dy > 0 else -0.5)],
                color="#94A3B8", linewidth=0.85, zorder=3)
    is_hero = c in ("United States", "China", "Norway", "India")
    ax.text(
        x1, y1, c,
        fontsize=10.8 if is_hero else 9.8,
        fontweight="bold",
        color="#0F172A" if is_hero else "#1E293B",
        ha=ha, va="center", zorder=5,
    )

# 3 brief plain-English story callouts under the 3 headline countries
s2_top = df.loc[df["scenario2_rank"].idxmin(), "country"]
scale_top = df.loc[df["scale_rank"].idxmin(), "country"]
s1_top = df.loc[df["scenario1_rank"].idxmin(), "country"]
callouts = {
    s2_top: "#1 overall (Scenario 2): strong on both",
    scale_top: "#1 in power & factory scale",
    s1_top: "#1 per person (Scenario 1)",
}
for c, note in callouts.items():
    row = df[df["country"] == c].iloc[0]
    dx, dy, ha = FEATURED[c]
    y_note = float(row[y_col]) + dy - (2.7 if dy < 0 else 2.6)
    ax.text(
        float(row[x_col]) + dx, y_note,
        note, fontsize=8.4, style="italic", color="#475569", ha=ha, va="center", zorder=5
    )

# Quadrant Story Badges (clean, plain English, zero jargon)
badge_kw = dict(boxstyle="round,pad=0.45", edgecolor="none", alpha=0.85)
ax.text(105.5, 99.5, "FRONT-RUNNERS\nMassive scale + high everyday readiness",
        fontsize=10.2, fontweight="bold", color=C_FRONT, ha="right", va="top",
        bbox=dict(facecolor="white", **badge_kw), zorder=6)
ax.text(-2.0, 99.5, "READY PER PERSON\nStrong foundations, smaller national scale",
        fontsize=10.2, fontweight="bold", color=C_READY, ha="left", va="top",
        bbox=dict(facecolor="white", **badge_kw), zorder=6)
ax.text(105.5, 1.5, "MEGA BUILDERS\nHuge power & factory scale, catching up per person",
        fontsize=10.2, fontweight="bold", color=C_MEGA, ha="right", va="bottom",
        bbox=dict(facecolor="white", **badge_kw), zorder=6)
ax.text(-2.0, 1.5, "STILL BUILDING\nGrowing both scale and everyday readiness",
        fontsize=10.2, fontweight="bold", color="#64748B", ha="left", va="bottom",
        bbox=dict(facecolor="white", **badge_kw), zorder=6)

# Clean axes & styling
ax.set_xlim(-4, 108)
ax.set_ylim(-4, 104)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0\n(Small)", "25", "50", "75", "100\n(Massive)"], fontsize=10.2, color="#475569")
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=10.2, color="#475569")

ax.set_xlabel("Ability to Build at Massive Scale  →\n(Total electricity supply & growth, manufacturing output, R&D investment, AI capacity)",
              fontsize=11.0, fontweight="bold", color="#1E293B", labelpad=8)
ax.set_ylabel("Scenario 1: Everyday Readiness per Person  →\n(Tech & AI, clean energy, resources, education & jobs)",
              fontsize=11.0, fontweight="bold", color="#1E293B", labelpad=8)

ax.grid(True, linestyle="-", linewidth=0.5, color="#E2E8F0", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.text(0.08, 0.945, "Who Will Reach the Age of Abundance First?", fontsize=18.0, fontweight="bold", color="#0F172A")
fig.text(0.08, 0.903, "Scenario 2 combines national scale (across) with Scenario 1, everyday readiness per person (up)",
         fontsize=11.3, color="#475569")
fig.text(0.08, 0.018,
         "Source: World Bank, Our World in Data / Ember, ILO & Global AI Index (2020–2026 data, 45 economies). Larger circles = larger population; faded dots = other countries.",
         fontsize=8.8, color="#64748B", va="bottom")

plt.subplots_adjust(left=0.095, right=0.97, top=0.875, bottom=0.185)
out_path = OUT / "quadrant_executive_friendly.png"
fig.savefig(out_path, dpi=220)
plt.close(fig)
print(f"Saved {out_path}")
