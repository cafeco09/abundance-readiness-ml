#!/usr/bin/env python3
"""Render an editorial-grade Rank-Shift Slopegraph comparing Scenario 1 vs. Scenario 2."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df = pd.read_csv(OUT / "two_scenario_rankings.csv")

# Select the union of Top 15 in Scenario 2 + Top 10 in Scenario 1 (18 countries) so every major leader & climber appears cleanly
top_s2 = set(df.nsmallest(15, "scenario2_rank")["iso3"])
top_s1 = set(df.nsmallest(10, "scenario1_rank")["iso3"])
mega = {"CHN", "IND", "BRA"}
sub = df[df["iso3"].isin(top_s1 | top_s2 | mega)].copy()

# Compute vertical display slots (1..N) for left and right sides so spacing is uniform & zero-overlap,
# while still printing each country's TRUE 1..45 rank and shift!
sub = sub.sort_values("scenario1_rank").reset_index(drop=True)
sub["y_left"] = np.arange(len(sub), 0, -1, dtype=float)

right_order = sub.sort_values("scenario2_rank")["iso3"].tolist()
right_pos = {iso: float(len(sub) - i) for i, iso in enumerate(right_order)}
sub["y_right"] = sub["iso3"].map(right_pos)
sub["rank_shift"] = sub["scenario1_rank"] - sub["scenario2_rank"]  # positive = climbed when scale added

# Color & emphasis styling
def style_row(row):
    shift = int(row["rank_shift"])
    iso = row["iso3"]
    if iso == "CHN":
        return "#EA580C", 3.0, 1.0, "bold"     # warm orange hero climber (+34)
    if iso in ("IND", "BRA"):
        return "#EA580C", 2.3, 0.90, "bold"    # Mega Builders climbers (IND +12, BRA +11)
    if iso == "USA":
        return "#1D4ED8", 3.0, 1.0, "bold"     # royal blue #1 overall climber (+10)
    if shift >= 6:
        return "#2563EB", 2.2, 0.92, "bold"    # strong scale climbers (JPN, FRA, DEU, KOR)
    if shift >= 1:
        return "#3B82F6", 1.6, 0.72, "normal"  # mild climbers (GBR, NLD)
    if shift == 0:
        return "#64748B", 1.6, 0.72, "normal"  # steady (CAN)
    if iso in ("DNK", "NOR", "SGP"):
        return "#0F766E", 2.2, 0.90, "bold"    # top per-capita leaders
    return "#5EEAD4" if False else "#0D9488", 1.4, 0.55, "normal"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(13.5, 9.8), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

x_left, x_right = 0.0, 1.0

# Subtle vertical guide rails
ax.plot([x_left, x_left], [0.7, len(sub) + 0.35], color="#CBD5E1", lw=1.3, zorder=1)
ax.plot([x_right, x_right], [0.7, len(sub) + 0.35], color="#CBD5E1", lw=1.3, zorder=1)

# Draw faint curves first, bold hero curves on top
sub["z_ord"] = sub["iso3"].map(lambda c: 5 if c in ("USA", "CHN") else (4 if c in ("DNK", "NOR", "SGP", "KOR", "JPN", "FRA", "DEU", "IND", "BRA") else 2))
for _, row in sub.sort_values("z_ord").iterrows():
    color, lw, alpha, weight = style_row(row)
    yl, yr = float(row["y_left"]), float(row["y_right"])
    # Smooth cubic Bezier-like S-curve via cosine interpolation
    xs = np.linspace(x_left, x_right, 80)
    t = 0.5 * (1 - np.cos(np.pi * xs))
    ys = yl + (yr - yl) * t

    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=int(row["z_ord"]))
    ax.scatter([x_left, x_right], [yl, yr], s=58 if weight == "bold" else 38,
               color=color, edgecolor="white", linewidth=1.1, alpha=min(1.0, alpha + 0.08), zorder=int(row["z_ord"]) + 1)

    r1 = int(row["scenario1_rank"])
    r2 = int(row["scenario2_rank"])
    shift = int(row["rank_shift"])
    name = row["country"]
    text_color = "#0F172A" if weight == "bold" else "#475569"

    # Left label: Country  #rank
    ax.text(x_left - 0.03, yl, f"{name}   #{r1}", ha="right", va="center",
            fontsize=10.2 if weight == "bold" else 9.4, fontweight=weight, color=text_color)

    # Right label: #rank  Country  (shift badge)
    if shift > 0:
        badge = f"(+{shift})"
        bcolor = "#EA580C" if row["iso3"] in ("CHN", "IND", "BRA") else "#1D4ED8"
    elif shift < 0:
        badge = f"({shift})"
        bcolor = "#0F766E"
    else:
        badge = "(=)"
        bcolor = "#64748B"

    ax.text(x_right + 0.03, yr, f"#{r2}   {name}", ha="left", va="center",
            fontsize=10.2 if weight == "bold" else 9.4, fontweight=weight, color=text_color)
    # Place shift pill cleanly to the right of right-hand column
    ax.text(x_right + 0.31, yr, badge, ha="right", va="center",
            fontsize=9.2, fontweight="bold" if abs(shift) >= 6 else "normal", color=bcolor)

# Column headers
top_y = len(sub) + 2.15
ax.text(x_left, top_y, "SCENARIO 1", ha="center", va="bottom",
        fontsize=11.5, fontweight="bold", color="#0F766E")
ax.text(x_left, top_y - 0.22, "Everyday Readiness per Person\n(4-Pillar + 28-Feature ML)", ha="center", va="top",
        fontsize=9.5, color="#475569")

ax.text(x_right, top_y, "SCENARIO 2", ha="center", va="bottom",
        fontsize=11.5, fontweight="bold", color="#1D4ED8")
ax.text(x_right, top_y - 0.22, "Dual-Track Scale & Readiness\n(50% Scenario 1 + 50% National Scale)", ha="center", va="top",
        fontsize=9.5, color="#475569")

# Mini legend bar across top center
ax.plot([0.20, 0.25], [top_y + 0.15, top_y + 0.15], color="#1D4ED8", lw=2.8)
ax.text(0.26, top_y + 0.15, "Climbs with scale", va="center", ha="left", fontsize=9.2, color="#1D4ED8", fontweight="bold")
ax.plot([0.48, 0.53], [top_y + 0.15, top_y + 0.15], color="#EA580C", lw=2.8)
ax.text(0.54, top_y + 0.15, "Mega Builders (CHN, IND, BRA)", va="center", ha="left", fontsize=9.2, color="#EA580C", fontweight="bold")
ax.plot([0.20, 0.25], [top_y - 0.38, top_y - 0.38], color="#0F766E", lw=2.4)
ax.text(0.26, top_y - 0.38, "Per-capita leader (smaller national scale)", va="center", ha="left", fontsize=9.2, color="#0F766E", fontweight="bold")

# Clean framing
ax.set_xlim(-0.42, 1.38)
ax.set_ylim(0.2, len(sub) + 2.95)
ax.axis("off")

# Title & subtitle
fig.text(0.055, 0.945, "How Adding National Scale Reshuffles the Abundance Leaderboard",
         fontsize=18.5, fontweight="bold", color="#0F172A")
fig.text(0.055, 0.912, "Comparing true 45-country ranks between Scenario 1 (Everyday Readiness per Person) and Scenario 2 (Dual-Track Scale & Readiness)",
         fontsize=11.0, color="#475569")

fig.text(0.055, 0.025,
         f"Includes Scenario 1 Top 10, Scenario 2 Top 15, plus Mega Builders India & Brazil ({len(sub)} economies). True 1–45 ranks shown; spacing is uniform for readability.",
         fontsize=8.8, color="#64748B")

plt.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.06)
out_path = OUT / "two_scenarios_top15_clean.png"
plt.savefig(out_path, dpi=220, facecolor="white")
plt.close()
print(f"Saved {out_path} ({len(sub)} countries)")
