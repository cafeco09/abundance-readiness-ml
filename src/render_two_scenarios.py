#!/usr/bin/env python3
"""Side-by-side Top 15: Scenario 1 (Everyday Readiness per Person) vs Scenario 2 (Dual-Track Scale & Readiness)."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df = pd.read_csv(OUT / "two_scenario_rankings.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})

fig, axes = plt.subplots(1, 2, figsize=(14.2, 8.6), dpi=220)
fig.patch.set_facecolor("white")

panels = [
    (axes[0], "scenario1_rank", "scenario1_everyday_readiness",
     "Scenario 1 — Everyday Readiness per Person",
     "Where ordinary citizens are best placed to benefit", "#0F766E"),
    (axes[1], "scenario2_rank", "scenario2_dual_track",
     "Scenario 2 — Dual-Track Scale & Readiness",
     "Who combines national scale with everyday readiness", "#1D4ED8"),
]

for ax, rank_col, score_col, title, subtitle, color in panels:
    top = df.sort_values([rank_col, "country"]).head(15).iloc[::-1]
    ax.set_facecolor("white")
    bars = ax.barh(top["country"], top[score_col], color=color, alpha=0.88, height=0.72, zorder=3)
    for bar, score, rank in zip(bars, top[score_col], top[rank_col]):
        ax.text(bar.get_width() + 1.1, bar.get_y() + bar.get_height() / 2,
                f"{int(rank)}   {score:.1f}", va="center", ha="left", fontsize=9.2, color="#0F172A")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Score (0–100)", fontsize=10.5, color="#334155")
    ax.set_title(title, fontsize=13.2, fontweight="bold", color="#0F172A", loc="left", pad=16)
    ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, fontsize=9.6, color="#475569", va="bottom")
    ax.grid(axis="x", linestyle="-", linewidth=0.5, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10.2, colors="#1E293B")
    ax.tick_params(axis="x", labelsize=9.2, colors="#475569")

fig.suptitle("Two Scenarios for the Age of Abundance", fontsize=18, fontweight="bold", color="#0F172A", x=0.06, ha="left")
fig.text(0.06, 0.925,
         "Scenario 1 blends the 23 per-person indicators with the 28-feature supervised model. Scenario 2 is half Scenario 1 and half national scale.",
         fontsize=10.4, color="#475569", ha="left")
fig.text(0.06, 0.018,
         "Source: World Bank, Our World in Data / Ember, ILO and Global AI Index. Labels show rank and score.",
         fontsize=8.8, color="#64748B", ha="left")
plt.subplots_adjust(left=0.12, right=0.98, top=0.84, bottom=0.09, wspace=0.38)
out_path = OUT / "two_scenarios_top15_clean.png"
fig.savefig(out_path, dpi=220)
plt.close(fig)
print(f"Saved {out_path}")
