#!/usr/bin/env python3
"""Render a crisp, publication-grade dumbbell chart comparing 4-Pillar Composite, Supervised Ensemble, and 50/50 Blended Consensus."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df = pd.read_csv(OUT / "ensemble_blend_rankings.csv")
top15 = df.sort_values("blended_rank").head(15).iloc[::-1].reset_index(drop=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

fig, ax = plt.subplots(figsize=(12.6, 8.2), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

y = np.arange(len(top15))

for i, row in top15.iterrows():
    lo = min(row["composite_primary"], row["supervised_ens_score"])
    hi = max(row["composite_primary"], row["supervised_ens_score"])
    ax.plot([lo, hi], [i, i], color="#CBD5E1", linewidth=3.4, zorder=1)

ax.scatter(top15["composite_primary"], y, s=115, color="#0B5FFF", edgecolor="white", linewidth=1.1,
           label="4-Pillar Composite (35/20/20/25)", zorder=3)
ax.scatter(top15["supervised_ens_score"], y, s=115, color="#E65100", edgecolor="white", linewidth=1.1,
           label="R²-Weighted ML Ensemble", zorder=3)
ax.scatter(top15["blended_score"], y, s=135, color="#0F172A", marker="D", edgecolor="white", linewidth=1.1,
           label="50/50 Blended Consensus Score", zorder=4)

for i, row in top15.iterrows():
    hi = max(row["composite_primary"], row["supervised_ens_score"], row["blended_score"])
    ax.text(
        hi + 1.6, i, f"{row['blended_score']:.1f}",
        fontsize=10.8, fontweight="bold", color="#0F172A", va="center", ha="left",
    )

labels = [f"#{int(r['blended_rank'])}  {r['country']}" for _, r in top15.iterrows()]
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=11.5, fontweight="bold", color="#1E293B")
ax.set_xlim(55, 106)
ax.set_xticks(range(55, 105, 5))
ax.tick_params(axis="x", labelsize=11, colors="#334155")
ax.set_xlabel("Score (0–100 scale)", fontsize=12, fontweight="bold", color="#1E293B", labelpad=8)

ax.grid(axis="x", linestyle="-", linewidth=0.6, color="#E2E8F0", zorder=0)
ax.grid(axis="y", visible=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.095), ncol=3, frameon=False, fontsize=9.8, handletextpad=0.4, columnspacing=1.3)

fig.text(0.06, 0.945, "Top 15 Countries: 4-Pillar Composite vs. Supervised ML Ensemble", fontsize=16.5, fontweight="bold", color="#0F172A")
fig.text(0.06, 0.905, "Pillar weights: 35% Tech & AI, 20% Clean Energy & Institutions, 20% Commodities, 25% Education & Jobs · black diamonds = 50/50 Blended Consensus",
         fontsize=11, color="#475569")
fig.text(0.06, 0.02,
         "Note: Supervised ML ensemble predicts log GDP per person employed (LOOCV R² = 0.791, MAE = 0.190), rescaled 0–100 across 45 countries.\n"
         "Singapore (#3 blended) scores 100.0 on the ML productivity ensemble vs. 65.5 on the 4-pillar index due to zero domestic commodities.",
         fontsize=8.8, color="#64748B", va="bottom")

plt.subplots_adjust(left=0.18, right=0.96, top=0.835, bottom=0.13)
out_path = OUT / "blended_consensus_top15_clean.png"
fig.savefig(out_path, dpi=220)
plt.close(fig)
print(f"Saved {out_path}")
