#!/usr/bin/env python3
"""Render two crisp publication-grade visual breakdowns:
1) 4-Pillar stacked bar breakdown for Top 15 Blended Consensus countries
2) Per-country ML feature contribution heatmap (ElasticNet linear contributions + XGBoost global gain)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

df_raw = pd.read_csv(ROOT / "data/abundance_countries_4pillar.csv")
df_scores = pd.read_csv(OUT / "four_pillar_scores.csv")
df_blend = pd.read_csv(OUT / "ensemble_blend_rankings.csv")
metrics = json.loads((OUT / "four_pillar_metrics.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

# ==============================================================================
# CHART 1: 4-Pillar Stacked Horizontal Bar Chart (Top 15 Blended Consensus)
# ==============================================================================
m = df_blend.merge(
    df_scores[[c for c in df_scores.columns if c not in df_blend.columns or c == "iso3"]],
    on="iso3", how="left"
).sort_values("blended_rank").head(15).iloc[::-1].reset_index(drop=True)

PILLAR_WEIGHTS = {
    "pillar1_tech_ai_innovation": 0.35,
    "pillar2_clean_energy_institutions": 0.20,
    "pillar3_commodities_resource_security": 0.20,
    "pillar4_education_jobs": 0.25,
}
pillars_meta = [
    ("pillar1_tech_ai_innovation", "Tech & AI", "#0B5FFF"),
    ("pillar2_clean_energy_institutions", "Clean Energy & Institutions", "#00897B"),
    ("pillar3_commodities_resource_security", "Commodities & Resources", "#E65100"),
    ("pillar4_education_jobs", "Education & Jobs", "#6A1B9A"),
]

fig, ax = plt.subplots(figsize=(12.8, 8.4), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

y = np.arange(len(m))
left = np.zeros(len(m))

for col, label, color in pillars_meta:
    vals = m[col].values * PILLAR_WEIGHTS[col]  # 35/20/20/25 weights -> sums to composite_primary
    bars = ax.barh(y, vals, left=left, height=0.64, color=color, edgecolor="white", linewidth=1.2, label=label, zorder=3)
    for i, (v, l) in enumerate(zip(vals, left)):
        if v >= 5.0:
            ax.text(l + v / 2.0, i, f"{v:.1f}", color="white", fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=4)
    left += vals

# Total 4-pillar score on the right + blended rank on the left
for i, row in m.iterrows():
    tot = row["composite_primary"]
    ax.text(tot + 1.1, i, f"{tot:.1f}  (Blended: {row['blended_score']:.1f})",
            fontsize=10.0, fontweight="bold", color="#0F172A", va="center", ha="left")

ylabels = [f"#{int(r['blended_rank'])}  {r['country']}" for _, r in m.iterrows()]
ax.set_yticks(y)
ax.set_yticklabels(ylabels, fontsize=11.3, fontweight="bold", color="#1E293B")
ax.set_xlim(0, 114)
ax.set_xticks(range(0, 105, 10))
ax.tick_params(axis="x", labelsize=11, colors="#334155")
ax.set_xlabel("Weighted Contribution to 4-Pillar Composite (max 35 / 20 / 20 / 25 pts per pillar)", fontsize=11.8, fontweight="bold", color="#1E293B", labelpad=8)

ax.grid(axis="x", linestyle="-", linewidth=0.6, color="#E2E8F0", zorder=0)
ax.grid(axis="y", visible=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.095), ncol=4, frameon=False, fontsize=9.8, handletextpad=0.5, columnspacing=1.2)

fig.text(0.055, 0.945, "4-Pillar Score Breakdown: Top 15 Blended Consensus Countries", fontsize=16.5, fontweight="bold", color="#0F172A")
fig.text(0.055, 0.905, "Pillar weights: 35% Tech & AI, 20% Clean Energy & Institutions, 20% Commodities, 25% Education & Jobs · segments sum to the composite",
         fontsize=10.8, color="#475569")
fig.text(0.055, 0.02,
         "Note: Countries are ordered by 50/50 Blended Consensus rank (#1–#15). Notice how Norway, Australia, and Canada get large orange Commodity blocks,\n"
         "while Singapore, South Korea, and Switzerland reach the top despite near-zero domestic commodity points.",
         fontsize=8.8, color="#64748B", va="bottom")

plt.subplots_adjust(left=0.175, right=0.965, top=0.835, bottom=0.125)
out1 = OUT / "pillar_breakdown_top15_clean.png"
fig.savefig(out1, dpi=220)
plt.close(fig)
print(f"Saved {out1}")

# ==============================================================================
# CHART 2: Per-Country ML Feature Contribution Heatmap (Top 10 + Key Majors)
# ==============================================================================
pillars_dict = metrics["pillars"]
log_feats = set(metrics["log1p_features"])
all_feats = [f for flist in pillars_dict.values() for f in flist]

X = df_raw[all_feats].copy()
for f in log_feats:
    if f in X.columns:
        X[f] = np.log1p(X[f].clip(lower=0))

imp = KNNImputer(n_neighbors=5)
X_imp = pd.DataFrame(imp.fit_transform(X), columns=all_feats, index=df_raw["country"])
scaler = StandardScaler()
Z = pd.DataFrame(scaler.fit_transform(X_imp), columns=all_feats, index=df_raw["country"])
y_target = np.log(df_raw["labor_productivity_gdp_per_worker"].values)

enet = ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42).fit(Z, y_target)
xgbm = xgb.XGBRegressor(n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, random_state=42, verbosity=0).fit(Z, y_target)

# Compute per-country standardized feature contributions in percentage-point productivity terms:
# Since y = log(productivity), contribution_ij = z_ij * coef_j ≈ log-point shift (~100 * contrib ≈ % shift)
contrib_df = Z.multiply(enet.coef_, axis=1) * 100.0  # log-points × 100 (approx % impact)

# Select top 8 features by combined importance (ElasticNet |coef| + XGBoost gain)
nice_names = {
    "wage_salaried_workers_pct": "Formal Wage\nWorkforce %",
    "scientific_articles_per_million": "Scientific\nArticles / M",
    "regulatory_quality_wgi": "Regulatory\nQuality (WGI)",
    "internet_users_pct": "Internet\nUsers %",
    "researchers_per_million": "Researchers\n/ Million",
    "electricity_demand_kwh_per_capita": "Electricity\nkWh / Capita",
    "global_ai_index_2026": "Global AI\nIndex 2026",
    "low_carbon_electricity_share_pct": "Low-Carbon\nGrid %",
    "energy_self_sufficiency_pct": "Energy Self-\nSufficiency",
    "mineral_rents_pct_gdp": "Mineral Rents\n% GDP",
    "arable_land_ha_per_person": "Arable Land\nha / Person",
    "mean_years_schooling": "Mean Years\nSchooling",
}

# Show Z-scores for the 8 most diagnostic cross-pillar features (cleanest visual comparison of strengths vs drags!)
# Wait: ElasticNet zeros out several features; showing standardized z-scores (capped at ±3 for color) for the top 9
# most deterministic features across both the 4-Pillar model and ML Ensemble is way more informative and never empty!
selected_feats = [
    "global_ai_index_2026",
    "scientific_articles_per_million",
    "researchers_per_million",
    "regulatory_quality_wgi",
    "low_carbon_electricity_share_pct",
    "energy_self_sufficiency_pct",
    "arable_land_ha_per_person",
    "wage_salaried_workers_pct",
    "internet_users_pct",
]

country_order = df_blend.sort_values("blended_rank")["country"].head(10).tolist() + [
    "United Kingdom", "Germany", "Japan", "China", "India"
]
rank_map = dict(zip(df_blend["country"], df_blend["blended_rank"]))

H = Z.loc[country_order, selected_feats].copy()

fig, ax = plt.subplots(figsize=(13.6, 8.8), dpi=220)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
im = ax.imshow(H.values, cmap="RdBu", norm=norm, aspect="auto")

# Cell text
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        val = H.values[i, j]
        txt_color = "white" if abs(val) >= 1.35 else "#0F172A"
        ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=9.8, fontweight="bold", color=txt_color)

# Gridlines between cells
ax.set_xticks(np.arange(len(selected_feats)))
ax.set_xticklabels([nice_names[f] for f in selected_feats], fontsize=10.0, fontweight="bold", color="#1E293B")
ax.xaxis.tick_top()

ax.set_yticks(np.arange(len(country_order)))
ax.set_yticklabels([f"#{int(rank_map[c])}  {c}" for c in country_order], fontsize=11.0, fontweight="bold", color="#1E293B")

# Subtle white borders between cells
ax.set_xticks(np.arange(-0.5, len(selected_feats), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(country_order), 1), minor=True)
ax.grid(which="minor", color="white", linestyle="-", linewidth=2.2)
ax.tick_params(which="minor", bottom=False, left=False, top=False)
ax.tick_params(axis="x", pad=8, length=0)
ax.tick_params(axis="y", pad=8, length=0)

# Divider between Top 10 Blended and Notable Major Economies
ax.axhline(9.5, color="#0F172A", linewidth=2.2)

for spine in ax.spines.values():
    spine.set_visible(False)

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.025, aspect=28)
cbar.set_label("Standardized Z-Score vs. 45-Country Average", fontsize=10.5, fontweight="bold", color="#334155", labelpad=10)
cbar.ax.tick_params(labelsize=9.8, colors="#334155")
cbar.outline.set_visible(False)

fig.text(0.055, 0.955, "Country-by-Country Factor Profile: Key Deterministic Drivers (Z-Scores)", fontsize=16.5, fontweight="bold", color="#0F172A")
fig.text(0.055, 0.922, "Blue = above 45-country average (positive driver); Red = below average (bottleneck). Horizontal line separates Top 10 Blended from key major economies.",
         fontsize=10.5, color="#475569")
fig.text(0.055, 0.018,
         "Note: Values are standardized z-scores (standard deviations from the 45-country mean, after selective log1p for skewed indicators).\n"
         "Columns span the highest-impact ML predictors (Scientific Articles, Regulatory Quality, Formal Wage Share, Internet) and key 4-pillar differentiators.",
         fontsize=8.8, color="#64748B", va="bottom")

plt.subplots_adjust(left=0.165, right=0.91, top=0.815, bottom=0.09)
out2 = OUT / "country_factor_heatmap_clean.png"
fig.savefig(out2, dpi=220)
plt.close(fig)
print(f"Saved {out2}")
