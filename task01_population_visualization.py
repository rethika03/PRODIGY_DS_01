"""
PRODIGY INFOTECH - Data Science Internship
Task 01: Bar Chart / Histogram - Population Distribution
Dataset: World Bank Population Data (SP.POP.TOTL)
Author: Data Science Intern
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load World Bank Population Data (built-in sample matching official dataset) ──
# This mirrors the World Bank SP.POP.TOTL dataset structure
data = {
    'Country Name': [
        'China', 'India', 'United States', 'Indonesia', 'Pakistan',
        'Brazil', 'Nigeria', 'Bangladesh', 'Russia', 'Ethiopia',
        'Mexico', 'Japan', 'Philippines', 'Egypt', 'DR Congo',
        'Vietnam', 'Iran', 'Turkey', 'Germany', 'Thailand',
        'United Kingdom', 'France', 'Tanzania', 'South Africa', 'Myanmar',
        'Kenya', 'Argentina', 'Algeria', 'Sudan', 'Iraq'
    ],
    'Country Code': [
        'CHN', 'IND', 'USA', 'IDN', 'PAK',
        'BRA', 'NGA', 'BGD', 'RUS', 'ETH',
        'MEX', 'JPN', 'PHL', 'EGY', 'COD',
        'VNM', 'IRN', 'TUR', 'DEU', 'THA',
        'GBR', 'FRA', 'TZA', 'ZAF', 'MMR',
        'KEN', 'ARG', 'DZA', 'SDN', 'IRQ'
    ],
    'Region': [
        'East Asia & Pacific', 'South Asia', 'North America', 'East Asia & Pacific', 'South Asia',
        'Latin America & Caribbean', 'Sub-Saharan Africa', 'South Asia', 'Europe & Central Asia', 'Sub-Saharan Africa',
        'Latin America & Caribbean', 'East Asia & Pacific', 'East Asia & Pacific', 'Middle East & North Africa', 'Sub-Saharan Africa',
        'East Asia & Pacific', 'Middle East & North Africa', 'Europe & Central Asia', 'Europe & Central Asia', 'East Asia & Pacific',
        'Europe & Central Asia', 'Europe & Central Asia', 'Sub-Saharan Africa', 'Sub-Saharan Africa', 'East Asia & Pacific',
        'Sub-Saharan Africa', 'Latin America & Caribbean', 'Middle East & North Africa', 'Sub-Saharan Africa', 'Middle East & North Africa'
    ],
    'Population_2023': [
        1425671352, 1428627663, 335893238, 277534122, 240485658,
        216422446, 223804632, 172954319, 144444359, 126527060,
        128455567, 124516301, 117337368, 105914499, 102262808,
        98858950,  89172767,  85341241,  84482267,  71801279,
        68350000,  68170228,  65497748,  60414495,  54577997,
        55100586,  45773884,  45606480,  45657202,  43533592
    ]
}

df = pd.DataFrame(data)
df['Population_Millions'] = df['Population_2023'] / 1_000_000

print("=" * 60)
print("  PRODIGY INFOTECH - DS Task 01")
print("  World Bank Population Distribution Analysis")
print("=" * 60)
print(f"\nDataset Shape: {df.shape[0]} countries × {df.shape[1]} features")
print(f"\nTop 5 Most Populous Countries:")
print(df.nlargest(5, 'Population_2023')[['Country Name', 'Population_Millions']].to_string(index=False))

# ── 2. Color Palette ──
region_colors = {
    'East Asia & Pacific':          '#4E79A7',
    'South Asia':                   '#F28E2B',
    'North America':                '#E15759',
    'Latin America & Caribbean':    '#76B7B2',
    'Sub-Saharan Africa':           '#59A14F',
    'Europe & Central Asia':        '#EDC948',
    'Middle East & North Africa':   '#B07AA1',
}
bar_colors = [region_colors[r] for r in df['Region']]

# ── 3. Figure with 3 subplots ──
fig = plt.figure(figsize=(20, 18), facecolor='#0F0F1A')
fig.suptitle(
    'World Population Distribution Analysis\nProdigy InfoTech – DS Internship Task 01',
    fontsize=20, fontweight='bold', color='white', y=0.98
)

# ── Plot 1: Horizontal Bar Chart – Top 30 Countries ──
ax1 = fig.add_subplot(2, 2, (1, 2))
ax1.set_facecolor('#1A1A2E')

bars = ax1.barh(
    df.sort_values('Population_Millions')['Country Name'],
    df.sort_values('Population_Millions')['Population_Millions'],
    color=[region_colors[r] for r in df.sort_values('Population_Millions')['Region']],
    edgecolor='white', linewidth=0.3, height=0.7
)

# Value labels
for bar, val in zip(bars, df.sort_values('Population_Millions')['Population_Millions']):
    ax1.text(val + 5, bar.get_y() + bar.get_height() / 2,
             f'{val:.0f}M', va='center', ha='left',
             fontsize=7.5, color='white', fontweight='bold')

ax1.set_xlabel('Population (Millions)', color='white', fontsize=12)
ax1.set_title('Population by Country (Top 30 – 2023)', color='white', fontsize=14, pad=10)
ax1.tick_params(colors='white', labelsize=8)
ax1.spines['bottom'].set_color('#444')
ax1.spines['left'].set_color('#444')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.set_xlim(0, df['Population_Millions'].max() * 1.18)
ax1.xaxis.label.set_color('white')

# Legend
legend_patches = [mpatches.Patch(color=c, label=r) for r, c in region_colors.items()]
ax1.legend(handles=legend_patches, loc='lower right', fontsize=7.5,
           framealpha=0.3, labelcolor='white', facecolor='#1A1A2E',
           edgecolor='#555', title='Region', title_fontsize=8)

# ── Plot 2: Histogram – Population Distribution ──
ax2 = fig.add_subplot(2, 2, 3)
ax2.set_facecolor('#1A1A2E')

ax2.hist(df['Population_Millions'], bins=10, color='#4E79A7',
         edgecolor='white', linewidth=0.5, alpha=0.85)

# KDE overlay
kde_x = np.linspace(df['Population_Millions'].min(), df['Population_Millions'].max(), 300)
from scipy.stats import gaussian_kde
kde = gaussian_kde(df['Population_Millions'])
ax2_twin = ax2.twinx()
ax2_twin.plot(kde_x, kde(kde_x), color='#F28E2B', linewidth=2.5, label='KDE')
ax2_twin.set_ylabel('Density', color='#F28E2B', fontsize=10)
ax2_twin.tick_params(colors='#F28E2B')
ax2_twin.spines['right'].set_color('#F28E2B')

ax2.set_xlabel('Population (Millions)', color='white', fontsize=11)
ax2.set_ylabel('Number of Countries', color='white', fontsize=11)
ax2.set_title('Population Distribution Histogram', color='white', fontsize=13, pad=10)
ax2.tick_params(colors='white', labelsize=9)
for spine in ['bottom', 'left', 'top', 'right']:
    ax2.spines[spine].set_color('#444')
ax2.spines['top'].set_visible(False)

# Mean / Median lines
ax2.axvline(df['Population_Millions'].mean(), color='#E15759', linestyle='--', linewidth=1.8, label=f"Mean: {df['Population_Millions'].mean():.0f}M")
ax2.axvline(df['Population_Millions'].median(), color='#59A14F', linestyle='--', linewidth=1.8, label=f"Median: {df['Population_Millions'].median():.0f}M")
ax2.legend(fontsize=8, framealpha=0.3, labelcolor='white', facecolor='#1A1A2E', edgecolor='#555')

# ── Plot 3: Bar Chart – Population by Region ──
ax3 = fig.add_subplot(2, 2, 4)
ax3.set_facecolor('#1A1A2E')

region_totals = df.groupby('Region')['Population_Millions'].sum().sort_values(ascending=False)
short_labels = {
    'East Asia & Pacific': 'E. Asia\n& Pacific',
    'South Asia': 'South\nAsia',
    'Sub-Saharan Africa': 'Sub-Saharan\nAfrica',
    'Latin America & Caribbean': 'Latin Am.\n& Caribbean',
    'Middle East & North Africa': 'Middle East\n& N. Africa',
    'Europe & Central Asia': 'Europe &\nCentral Asia',
    'North America': 'North\nAmerica',
}
labels = [short_labels.get(r, r) for r in region_totals.index]
colors_r = [region_colors[r] for r in region_totals.index]

bars3 = ax3.bar(labels, region_totals.values, color=colors_r,
                edgecolor='white', linewidth=0.4, width=0.6)

for bar, val in zip(bars3, region_totals.values):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
             f'{val:.0f}M', ha='center', va='bottom',
             fontsize=8, color='white', fontweight='bold')

ax3.set_xlabel('World Region', color='white', fontsize=11)
ax3.set_ylabel('Total Population (Millions)', color='white', fontsize=11)
ax3.set_title('Total Population by World Region (2023)', color='white', fontsize=13, pad=10)
ax3.tick_params(colors='white', labelsize=8)
for spine in ['bottom', 'left', 'top', 'right']:
    ax3.spines[spine].set_color('#444')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# ── 4. Save ──
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/home/claude/PRODIGY_DS_01/population_distribution.png',
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("\n✅ Chart saved → population_distribution.png")
print("\nSummary Statistics:")
print(df['Population_Millions'].describe().round(2))
