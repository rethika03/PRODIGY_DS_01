# ============================================================
# PRODIGY INFOTECH - DATA SCIENCE INTERNSHIP
# Task-01: Bar Chart / Histogram - Population Distribution
# Dataset: World Bank Population Data
# Author: [Your Name]
# ============================================================

# Step 1: Install & Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================
# Step 2: Load the Dataset
# World Bank Population Data
# Download from: https://data.worldbank.org/indicator/SP.POP.TOTL
# OR use this direct approach with a sample built-in dataset
# ============================================================

# --- Option A: Load from World Bank CSV (if you downloaded it) ---
# df = pd.read_csv('API_SP.POP.TOTL_DS2_en_csv_v2.csv', skiprows=4)

# --- Option B: Use a synthetic population dataset (runs without download) ---
np.random.seed(42)

# Simulate a population dataset with Age and Gender
n = 10000
ages = np.concatenate([
    np.random.normal(loc=28, scale=8, size=3000),   # Young adults
    np.random.normal(loc=45, scale=10, size=4000),  # Middle-aged
    np.random.normal(loc=65, scale=8, size=2000),   # Seniors
    np.random.normal(loc=10, scale=5, size=1000),   # Children
])
ages = np.clip(ages, 0, 100).astype(int)
genders = np.random.choice(['Male', 'Female', 'Other'], size=n, p=[0.49, 0.49, 0.02])

df = pd.DataFrame({'Age': ages, 'Gender': genders})

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nBasic Statistics:")
print(df.describe())
print("\nGender Distribution:")
print(df['Gender'].value_counts())

# ============================================================
# Step 3: Visualization
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Population Distribution Analysis\nProdigy InfoTech - Task 01', 
             fontsize=18, fontweight='bold', y=1.01)

# ----- Plot 1: Histogram of Age Distribution -----
ax1 = axes[0, 0]
ax1.hist(df['Age'], bins=30, color='steelblue', edgecolor='white', linewidth=0.8, alpha=0.85)
ax1.set_title('Age Distribution (Histogram)', fontsize=13, fontweight='bold')
ax1.set_xlabel('Age', fontsize=11)
ax1.set_ylabel('Count', fontsize=11)
ax1.axvline(df['Age'].mean(), color='red', linestyle='--', linewidth=1.8, label=f"Mean: {df['Age'].mean():.1f}")
ax1.axvline(df['Age'].median(), color='orange', linestyle='--', linewidth=1.8, label=f"Median: {df['Age'].median():.1f}")
ax1.legend(fontsize=10)

# ----- Plot 2: Bar Chart of Gender Distribution -----
ax2 = axes[0, 1]
gender_counts = df['Gender'].value_counts()
bars = ax2.bar(gender_counts.index, gender_counts.values, 
               color=['#4C72B0', '#DD8452', '#55A868'], edgecolor='white', linewidth=0.8)
ax2.set_title('Gender Distribution (Bar Chart)', fontsize=13, fontweight='bold')
ax2.set_xlabel('Gender', fontsize=11)
ax2.set_ylabel('Count', fontsize=11)
for bar, val in zip(bars, gender_counts.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
             f'{val:,}\n({val/n*100:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')

# ----- Plot 3: Age Distribution by Gender (KDE Plot) -----
ax3 = axes[1, 0]
for gender, color in zip(['Male', 'Female', 'Other'], ['#4C72B0', '#DD8452', '#55A868']):
    subset = df[df['Gender'] == gender]['Age']
    ax3.hist(subset, bins=25, alpha=0.5, label=gender, color=color, edgecolor='white')
ax3.set_title('Age Distribution by Gender', fontsize=13, fontweight='bold')
ax3.set_xlabel('Age', fontsize=11)
ax3.set_ylabel('Count', fontsize=11)
ax3.legend(fontsize=10)

# ----- Plot 4: Age Group Distribution (Bar Chart) -----
ax4 = axes[1, 1]
bins = [0, 12, 18, 30, 45, 60, 100]
labels = ['Children\n(0-12)', 'Teens\n(13-18)', 'Young Adults\n(19-30)', 
          'Adults\n(31-45)', 'Middle-Aged\n(46-60)', 'Seniors\n(61+)']
df['Age Group'] = pd.cut(df['Age'], bins=bins, labels=labels)
age_group_counts = df['Age Group'].value_counts().sort_index()

colors = sns.color_palette("husl", len(labels))
bars2 = ax4.bar(age_group_counts.index, age_group_counts.values, color=colors, edgecolor='white', linewidth=0.8)
ax4.set_title('Population by Age Group (Bar Chart)', fontsize=13, fontweight='bold')
ax4.set_xlabel('Age Group', fontsize=11)
ax4.set_ylabel('Count', fontsize=11)
ax4.tick_params(axis='x', labelsize=8)
for bar, val in zip(bars2, age_group_counts.values):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f'{val:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('PRODIGY_DS_01_output.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Task-01 Complete! Chart saved as 'PRODIGY_DS_01_output.png'")

# ============================================================
# Step 4: Summary Insights
# ============================================================
print("\n" + "="*50)
print("📊 KEY INSIGHTS")
print("="*50)
print(f"Total Population Sample  : {n:,}")
print(f"Average Age              : {df['Age'].mean():.2f} years")
print(f"Median Age               : {df['Age'].median():.2f} years")
print(f"Age Range                : {df['Age'].min()} - {df['Age'].max()} years")
print(f"Most Common Age Group    : {age_group_counts.idxmax()}")
print(f"Gender Majority          : {gender_counts.idxmax()} ({gender_counts.max()/n*100:.1f}%)")
