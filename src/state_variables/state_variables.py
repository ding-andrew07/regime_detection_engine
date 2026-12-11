# state_variables.py | Section 2 – Economic State Variables
# ------------------------------------------------------------------------------
# Loads and processes 7 economic state variables for regime analysis.
# Generates raw data, z-scores, and winsorized z-scores with visualizations.
#
# Uses config.yaml for parameters and includes caching for efficiency.

import pandas as pd
import numpy as np

try:
    from . import build
except ImportError:
    import build
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from typing import Dict
import yaml
from pathlib import Path
import joblib

# Apply a professional plot style
sns.set_style("whitegrid")
# Ignore common FutureWarnings from pandas
warnings.filterwarnings('ignore', category=FutureWarning)

print("Libraries imported and settings configured.")

# -----------------------------------------------------------------------------#
# 0  Config helpers
# -----------------------------------------------------------------------------#
def load_config():
    """Read parameters from config.yaml."""
    with open('config.yaml', 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

# Load config
cfg = load_config()

# -----------------------------------------------------------------------------#
# 1  Raw Data Loading
# -----------------------------------------------------------------------------#
# Loading and transforming live in build.py so they can be reused (e.g. by
# src/analysis/current_regime.py) without running this script's side effects.
end_date = cfg['state_variables']['end_date']
raw_data_dict = build.load_raw_series(cfg, end_date)

# -----------------------------------------------------------------------------#
# 2  Data Combination & Cleaning
# -----------------------------------------------------------------------------#
df_raw = build.combine_raw(raw_data_dict, end_date)

print("\nAll raw data series have been processed and combined:")
df_raw.info()
print("Enforced float64 dtype on all columns in df_raw")

# Export df_raw to Excel for inspection
data_dir = Path(cfg['paths']['data_dir'])
data_dir.mkdir(parents=True, exist_ok=True)
excel_path = data_dir / 'df_raw.xlsx'
df_raw.to_excel(excel_path, sheet_name='Raw State Variables')
print(f"\nExported df_raw to Excel: {excel_path}")

# -----------------------------------------------------------------------------#
# 3  Data Transformation
# -----------------------------------------------------------------------------#
df_zscored, df_winsorized, common_start_date = build.transform(df_raw, cfg)
print("Transformation complete. We have raw z-scores and winsorized z-scores.")
print(f"Cut df_winsorized to start from {common_start_date} - all variables now have data from this date")
print(f"New df_winsorized shape: {df_winsorized.shape}")
print("\nHead of the new df_winsorized (all variables start from same date):")
print(df_winsorized.head())
print(f"\nTail of df_winsorized:")
print(df_winsorized.tail())

# Cache the winsorized data for use by other scripts
# Always overwrite cache to ensure parameter changes take effect
cache_dir = Path(cfg['paths']['cache_dir'])
cache_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(df_winsorized, cache_dir / "df_winsorized.pkl", compress=3)
print(f"Cached winsorized data to {cache_dir / 'df_winsorized.pkl'}")

# Also cache the unwinsorized z-scores. clustering_analysis.py needs these and
# previously obtained them by dynamically exec'ing this module, which re-ran the
# whole pipeline — network calls included — just to read one in-memory frame.
joblib.dump(df_zscored.loc[common_start_date:], cache_dir / "df_zscored.pkl", compress=3)
print(f"Cached z-scored data to {cache_dir / 'df_zscored.pkl'}")

# -----------------------------------------------------------------------------#
# 4  Visualization
# -----------------------------------------------------------------------------#
# 4.1 Exhibit 2: Raw economic state variables
print("Generating Exhibit 2: Raw economic state variables")

# Define the order and specific y-labels from the paper
plot_specs = {
    'Market': {'ylabel': 'log(price)'},
    'Yield curve': {'ylabel': '10yr - 3m'},
    'Oil': {'ylabel': 'Price'},
    'Copper': {'ylabel': 'Price'},
    'Monetary policy': {'ylabel': 'Yield'},
    'Volatility': {'ylabel': 'Value'},
    'Stock-bond correlation': {'ylabel': '3yr correlation'}
}

# Create a figure with subplots. 4 rows, 2 columns.
fig, axes = plt.subplots(4, 2, figsize=(15, 10))
# Flatten the axes array for easy iteration
axes = axes.flatten()

for i, (col, spec) in enumerate(plot_specs.items()):
    ax = axes[i]
    df_raw[col].dropna().plot(ax=ax, color='tab:blue', linewidth=0.8)
    ax.set_title(col, fontsize=10, fontweight='bold')
    ax.set_xlabel('Date', fontsize=8)
    ax.set_ylabel(spec['ylabel'], fontsize=8)
    ax.grid(True, which='both', linestyle='--', linewidth=0.3, alpha=0.7)
    ax.tick_params(labelsize=8)

# Hide the last (unused) subplot
axes[-1].set_visible(False)
fig.suptitle('Exhibit 2. Raw economic state variables', fontsize=14, y=0.98)
plt.tight_layout(rect=(0, 0, 1, 0.96))

# Save to reports directory
reports_dir = Path(cfg['paths']['reports_dir']) / 'state variables'
reports_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(reports_dir / 'exhibit2_raw_state_variables.png', dpi=300, bbox_inches='tight')
# plt.show(block=False)  # Commented out to prevent automatic plot display

# 4.2 Exhibit 3: Transformed economic state variables
print("Generating Exhibit 3: Transformed economic state variables")

# Define titles for the z-scored plots
z_plot_titles = {
    'Market': 'Market zscored',
    'Yield curve': 'Yield curve zscored',
    'Oil': 'Oil zscored',
    'Copper': 'Copper zscored',
    'Monetary policy': 'Monetary policy zscored',
    'Volatility': 'Volatility zscored',
    'Stock-bond correlation': 'Stock-bond correlation zscored'
}

fig, axes = plt.subplots(4, 2, figsize=(15, 10))
axes = axes.flatten()

for i, col in enumerate(z_plot_titles.keys()):
    ax = axes[i]
    # Use the full df_winsorized since it's already cut to common start date
    raw_series_to_plot = df_zscored[col].loc[common_start_date:]
    win_series_to_plot = df_winsorized[col]
    ax.plot(raw_series_to_plot.index, raw_series_to_plot.values, 
            label='raw z-score', color='tab:blue', linewidth=1.5)
    ax.plot(win_series_to_plot.index, win_series_to_plot.values, 
            label='winsorized', color='tab:orange', linestyle='--', linewidth=1.5)
    ax.set_title(z_plot_titles[col], fontsize=10, fontweight='bold')
    ax.set_xlabel('Date', fontsize=8)
    ax.set_ylabel('Z-score', fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, which='both', linestyle='--', linewidth=0.3, alpha=0.7)
    ax.tick_params(labelsize=8)

axes[-1].set_visible(False)
fig.suptitle('Exhibit 3. Transformed economic state variables', fontsize=14, y=0.98)
plt.tight_layout(rect=(0, 0, 1, 0.96))

# Save to reports directory
reports_dir = Path(cfg['paths']['reports_dir']) / 'state variables'
reports_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(reports_dir / 'exhibit3_transformed_state_variables.png', dpi=300, bbox_inches='tight')
# plt.show(block=False)  # Commented out to prevent automatic plot display

# 4.3 Exhibit 4: Autocorrelation table
print("Generating Exhibit 4: Persistence of the economic state variables & Autocorrelation table")

# We will analyze the winsorized data (no NaNs since we cut to common start date)
data_for_stats = df_winsorized

# Lags for autocorrelation in months
lags = {'1 month': 1, '3 month': 3, '12 month': 12, '3 year': 36, '10 year': 120}
autocorrs = {}

for col in data_for_stats.columns:
    autocorrs[col] = [data_for_stats[col].autocorr(lag=l) for l in lags.values()]

# Create a DataFrame from the results
df_autocorr = pd.DataFrame(autocorrs).T
df_autocorr.columns = list(lags.keys())

# Add other descriptive stats from the paper's table
df_autocorr['monthly mean'] = data_for_stats.mean()
df_autocorr['std'] = data_for_stats.std()
df_autocorr['frequency'] = 'monthly'

# Style the DataFrame to match the paper (green for positive, red for negative)
styled_autocorr = df_autocorr.style.background_gradient(
    cmap='RdYlGn',
    axis=1,
    subset=['1 month', '3 month', '12 month', '3 year', '10 year'],
    vmin=-0.5,
    vmax=0.5
).format(
    '{:.2f}',
    subset=pd.IndexSlice[:, df_autocorr.columns[:-1]]
)

# Create a new figure for the autocorrelation table
plt.figure(figsize=(14, 10))
plt.axis('off')  # Turn off axes

# Prepare data for the table
table_data = df_autocorr.round(2).values
table_cols = df_autocorr.columns.tolist()
table_rows = df_autocorr.index.tolist()

# Create the table with variable names as first column
# Add variable names as the first column in the data
table_data_with_names = np.column_stack([table_rows, table_data])
table_cols_with_names = ['Variable'] + table_cols

table = plt.table(cellText=table_data_with_names, 
                  colLabels=table_cols_with_names,
                  cellLoc='center',
                  loc='center',
                  bbox=[0, 0, 1, 1])

# Style the table to match the image
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Color code the cells based on values (green for positive, red for negative)
for i in range(len(table_rows)):
    for j in range(len(table_cols_with_names)):
        cell = table[(i+1, j)]  # +1 because row 0 is header
        if j == 0:  # Variable name column
            value = table_rows[i]  # This is a string
        else:
            value = table_data[i, j-1]  # j-1 because we added a column
        
        # Color coding for different columns
        if j == 0:  # First column (variable names) - grey out like headers
            cell.set_facecolor('#F0F0F0')  # Very light gray background
        elif j >= 1 and j <= 5:  # Autocorrelation columns (1 month, 3 month, 12 month, 3 year, 10 year)
            if isinstance(value, (int, float)) and value > 0:
                # Green gradient for positive values
                intensity = min(abs(value), 1.0)
                cell.set_facecolor((0.9 - 0.4*intensity, 1.0, 0.9 - 0.4*intensity))
            elif isinstance(value, (int, float)) and value < 0:
                # Red gradient for negative values
                intensity = min(abs(value), 1.0)
                cell.set_facecolor((1.0, 0.9 - 0.4*intensity, 0.9 - 0.4*intensity))
            else:
                cell.set_facecolor('white')
        elif j == 6:  # monthly mean column
            if isinstance(value, (int, float)) and value > 0:
                # Blue gradient for positive values (same as std)
                intensity = min(abs(value), 1.0)
                cell.set_facecolor((0.9 - 0.4*intensity, 0.9 - 0.4*intensity, 1.0))
            elif isinstance(value, (int, float)) and value < 0:
                # Red gradient for negative values
                intensity = min(abs(value), 1.0)
                cell.set_facecolor((1.0, 0.9 - 0.4*intensity, 0.9 - 0.4*intensity))
            else:
                cell.set_facecolor('white')
        elif j == 7:  # std column
            if isinstance(value, (int, float)):
                # Blue gradient for standard deviation values
                intensity = min(value / 1.5, 1.0)  # Normalize to max std of ~1.5
                cell.set_facecolor((0.9 - 0.4*intensity, 0.9 - 0.4*intensity, 1.0))
            else:
                cell.set_facecolor('white')
        else:
            cell.set_facecolor('white')
        
        # Make text bold for better readability
        cell.set_text_props(weight='bold')

# Style header row
for j in range(len(table_cols_with_names)):
    cell = table[(0, j)]
    cell.set_facecolor('#E6E6E6')  # Light gray background
    cell.set_text_props(weight='bold', size=12)

# Style row labels (first column)
for i in range(len(table_rows)):
    cell = table[(i+1, 0)]
    cell.set_facecolor('#F0F0F0')  # Very light gray background
    cell.set_text_props(weight='bold', size=11)

plt.title('Exhibit 4: Autocorrelations of Economic State Variables', fontsize=16, pad=30, weight='bold')

# Save to reports directory
reports_dir = Path(cfg['paths']['reports_dir']) / 'state variables'
reports_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(reports_dir / 'exhibit4_autocorrelations.png', dpi=300, bbox_inches='tight')
# plt.show(block=False)  # Commented out to prevent automatic plot display

# 4.4 Exhibit 5: Correlation heatmap
print("Generating Exhibit 5: Correlation heatmap")

# We will use the z-scored data that has been winsorized (no NaNs since we cut to common start date)
data_for_stats = df_winsorized

# Calculate the correlation matrix
corr_matrix = data_for_stats.corr()

paper_order = [
    'Copper',
    'Monetary policy',
    'Oil',
    'Yield curve',
    'Stock-bond correlation', # Use full name to match what's in our columns
    'Volatility',
    'Market'
]

ordered_cols = []
for name in paper_order:
    # Find the column that contains the partial name
    match = [col for col in corr_matrix.columns if name in col]
    if match:
        ordered_cols.append(match[0])

# If we couldn't find all columns, use the original order
if len(ordered_cols) < len(corr_matrix.columns):
    ordered_cols = corr_matrix.columns.tolist()

corr_matrix_ordered = corr_matrix.loc[ordered_cols, ordered_cols]

plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix_ordered,
    annot=True,          # Show the correlation values
    cmap='RdBu_r',       # Use Red-White-Blue (reversed) for positive=red, negative=blue
    center=0,            # Center the colormap at zero
    fmt='.2f',           # Format annotations to two decimal places
    linewidths=.5,
    cbar=True,           # Show color bar
    square=True          # Make cells square
)
plt.title('Exhibit 5: Cross-Correlation of Economic State Variables', fontsize=14, pad=20)
plt.xticks(rotation=45, ha='right') # Rotate labels for better readability
plt.yticks(rotation=0)
plt.tight_layout()

# Save to reports directory
reports_dir = Path(cfg['paths']['reports_dir']) / 'state variables'
reports_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(reports_dir / 'exhibit5_correlation_heatmap.png', dpi=300, bbox_inches='tight')
# plt.show(block=False)  # Commented out to prevent automatic plot display

print("\nAll 4 exhibits have been generated and saved to files.")
print("Exhibit 2: Raw economic state variables")
print("Exhibit 3: Transformed economic state variables (z-scored)")
print("Exhibit 4: Autocorrelation table")
print("Exhibit 5: Cross-correlation heatmap")
print(f"\nAll exhibits have been saved to: {reports_dir}")
# plt.show()  # Commented out to prevent automatic plot display