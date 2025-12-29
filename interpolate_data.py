import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# CONFIGURATION
INPUT_FILE = 'tracking_data_trimmed_save.csv'
OUTPUT_FILE = 'tracking_data_interpolated.csv'
MAX_GAP_SIZE = 60  # Maximum gap size (in frames) to interpolate

print("="*60)
print("Data Interpolation Script")
print("="*60)

# Load trimmed data
print(f"\nLoading {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
print(f"  Total frames: {len(df)}")
print(f"  Time range: {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Extract color columns
colors = []
for col in df.columns:
    if col.endswith('_x'):
        colors.append(col.replace('_x', ''))
print(f"  Detected colors: {', '.join(colors)}")

# Analyze gaps before interpolation
print("\n" + "-"*60)
print("Gap Analysis Before Interpolation")
print("-"*60)

gap_info = {}
for color in colors:
    x_col = f'{color}_x'
    y_col = f'{color}_y'
    
    x_missing = df[x_col].isna().sum()
    y_missing = df[y_col].isna().sum()
    
    gap_info[color] = {
        'x_before': x_missing,
        'y_before': y_missing
    }
    
    print(f"\n  {color.capitalize()}:")
    print(f"    X: {x_missing} missing values")
    print(f"    Y: {y_missing} missing values")

# Interpolate gaps
print("\n" + "-"*60)
print(f"Interpolating gaps (max gap size: {MAX_GAP_SIZE} frames)")
print("-"*60)

df_interpolated = df.copy()

for color in colors:
    x_col = f'{color}_x'
    y_col = f'{color}_y'
    
    # Mark which values were interpolated (for visualization)
    x_was_nan = df[x_col].isna()
    y_was_nan = df[y_col].isna()
    
    # Interpolate
    df_interpolated[x_col] = df[x_col].interpolate(
        method='linear', 
        limit=MAX_GAP_SIZE, 
        limit_area='inside'
    )
    df_interpolated[y_col] = df[y_col].interpolate(
        method='linear', 
        limit=MAX_GAP_SIZE, 
        limit_area='inside'
    )
    
    # Store interpolation markers
    df_interpolated[f'{color}_x_interpolated'] = x_was_nan & df_interpolated[x_col].notna()
    df_interpolated[f'{color}_y_interpolated'] = y_was_nan & df_interpolated[y_col].notna()
    
    x_after = df_interpolated[x_col].isna().sum()
    y_after = df_interpolated[y_col].isna().sum()
    
    x_filled = gap_info[color]['x_before'] - x_after
    y_filled = gap_info[color]['y_before'] - y_after
    
    print(f"\n  {color.capitalize()}:")
    print(f"    X: Filled {x_filled}/{gap_info[color]['x_before']} gaps, {x_after} remain")
    print(f"    Y: Filled {y_filled}/{gap_info[color]['y_before']} gaps, {y_after} remain")

# Save interpolated data (without marker columns)
output_df = df_interpolated[[col for col in df_interpolated.columns if not col.endswith('_interpolated')]]
output_df.to_csv(OUTPUT_FILE, index=False)
print(f"\n✓ Saved to {OUTPUT_FILE}")

# Visualize results
print("\n" + "-"*60)
print("Generating visualization...")
print("-"*60)

fig, axes = plt.subplots(len(colors), 2, figsize=(16, 4*len(colors)))
fig.suptitle('Interpolation Results - Blue dots show interpolated values', fontsize=14, fontweight='bold')

if len(colors) == 1:
    axes = axes.reshape(1, -1)

for i, color in enumerate(colors):
    x_col = f'{color}_x'
    y_col = f'{color}_y'
    
    # X position plot
    ax_x = axes[i, 0]
    # Original data
    ax_x.plot(df['time'], df[x_col], 'o-', markersize=3, color='gray', alpha=0.6, label='Original')
    # Interpolated points
    interp_mask_x = df_interpolated[f'{color}_x_interpolated']
    ax_x.plot(df_interpolated.loc[interp_mask_x, 'time'], 
              df_interpolated.loc[interp_mask_x, x_col], 
              'o', markersize=5, color='blue', label='Interpolated')
    ax_x.set_ylabel(f'{color.capitalize()} X Position (px)', fontweight='bold')
    ax_x.set_xlabel('Time (s)')
    ax_x.grid(True, alpha=0.3)
    ax_x.legend()
    ax_x.set_title(f'{interp_mask_x.sum()} values interpolated')
    
    # Y position plot
    ax_y = axes[i, 1]
    # Original data
    ax_y.plot(df['time'], df[y_col], 'o-', markersize=3, color='gray', alpha=0.6, label='Original')
    # Interpolated points
    interp_mask_y = df_interpolated[f'{color}_y_interpolated']
    ax_y.plot(df_interpolated.loc[interp_mask_y, 'time'], 
              df_interpolated.loc[interp_mask_y, y_col], 
              'o', markersize=5, color='blue', label='Interpolated')
    ax_y.set_ylabel(f'{color.capitalize()} Y Position (px)', fontweight='bold')
    ax_y.set_xlabel('Time (s)')
    ax_y.grid(True, alpha=0.3)
    ax_y.legend()
    ax_y.set_title(f'{interp_mask_y.sum()} values interpolated')

plt.tight_layout()
print("✓ Showing visualization...")
plt.show()

# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Total frames: {len(df_interpolated)}")
print(f"Frames with complete data: {df_interpolated[list(df.columns)].notna().all(axis=1).sum()}")
print(f"Frames with remaining gaps: {df_interpolated[list(df.columns)].isna().any(axis=1).sum()}")
print("="*60)
