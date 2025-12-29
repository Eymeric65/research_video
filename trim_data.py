import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import numpy as np

# CONFIGURATION
INPUT_FILE = 'tracking_data_trimmed_save.csv'
OUTPUT_FILE = 'tracking_data_trimmed.csv'

# Load data
print(f"Loading {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
print(f"Loaded {len(df)} frames from {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Extract colors from column names
colors = []
for col in df.columns:
    if col.endswith('_x'):
        colors.append(col.replace('_x', ''))

print(f"Found colors: {', '.join(colors)}")

# Store excluded regions as list of (start, end) tuples
excluded_regions = []
current_mark = None  # Temp storage for marking start time

# Create figure with subplots
fig = plt.figure(figsize=(16, 4*len(colors) + 2))
gs = fig.add_gridspec(len(colors) + 1, 2, height_ratios=[*[1]*len(colors), 0.3], 
                      hspace=0.4, wspace=0.3, left=0.08, right=0.95, top=0.94, bottom=0.08)

axes = []
# Create first subplot
first_ax = fig.add_subplot(gs[0, 0])
axes.append([first_ax, fig.add_subplot(gs[0, 1], sharex=first_ax)])

# Create remaining subplots with shared x-axis
for i in range(1, len(colors)):
    axes.append([fig.add_subplot(gs[i, 0], sharex=first_ax), 
                 fig.add_subplot(gs[i, 1], sharex=first_ax)])

fig.suptitle('Tracking Data Editor - Mark regions to EXCLUDE', fontsize=14, fontweight='bold')

# Plot data
line_objects = []
excluded_spans = []

for i, color in enumerate(colors):
    x_col = f'{color}_x'
    y_col = f'{color}_y'
    
    # X position plot
    ax_x = axes[i][0]
    line_x, = ax_x.plot(df['time'], df[x_col], 'o-', markersize=2, color='blue')
    ax_x.set_ylabel(f'{color.capitalize()} X Position (px)', fontweight='bold')
    ax_x.set_xlabel('Time (s)')
    ax_x.grid(True, alpha=0.3)
    line_objects.append(line_x)
    
    # Y position plot
    ax_y = axes[i][1]
    line_y, = ax_y.plot(df['time'], df[y_col], 'o-', markersize=2, color='red')
    ax_y.set_ylabel(f'{color.capitalize()} Y Position (px)', fontweight='bold')
    ax_y.set_xlabel('Time (s)')
    ax_y.grid(True, alpha=0.3)
    line_objects.append(line_y)

# Add time slider
slider_ax = fig.add_subplot(gs[-1, :])
time_slider = Slider(slider_ax, 'Current Time', df['time'].min(), df['time'].max(), 
                     valinit=df['time'].min(), valstep=0.01)

# Add vertical line for current time
vlines = []
for i in range(len(colors)):
    vlines.append(axes[i][0].axvline(df['time'].min(), color='green', linewidth=2, linestyle='--', alpha=0.7))
    vlines.append(axes[i][1].axvline(df['time'].min(), color='green', linewidth=2, linestyle='--', alpha=0.7))

# Status text
status_text = fig.text(0.5, 0.97, 'Ready - Use slider to navigate, then mark regions to exclude', 
                       ha='center', fontsize=11, style='italic',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

def update_vlines(val):
    """Update vertical line position"""
    for vline in vlines:
        vline.set_xdata([val, val])
    fig.canvas.draw_idle()

def update_excluded_display():
    """Redraw excluded regions"""
    # Clear old spans
    for span_list in excluded_spans:
        for span in span_list:
            span.remove()
    excluded_spans.clear()
    
    # Draw new spans
    for start, end in excluded_regions:
        spans = []
        for i in range(len(colors)):
            span1 = axes[i][0].axvspan(start, end, color='red', alpha=0.3)
            span2 = axes[i][1].axvspan(start, end, color='red', alpha=0.3)
            spans.extend([span1, span2])
        excluded_spans.append(spans)
    
    fig.canvas.draw_idle()

def mark_start(event):
    """Mark start of exclusion region"""
    global current_mark
    current_time = time_slider.val
    current_mark = current_time
    status_text.set_text(f'Start marked at {current_time:.2f}s - Now click "Mark End" to complete exclusion')
    status_text.set_bbox(dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    fig.canvas.draw_idle()
    print(f"Start marked at {current_time:.2f}s")

def mark_end(event):
    """Mark end of exclusion region"""
    global current_mark
    if current_mark is None:
        status_text.set_text('ERROR: Click "Mark Start" first!')
        status_text.set_bbox(dict(boxstyle='round', facecolor='red', alpha=0.8))
        fig.canvas.draw_idle()
        return
    
    current_time = time_slider.val
    start = min(current_mark, current_time)
    end = max(current_mark, current_time)
    
    excluded_regions.append((start, end))
    update_excluded_display()
    
    frames_excluded = len(df[(df['time'] >= start) & (df['time'] <= end)])
    status_text.set_text(f'Excluded {start:.2f}s to {end:.2f}s ({frames_excluded} frames) - Total exclusions: {len(excluded_regions)}')
    status_text.set_bbox(dict(boxstyle='round', facecolor='orange', alpha=0.8))
    current_mark = None
    fig.canvas.draw_idle()
    print(f"Excluded region: {start:.2f}s to {end:.2f}s ({frames_excluded} frames)")

def clear_last(event):
    """Remove last exclusion"""
    if excluded_regions:
        removed = excluded_regions.pop()
        update_excluded_display()
        status_text.set_text(f'Removed last exclusion ({removed[0]:.2f}s to {removed[1]:.2f}s) - Remaining: {len(excluded_regions)}')
        status_text.set_bbox(dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        fig.canvas.draw_idle()
        print(f"Removed exclusion: {removed[0]:.2f}s to {removed[1]:.2f}s")
    else:
        status_text.set_text('No exclusions to remove')
        fig.canvas.draw_idle()

def clear_all(event):
    """Clear all exclusions"""
    global current_mark
    excluded_regions.clear()
    current_mark = None
    update_excluded_display()
    status_text.set_text('All exclusions cleared')
    status_text.set_bbox(dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    fig.canvas.draw_idle()
    print("All exclusions cleared")

def save_data(event):
    """Save trimmed data"""
    if not excluded_regions:
        status_text.set_text('No exclusions marked - nothing to save')
        status_text.set_bbox(dict(boxstyle='round', facecolor='yellow', alpha=0.8))
        fig.canvas.draw_idle()
        print("No exclusions marked")
        return
    
    # Create mask for rows to keep
    keep_mask = pd.Series([True] * len(df))
    for start, end in excluded_regions:
        keep_mask &= ~((df['time'] >= start) & (df['time'] <= end))
    
    trimmed_df = df[keep_mask].copy()
    trimmed_df.to_csv(OUTPUT_FILE, index=False)
    
    status_text.set_text(f'✓ SAVED! {len(trimmed_df)}/{len(df)} frames kept ({len(excluded_regions)} regions excluded)')
    status_text.set_bbox(dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    fig.canvas.draw_idle()
    
    print(f"\n{'='*60}")
    print(f"✓ Saved to {OUTPUT_FILE}")
    print(f"  Original frames: {len(df)}")
    print(f"  Excluded regions: {len(excluded_regions)}")
    print(f"  Frames kept: {len(trimmed_df)}")
    print(f"  Frames removed: {len(df) - len(trimmed_df)}")
    print(f"{'='*60}")

# Create buttons
button_height = 0.04
button_width = 0.12
button_y = 0.01

btn_start_ax = plt.axes([0.15, button_y, button_width, button_height])
btn_end_ax = plt.axes([0.28, button_y, button_width, button_height])
btn_clear_last_ax = plt.axes([0.45, button_y, button_width, button_height])
btn_clear_all_ax = plt.axes([0.58, button_y, button_width, button_height])
btn_save_ax = plt.axes([0.75, button_y, button_width, button_height])

btn_start = Button(btn_start_ax, 'Mark Start', color='lightblue')
btn_end = Button(btn_end_ax, 'Mark End', color='lightcoral')
btn_clear_last = Button(btn_clear_last_ax, 'Undo Last', color='lightyellow')
btn_clear_all = Button(btn_clear_all_ax, 'Clear All', color='lightgray')
btn_save = Button(btn_save_ax, 'Save Data', color='lightgreen')

btn_start.on_clicked(mark_start)
btn_end.on_clicked(mark_end)
btn_clear_last.on_clicked(clear_last)
btn_clear_all.on_clicked(clear_all)
btn_save.on_clicked(save_data)

time_slider.on_changed(update_vlines)

print("\n" + "="*60)
print("INSTRUCTIONS:")
print("1. Use the time slider to navigate through your data")
print("2. Click 'Mark Start' at the beginning of a region to EXCLUDE")
print("3. Move slider to end of region and click 'Mark End'")
print("4. Repeat for all regions you want to remove")
print("5. Use 'Undo Last' or 'Clear All' if you make mistakes")
print("6. Click 'Save Data' when done (red regions will be removed)")
print("="*60)

plt.show()
