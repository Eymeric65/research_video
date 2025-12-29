import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.patches import Circle
import matplotlib.lines as mlines

# CONFIGURATION
INPUT_FILE = 'pendulum_angular_kinematics.csv'

# Pendulum link lengths (in pixels) - adjust based on your video
L1 = 200  # Length of first link (cyan to yellow)
L2 = 200  # Length of second link (yellow to red)

print("="*60)
print("Double Pendulum Visualization")
print("="*60)

# Load data
print(f"\nLoading {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
df = df.dropna()  # Remove any NaN values
print(f"  Total frames: {len(df)}")
print(f"  Time range: {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Extract angles (using wrapped angles for display)
time = df['time'].values
theta1 = df['theta1_rad'].values
theta2 = df['theta2_rad'].values
omega1 = df['theta1_omega_rad'].values
omega2 = df['theta2_omega_rad'].values

# Convert angles to Cartesian coordinates
# Anchor point (pivot)
x0, y0 = 0, 0

# First joint (yellow marker - end of link 1)
x1 = x0 + L1 * np.sin(theta1)
y1 = y0 + L1 * -np.cos(theta1)

# Second joint (red marker - end of link 2)
x2 = x1 + L2 * np.sin(theta2)
y2 = y1 + L2 * -np.cos(theta2)

print("\nGenerating visualization...")

# Create figure
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.3, wspace=0.3,
                      left=0.08, right=0.95, top=0.94, bottom=0.08)

# Main pendulum plot
ax_pendulum = fig.add_subplot(gs[0, :])
ax_pendulum.set_xlim(-1.2*(L1+L2), 1.2*(L1+L2))
ax_pendulum.set_ylim(-1.2*(L1+L2), 1.2*(L1+L2))
ax_pendulum.set_aspect('equal')
ax_pendulum.grid(True, alpha=0.3)
ax_pendulum.set_xlabel('X Position', fontweight='bold')
ax_pendulum.set_ylabel('Y Position', fontweight='bold')
ax_pendulum.set_title('Double Pendulum Reconstruction', fontsize=14, fontweight='bold')

# Draw trajectory traces (faint)
ax_pendulum.plot(x1, y1, 'y-', alpha=0.1, linewidth=0.5, label='Link 1 trace')
ax_pendulum.plot(x2, y2, 'r-', alpha=0.1, linewidth=0.5, label='Link 2 trace')

# Initial pendulum elements
# Pivot point
pivot = Circle((x0, y0), 8, color='black', zorder=5)
ax_pendulum.add_patch(pivot)

# Links
link1, = ax_pendulum.plot([x0, x1[0]], [y0, y1[0]], 'o-', linewidth=4, 
                          markersize=12, color='cyan', label='Link 1 (Cyan→Yellow)')
link2, = ax_pendulum.plot([x1[0], x2[0]], [y1[0], y2[0]], 'o-', linewidth=4, 
                          markersize=12, color='yellow', label='Link 2 (Yellow→Red)')

# Joint markers
joint1 = Circle((x1[0], y1[0]), 10, color='yellow', zorder=5)
joint2 = Circle((x2[0], y2[0]), 10, color='red', zorder=5)
ax_pendulum.add_patch(joint1)
ax_pendulum.add_patch(joint2)

# Vertical reference line
ax_pendulum.axvline(x=0, color='gray', linestyle='--', alpha=0.3, linewidth=1)

ax_pendulum.legend(loc='upper right')

# Info text
info_text = ax_pendulum.text(0.02, 0.98, '', transform=ax_pendulum.transAxes,
                             verticalalignment='top', fontsize=10,
                             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# Angle plots
ax_angle1 = fig.add_subplot(gs[1, 0])
ax_angle1.plot(time, np.degrees(theta1), 'b-', linewidth=1, alpha=0.7)
ax_angle1.set_ylabel('Theta1 (degrees)', fontweight='bold')
ax_angle1.set_xlabel('Time (s)')
ax_angle1.set_title('Link 1 Angle')
ax_angle1.grid(True, alpha=0.3)
line_angle1 = ax_angle1.axvline(time[0], color='red', linewidth=2)

ax_angle2 = fig.add_subplot(gs[1, 1])
ax_angle2.plot(time, np.degrees(theta2), 'g-', linewidth=1, alpha=0.7)
ax_angle2.set_ylabel('Theta2 (degrees)', fontweight='bold')
ax_angle2.set_xlabel('Time (s)')
ax_angle2.set_title('Link 2 Angle')
ax_angle2.grid(True, alpha=0.3)
line_angle2 = ax_angle2.axvline(time[0], color='red', linewidth=2)

# Add slider
slider_ax = plt.axes([0.15, 0.02, 0.7, 0.02])
time_slider = Slider(slider_ax, 'Time', time.min(), time.max(), 
                     valinit=time[0], valstep=time[1]-time[0])

def update(val):
    """Update pendulum visualization based on slider"""
    current_time = time_slider.val
    
    # Find closest frame
    idx = np.argmin(np.abs(time - current_time))
    
    # Update pendulum links
    link1.set_data([x0, x1[idx]], [y0, y1[idx]])
    link2.set_data([x1[idx], x2[idx]], [y1[idx], y2[idx]])
    
    # Update joint positions
    joint1.center = (x1[idx], y1[idx])
    joint2.center = (x2[idx], y2[idx])
    
    # Update info text
    info_text.set_text(
        f'Time: {current_time:.3f}s (Frame {idx}/{len(time)-1})\n'
        f'Theta1: {np.degrees(theta1[idx]):+.1f}° | Omega1: {np.degrees(omega1[idx]):+.1f}°/s\n'
        f'Theta2: {np.degrees(theta2[idx]):+.1f}° | Omega2: {np.degrees(omega2[idx]):+.1f}°/s\n'
        f'Joint 1: ({x1[idx]:.0f}, {y1[idx]:.0f})\n'
        f'Joint 2: ({x2[idx]:.0f}, {y2[idx]:.0f})'
    )
    
    # Update angle plot markers
    line_angle1.set_xdata([current_time, current_time])
    line_angle2.set_xdata([current_time, current_time])
    
    fig.canvas.draw_idle()

time_slider.on_changed(update)

# Initialize display
update(time[0])

print("\n" + "="*60)
print("INSTRUCTIONS:")
print("  - Use the slider to navigate through time")
print("  - The pendulum shows the reconstructed configuration")
print("  - Cyan: Pivot → Yellow joint (Link 1)")
print("  - Yellow: Yellow → Red joint (Link 2)")
print("  - Faint traces show the full trajectory")
print("="*60)

plt.show()
