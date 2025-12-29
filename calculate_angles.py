import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# CONFIGURATION
INPUT_FILE = 'tracking_data_interpolated.csv'
OUTPUT_FILE = 'pendulum_angles.csv'

print("="*60)
print("Double Pendulum Angle Calculation")
print("="*60)

# Load interpolated data
print(f"\nLoading {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
print(f"  Total frames: {len(df)}")
print(f"  Time range: {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Calculate angles
print("\n" + "-"*60)
print("Calculating angles from vertical (downward)")
print("  Link 1: Cyan → Yellow")
print("  Link 2: Yellow → Red")
print("-"*60)

# First link: cyan to yellow (relative to vertical downward)
dx1 = df['yellow_x'] - df['cyan_x']
dy1 = df['yellow_y'] - df['cyan_y']  # Positive y is downward in image coordinates
theta1 = np.arctan2(dx1, dy1)  # Angle from vertical (radians)
theta1_deg = np.degrees(theta1)

# Second link: yellow to red (relative to vertical downward)
dx2 = df['red_x'] - df['yellow_x']
dy2 = df['red_y'] - df['yellow_y']
theta2 = np.arctan2(dx2, dy2)  # Angle from vertical (radians)
theta2_deg = np.degrees(theta2)

# Create output dataframe
df_angles = pd.DataFrame({
    'time': df['time'],
    'theta1_rad': theta1,
    'theta1_deg': theta1_deg,
    'theta2_rad': theta2,
    'theta2_deg': theta2_deg,
    # Also include positions for reference
    'cyan_x': df['cyan_x'],
    'cyan_y': df['cyan_y'],
    'yellow_x': df['yellow_x'],
    'yellow_y': df['yellow_y'],
    'red_x': df['red_x'],
    'red_y': df['red_y']
})

# Statistics
valid_frames = df_angles[['theta1_rad', 'theta2_rad']].notna().all(axis=1).sum()
print(f"\n✓ Calculated angles for {valid_frames}/{len(df)} frames")
print(f"\nAngle Statistics:")
print(f"  Theta1 (Link 1):")
print(f"    Range: {theta1_deg.min():.1f}° to {theta1_deg.max():.1f}°")
print(f"    Mean: {theta1_deg.mean():.1f}°")
print(f"  Theta2 (Link 2):")
print(f"    Range: {theta2_deg.min():.1f}° to {theta2_deg.max():.1f}°")
print(f"    Mean: {theta2_deg.mean():.1f}°")

# Save data
df_angles.to_csv(OUTPUT_FILE, index=False)
print(f"\n✓ Saved to {OUTPUT_FILE}")

# Visualize results
print("\n" + "-"*60)
print("Generating visualization...")
print("-"*60)

fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle('Double Pendulum Angles (relative to vertical downward)', fontsize=14, fontweight='bold')

# Theta1 (degrees)
axes[0].plot(df_angles['time'], df_angles['theta1_deg'], 'o-', markersize=2, color='blue', linewidth=1)
axes[0].set_ylabel('Theta1 (degrees)', fontweight='bold')
axes[0].set_xlabel('Time (s)')
axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.3, label='Vertical')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[0].set_title('Link 1 Angle (Cyan → Yellow)')

# Theta2 (degrees)
axes[1].plot(df_angles['time'], df_angles['theta2_deg'], 'o-', markersize=2, color='green', linewidth=1)
axes[1].set_ylabel('Theta2 (degrees)', fontweight='bold')
axes[1].set_xlabel('Time (s)')
axes[1].axhline(y=0, color='red', linestyle='--', alpha=0.3, label='Vertical')
axes[1].grid(True, alpha=0.3)
axes[1].legend()
axes[1].set_title('Link 2 Angle (Yellow → Red)')

# Both angles together
axes[2].plot(df_angles['time'], df_angles['theta1_deg'], 'o-', markersize=2, color='blue', linewidth=1, label='Theta1 (Link 1)', alpha=0.7)
axes[2].plot(df_angles['time'], df_angles['theta2_deg'], 'o-', markersize=2, color='green', linewidth=1, label='Theta2 (Link 2)', alpha=0.7)
axes[2].set_ylabel('Angle (degrees)', fontweight='bold')
axes[2].set_xlabel('Time (s)')
axes[2].axhline(y=0, color='red', linestyle='--', alpha=0.3, label='Vertical')
axes[2].grid(True, alpha=0.3)
axes[2].legend()
axes[2].set_title('Both Angles')

plt.tight_layout()
print("✓ Showing visualization...")
plt.show()

# Phase space plot
fig2, ax = plt.subplots(1, 1, figsize=(10, 8))
scatter = ax.scatter(df_angles['theta1_deg'], df_angles['theta2_deg'], 
                     c=df_angles['time'], cmap='viridis', s=10, alpha=0.6)
ax.set_xlabel('Theta1 (degrees) - Link 1', fontweight='bold')
ax.set_ylabel('Theta2 (degrees) - Link 2', fontweight='bold')
ax.set_title('Phase Space: Theta1 vs Theta2', fontweight='bold', fontsize=14)
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
ax.axvline(x=0, color='red', linestyle='--', alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Time (s)', fontweight='bold')
plt.tight_layout()
print("✓ Showing phase space plot...")
plt.show()

print("\n" + "="*60)
print("NOTES:")
print("  - Angles are measured from vertical (downward)")
print("  - Positive angle = clockwise rotation from vertical")
print("  - Negative angle = counter-clockwise rotation from vertical")
print("  - 0° = perfectly vertical downward")
print("="*60)
