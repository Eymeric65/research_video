import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# CONFIGURATION
INPUT_FILE = 'pendulum_angles.csv'
OUTPUT_FILE = 'pendulum_angular_kinematics.csv'

# Savitzky-Golay filter parameters
WINDOW_LENGTH = 11  # Must be odd, increase for more smoothing
POLY_ORDER = 3      # Polynomial order (3 is good for most cases)

# Time gap threshold to detect batch boundaries (in seconds)
GAP_THRESHOLD = 0.5  # Flag gaps larger than this

print("="*60)
print("Angular Kinematics Calculation")
print("(Angle → Angular Velocity → Angular Acceleration)")
print("="*60)

# Load data
print(f"\nLoading {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
print(f"  Total frames: {len(df)}")
print(f"  Time range: {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Detect time gaps (batch boundaries)
print("\n" + "-"*60)
print("Analyzing time series continuity...")
print("-"*60)

dt = np.diff(df['time'])
median_dt = np.median(dt)
gaps = np.where(dt > GAP_THRESHOLD)[0]

print(f"  Median time step: {median_dt*1000:.2f} ms")
print(f"  Detected {len(gaps)} large time gaps (>{GAP_THRESHOLD}s)")
if len(gaps) > 0:
    print(f"  Gap locations (frame indices): {gaps + 1}")
    for gap_idx in gaps:
        gap_size = dt[gap_idx]
        print(f"    Frame {gap_idx} → {gap_idx+1}: {gap_size:.3f}s gap")

# Create segments (continuous data between gaps)
segment_boundaries = [0] + [g + 1 for g in gaps] + [len(df)]
segments = [(segment_boundaries[i], segment_boundaries[i+1]) 
            for i in range(len(segment_boundaries)-1)]
print(f"\n  Data divided into {len(segments)} continuous segments")
for i, (start, end) in enumerate(segments):
    print(f"    Segment {i+1}: frames {start}-{end-1} ({end-start} frames, "
          f"{df.loc[start, 'time']:.2f}s to {df.loc[end-1, 'time']:.2f}s)")

# Initialize output dataframe
df_out = df.copy()

# Calculate angular derivatives
print("\n" + "-"*60)
print("Calculating angular velocities and accelerations...")
print("  Method: Savitzky-Golay filter differentiation")
print(f"  Window length: {WINDOW_LENGTH} frames")
print(f"  Polynomial order: {POLY_ORDER}")
print("-"*60)

angles = ['theta1', 'theta2']
angle_names = ['Link 1 (Cyan→Yellow)', 'Link 2 (Yellow→Red)']

for angle_name, display_name in zip(angles, angle_names):
    print(f"\n  Processing {display_name}...")
    
    # Work with radians for physical correctness
    angle_col = f'{angle_name}_rad'
    
    # Initialize arrays with NaN
    theta_unwrapped = np.full(len(df), np.nan)  # Unwrapped angle
    omega = np.full(len(df), np.nan)  # Angular velocity (rad/s)
    alpha = np.full(len(df), np.nan)  # Angular acceleration (rad/s²)
    
    # Process each segment independently
    for seg_idx, (start, end) in enumerate(segments):
        seg_length = end - start
        
        # Get segment data
        t_seg = df.loc[start:end-1, 'time'].values
        theta_seg = df.loc[start:end-1, angle_col].values
        
        # Check for NaN values
        valid_mask = ~np.isnan(theta_seg)
        if valid_mask.sum() < 2:
            print(f"    Segment {seg_idx+1}: Insufficient valid data, skipping")
            continue
        
        # UNWRAP angles to handle 2π discontinuities
        theta_seg_unwrapped = np.unwrap(theta_seg)
        theta_unwrapped[start:end] = theta_seg_unwrapped
        
        n_wraps = int(np.abs(theta_seg_unwrapped[-1] - theta_seg[0]) / (2*np.pi))
        if n_wraps > 0:
            print(f"    Segment {seg_idx+1}: Unwrapped {n_wraps} angle wrap(s)")
        
        # Skip segments too short for the filter
        if seg_length < WINDOW_LENGTH:
            print(f"    Segment {seg_idx+1}: Too short ({seg_length} frames), using simple finite differences")
            
            # Simple finite differences on unwrapped angles
            omega_seg = np.gradient(theta_seg_unwrapped, t_seg, edge_order=2)
            alpha_seg = np.gradient(omega_seg, t_seg, edge_order=2)
            
            omega[start:end] = omega_seg
            alpha[start:end] = alpha_seg
            
        else:
            print(f"    Segment {seg_idx+1}: {seg_length} frames, using Savitzky-Golay filter")
            
            n_valid = valid_mask.sum()
            
            if n_valid < WINDOW_LENGTH:
                print(f"      Warning: Only {n_valid} valid points, using simple differences")
                omega_seg = np.gradient(theta_seg_unwrapped, t_seg, edge_order=2)
                alpha_seg = np.gradient(omega_seg, t_seg, edge_order=2)
            else:
                # Angular velocity: First derivative using Savitzky-Golay on unwrapped angles
                dt_seg = np.median(np.diff(t_seg))
                
                omega_seg = savgol_filter(theta_seg_unwrapped, WINDOW_LENGTH, POLY_ORDER, 
                                          deriv=1, delta=dt_seg)
                
                # Angular acceleration: Second derivative using Savitzky-Golay
                alpha_seg = savgol_filter(theta_seg_unwrapped, WINDOW_LENGTH, POLY_ORDER, 
                                          deriv=2, delta=dt_seg)
            
            omega[start:end] = omega_seg
            alpha[start:end] = alpha_seg
    
    # Add to output dataframe (both rad/s and deg/s)
    df_out[f'{angle_name}_unwrapped_rad'] = theta_unwrapped
    df_out[f'{angle_name}_unwrapped_deg'] = np.degrees(theta_unwrapped)
    df_out[f'{angle_name}_omega_rad'] = omega
    df_out[f'{angle_name}_omega_deg'] = np.degrees(omega)
    df_out[f'{angle_name}_alpha_rad'] = alpha
    df_out[f'{angle_name}_alpha_deg'] = np.degrees(alpha)
    
    # Statistics
    valid_omega = ~np.isnan(omega)
    valid_alpha = ~np.isnan(alpha)
    print(f"    Angular velocity: {valid_omega.sum()}/{len(df)} frames calculated")
    print(f"      Range: {np.nanmin(omega):.2f} to {np.nanmax(omega):.2f} rad/s")
    print(f"             ({np.nanmin(np.degrees(omega)):.1f}° to {np.nanmax(np.degrees(omega)):.1f}°/s)")
    print(f"    Angular acceleration: {valid_alpha.sum()}/{len(df)} frames calculated")
    print(f"      Range: {np.nanmin(alpha):.2f} to {np.nanmax(alpha):.2f} rad/s²")
    print(f"             ({np.nanmin(np.degrees(alpha)):.1f}° to {np.nanmax(np.degrees(alpha)):.1f}°/s²)")

# Save results
print("\n" + "-"*60)
print("Saving results...")
print("-"*60)
df_out.to_csv(OUTPUT_FILE, index=False)
print(f"✓ Saved to {OUTPUT_FILE}")

# Visualization
print("\n" + "-"*60)
print("Generating visualization...")
print("-"*60)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Angular Kinematics: Angle, Angular Velocity, and Angular Acceleration', 
             fontsize=14, fontweight='bold')

for i, (angle_name, display_name) in enumerate(zip(angles, angle_names)):
    # Angle
    ax_angle = axes[i, 0]
    ax_angle.plot(df_out['time'], df_out[f'{angle_name}_deg'], 
                  linewidth=1.5, alpha=0.8, color='blue')
    ax_angle.axhline(y=0, color='red', linestyle='--', alpha=0.3, label='Vertical')
    ax_angle.set_ylabel('Angle (degrees)', fontweight='bold')
    ax_angle.set_xlabel('Time (s)')
    ax_angle.set_title(f'{display_name} - Angle')
    ax_angle.legend()
    ax_angle.grid(True, alpha=0.3)
    
    # Mark gaps
    for gap_idx in gaps:
        ax_angle.axvline(df.loc[gap_idx, 'time'], color='red', linestyle='--', alpha=0.3)
    
    # Angular Velocity
    ax_omega = axes[i, 1]
    ax_omega.plot(df_out['time'], df_out[f'{angle_name}_omega_deg'], 
                  linewidth=1.5, alpha=0.8, color='green')
    ax_omega.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax_omega.set_ylabel('Angular Velocity (°/s)', fontweight='bold')
    ax_omega.set_xlabel('Time (s)')
    ax_omega.set_title(f'{display_name} - Angular Velocity')
    ax_omega.grid(True, alpha=0.3)
    
    # Mark gaps
    for gap_idx in gaps:
        ax_omega.axvline(df.loc[gap_idx, 'time'], color='red', linestyle='--', alpha=0.3)
    
    # Angular Acceleration
    ax_alpha = axes[i, 2]
    ax_alpha.plot(df_out['time'], df_out[f'{angle_name}_alpha_deg'], 
                  linewidth=1.5, alpha=0.8, color='orange')
    ax_alpha.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax_alpha.set_ylabel('Angular Acceleration (°/s²)', fontweight='bold')
    ax_alpha.set_xlabel('Time (s)')
    ax_alpha.set_title(f'{display_name} - Angular Acceleration')
    ax_alpha.grid(True, alpha=0.3)
    
    # Mark gaps
    for gap_idx in gaps:
        ax_alpha.axvline(df.loc[gap_idx, 'time'], color='red', linestyle='--', alpha=0.3)

plt.tight_layout()
print("✓ Showing visualization...")
plt.show()

# Phase space plots
fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
fig2.suptitle('Phase Space Diagrams', fontsize=14, fontweight='bold')

for i, (angle_name, display_name) in enumerate(zip(angles, angle_names)):
    ax = axes2[i]
    scatter = ax.scatter(df_out[f'{angle_name}_deg'], df_out[f'{angle_name}_omega_deg'],
                        c=df_out['time'], cmap='viridis', s=10, alpha=0.6)
    ax.set_xlabel(f'Angle (degrees)', fontweight='bold')
    ax.set_ylabel(f'Angular Velocity (°/s)', fontweight='bold')
    ax.set_title(f'{display_name}', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.3)
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Time (s)', fontweight='bold')

plt.tight_layout()
print("✓ Showing phase space plots...")
plt.show()

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Processed 2 angles across {len(segments)} continuous segments")
print(f"\nOutput columns per angle:")
print(f"  - theta_rad/deg: Angle (rad/degrees)")
print(f"  - omega_rad/deg: Angular velocity (rad/s or °/s)")
print(f"  - alpha_rad/deg: Angular acceleration (rad/s² or °/s²)")
print("\nNote: Red dashed lines in plots indicate time gaps between segments")
print("="*60)
