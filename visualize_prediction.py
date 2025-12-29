import numpy as np
import pandas as pd
import pickle
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import xlsindy
import sympy as sp

video_path = 'DSC_0500.MOV'  # You'll need to update this to your actual video path
# Load the regression solution
print("Loading regression solution...")
with open('regression_solution.pkl', 'rb') as f:
    saved_data = pickle.load(f)

solution = saved_data['solution']
lagrange_catalog = saved_data['lagrange_catalog']
friction_catalog = saved_data['friction_catalog']
num_coordinates = saved_data['num_coordinates']

print(f"✓ Loaded solution with {len(saved_data['catalog_labels'])} catalog terms")
print(f"  Non-zero terms: {len(saved_data['final_equation'])}")

# Recreate the catalog structure
time_sym = sp.symbols("t")
symbols_matrix = xlsindy.symbolic_util.generate_symbolic_matrix(num_coordinates, time_sym)

friction_function = np.array([[symbols_matrix[2, x] for x in range(num_coordinates)]])
friction_catalog_flat = friction_function.flatten()
expand_matrix = np.ones((len(friction_catalog_flat), num_coordinates), dtype=int)

catalog_repartition = xlsindy.catalog.CatalogRepartition([
    xlsindy.catalog_base.ExternalForces([[1], [2]], symbols_matrix),
    xlsindy.catalog_base.Lagrange(lagrange_catalog, symbols_matrix, time_sym),
    xlsindy.catalog_base.Classical(friction_catalog_flat, expand_matrix),
])

# Generate the acceleration function
model_acceleration_func, valid_model = xlsindy.dynamics_modeling.generate_acceleration_function(
    solution, 
    catalog_repartition,
    symbols_matrix,
    time_sym,
    lambdify_module="numpy",
)

if not valid_model:
    raise ValueError("Failed to generate valid model from saved solution")

print("✓ Acceleration function generated successfully")

# Create zero force function
def zero_force_function(t):
    if np.isscalar(t):
        return np.zeros(2)
    else:
        return np.zeros((len(t), 2))

# Load experimental data
print("\nLoading experimental data...")
df = pd.read_csv('pendulum_angular_kinematics.csv')
df = df.dropna()

exp_time = df['time'].values
exp_theta1 = df['theta1_rad'].values
exp_theta2 = df['theta2_rad'].values
exp_omega1 = df['theta1_omega_rad'].values
exp_omega2 = df['theta2_omega_rad'].values
exp_alpha1 = df['theta1_alpha_rad'].values
exp_alpha2 = df['theta2_alpha_rad'].values

print(f"✓ Loaded {len(df)} data points")

# Load video
print("\nLoading video...")

# For now, I'll assume you have a video file - update the path below

video_cap = cv2.VideoCapture(video_path)

# Get video properties
if video_cap and video_cap.isOpened():
    fps = video_cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / fps
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {video_duration:.2f}s")
else:
    print("  Running without video")
    video_cap = None

# Physical parameters (from compare_exp.py)
link1_length = 0.05
link2_length = 0.05


def find_low_accel_index(target_time):
    """Find the nearest low-acceleration index to the target time"""
    clicked_idx = np.argmin(np.abs(exp_time - target_time))
    
    # Find indices where both accelerations are small
    null_accel_mask = (np.abs(exp_alpha1) < 10) & (np.abs(exp_alpha2) < 10)
    
    if np.any(null_accel_mask):
        valid_indices = np.where(null_accel_mask)[0]
        distances = np.abs(valid_indices - clicked_idx)
        nearest_valid = valid_indices[np.argmin(distances)]
        idx = nearest_valid
        print(f"  Clicked at t={exp_time[clicked_idx]:.3f}s")
        print(f"  Offset to low-accel point: t={exp_time[idx]:.3f}s")
        print(f"    α1={exp_alpha1[idx]:.2f} rad/s², α2={exp_alpha2[idx]:.2f} rad/s²")
    else:
        idx = clicked_idx
        print(f"  Using clicked point (no low-accel found)")
    
    return idx


def generate_prediction(start_time, duration=1.0):
    """Generate prediction from start_time for specified duration"""
    idx = find_low_accel_index(start_time)
    t0 = exp_time[idx]
    
    theta_init = np.array([exp_theta1[idx], exp_theta2[idx]])
    omega_init = np.array([exp_omega1[idx], exp_omega2[idx]])
    
    print(f"  θ1={np.degrees(theta_init[0]):.1f}°, θ2={np.degrees(theta_init[1]):.1f}°")
    print(f"  ω1={np.degrees(omega_init[0]):.1f}°/s, ω2={np.degrees(omega_init[1]):.1f}°/s")
    
    model_dynamics_system = xlsindy.dynamics_modeling.dynamics_function(
        model_acceleration_func, 
        zero_force_function
    )
    
    initial_conditions = np.column_stack([theta_init, omega_init])
    
    pred_time_array, phase_values = xlsindy.dynamics_modeling.run_rk45_integration(
        model_dynamics_system, 
        initial_conditions,
        duration, 
        max_step=0.005
    )
    
    pred_theta = phase_values[:, ::2]
    pred_omega = phase_values[:, 1::2]
    
    return t0, pred_time_array, pred_theta, pred_omega


def draw_pendulum(ax, theta1, theta2, color='red', alpha=0.8, label=None, draw_velocity=False, omega1=0, omega2=0):
    """Draw a double pendulum on the given axes"""
    # Calculate joint positions
    x1 = link1_length * np.sin(theta1)
    y1 = -link1_length * np.cos(theta1)
    
    x2 = x1 + link2_length * np.sin(theta2)
    y2 = y1 - link2_length * np.cos(theta2)
    
    # Draw links
    ax.plot([0, x1], [0, y1], 'o-', color=color, linewidth=3, 
            markersize=8, alpha=alpha, label=label)
    ax.plot([x1, x2], [y1, y2], 'o-', color=color, linewidth=3, 
            markersize=8, alpha=alpha)
    
    # Draw velocity vectors if requested
    if draw_velocity:
        # Velocity vector for link 1
        v1_scale = 0.01  # Scale factor for visualization
        v1x = omega1 * link1_length * np.cos(theta1) * v1_scale
        v1y = omega1 * link1_length * np.sin(theta1) * v1_scale
        ax.arrow(x1, y1, v1x, v1y, head_width=0.005, head_length=0.003, 
                fc='cyan', ec='cyan', alpha=0.8, linewidth=2)
        
        # Velocity vector for link 2
        v2x = (omega1 * link1_length * np.cos(theta1) + 
               omega2 * link2_length * np.cos(theta2)) * v1_scale
        v2y = (omega1 * link1_length * np.sin(theta1) + 
               omega2 * link2_length * np.sin(theta2)) * v1_scale
        ax.arrow(x2, y2, v2x, v2y, head_width=0.005, head_length=0.003, 
                fc='yellow', ec='yellow', alpha=0.8, linewidth=2)
    
    return x2, y2


def visualize_at_timestamp(timestamp, save_video=True):
    """Visualize video and prediction at given timestamp"""
    print(f"\n{'='*60}")
    print(f"Generating visualization for t={timestamp:.3f}s")
    print("="*60)
    
    # Generate prediction
    t0, pred_time, pred_theta, pred_omega = generate_prediction(timestamp, duration=1.0)
    
    # Create figure with subplots - use explicit positioning for better control
    fig = plt.figure(figsize=(20, 14))
    
    # Define positions for subplots [left, bottom, width, height]
    ax_video = fig.add_axes([0.05, 0.55, 0.35, 0.35])  # Square video on top left
    ax_video.set_title('Video Playback', fontsize=14, fontweight='bold')
    ax_video.axis('off')
    ax_video.set_aspect('equal')
    
    ax_pendulum = fig.add_axes([0.55, 0.55, 0.35, 0.35])  # Square pendulum on top right
    ax_pendulum.set_title('Model Prediction (1s)', fontsize=14, fontweight='bold')
    ax_pendulum.set_xlim(-0.12, 0.12)
    ax_pendulum.set_ylim(-0.12, 0.12)
    ax_pendulum.set_aspect('equal')
    ax_pendulum.grid(True, alpha=0.3)
    ax_pendulum.set_xlabel('X (m)', fontweight='bold')
    ax_pendulum.set_ylabel('Y (m)', fontweight='bold')
    
    # Middle row - time series plots (rectangles matching width of top squares)
    ax_exp_angles = fig.add_axes([0.05, 0.32, 0.35, 0.13])  # Left middle
    ax_exp_angles.set_xlabel('Time (s)', fontweight='bold')
    ax_exp_angles.set_ylabel('Angle (rad)', fontweight='bold')
    ax_exp_angles.set_title('Experimental Angles (from tracking)', fontsize=12, fontweight='bold')
    ax_exp_angles.grid(True, alpha=0.3)
    
    ax_pred_angles = fig.add_axes([0.55, 0.32, 0.35, 0.13])  # Right middle
    ax_pred_angles.set_xlabel('Time (s)', fontweight='bold')
    ax_pred_angles.set_ylabel('Angle (rad)', fontweight='bold')
    ax_pred_angles.set_title('Predicted Angles', fontsize=12, fontweight='bold')
    ax_pred_angles.grid(True, alpha=0.3)
    
    # Bottom row - comparison plots (rectangles matching width of top squares)
    ax_compare1 = fig.add_axes([0.05, 0.08, 0.35, 0.13])  # Left bottom
    ax_compare1.set_xlabel('Time (s)', fontweight='bold')
    ax_compare1.set_ylabel('θ1 (rad)', fontweight='bold')
    ax_compare1.set_title('Link 1 Angle Comparison', fontsize=10, fontweight='bold')
    ax_compare1.grid(True, alpha=0.3)
    
    ax_compare2 = fig.add_axes([0.55, 0.08, 0.35, 0.13])  # Right bottom
    ax_compare2.set_xlabel('Time (s)', fontweight='bold')
    ax_compare2.set_ylabel('θ2 (rad)', fontweight='bold')
    ax_compare2.set_title('Link 2 Angle Comparison', fontsize=10, fontweight='bold')
    ax_compare2.grid(True, alpha=0.3)
    
    # Initialize video frame display
    video_img = None
    if video_cap:
        # Get initial frame
        frame_idx = int(t0 * fps)
        video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = video_cap.read()
        
        if ret:
            # Resize to 1080p first
            frame_1080p = cv2.resize(frame, (1920, 1080))
            # Crop center square (1080x1080)
            h, w = frame_1080p.shape[:2]
            center_x = w // 2
            crop_size = 1080
            x_start = center_x - crop_size // 2
            x_end = x_start + crop_size
            frame_cropped = frame_1080p[:, x_start:x_end]
            frame_rgb = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
            video_img = ax_video.imshow(frame_rgb, aspect='equal')
        else:
            ax_video.text(0.5, 0.5, 'Frame not available', 
                         ha='center', va='center', fontsize=16)
    else:
        ax_video.text(0.5, 0.5, 'No video loaded', 
                     ha='center', va='center', fontsize=16)
    
    # Draw initial position with velocity vectors
    idx = find_low_accel_index(timestamp)
    draw_pendulum(ax_pendulum, exp_theta1[idx], exp_theta2[idx], 
                  color='blue', alpha=0.3, label='Initial',
                  draw_velocity=True, omega1=exp_omega1[idx], omega2=exp_omega2[idx])
    
    # Initialize prediction lines (will be updated in animation)
    line_pred, = ax_pendulum.plot([], [], 'r-', linewidth=2, alpha=0.6, label='Prediction')
    pendulum_links = [ax_pendulum.plot([], [], 'ro-', linewidth=3, markersize=8)[0]]
    
    # Trail to show path
    trail_x, trail_y = [], []
    trail_line, = ax_pendulum.plot([], [], 'r-', alpha=0.3, linewidth=1)
    
    time_text = ax_pendulum.text(0.02, 0.98, '', transform=ax_pendulum.transAxes,
                                 verticalalignment='top', fontsize=12,
                                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax_pendulum.legend(loc='upper right')
    
    # Plot full experimental data
    ax_exp_angles.plot(exp_time, exp_theta1, 'b-', alpha=0.3, linewidth=1, label='θ1 (full)')
    ax_exp_angles.plot(exp_time, exp_theta2, 'g-', alpha=0.3, linewidth=1, label='θ2 (full)')
    
    # Highlighted current window
    exp_line1, = ax_exp_angles.plot([], [], 'b-', linewidth=2, label='θ1')
    exp_line2, = ax_exp_angles.plot([], [], 'g-', linewidth=2, label='θ2')
    exp_marker, = ax_exp_angles.plot([], [], 'ro', markersize=8, label='Current')
    
    ax_exp_angles.legend(loc='upper right', fontsize=8)
    ax_exp_angles.set_xlim(max(0, t0 - 1), min(exp_time[-1], t0 + 2))
    
    # Plot full prediction trajectory
    pred_line1, = ax_pred_angles.plot([], [], 'r-', linewidth=2, label='θ1 pred')
    pred_line2, = ax_pred_angles.plot([], [], 'orange', linewidth=2, label='θ2 pred')
    pred_marker, = ax_pred_angles.plot([], [], 'ro', markersize=8, label='Current')
    
    ax_pred_angles.legend(loc='upper right', fontsize=8)
    ax_pred_angles.set_xlim(t0, t0 + 1.0)
    
    # Plot experimental data in comparison plots
    exp_window_mask = (exp_time >= t0) & (exp_time <= t0 + 1.0)
    ax_compare1.plot(exp_time[exp_window_mask], exp_theta1[exp_window_mask], 
                     'b-', alpha=0.5, linewidth=2, label='Experimental')
    ax_compare2.plot(exp_time[exp_window_mask], exp_theta2[exp_window_mask], 
                     'g-', alpha=0.5, linewidth=2, label='Experimental')
    
    # Prediction lines for comparison
    comp_pred_line1, = ax_compare1.plot([], [], 'r--', linewidth=2, label='Predicted')
    comp_pred_line2, = ax_compare2.plot([], [], 'r--', linewidth=2, label='Predicted')
    
    ax_compare1.legend(loc='upper right', fontsize=8)
    ax_compare2.legend(loc='upper right', fontsize=8)
    ax_compare1.set_xlim(t0, t0 + 1.0)
    ax_compare2.set_xlim(t0, t0 + 1.0)
    
    # Animation function
    def animate(frame):
        if frame >= len(pred_time):
            frame = len(pred_time) - 1
        
        current_time = t0 + pred_time[frame]
        
        # Update video frame
        if video_cap and video_img is not None:
            video_frame_idx = int(current_time * fps)
            
            if video_frame_idx < total_frames:
                video_cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_idx)
                ret, video_frame = video_cap.read()
                
                if ret:
                    # Resize to 1080p first
                    frame_1080p = cv2.resize(video_frame, (1920, 1080))
                    # Crop center square (1080x1080)
                    h, w = frame_1080p.shape[:2]
                    center_x = w // 2
                    crop_size = 1080
                    x_start = center_x - crop_size // 2
                    x_end = x_start + crop_size
                    frame_cropped = frame_1080p[:, x_start:x_end]
                    frame_rgb = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
                    video_img.set_data(frame_rgb)
        
        # Update pendulum
        theta1 = pred_theta[frame, 0]
        theta2 = pred_theta[frame, 1]
        
        # Calculate positions
        x1 = link1_length * np.sin(theta1)
        y1 = -link1_length * np.cos(theta1)
        x2 = x1 + link2_length * np.sin(theta2)
        y2 = y1 - link2_length * np.cos(theta2)
        
        # Update pendulum
        pendulum_links[0].set_data([0, x1, x2], [0, y1, y2])
        
        # Update trail
        trail_x.append(x2)
        trail_y.append(y2)
        if len(trail_x) > 100:
            trail_x.pop(0)
            trail_y.pop(0)
        trail_line.set_data(trail_x, trail_y)
        
        # Update time text
        time_text.set_text(f't = {current_time:.3f}s')
        
        # Update experimental angle time series
        exp_mask = (exp_time >= max(0, current_time - 0.5)) & (exp_time <= current_time)
        exp_line1.set_data(exp_time[exp_mask], exp_theta1[exp_mask])
        exp_line2.set_data(exp_time[exp_mask], exp_theta2[exp_mask])
        
        # Find current experimental point
        exp_idx = np.argmin(np.abs(exp_time - current_time))
        if exp_idx < len(exp_time):
            exp_marker.set_data([exp_time[exp_idx]], [exp_theta1[exp_idx]])
        
        # Update predicted angle time series
        pred_line1.set_data(t0 + pred_time[:frame+1], pred_theta[:frame+1, 0])
        pred_line2.set_data(t0 + pred_time[:frame+1], pred_theta[:frame+1, 1])
        pred_marker.set_data([current_time], [theta1])
        
        # Update comparison plots
        comp_pred_line1.set_data(t0 + pred_time[:frame+1], pred_theta[:frame+1, 0])
        comp_pred_line2.set_data(t0 + pred_time[:frame+1], pred_theta[:frame+1, 1])
        
        # Adjust y-limits dynamically
        if frame > 0:
            y1_data = np.concatenate([exp_theta1[exp_window_mask], pred_theta[:frame+1, 0]])
            y2_data = np.concatenate([exp_theta2[exp_window_mask], pred_theta[:frame+1, 1]])
            
            y1_min, y1_max = np.min(y1_data), np.max(y1_data)
            y2_min, y2_max = np.min(y2_data), np.max(y2_data)
            
            margin1 = (y1_max - y1_min) * 0.1
            margin2 = (y2_max - y2_min) * 0.1
            
            ax_compare1.set_ylim(y1_min - margin1, y1_max + margin1)
            ax_compare2.set_ylim(y2_min - margin2, y2_max + margin2)
            
            ax_pred_angles.set_ylim(min(y1_min, y2_min) - margin1, 
                                   max(y1_max, y2_max) + margin1)
        
        return_list = [pendulum_links[0], trail_line, time_text,
                      exp_line1, exp_line2, exp_marker,
                      pred_line1, pred_line2, pred_marker,
                      comp_pred_line1, comp_pred_line2]
        
        if video_img is not None:
            return_list.append(video_img)
        
        return return_list
    
    # Create animation
    anim = FuncAnimation(fig, animate, frames=len(pred_time), 
                        interval=1000/30, blit=True, repeat=True)
    
    # Save video if requested
    if save_video:
        output_filename = f'prediction_t{timestamp:.2f}s.mp4'
        print(f"\nSaving animation to {output_filename}...")
        print("This may take a few minutes...")
        
        try:
            writer = FFMpegWriter(fps=30, metadata=dict(artist='Pendulum Predictor'), bitrate=5000)
            anim.save(output_filename, writer=writer, dpi=100)
            print(f"✓ Video saved successfully: {output_filename}")
        except Exception as e:
            print(f"⚠ Could not save video: {e}")
            print("  Make sure FFmpeg is installed on your system")
    
    plt.show()
    
    return fig, anim


# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("PENDULUM PREDICTION VISUALIZER")
    print("="*60)
    
    while True:
        try:
            timestamp_input = input("\nEnter timestamp in seconds (or 'q' to quit): ").strip()
            
            if timestamp_input.lower() in ['q', 'quit', 'exit']:
                break
            
            timestamp = float(timestamp_input)
            
            if timestamp < exp_time[0] or timestamp > exp_time[-1]:
                print(f"⚠ Timestamp must be between {exp_time[0]:.2f}s and {exp_time[-1]:.2f}s")
                continue
            
            # Ask if user wants to save video
            save_choice = input("Save video to file? (y/n, default=y): ").strip().lower()
            save_video = save_choice != 'n'
            
            visualize_at_timestamp(timestamp, save_video=save_video)
            
        except ValueError:
            print("⚠ Invalid input. Please enter a number.")
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
    
    if video_cap:
        video_cap.release()
    
    print("\nDone!")
