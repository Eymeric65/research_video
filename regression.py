import xlsindy
import sympy as sp
import numpy as np
import pandas as pd
import glob
import os
import time
import matplotlib.pyplot as plt
from scipy import signal


data_ratio = 1.5

## Create the catalog (Mandatory part)
time_sym = sp.symbols("t")

num_coordinates = 2

symbols_matrix = xlsindy.symbolic_util.generate_symbolic_matrix(
    num_coordinates, time_sym
)

function_catalog_1 = [lambda x: symbols_matrix[2, x]]
function_catalog_2 = [
    lambda x: sp.sin(symbols_matrix[1, x]),
    lambda x: sp.cos(symbols_matrix[1, x]),
]

# Hard-coded Lagrangian catalog for double pendulum
# L = 1/2 (I1 + m1*d1^2 + m2*l1^2) θ̇1^2 + 1/2 (I2 + m2*d2^2) θ̇2^2 
#     + m2*l1*d2 θ̇1 θ̇2 cos(θ1 - θ2) + (m1*d1 + m2*l1)*g cos(θ1) + m2*d2*g cos(θ2)

theta1 = symbols_matrix[1, 0]  # θ1
theta2 = symbols_matrix[1, 1]  # θ2
theta1_d = symbols_matrix[2, 0]  # θ̇1
theta2_d = symbols_matrix[2, 1]  # θ̇2

lagrange_catalog = np.array([ # Wworking ? 
    theta1_d**2,                                    # Term 1: θ̇1^2
    theta2_d**2,                                    # Term 2: θ̇2^2
    theta1_d * theta2_d * sp.cos(theta1 - theta2),   # Term 3: θ̇1 θ̇2 cos(θ1 - θ2)
    sp.cos(theta1),                               # Term 4: cos(θ1)
    sp.cos(theta2),                               # Term 5: cos(θ2)
])

lagrange_catalog = np.array([ # Wworking ? 
    theta1_d**2,                                    # Term 1: θ̇1^2
    theta2_d**2,                                    # Term 2: θ̇2^2
    theta1_d * theta2_d * sp.cos(theta1),
    theta1_d * theta2_d * sp.sin(theta1),
    theta1_d * theta2_d * sp.cos(theta2),
    theta1_d * theta2_d * sp.sin(theta2),
    theta1_d * theta2_d * sp.cos(theta1) * sp.sin(theta2),
    theta1_d * theta2_d * sp.sin(theta1) * sp.cos(theta2),
    theta1_d * theta2_d * sp.cos(theta1) * sp.cos(theta2),
    theta1_d * theta2_d * sp.sin(theta1) * sp.sin(theta2),
    sp.cos(theta1),                               # Term 4: cos(θ1)
    sp.cos(theta2),                               # Term 5: cos(θ2)
    sp.sin(theta1),                               # Term 6: sin(θ1)
    sp.sin(theta2),                               # Term 7: sin(θ2)
    sp.cos(theta1) * sp.sin(theta2),
    sp.sin(theta1) * sp.cos(theta2),
    sp.cos(theta1) * sp.cos(theta2),
    sp.sin(theta1) * sp.sin(theta2),
    theta1_d * sp.cos(theta1),
    theta1_d * sp.cos(theta1),
    theta1_d * sp.cos(theta1),
    theta1_d * sp.cos(theta1),
    theta2_d * sp.cos(theta1),
    theta2_d * sp.cos(theta1),
    theta2_d * sp.cos(theta1),
    theta2_d * sp.cos(theta1),

])

# print(f"Lagrangian catalog with {len(lagrange_catalog)} terms:")
# for i, term in enumerate(lagrange_catalog):
#     print(f"  Term {i+1}: {term}")

friction_function = np.array(
    [[symbols_matrix[2, x] for x in range(num_coordinates)]]
)

catalog_part1 = np.array(
    xlsindy.symbolic_util.generate_full_catalog(
        function_catalog_1, num_coordinates, 2
    )
)
catalog_part2 = np.array(
    xlsindy.symbolic_util.generate_full_catalog(
        function_catalog_2, num_coordinates, 2
    )
)
cross_catalog = np.outer(catalog_part2, catalog_part1)

# lagrange_catalog = np.concatenate(
#     (cross_catalog.flatten(), catalog_part1, catalog_part2)
# ) 

# Search for specific terms in the catalog
theta1_d = symbols_matrix[2, 0]  # θ̇1
theta2_d = symbols_matrix[2, 1]  # θ̇2

# Find indices of θ̇1² and θ̇2² in the lagrange catalog
theta1_d_squared_idx = None
theta2_d_squared_idx = None

for idx, term in enumerate(lagrange_catalog):
    if term.equals(theta1_d**2):
        theta1_d_squared_idx = idx
        print(f"Found θ̇1² at index {idx}")
    if term.equals(theta2_d**2):
        theta2_d_squared_idx = idx
        print(f"Found θ̇2² at index {idx}")

if theta1_d_squared_idx is None or theta2_d_squared_idx is None:
    raise ValueError("Could not find θ̇1² and θ̇2² terms in catalog")

kinetic_energy_indices = np.array([theta1_d_squared_idx, theta2_d_squared_idx]) 



friction_catalog = (
    friction_function.flatten()
)  # Contain only \dot{q}_1 \dot{q}_2

expand_matrix = np.ones((len(friction_catalog), num_coordinates), dtype=int)


catalog_repartition = xlsindy.catalog.CatalogRepartition(
    [
        xlsindy.catalog_base.ExternalForces(
            [[1], [2]], symbols_matrix
        ),
        xlsindy.catalog_base.Lagrange(
            lagrange_catalog, symbols_matrix, time_sym
        ),
        xlsindy.catalog_base.Classical(
            friction_catalog, expand_matrix
        ),
    ]
)

## Import the data from pendulum tracking

# Load pendulum angular kinematics data
pendulum_file = 'pendulum_angular_kinematics.csv'

if not os.path.exists(pendulum_file):
    raise FileNotFoundError(f"Pendulum data file not found: {pendulum_file}")

print(f"Loading pendulum data from: {pendulum_file}")

df = pd.read_csv(pendulum_file)

# Remove rows with NaN values
df = df.dropna()

print(f"Loaded {len(df)} valid data points")
print(f"Time span: {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Module names for double pendulum
modules_name = ["Link1", "Link2"]  # Link 1 (cyan-yellow), Link 2 (yellow-red)

# Extract time
train_time = df['time'].values
m_time = len(train_time)

# Initialize arrays with shape (m_time, n_coordinates)
train_position = np.zeros((m_time, num_coordinates))
train_velocity = np.zeros((m_time, num_coordinates))
train_acceleration = np.zeros((m_time, num_coordinates))

# Fill the arrays with unwrapped angles and their derivatives
train_position[:, 0] = df['theta1_unwrapped_rad'].values  # Link 1 angle (unwrapped)
train_position[:, 1] = df['theta2_unwrapped_rad'].values  # Link 2 angle (unwrapped)

train_velocity[:, 0] = df['theta1_omega_rad'].values  # Link 1 angular velocity
train_velocity[:, 1] = df['theta2_omega_rad'].values  # Link 2 angular velocity

train_acceleration[:, 0] = df['theta1_alpha_rad'].values  # Link 1 angular acceleration
train_acceleration[:, 1] = df['theta2_alpha_rad'].values  # Link 2 angular acceleration

# No external forces for passive pendulum (only gravity which is implicit in the dynamics)
train_forces = np.zeros((m_time, num_coordinates))

print(f"Data shape:")
print(f"  position: {train_position.shape}")
print(f"  velocity: {train_velocity.shape}")
print(f"  acceleration: {train_acceleration.shape}")
print(f"  forces: {train_forces.shape}")
print(f"  time points: {m_time}")
print(f"  coordinates: {num_coordinates}")

## Apply mujoco transformation (skip for pendulum - data is already in correct format)
# For pendulum, angles are already absolute from vertical
# train_position, train_velocity, train_acceleration = mujoco_transform(
#     train_position, train_velocity, train_acceleration
# )

print("Using pendulum angles directly (no transformation needed)")

## sampling to data ratio
catalog_size = catalog_repartition.catalog_length


# Sample uniformly n samples from the imported arrays
n_samples = int(catalog_size * data_ratio)
total_samples = train_position.shape[0]



if n_samples < total_samples:

    # Evenly spaced sampling (deterministic, uniform distribution)
    truncate = 0  # No truncation needed for pendulum data (already clean)
    sample_indices = np.linspace(truncate, total_samples - 1 - truncate, n_samples, dtype=int)
    
    # Apply sampling to all arrays
    t_position = train_position[sample_indices]
    t_velocity = train_velocity[sample_indices]
    t_acceleration = train_acceleration[sample_indices]
    t_forces = train_forces[sample_indices]
    t_train_time = train_time[sample_indices]
    
    print(f"Sampled {n_samples} points uniformly from {total_samples} total samples")
else:
    print(f"Using all {total_samples} samples (requested {n_samples})")

pre_knowledge_indices = kinetic_energy_indices + catalog_repartition.starting_index_by_type("Lagrange")

pre_knowledge_lagrange = catalog_repartition.starting_index_by_type("Lagrange") + kinetic_energy_indices

pre_knowledge_mask = np.zeros((catalog_repartition.catalog_length,))
pre_knowledge_mask[pre_knowledge_indices] = 1.0
pre_knowledge_mask[pre_knowledge_lagrange] = 1.0

print(f"Pre-knowledge indices: {pre_knowledge_indices} (θ̇1² and θ̇2² terms)")
print(sample_indices)

start_time = time.perf_counter()

solution, exp_matrix = xlsindy.simulation.regression_mixed(
    theta_values=t_position,
    velocity_values=t_velocity,
    acceleration_values=t_acceleration,
    time_symbol=time_sym,
    symbol_matrix=symbols_matrix,
    catalog_repartition=catalog_repartition,
    external_force=t_forces,
    #regression_function=regression_function,#Lasso by default
    pre_knowledge_mask=pre_knowledge_mask,
    deg_tol=35,
    weight_distribution_threshold=0.4
)

regression_time = time.perf_counter() - start_time

print(f"Regression completed in {regression_time:.2f} seconds")

#threshold = 1e-2  # Adjust threshold value as needed
#solution = np.where(np.abs(solution) < threshold, 0, solution)

##--------------------------------

final_equation=[]
catalog_label = catalog_repartition.label()
print("Identified model terms:")
for idx, coeff in enumerate(solution.flatten()):
    if coeff != 0:
        print(f"  Coefficient: {coeff:.6f} | Term: {catalog_label[idx]}")
        final_equation.append((coeff, catalog_label[idx]))

##--------------------------------
for term in final_equation:
    print(f"{term[0]:+.6f} * {term[1]}")

# Save solution and catalog information
import pickle

save_data = {
    'solution': solution,
    'catalog_labels': catalog_label,
    'final_equation': final_equation,
    'lagrange_catalog': lagrange_catalog,
    'friction_catalog': friction_catalog,
    'num_coordinates': num_coordinates,
    'regression_time': regression_time,
    'data_ratio': data_ratio,
    'catalog_size': catalog_size,
    'n_samples': n_samples
}

save_filename = 'regression_solution.pkl'
with open(save_filename, 'wb') as f:
    pickle.dump(save_data, f)

print(f"\n✓ Solution and catalog saved to: {save_filename}")

# Also save as numpy array for easy loading
np.save('regression_solution_array.npy', solution)
print(f"✓ Solution array saved to: regression_solution_array.npy")

model_acceleration_func, valid_model = (
    xlsindy.dynamics_modeling.generate_acceleration_function(
        solution, 
        catalog_repartition,
        symbols_matrix,
        time_sym,
        lambdify_module="numpy",
    )
)

if valid_model:
    print("✓ Regression model generated successfully")
    
    # Create zero force function for passive pendulum
    def zero_force_function(t):
        """Returns zero forces for all time points"""
        if np.isscalar(t):
            return np.zeros(2)
        else:
            return np.zeros((len(t), 2))
    
    # Load experimental data for comparison
    print("\n" + "="*60)
    print("Creating interactive visualization...")
    print("="*60)
    
    # Use full dataset for visualization
    exp_time = df['time'].values
    exp_theta1 = df['theta1_unwrapped_rad'].values
    exp_theta2 = df['theta2_unwrapped_rad'].values
    exp_omega1 = df['theta1_omega_rad'].values
    exp_omega2 = df['theta2_omega_rad'].values
    exp_alpha1 = df['theta1_alpha_rad'].values
    exp_alpha2 = df['theta2_alpha_rad'].values
    
    # Create interactive plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Interactive Regression Model Forecast - Click on any plot to generate prediction', 
                 fontsize=14, fontweight='bold')
    
    # Store plot objects
    predicted_lines = []
    click_markers = []
    
    # Plot experimental data
    axes[0, 0].plot(exp_time, exp_theta1, 'b-', alpha=0.7, linewidth=1.5, label='Experimental')
    axes[0, 0].set_ylabel('Theta1 (rad)', fontweight='bold')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_title('Link 1 Angle')
    axes[0, 0].grid(True, alpha=0.3)
    pred_line1, = axes[0, 0].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
    click_marker1 = axes[0, 0].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
    predicted_lines.append(pred_line1)
    click_markers.append(click_marker1)
    axes[0, 0].legend()
    
    axes[0, 1].plot(exp_time, exp_theta2, 'g-', alpha=0.7, linewidth=1.5, label='Experimental')
    axes[0, 1].set_ylabel('Theta2 (rad)', fontweight='bold')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_title('Link 2 Angle')
    axes[0, 1].grid(True, alpha=0.3)
    pred_line2, = axes[0, 1].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
    click_marker2 = axes[0, 1].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
    predicted_lines.append(pred_line2)
    click_markers.append(click_marker2)
    axes[0, 1].legend()
    
    axes[1, 0].plot(exp_time, exp_omega1, 'b-', alpha=0.7, linewidth=1.5, label='Experimental')
    axes[1, 0].set_ylabel('Omega1 (rad/s)', fontweight='bold')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_title('Link 1 Angular Velocity')
    axes[1, 0].grid(True, alpha=0.3)
    pred_line3, = axes[1, 0].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
    click_marker3 = axes[1, 0].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
    predicted_lines.append(pred_line3)
    click_markers.append(click_marker3)
    axes[1, 0].legend()
    
    axes[1, 1].plot(exp_time, exp_omega2, 'g-', alpha=0.7, linewidth=1.5, label='Experimental')
    axes[1, 1].set_ylabel('Omega2 (rad/s)', fontweight='bold')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_title('Link 2 Angular Velocity')
    axes[1, 1].grid(True, alpha=0.3)
    pred_line4, = axes[1, 1].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
    click_marker4 = axes[1, 1].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
    predicted_lines.append(pred_line4)
    click_markers.append(click_marker4)
    axes[1, 1].legend()
    
    # Info text
    info_text = fig.text(0.5, 0.01, 'Click anywhere on the plots to select initial condition and generate 5s prediction', 
                         ha='center', fontsize=11, style='italic',
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    def onclick(event):
        """Handle click event to generate trajectory"""
        if event.inaxes is None:
            return
        
        clicked_time = event.xdata
        if clicked_time is None:
            return
        
        # Find closest time point in data to clicked position
        clicked_idx = np.argmin(np.abs(exp_time - clicked_time))
        
        # Find nearest point where both accelerations are nearly null (< 10)
        # Calculate total acceleration magnitude for each point
        accel_magnitude = np.sqrt(exp_alpha1**2 + exp_alpha2**2)
        
        # Find indices where both accelerations are small
        null_accel_mask = (np.abs(exp_alpha1) < 10) & (np.abs(exp_alpha2) < 10)
        
        if np.any(null_accel_mask):
            # Find valid indices
            valid_indices = np.where(null_accel_mask)[0]
            
            # Find the closest valid index to the clicked point
            distances = np.abs(valid_indices - clicked_idx)
            nearest_valid = valid_indices[np.argmin(distances)]
            idx = nearest_valid
            
            print(f"\n{'='*60}")
            print(f"Clicked at t={exp_time[clicked_idx]:.3f}s")
            print(f"Offsetting to nearest low-acceleration point: t={exp_time[idx]:.3f}s")
            print(f"  α1={exp_alpha1[idx]:.2f} rad/s², α2={exp_alpha2[idx]:.2f} rad/s²")
        else:
            # If no points with nearly null acceleration, use clicked point
            idx = clicked_idx
            print(f"\n{'='*60}")
            print(f"No low-acceleration points found, using clicked point")
            print(f"  α1={exp_alpha1[idx]:.2f} rad/s², α2={exp_alpha2[idx]:.2f} rad/s²")
        
        t0 = exp_time[idx]
        
        # Get initial conditions
        theta_init = np.array([exp_theta1[idx], exp_theta2[idx]])
        omega_init = np.array([exp_omega1[idx], exp_omega2[idx]])
        
        print(f"Starting prediction from t={t0:.3f}s")
        print(f"  Initial angles: θ1={np.degrees(theta_init[0]):.1f}°, θ2={np.degrees(theta_init[1]):.1f}°")
        print(f"  Initial velocities: ω1={np.degrees(omega_init[0]):.1f}°/s, ω2={np.degrees(omega_init[1]):.1f}°/s")
        
        # Generate 5 second forecast
        prediction_duration = 2.0
        
        # Generate trajectory using regression model
        model_dynamics_system = xlsindy.dynamics_modeling.dynamics_function(
            model_acceleration_func, 
            zero_force_function
        )
        
        initial_conditions = np.column_stack([theta_init, omega_init])
        
        try:
            pred_time_array, phase_values = xlsindy.dynamics_modeling.run_rk45_integration(
                model_dynamics_system, 
                initial_conditions,  # Shape: (2, 2) [positions, velocities]
                prediction_duration, 
                max_step=0.005
            )
        except Exception as e:
            info_text.set_text(f'Integration failed: {str(e)}')
            fig.canvas.draw_idle()
            print(f"  Integration error: {e}")
            return
        
        pred_theta = phase_values[:, ::2]  # Even columns are positions
        pred_omega = phase_values[:, 1::2]  # Odd columns are velocities
        
        # Shift time to match actual time axis
        pred_time_shifted = pred_time_array + t0
        
        # Update prediction lines
        predicted_lines[0].set_data(pred_time_shifted, pred_theta[:, 0])
        predicted_lines[1].set_data(pred_time_shifted, pred_theta[:, 1])
        predicted_lines[2].set_data(pred_time_shifted, pred_omega[:, 0])
        predicted_lines[3].set_data(pred_time_shifted, pred_omega[:, 1])
        
        # Update click markers
        click_markers[0].set_data([t0], [theta_init[0]])
        click_markers[1].set_data([t0], [theta_init[1]])
        click_markers[2].set_data([t0], [omega_init[0]])
        click_markers[3].set_data([t0], [omega_init[1]])
        
        # Calculate error at end of prediction if within experimental range
        if pred_time_shifted[-1] <= exp_time[-1]:
            end_idx = np.argmin(np.abs(exp_time - pred_time_shifted[-1]))
            theta1_error = np.degrees(np.abs(pred_theta[-1, 0] - exp_theta1[end_idx]))
            theta2_error = np.degrees(np.abs(pred_theta[-1, 1] - exp_theta2[end_idx]))
            
            info_text.set_text(
                f'Prediction from t={t0:.3f}s to t={pred_time_shifted[-1]:.3f}s (5s forecast) | '
                f'End errors: θ1={theta1_error:.1f}°, θ2={theta2_error:.1f}°'
            )
            print(f"  Prediction duration: 5.0s")
            print(f"  End errors: θ1={theta1_error:.1f}°, θ2={theta2_error:.1f}°")
        else:
            info_text.set_text(f'Prediction from t={t0:.3f}s (5s forecast, extends beyond data)')
            print(f"  5s prediction extends beyond experimental data range")
        
        print(f"{'='*60}")
        
        fig.canvas.draw_idle()
    
    # Connect click event
    fig.canvas.mpl_connect('button_press_event', onclick)
    
    plt.tight_layout()
    
    print("\n" + "="*60)
    print("INSTRUCTIONS:")
    print("  - Click anywhere on the plots to select an initial condition")
    print("  - The regression model will predict 5 seconds forward from that point")
    print("  - Red dashed lines show the model prediction")
    print("  - Green dots mark the selected initial condition")
    print("  - Compare predicted vs experimental trajectories")
    print("="*60)
    
    plt.show()
    
else:
    print("Model validation failed - cannot generate forecasts")
    
    # Show training data only
    fig, axes = plt.subplots(4, num_coordinates, figsize=(12, 16))
    fig.suptitle('Training Data (Regression Failed)', fontsize=16)
    
    data_labels = ['Position (qpos)', 'Velocity (qvel)', 'Acceleration (qacc)', 'Forces']
    train_data = [train_position, train_velocity, train_acceleration, train_forces]
    
    for row_idx, (label, train_arr) in enumerate(zip(data_labels, train_data)):
        for col_idx, module in enumerate(modules_name):
            ax = axes[row_idx, col_idx]
            
            # Plot training data
            ax.plot(train_time, train_arr[:, col_idx], 'b-', label='Training', alpha=0.7, linewidth=1.5)
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(label)
            ax.set_title(f'{module} q_{col_idx} - {label}')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('pendulum_training_data.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'pendulum_training_data.png'")
    plt.show()
