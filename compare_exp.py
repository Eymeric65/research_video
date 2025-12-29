import numpy as np
import sympy as sp
import xlsindy
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


link1_length = 0.05
link2_length = 0.05
mass1 = 0.005
mass2 = 0.005

damping_coefficients = [-0.0, -0.0]


time_sym = sp.symbols("t")

num_coordinates = 2

symbols_matrix = xlsindy.symbolic_util.generate_symbolic_matrix(
    num_coordinates, time_sym
)


friction_forces = np.array(
    [
        [damping_coefficients[0] + damping_coefficients[1], -damping_coefficients[1]],
        [-damping_coefficients[1], damping_coefficients[1]],
    ]
)
friction_function = np.array(
    [[symbols_matrix[2, x] for x in range(num_coordinates)]]
)
# Assign ideal model variables
theta1 = symbols_matrix[1, 0]
theta1_d = symbols_matrix[2, 0]
theta1_dd = symbols_matrix[3, 0]

theta2 = symbols_matrix[1, 1]
theta2_d = symbols_matrix[2, 1]
theta2_dd = symbols_matrix[3, 1]

m1, l1, m2, l2, g = sp.symbols("m1 l1 m2 l2 g")
total_length = link1_length + link2_length
substitutions = {
    "g": 9.81,
    "l1": link1_length,
    "m1": mass1,
    "l2": link2_length,
    "m2": mass2,
}

# Lagrangian (L)
Lagrangian = (
    0.5 * (m1 + m2) * l1**2 * theta1_d**2
    + 0.5 * m2 * l2**2 * theta2_d**2
    + m2 * l1 * l2 * theta1_d * theta2_d * sp.cos(theta1 - theta2)
    + (m1 + m2) * g * l1 * sp.cos(theta1)
    + m2 * g * l2 * sp.cos(theta2)
)


lagrange_catalog = np.array([
    theta1_d**2,                                    # Term 1: θ̇1^2
    theta2_d**2,                                    # Term 2: θ̇2^2
    theta1_d * theta2_d * sp.cos(theta1 - theta2),   # Term 3: θ̇1 θ̇2 cos(θ1 - θ2)
    sp.cos(theta1),                               # Term 4: cos(θ1)
    sp.cos(theta2),                               # Term 5: cos(θ2)
])

print(f"Lagrangian catalog with {len(lagrange_catalog)} terms:")
for i, term in enumerate(lagrange_catalog):
    print(f"  Term {i+1}: {term}")

friction_function = np.array(
    [[symbols_matrix[2, x] for x in range(num_coordinates)]]
)

# catalog_part1 = np.array(
#     xlsindy.symbolic_util.generate_full_catalog(
#         function_catalog_1, num_coordinates, 2
#     )
# )
# catalog_part2 = np.array(
#     xlsindy.symbolic_util.generate_full_catalog(
#         function_catalog_2, num_coordinates, 2
#     )
# )
# cross_catalog = np.outer(catalog_part2, catalog_part1)

# lagrange_catalog = np.concatenate(
#     (cross_catalog.flatten(), catalog_part1, catalog_part2)
# ) 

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


ideal_solution_vector = catalog_repartition.create_solution_vector(
    [
        ([]),
        ([Lagrangian.subs(substitutions)]),
        ([friction_forces]),
    ]
)

# Generate theoretical acceleration function
model_acceleration_func, valid_model = (
    xlsindy.dynamics_modeling.generate_acceleration_function(
        ideal_solution_vector, 
        catalog_repartition,
        symbols_matrix,
        time_sym,
        lambdify_module="numpy",
    )
)

if not valid_model:
    raise ValueError("Failed to generate valid theoretical model")

print("✓ Theoretical model generated successfully")

# Create zero force function for passive pendulum
def zero_force_function(t):
    """Returns zero forces for all time points"""
    if np.isscalar(t):
        return np.zeros(2)
    else:
        return np.zeros((len(t), 2))

# Load experimental data
print("\n" + "="*60)
print("Loading experimental data...")
print("="*60)

pendulum_file = 'pendulum_angular_kinematics.csv'
df = pd.read_csv(pendulum_file)
df = df.dropna()

print(f"Loaded {len(df)} data points")
print(f"Time range: {df['time'].min():.2f}s to {df['time'].max():.2f}s")

# Extract data
exp_time = df['time'].values
exp_theta1 = df['theta1_unwrapped_rad'].values
exp_theta2 = df['theta2_unwrapped_rad'].values
exp_omega1 = df['theta1_omega_rad'].values
exp_omega2 = df['theta2_omega_rad'].values

# Create interactive plot
print("\n" + "="*60)
print("Creating interactive visualization...")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Interactive Trajectory Comparison - Click on any plot to generate prediction', 
             fontsize=14, fontweight='bold')

# Store plot objects
plot_lines = []
predicted_lines = []

# Plot experimental data
axes[0, 0].plot(exp_time, exp_theta1, 'b-', alpha=0.7, linewidth=1.5, label='Experimental')
axes[0, 0].set_ylabel('Theta1 (rad)', fontweight='bold')
axes[0, 0].set_xlabel('Time (s)')
axes[0, 0].set_title('Link 1 Angle')
axes[0, 0].grid(True, alpha=0.3)
pred_line1, = axes[0, 0].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
click_marker1 = axes[0, 0].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
predicted_lines.append(pred_line1)
axes[0, 0].legend()

axes[0, 1].plot(exp_time, exp_theta2, 'g-', alpha=0.7, linewidth=1.5, label='Experimental')
axes[0, 1].set_ylabel('Theta2 (rad)', fontweight='bold')
axes[0, 1].set_xlabel('Time (s)')
axes[0, 1].set_title('Link 2 Angle')
axes[0, 1].grid(True, alpha=0.3)
pred_line2, = axes[0, 1].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
click_marker2 = axes[0, 1].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
predicted_lines.append(pred_line2)
axes[0, 1].legend()

axes[1, 0].plot(exp_time, exp_omega1, 'b-', alpha=0.7, linewidth=1.5, label='Experimental')
axes[1, 0].set_ylabel('Omega1 (rad/s)', fontweight='bold')
axes[1, 0].set_xlabel('Time (s)')
axes[1, 0].set_title('Link 1 Angular Velocity')
axes[1, 0].grid(True, alpha=0.3)
pred_line3, = axes[1, 0].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
click_marker3 = axes[1, 0].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
predicted_lines.append(pred_line3)
axes[1, 0].legend()

axes[1, 1].plot(exp_time, exp_omega2, 'g-', alpha=0.7, linewidth=1.5, label='Experimental')
axes[1, 1].set_ylabel('Omega2 (rad/s)', fontweight='bold')
axes[1, 1].set_xlabel('Time (s)')
axes[1, 1].set_title('Link 2 Angular Velocity')
axes[1, 1].grid(True, alpha=0.3)
pred_line4, = axes[1, 1].plot([], [], 'r--', linewidth=2, alpha=0.8, label='Predicted')
click_marker4 = axes[1, 1].plot([], [], 'go', markersize=10, label='Initial Condition')[0]
predicted_lines.append(pred_line4)
axes[1, 1].legend()

click_markers = [click_marker1, click_marker2, click_marker3, click_marker4]

# Info text
info_text = fig.text(0.5, 0.01, 'Click anywhere on the plots to select initial condition and generate prediction', 
                     ha='center', fontsize=11, style='italic',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

def onclick(event):
    """Handle click event to generate trajectory"""
    if event.inaxes is None:
        return
    
    clicked_time = event.xdata
    if clicked_time is None:
        return
    
    # Find closest time point in data
    idx = np.argmin(np.abs(exp_time - clicked_time))
    t0 = exp_time[idx]
    
    # Get initial conditions
    theta_init = np.array([exp_theta1[idx], exp_theta2[idx]])
    omega_init = np.array([exp_omega1[idx], exp_omega2[idx]])
    #omega_init = np.array([0, 0])
    
    print(f"\n{'='*60}")
    print(f"Generating prediction from t={t0:.3f}s")
    print(f"  Initial angles: θ1={np.degrees(theta_init[0]):.1f}°, θ2={np.degrees(theta_init[1]):.1f}°")
    print(f"  Initial velocities: ω1={np.degrees(omega_init[0]):.1f}°/s, ω2={np.degrees(omega_init[1]):.1f}°/s")
    
    # Generate trajectory from this point
    #prediction_duration = exp_time[-1] - t0
    prediction_duration = 5.0
    
    if prediction_duration < 0.1:
        info_text.set_text('Click earlier in time for meaningful prediction!')
        fig.canvas.draw_idle()
        return
    
    # Generate theoretical trajectory using xlsindy integration
    model_dynamics_system = xlsindy.dynamics_modeling.dynamics_function(
        model_acceleration_func, 
        zero_force_function
    )
    
    initial_conditions = np.column_stack([theta_init, omega_init])

    print(initial_conditions)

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
    
    # Calculate error at end of prediction
    if pred_time_shifted[-1] <= exp_time[-1]:
        end_idx = np.argmin(np.abs(exp_time - pred_time_shifted[-1]))
        theta1_error = np.degrees(np.abs(pred_theta[-1, 0] - exp_theta1[end_idx]))
        theta2_error = np.degrees(np.abs(pred_theta[-1, 1] - exp_theta2[end_idx]))
        
        info_text.set_text(
            f'Prediction from t={t0:.3f}s to t={pred_time_shifted[-1]:.3f}s ({prediction_duration:.2f}s) | '
            f'End errors: θ1={theta1_error:.1f}°, θ2={theta2_error:.1f}°'
        )
        print(f"  Prediction duration: {prediction_duration:.2f}s")
        print(f"  End errors: θ1={theta1_error:.1f}°, θ2={theta2_error:.1f}°")
    else:
        info_text.set_text(f'Prediction from t={t0:.3f}s ({prediction_duration:.2f}s duration)')
    
    print(f"{'='*60}")
    
    fig.canvas.draw_idle()

# Connect click event
fig.canvas.mpl_connect('button_press_event', onclick)

plt.tight_layout()

print("\n" + "="*60)
print("INSTRUCTIONS:")
print("  - Click anywhere on the plots to select an initial condition")
print("  - The model will predict forward in time from that point")
print("  - Red dashed lines show the theoretical prediction")
print("  - Green dots mark the selected initial condition")
print("  - Compare predicted vs experimental trajectories")
print("="*60)

plt.show()