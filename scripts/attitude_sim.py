import sys
from pathlib import Path

# Resolve DroneFlightController root directory and prepend to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import glfw
import numpy as np
from crazyflow.sim import Sim
from crazyflow.control import Control
from crazyflow.drones import load_params
from scipy.spatial.transform import Rotation as R

from config.drone_params import DroneParams
from controllers.attitude_controller import AttitudeController
from controllers.cascaded_controller import CascadedGains
from scripts.channel_plot import plot_attitude_tracking

HEADLESS_MODE = True  # Set to True to disable rendering for faster simulation

def quit_requested(sim: Sim) -> bool:
    """Return whether the viewer requested that the simulation stop."""
    if sim.viewer is None or sim.viewer.viewer is None:
        return False

    window = getattr(sim.viewer.viewer, "window", None)
    if window is None or glfw.window_should_close(window):
        return True

    command_pressed = any(
        glfw.get_key(window, key) == glfw.PRESS
        for key in (glfw.KEY_LEFT_SUPER, glfw.KEY_RIGHT_SUPER)
    )
    return command_pressed and glfw.get_key(window, glfw.KEY_Z) == glfw.PRESS


# Simulator setup at 500 Hz for high-precision torque integration
SIM_FREQ = 500
sim = Sim(n_worlds=1, n_drones=1, control=Control.force_torque, freq=SIM_FREQ)

dt = 1.0 / SIM_FREQ

raw_params = load_params("cf21B_500")
drone_params = DroneParams(
    mass=raw_params["mass"],
    arm_length=raw_params.get("arm_length", np.hypot(0.03536, 0.03536)),
    max_thrust=0.588,
    inertia=np.array([2.3951e-5, 2.3951e-5, 3.2347e-5])
)

# Roll & Pitch gains (Starting P-only inner loop for tuning)
pr_gains = CascadedGains(
    kp_outer=16.0,
    kp_inner=15.0,
    ki_inner=0.1,
    kd_inner=0.28,  # Add D gain after tuning inner P
    max_rate_up=15.0,
    max_rate_down=15.0
)

# Yaw gains (Baseline holding gains)
y_gains = CascadedGains(
    kp_outer=20.0,
    kp_inner=12.0,
    ki_inner=0.0,
    kd_inner=0.06,
    max_rate_up=5.0,
    max_rate_down=5.0
)

controller = AttitudeController(
    roll_gains=pr_gains, 
    pitch_gains=pr_gains, 
    yaw_gains=y_gains, 
    dt=dt
)

sim.reset()

# Constant collective thrust required to hover
hover_thrust = drone_params.mass * 9.80665

# Preallocate telemetry buffers
log_time = []
log_roll, log_target_roll = [], []
log_pitch, log_target_pitch = [], []
log_yaw, log_target_yaw = [], []

TOTAL_STEPS = 1250  # 2.0 seconds total simulation time at 500 Hz

try:
    for step_idx in range(TOTAL_STEPS):
        # Step Roll angle to 0.2 rad (~11.5 deg) from 0.4s to 1.0s
        target_roll = 0.2 if 200 <= step_idx < 500 else 0.0
        target_pitch = 0.0
        # Step Yaw angle to 0.3 rad (~17.2 deg) from 1.2s to 1.8s
        target_yaw = 0.3 if 600 <= step_idx < 900 else 0.0

        controller.set_target_attitude(target_roll, target_pitch, target_yaw)

        # Extract angular body rates [p, q, r] in rad/s and orientation quaternion [x, y, z, w]
        current_rates = sim.data.states.ang_vel[0, 0]
        q = sim.data.states.quat[0, 0]

        # Compute required 3-axis rotational torques directly from quaternion
        tau_x, tau_y, tau_z = controller.compute(q, current_rates)

        # Convert to Euler angles strictly for telemetry plotting
        current_euler = R.from_quat(q).as_euler('xyz', degrees=False)

        if step_idx in (200, 205, 250):
            print(step_idx, "tau_x:", tau_x, "roll:", current_euler[0], "p:", current_rates[0])

        log_time.append(step_idx * dt)
        log_roll.append(current_euler[0])
        log_target_roll.append(target_roll)
        log_pitch.append(current_euler[1])
        log_target_pitch.append(target_pitch)
        log_yaw.append(current_euler[2])
        log_target_yaw.append(target_yaw)

        if quit_requested(sim):
            break

        # Pass collective thrust + 3D torques into simulator
        action = np.array([[[hover_thrust, tau_x, tau_y, tau_z]]], dtype=np.float32)
        sim.force_torque_control(action)  # type: ignore
        sim.step(1)

        if not HEADLESS_MODE:
            sim.render()

    if log_time:
        plot_attitude_tracking(
            time=np.array(log_time),
            roll_actual=np.array(log_roll),
            roll_target=np.array(log_target_roll),
            pitch_actual=np.array(log_pitch),
            pitch_target=np.array(log_target_pitch),
            yaw_actual=np.array(log_yaw),
            yaw_target=np.array(log_target_yaw),
            unit="rad",
            show=True,
        )
finally:
    sim.close()