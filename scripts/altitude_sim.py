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

from config.drone_params import DroneParams
from controllers.altitude_controller import AltitudeController
from controllers.cascaded_controller import CascadedGains
from scripts.channel_plot import plot_tracking_performance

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


sim: Sim | None = None

try:
    # Simulator setup at 100 Hz
    SIM_FREQ = 100
    sim = Sim(n_worlds=1, n_drones=1, control=Control.attitude, freq=SIM_FREQ)

    dt = 1.0 / SIM_FREQ

    raw_params = load_params("cf21B_500")
    drone_params = DroneParams(
        mass=raw_params["mass"],
        arm_length=raw_params.get("arm_length", np.hypot(0.03536, 0.03536)),
        max_thrust=0.588,
        inertia=np.array([2.3951e-5, 2.3951e-5, 3.2347e-5]),
    )

    # Instantiate AltitudeController with gains and physics params
    z_gains = CascadedGains(
        kp_outer=5.50,
        kp_inner=20.0,
        ki_inner=0.0,
        kd_inner=0.6,
        max_rate_up=2.0,
        max_rate_down=1.0,
    )

    controller = AltitudeController(gains=z_gains, params=drone_params, dt=dt)

    sim.reset()

    # Preallocate telemetry buffers
    log_time = []
    log_z = []
    log_zd = []
    log_vz = []
    log_vzd = []

    TOTAL_STEPS = 1000

    for step_idx in range(TOTAL_STEPS):
        target_altitude = 3.0 if step_idx < 300 else 1.0
        controller.set_target_altitude(target_altitude)

        current_z = float(sim.data.states.pos[0, 0, 2])
        current_vz = float(sim.data.states.vel[0, 0, 2])

        total_thrust = controller.compute(current_z, current_vz)

        desired_z = float(controller.target_z)
        desired_vz = float(controller.target_vz)

        log_time.append(step_idx * dt)
        log_z.append(current_z)
        log_zd.append(desired_z)
        log_vz.append(current_vz)
        log_vzd.append(desired_vz)

        if quit_requested(sim):
            break

        action = np.array([[[0.0, 0.0, 0.0, total_thrust]]], dtype=np.float32)
        sim.attitude_control(action)  # type: ignore
        sim.step(1)

        if not HEADLESS_MODE:
            sim.render()

    if log_time:
        plot_tracking_performance(
            time=np.array(log_time),
            ch1_actual=np.array(log_z),
            ch1_target=np.array(log_zd),
            ch1_label="Altitude",
            ch1_unit="m",
            ch2_actual=np.array(log_vz),
            ch2_target=np.array(log_vzd),
            ch2_label="Vertical Velocity",
            ch2_unit="m/s",
            show=True,
        )
finally:
    if sim is not None:
        sim.close()