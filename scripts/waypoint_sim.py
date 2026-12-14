import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import glfw
import numpy as np
from crazyflow.control import Control
from crazyflow.drones import load_params
from crazyflow.sim import Sim
from scipy.spatial.transform import Rotation

from config.drone_params import DroneParams
from controllers.altitude_controller import AltitudeController
from controllers.attitude_controller import AttitudeController
from controllers.cascaded_controller import CascadedGains
from controllers.motor_mixer import MotorMixer
from controllers.horizontal_controller import HorizontalPositionController
from scripts.channel_plot import plot_attitude_tracking, plot_position_tracking

HEADLESS_MODE = True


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


def get_waypoint(t: float) -> tuple[float, float, float, float]:
    """Return (target_x, target_y, target_z, target_yaw) for simulation time t (s)."""
    if t < 3.0:
        return 0.0, 0.0, 1.5, 0.0
    if t < 6.5:
        return 1.5, 0.0, 1.5, 0.0
    return 1.5, 1.5, 1.5, 0.0


sim: Sim | None = None

try:
    INNER_FREQ = 500
    OUTER_DIVIDER = 5  # 100 Hz outer position & altitude loops
    dt_inner = 1.0 / INNER_FREQ
    dt_outer = dt_inner * OUTER_DIVIDER

    from crazyflow.sim.sim import motor_force2rotor_vel
    sim = Sim(n_worlds=1, n_drones=1, control=Control.rotor_vel, freq=INNER_FREQ)

    raw_params = load_params("cf21B_500")
    drone_params = DroneParams(
        mass=float(raw_params["mass"]),
        arm_length=float(raw_params.get("arm_length", np.hypot(0.03536, 0.03536))),
        min_thrust=float(4.0 * raw_params["thrust_min"]),
        max_thrust=float(4.0 * raw_params["thrust_max"]),
        inertia=np.diag(raw_params["J"]) if "J" in raw_params else np.array([2.3951e-5, 2.3951e-5, 3.2347e-5]),
    )

    # 1. Outer Horizontal XY Position Gains (100 Hz)
    xy_gains = CascadedGains(
        kp_outer=1.5,
        kp_inner=2.5,
        ki_inner=0.05,
        kd_inner=0.15,
        max_rate_up=2.0,
        max_rate_down=2.0,
    )
    pos_ctrl = HorizontalPositionController(
        x_gains=xy_gains,
        y_gains=xy_gains,
        dt=dt_outer,
        max_tilt_rad=0.2,
    )

    # 2. Outer Altitude Z Gains (100 Hz)
    z_gains = CascadedGains(
        kp_outer=5.5,
        kp_inner=25.0,
        ki_inner=2.5,
        kd_inner=0.6,
        max_rate_up=2.0,
        max_rate_down=1.5,
    )
    alt_ctrl = AltitudeController(gains=z_gains, params=drone_params, dt=dt_outer)

    # 3. Inner Attitude Gains (500 Hz — tuned from attitude_sim.py)
    pr_gains = CascadedGains(
        kp_outer=16.0,
        kp_inner=15.0,
        ki_inner=0.1,
        kd_inner=0.28,
        max_rate_up=15.0,
        max_rate_down=15.0,
    )
    y_gains = CascadedGains(
        kp_outer=20.0,
        kp_inner=16.0,
        ki_inner=2.0,
        kd_inner=0.08,
        max_rate_up=5.0,
        max_rate_down=5.0,
    )
    att_ctrl = AttitudeController(
        roll_gains=pr_gains,
        pitch_gains=pr_gains,
        yaw_gains=y_gains,
        dt=dt_inner,
    )

    # 4. Control Allocator (Motor Mixer)
    mixer = MotorMixer(params=drone_params, spin_dirs=(-1, 1, -1, 1))

    sim.reset()

    # Telemetry buffers
    log_time = []
    log_x, log_xd = [], []
    log_y, log_yd = [], []
    log_z, log_zd = [], []
    log_roll, log_rolld = [], []
    log_pitch, log_pitchd = [], []
    log_yaw, log_yawd = [], []

    total_thrust = drone_params.mass * 9.80665
    target_roll, target_pitch, target_yaw = 0.0, 0.0, 0.0

    TOTAL_STEPS = 5000  # 10.0 seconds at 500 Hz

    for step_idx in range(TOTAL_STEPS):
        t = step_idx * dt_inner
        tx, ty, tz, tyaw = get_waypoint(t)

        # Read full 6-DOF state from Crazyflow
        pos = sim.data.states.pos[0, 0]       # [x, y, z]
        vel = sim.data.states.vel[0, 0]       # [vx, vy, vz]
        quat = sim.data.states.quat[0, 0]     # [qx, qy, qz, qw] (scalar-last)
        rates = sim.data.states.ang_vel[0, 0] # [p, q, r] body angular rates

        roll, pitch, yaw = Rotation.from_quat(quat).as_euler("xyz", degrees=False)

        # Outer loop update at 100 Hz (Position + Altitude -> Attitude & Collective Thrust)
        if step_idx % OUTER_DIVIDER == 0:
            pos_ctrl.set_target_xy(tx, ty)
            alt_ctrl.set_target_altitude(tz)

            target_roll, target_pitch = pos_ctrl.compute(
                current_x=float(pos[0]),
                current_y=float(pos[1]),
                current_vx=float(vel[0]),
                current_vy=float(vel[1]),
                current_yaw=float(yaw),
            )
            target_yaw = tyaw

            raw_thrust = alt_ctrl.compute(current_z=float(pos[2]), current_vz=float(vel[2]))
            # Tilt compensation so vertical lift remains constant while banking/pitching
            tilt_cos = max(0.5, math.cos(roll) * math.cos(pitch))
            total_thrust = min(0.9*drone_params.max_thrust, raw_thrust / tilt_cos)

        # Inner loop update at 500 Hz (Attitude -> Torques -> Motor Mixer)
        att_ctrl.set_target_attitude(target_roll, target_pitch, target_yaw)
        tau_x, tau_y, tau_z = att_ctrl.compute(current_quat=quat, current_rates=rates)

        mix = mixer.allocate(total_thrust, tau_x, tau_y, tau_z)
        att_ctrl.set_saturation(*mix.saturation_dirs)

        # Log telemetry
        log_time.append(t)
        log_x.append(float(pos[0]))
        log_xd.append(pos_ctrl.target_x)
        log_y.append(float(pos[1]))
        log_yd.append(pos_ctrl.target_y)
        log_z.append(float(pos[2]))
        log_zd.append(alt_ctrl.target_z)
        log_roll.append(float(roll))
        log_rolld.append(target_roll)
        log_pitch.append(float(pitch))
        log_pitchd.append(target_pitch)
        log_yaw.append(float(yaw))
        log_yawd.append(target_yaw)

        if quit_requested(sim):
            break

        # Convert allocated motor thrusts [f0, f1, f2, f3] (N) -> rotor RPMs
        motor_rpms = motor_force2rotor_vel(mix.motor_thrusts, raw_params["rpm2thrust"])
        action = np.asarray(motor_rpms, dtype=np.float32).reshape(1, 1, 4)
        sim.rotor_vel_control(action)  # type: ignore
        if step_idx in (0, 10, 100):
            print(f"step={step_idx} raw_thrust={raw_thrust:.4f} thrusts={mix.motor_thrusts} rpms={motor_rpms} pos={pos}") #type: ignore
        sim.step(1)

        if not HEADLESS_MODE:
            sim.render()

    if log_time:
        t_arr = np.array(log_time)
        plot_position_tracking(
            time=t_arr,
            x_actual=np.array(log_x),
            x_target=np.array(log_xd),
            y_actual=np.array(log_y),
            y_target=np.array(log_yd),
            z_actual=np.array(log_z),
            z_target=np.array(log_zd),
            unit="m",
            show=False,
        )
        plot_attitude_tracking(
            time=t_arr,
            roll_actual=np.array(log_roll),
            roll_target=np.array(log_rolld),
            pitch_actual=np.array(log_pitch),
            pitch_target=np.array(log_pitchd),
            yaw_actual=np.array(log_yaw),
            yaw_target=np.array(log_yawd),
            unit="rad",
            show=True,
        )
finally:
    if sim is not None:
        sim.close()