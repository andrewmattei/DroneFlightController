import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from controllers.cascaded_controller import CascadedGains
from controllers.pid_controller import PIDController


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return conjugate of scalar-last quaternion [x, y, z, w]."""
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two scalar-last quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=float)


def _quat_rotate_z(q: np.ndarray) -> np.ndarray:
    """Rotate body +Z unit vector [0, 0, 1] into world frame using quaternion [x, y, z, w]."""
    x, y, z, w = q
    return np.array([
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    ], dtype=float)


class AttitudeController:
    """
    Airframe-agnostic 3-axis attitude controller with a decoupled quaternion outer loop
    and body-rate PID inner loops.

    Quaternion convention:
        Scalar-last [x, y, z, w] (matching SciPy and Crazyflow).

    Saturation contract:
        Outer P-loops bound desired body angular rates via `CascadedGains.max_rate_up`
        and `max_rate_down` (rad/s). Inner PID loops output unbounded physical body
        torques (N*m); downstream control allocation enforces motor limits and reports
        per-axis saturation via `set_saturation()`.
    """

    def __init__(
        self,
        roll_gains: CascadedGains,
        pitch_gains: CascadedGains,
        yaw_gains: CascadedGains,
        dt: float = 0.01,
    ):
        self.dt = dt
        self.roll_gains = roll_gains
        self.pitch_gains = pitch_gains
        self.yaw_gains = yaw_gains

        # Target orientation stored canonically as unit quaternion [x, y, z, w]
        self.target_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

        # Inner body-rate PID controllers (p, q, r in rad/s -> tau_x, tau_y, tau_z in N*m)
        self.roll_rate_pid = PIDController(
            kp=roll_gains.kp_inner,
            ki=roll_gains.ki_inner,
            kd=roll_gains.kd_inner,
            dt=dt,
        )
        self.pitch_rate_pid = PIDController(
            kp=pitch_gains.kp_inner,
            ki=pitch_gains.ki_inner,
            kd=pitch_gains.kd_inner,
            dt=dt,
        )
        self.yaw_rate_pid = PIDController(
            kp=yaw_gains.kp_inner,
            ki=yaw_gains.ki_inner,
            kd=yaw_gains.kd_inner,
            dt=dt,
        )

    def set_target_quaternion(self, target_quat):
        """Sets the desired orientation using a scalar-last quaternion [x, y, z, w]."""
        q = np.asarray(target_quat, dtype=float)
        if q.shape != (4,) or not np.all(np.isfinite(q)):
            raise ValueError("target_quat must be a finite 4-element vector [x, y, z, w]")
        norm = np.linalg.norm(q)
        if norm < 1e-8:
            raise ValueError("target_quat must be non-zero")
        self.target_quat = q / norm

    def set_target_attitude(self, target_roll: float, target_pitch: float, target_yaw: float):
        """Convenience setter converting extrinsic 'xyz' Euler angles (rad) to target quaternion."""
        for name, val in (("target_roll", target_roll), ("target_pitch", target_pitch), ("target_yaw", target_yaw)):
            if val is None or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number")
        self.target_quat = R.from_euler("xyz", [target_roll, target_pitch, target_yaw], degrees=False).as_quat()

    def set_saturation(self, roll_dir: int = 0, pitch_dir: int = 0, yaw_dir: int = 0):
        """Updates downstream actuator saturation state (-1, 0, or +1) for each rate loop."""
        self.roll_rate_pid.set_external_saturation(roll_dir)
        self.pitch_rate_pid.set_external_saturation(pitch_dir)
        self.yaw_rate_pid.set_external_saturation(yaw_dir)

    def _compute_attitude_error(self, current_quat: np.ndarray) -> np.ndarray:
        """
        Compute decoupled body-frame rotation error vector [e_roll, e_pitch, e_yaw] (rad)
        from current_quat to self.target_quat without Euler singularities.
        """
        q = np.asarray(current_quat, dtype=float)
        q = q / np.linalg.norm(q)
        q_des = self.target_quat

        # 1. Tilt alignment: rotate current body +Z axis to desired body +Z axis
        z_cur = _quat_rotate_z(q)
        z_des = _quat_rotate_z(q_des)

        dot_z = float(np.clip(np.dot(z_cur, z_des), -1.0, 1.0))
        cross_world = np.cross(z_cur, z_des)
        cross_norm = float(np.linalg.norm(cross_world))

        if cross_norm < 1e-8:
            if dot_z > 0.0:
                q_tilt = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
            else:
                # 180-deg flip: pick body X axis as recovery rotation axis
                q_tilt = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        else:
            # Express tilt axis in current body frame: v_body = q* (x) [v_world, 0] (x) q
            axis_world = cross_world / cross_norm
            axis_body = _quat_multiply(
                _quat_multiply(_quat_conjugate(q), np.append(axis_world, 0.0)),
                q,
            )[:3]
            tilt_angle = math.atan2(cross_norm, dot_z)
            half_tilt = 0.5 * tilt_angle
            q_tilt = np.append(axis_body * math.sin(half_tilt), math.cos(half_tilt))

        # 2. Residual yaw alignment after tilt is removed
        q_aligned = _quat_multiply(q, q_tilt)
        q_yaw = _quat_multiply(_quat_conjugate(q_aligned), q_des)
        if q_yaw[3] < 0.0:
            q_yaw = -q_yaw  # Enforce shortest rotational path

        # Extract axis-angle error vectors
        tilt_vec_norm = float(np.linalg.norm(q_tilt[:3]))
        if tilt_vec_norm < 1e-8:
            e_roll, e_pitch = 0.0, 0.0
        else:
            tilt_angle = 2.0 * math.atan2(tilt_vec_norm, float(np.clip(q_tilt[3], -1.0, 1.0)))
            tilt_err = (q_tilt[:3] / tilt_vec_norm) * tilt_angle
            e_roll, e_pitch = float(tilt_err[0]), float(tilt_err[1])

        yaw_angle = 2.0 * math.atan2(abs(float(q_yaw[2])), float(np.clip(q_yaw[3], -1.0, 1.0)))
        e_yaw = math.copysign(yaw_angle, float(q_yaw[2]))

        return np.array([e_roll, e_pitch, e_yaw], dtype=float)

    def compute(self, current_quat, current_rates):
        """
        Computes 3-axis rotational torques.

        Parameters:
            current_quat: Array-like scalar-last quaternion [x, y, z, w]
            current_rates: Tuple or Array of body angular rates [p, q, r] (rad/s)

        Returns:
            Tuple of (tau_x, tau_y, tau_z) rotational torques (N*m)
        """
        e_roll, e_pitch, e_yaw = self._compute_attitude_error(current_quat)

        # Outer proportional loops -> desired body angular rates (rad/s)
        p_des = np.clip(
            self.roll_gains.kp_outer * e_roll,
            -self.roll_gains.max_rate_down,
            self.roll_gains.max_rate_up,
        )
        q_des = np.clip(
            self.pitch_gains.kp_outer * e_pitch,
            -self.pitch_gains.max_rate_down,
            self.pitch_gains.max_rate_up,
        )
        r_des = np.clip(
            self.yaw_gains.kp_outer * e_yaw,
            -self.yaw_gains.max_rate_down,
            self.yaw_gains.max_rate_up,
        )

        # Inner PID loops -> body torques (N*m)
        self.roll_rate_pid.set_target(float(p_des))
        self.pitch_rate_pid.set_target(float(q_des))
        self.yaw_rate_pid.set_target(float(r_des))

        tau_x = self.roll_rate_pid.compute(float(current_rates[0]))
        tau_y = self.pitch_rate_pid.compute(float(current_rates[1]))
        tau_z = self.yaw_rate_pid.compute(float(current_rates[2]))

        return tau_x, tau_y, tau_z

    def reset(self):
        """Resets the internal state of all inner rate PID controllers."""
        self.roll_rate_pid.reset()
        self.pitch_rate_pid.reset()
        self.yaw_rate_pid.reset()