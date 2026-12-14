from dataclasses import dataclass
import math
import numpy as np
from config.drone_params import DroneParams


@dataclass(frozen=True)
class MixerOutput:
    """
    Immutable container for the control allocation result on a single control tick.

    Attributes:
        motor_thrusts: Shape (4,) array of feasible per-motor upward thrusts [f0, f1, f2, f3] (N),
            each guaranteed to lie within [min_motor_thrust, max_motor_thrust].
        realized_wrench: Shape (4,) array of the actual body wrench [Fz, tau_x, tau_y, tau_z]
            produced by `motor_thrusts` after actuator limits and desaturation (B @ motor_thrusts).
        saturation_dirs: Tuple of (roll_dir, pitch_dir, yaw_dir), each in {-1, 0, +1}, indicating
            whether torque demand on that axis was clipped (+1 high, -1 low, 0 unsaturated) so
            upstream rate PIDs can freeze integral windup.
    """
    motor_thrusts: np.ndarray
    realized_wrench: np.ndarray
    saturation_dirs: tuple[int, int, int]


class MotorMixer:
    """
    Control allocator mapping desired body wrenches [Fz, tau_x, tau_y, tau_z]
    to individual rotor thrusts [f0, f1, f2, f3] for a quadrotor.
    """

    def __init__(
        self,
        params: DroneParams,
        spin_dirs: tuple[int, int, int, int] = (-1, 1, -1, 1),
    ):
        self.params = params
        if self.params.motor_xy.shape != (4, 2) or not np.all(np.isfinite(self.params.motor_xy)):
            raise ValueError("params.motor_xy must be a finite 4x2 array of motor coordinates [x, y]")
        if not math.isfinite(params.kappa) or params.kappa <= 0:
            raise ValueError("params.kappa must be a positive finite number")
        if len(spin_dirs) != 4 or not all(d in (-1, 1) for d in spin_dirs):
            raise ValueError("spin_dirs must be a 4-element tuple of -1 or +1")

        self.spin_dirs = np.array(spin_dirs, dtype=float)
        self.B = self._build_allocation_matrix()
        try:
            self.B_inv = np.linalg.inv(self.B)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Allocation matrix B is singular; check motor geometry and spin_dirs") from exc

        self.min_motor_thrust = float(self.params.min_thrust) / 4.0
        self.max_motor_thrust = float(self.params.max_thrust) / 4.0
        self.thrust_span = self.max_motor_thrust - self.min_motor_thrust

    def _build_allocation_matrix(self) -> np.ndarray:
        """Construct the 4x4 forward allocation matrix B: [Fz, tau_x, tau_y, tau_z]^T = B @ f."""
        motor_xy = self.params.motor_xy
        f_row = np.ones(4, dtype=float)
        tau_x_row = motor_xy[:, 1]
        tau_y_row = -motor_xy[:, 0]
        tau_z_row = self.spin_dirs * float(self.params.kappa)
        return np.vstack([f_row, tau_x_row, tau_y_row, tau_z_row])

    def _compute_saturation_dirs(
        self,
        desired_torques: tuple[float, float, float],
        realized_torques: tuple[float, float, float],
        tol: float = 1e-6,
    ) -> tuple[int, int, int]:
        """Compare commanded vs. realized torques on (roll, pitch, yaw) for PID anti-windup."""
        sat_dirs = []
        for desired, realized in zip(desired_torques, realized_torques):
            if abs(desired) - abs(realized) > tol:
                sat_dirs.append(1 if desired > 0.0 else -1)
            else:
                sat_dirs.append(0)
        return (sat_dirs[0], sat_dirs[1], sat_dirs[2])

    def _desaturate(
        self,
        f_coll: np.ndarray,
        f_rp: np.ndarray,
        f_yaw: np.ndarray,
    ) -> np.ndarray:
        """Prioritized desaturation (Roll/Pitch > Collective Thrust > Yaw) within per-motor bounds."""
        rp_span = float(np.max(f_rp) - np.min(f_rp))
        if rp_span > self.thrust_span and rp_span > 1e-12:
            f_rp = f_rp * (self.thrust_span / rp_span)
            rp_span = self.thrust_span

        f_base = f_coll + f_rp
        min_base = float(np.min(f_base))
        max_base = float(np.max(f_base))
        if min_base < self.min_motor_thrust:
            f_base = f_base + (self.min_motor_thrust - min_base)
        elif max_base > self.max_motor_thrust:
            f_base = f_base - (max_base - self.max_motor_thrust)

        # Only allocate yaw from remaining headroom so yaw never steals collective lift or roll/pitch
        headroom_up = max(0.0, self.max_motor_thrust - float(np.max(f_base)))
        headroom_dn = max(0.0, float(np.min(f_base)) - self.min_motor_thrust)
        max_yaw_delta = min(headroom_up, headroom_dn)
        yaw_half_span = 0.5 * float(np.max(f_yaw) - np.min(f_yaw))
        if yaw_half_span > max_yaw_delta and yaw_half_span > 1e-12:
            f_yaw = f_yaw * (max_yaw_delta / yaw_half_span)

        return np.clip(f_base + f_yaw, self.min_motor_thrust, self.max_motor_thrust)

    def allocate(
        self,
        total_thrust: float,
        tau_x: float,
        tau_y: float,
        tau_z: float,
    ) -> MixerOutput:
        """Allocate a desired body wrench into feasible per-motor thrusts."""
        if not all(math.isfinite(val) for val in (total_thrust, tau_x, tau_y, tau_z)):
            raise ValueError("All desired wrench components must be finite numbers")

        f_coll = np.full(4, float(total_thrust) / 4.0, dtype=float)
        f_rp = self.B_inv[:, 1:3] @ np.array([tau_x, tau_y], dtype=float)
        f_yaw = self.B_inv[:, 3] * float(tau_z)

        motor_thrusts = self._desaturate(f_coll, f_rp, f_yaw)
        realized_wrench = self.B @ motor_thrusts
        saturation_dirs = self._compute_saturation_dirs(
            desired_torques=(float(tau_x), float(tau_y), float(tau_z)),
            realized_torques=(float(realized_wrench[1]), float(realized_wrench[2]), float(realized_wrench[3])),
        )

        return MixerOutput(
            motor_thrusts=motor_thrusts,
            realized_wrench=realized_wrench,
            saturation_dirs=saturation_dirs,
        )