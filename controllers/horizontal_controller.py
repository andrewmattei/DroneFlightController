import math
from controllers.cascaded_controller import CascadedController, CascadedGains

G = 9.80665  # Acceleration due to gravity (m/s^2)


class HorizontalPositionController:
    """
    Cascaded XY horizontal position controller (Position P -> Velocity PID -> Desired Roll/Pitch)
    operating in a right-handed FLU world frame (+X forward, +Y left, +Z up).
    """

    def __init__(
        self,
        x_gains: CascadedGains,
        y_gains: CascadedGains,
        dt: float = 0.01,
        max_tilt_rad: float = 0.35,
    ):
        """
        Initialize X and Y cascaded position-velocity loops with tilt-derived acceleration bounds.

        Steps:
            1. Validate `dt > 0` and `0 < max_tilt_rad < pi / 2` (both finite).
            2. Compute `max_horiz_accel = G * math.tan(max_tilt_rad)` so inner velocity PIDs
               saturate cleanly at the maximum physical horizontal acceleration allowed by tilt.
            3. Instantiate `self.x_loop` and `self.y_loop` using `CascadedController` with
               `min_inner_out=-max_horiz_accel` and `max_inner_out=max_horiz_accel`.

        Parameters:
            x_gains: Cascaded gains for world X position (outer P) and X velocity (inner PID).
            y_gains: Cascaded gains for world Y position (outer P) and Y velocity (inner PID).
            dt: Control loop timestep in seconds.
            max_tilt_rad: Maximum commanded roll or pitch magnitude in radians (default ~20 deg).
        """
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("dt must be a finite, positive number")
        if not (math.isfinite(max_tilt_rad) and 0.0 < max_tilt_rad < math.pi / 2.0):
            raise ValueError("max_tilt_rad must be a finite number in (0, pi/2)")
        
        self.max_tilt_rad = max_tilt_rad
        self.max_horiz_accel = G * math.tan(max_tilt_rad)

        self.x_loop = CascadedController(x_gains, dt, min_inner_out=-self.max_horiz_accel, max_inner_out=self.max_horiz_accel)
        self.y_loop = CascadedController(y_gains, dt, min_inner_out=-self.max_horiz_accel, max_inner_out=self.max_horiz_accel)

    def set_target_xy(self, target_x: float, target_y: float):
        """
        Set the desired horizontal position setpoint (target_x, target_y) in meters.

        Steps:
            1. Validate that both `target_x` and `target_y` are finite numbers.
            2. Forward targets to `self.x_loop.set_target(...)` and `self.y_loop.set_target(...)`.
        """
        if not (math.isfinite(target_x) and math.isfinite(target_y)):
            raise ValueError("target_x and target_y must be finite numbers")
        
        self.x_loop.set_target(target_x)
        self.y_loop.set_target(target_y)

    def _accel_to_attitude(
        self,
        ax_des: float,
        ay_des: float,
        current_yaw: float,
    ) -> tuple[float, float]:
        """
        Convert desired world-frame horizontal accelerations (ax_des, ay_des) and current
        heading `current_yaw` (rad) into desired (target_roll, target_pitch) angles (rad).

        Steps:
            1. Rotate world (ax_des, ay_des) into the yaw-aligned horizontal frame (a_fwd, a_left).
            2. Apply small-angle gravity inversion:
                 roll_des  = -a_left / G = (sin(yaw) * ax_des - cos(yaw) * ay_des) / G
                 pitch_des =  a_fwd  / G = (cos(yaw) * ax_des + sin(yaw) * ay_des) / G
            3. Clamp both `roll_des` and `pitch_des` to [-self.max_tilt_rad, self.max_tilt_rad].

        Returns:
            Tuple of (target_roll, target_pitch) in radians.
        """
        a_fwd =  ax_des * math.cos(current_yaw) + ay_des * math.sin(current_yaw)
        a_left = -ax_des * math.sin(current_yaw) + ay_des * math.cos(current_yaw)

        roll_des  = -a_left / G
        pitch_des = a_fwd / G

        roll_des  = max(-self.max_tilt_rad, min(self.max_tilt_rad, roll_des))
        pitch_des = max(-self.max_tilt_rad, min(self.max_tilt_rad, pitch_des))

        return roll_des, pitch_des

    def compute(
        self,
        current_x: float,
        current_y: float,
        current_vx: float,
        current_vy: float,
        current_yaw: float,
    ) -> tuple[float, float]:
        """
        Compute desired roll and pitch angles to track the target XY position.

        Steps:
            1. Validate that all inputs are finite numbers.
            2. Compute desired world accelerations:
                 ax_des = self.x_loop.compute(current_x, current_vx)
                 ay_des = self.y_loop.compute(current_y, current_vy)
            3. Convert (ax_des, ay_des) to (target_roll, target_pitch) via `_accel_to_attitude()`.

        Returns:
            Tuple of (target_roll, target_pitch) in radians for `AttitudeController`.
        """
        if not all(math.isfinite(val) for val in (current_x, current_y, current_vx, current_vy, current_yaw)):
            raise ValueError("All current state inputs must be finite numbers")

        ax_des = self.x_loop.compute(current_x, current_vx)
        ay_des = self.y_loop.compute(current_y, current_vy)

        return self._accel_to_attitude(ax_des, ay_des, current_yaw)

    def reset(self):
        """Reset the internal integral/derivative state of both X and Y velocity PID loops."""
        self.x_loop.reset()
        self.y_loop.reset()

    @property
    def target_x(self) -> float:
        """Expose outer X position target (m) for telemetry."""
        return float(self.x_loop.outer_controller.target)

    @property
    def target_y(self) -> float:
        """Expose outer Y position target (m) for telemetry."""
        return float(self.y_loop.outer_controller.target)

    @property
    def target_vx(self) -> float:
        """Expose inner X velocity target (m/s) for telemetry."""
        return float(self.x_loop.inner_controller.target)

    @property
    def target_vy(self) -> float:
        """Expose inner Y velocity target (m/s) for telemetry."""
        return float(self.y_loop.inner_controller.target)