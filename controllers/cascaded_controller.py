import math
from dataclasses import dataclass
from controllers.pid_controller import PIDController
from controllers.proportion_controller import ProportionalController

@dataclass
class CascadedGains:
    """Configuration bundle for a single cascaded axis."""
    kp_outer: float
    kp_inner: float
    ki_inner: float = 0.0
    kd_inner: float = 0.0
    max_rate_up: float = float('inf')    # e.g., max climb rate or max roll rate (>= 0)
    max_rate_down: float = float('inf')  # Kept positive (>= 0); applied as -max_rate_down internally

    def __post_init__(self):
        for name, gain in (
            ("kp_outer", self.kp_outer),
            ("kp_inner", self.kp_inner),
            ("ki_inner", self.ki_inner),
            ("kd_inner", self.kd_inner),
        ):
            if gain is None or not math.isfinite(gain) or gain < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")

        for name, limit in (
            ("max_rate_up", self.max_rate_up),
            ("max_rate_down", self.max_rate_down),
        ):
            if limit is None or math.isnan(limit) or limit < 0:
                raise ValueError(f"{name} must be a non-negative number (or inf)")

        self.kp_outer = float(self.kp_outer)
        self.kp_inner = float(self.kp_inner)
        self.ki_inner = float(self.ki_inner)
        self.kd_inner = float(self.kd_inner)
        self.max_rate_up = float(self.max_rate_up)
        self.max_rate_down = float(self.max_rate_down)


class CascadedController:
    def __init__(
        self,
        gains: CascadedGains,
        dt: float,
        min_inner_out: float | None = None,
        max_inner_out: float | None = None,
        angle_wrap: bool = False
    ):
        self.gains = gains

        self.outer_controller = ProportionalController(
            kp=gains.kp_outer,
            dt=dt,
            angle_wrap=angle_wrap
        )

        self.inner_controller = PIDController(
            kp=gains.kp_inner,
            ki=gains.ki_inner,
            kd=gains.kd_inner,
            dt=dt,
            min_output=min_inner_out,
            max_output=max_inner_out
        )

    def compute(self, current_pos, current_rate):
        desired_rate = self.outer_controller.compute(current_pos)

        # Asymmetric Saturation
        desired_rate = max(-self.gains.max_rate_down, min(self.gains.max_rate_up, desired_rate))

        self.inner_controller.set_target(desired_rate)
        return self.inner_controller.compute(current_rate)

    def set_target(self, target):
        self.outer_controller.set_target(target)

    def reset(self):
        self.inner_controller.reset()