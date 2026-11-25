import math

class PIDController:
    def __init__(self, kp, ki, kd, target=0.0, dt=0.01, min_output=None, max_output=None):
        for name, gain in (("kp", kp), ("ki", ki), ("kd", kd)):
            if gain is None or not math.isfinite(gain) or gain < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")

        if target is None or not math.isfinite(target):
            raise ValueError("target must be a finite number")

        if dt is None or not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite, positive number")

        if min_output is not None and not math.isfinite(min_output):
            raise ValueError("min_output must be a finite number or None")
        if max_output is not None and not math.isfinite(max_output):
            raise ValueError("max_output must be a finite number or None")
        if min_output is not None and max_output is not None and min_output > max_output:
            raise ValueError("min_output cannot be greater than max_output")

        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.target = float(target)
        self.dt = float(dt)

        # Output Saturation Limits
        self.min_output = float(min_output) if min_output is not None else None
        self.max_output = float(max_output) if max_output is not None else None

        self.error = 0.0
        self.i_error = 0.0
        self.last_value = None
        self.d_error = 0.0
        self.output = 0.0
        self.external_sat_dir = 0  # +1: saturated high, -1: saturated low, 0: unsaturated

    def compute(self, current_value):
        # Calculate proportional error and derivative-on-measurement
        self.error = self.target - current_value
        if self.last_value is None:
            self.d_error = 0.0
        else:
            self.d_error = -(current_value - self.last_value) / self.dt

        # Calculate P and D terms
        p_term = self.kp * self.error
        d_term = self.kd * self.d_error

        # Evaluate candidate output with proposed integral step
        candidate_i_error = self.i_error + self.error * self.dt
        raw_output = p_term + (self.ki * candidate_i_error) + d_term

        is_max_saturated = (
            (self.max_output is not None and raw_output >= self.max_output)
            or self.external_sat_dir > 0
        )
        is_min_saturated = (
            (self.min_output is not None and raw_output <= self.min_output)
            or self.external_sat_dir < 0
        )

        # Only commit integral error if it won't push us further into saturation
        if not ((is_max_saturated and self.error > 0) or (is_min_saturated and self.error < 0)):
            self.i_error = candidate_i_error

        self.output = p_term + (self.ki * self.i_error) + d_term

        if self.max_output is not None:
            self.output = min(self.output, self.max_output)
        if self.min_output is not None:
            self.output = max(self.output, self.min_output)

        self.last_value = current_value
        return self.output

    def set_external_saturation(self, direction: int):
        """Notify the controller of downstream actuator saturation (+1 high, -1 low, 0 none)."""
        if direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0, or 1")
        self.external_sat_dir = direction

    def set_target(self, target):
        if target is None or not math.isfinite(target):
            raise ValueError("target must be a finite number")
        self.target = float(target)

    def reset(self):
        """Reset dynamic controller state while preserving configuration and target."""
        self.error = 0.0
        self.i_error = 0.0
        self.last_value = None
        self.d_error = 0.0
        self.output = 0.0
        self.external_sat_dir = 0