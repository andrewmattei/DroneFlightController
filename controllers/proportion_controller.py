import math

class ProportionalController:
    def __init__(self, kp, target=0.0, dt=0.01, angle_wrap=False):
        self.kp = kp  # Proportional gain
        self.target = target  # Desired target value
        self.dt = dt  # Time step for integration
        self.error = 0.0
        self.output = 0.0
        self.angle_wrap = angle_wrap  # Whether to wrap angles to [-pi, pi]

    def compute(self, current_value):
        if self.angle_wrap:
            self.error = (self.target - current_value + math.pi) % (2 * math.pi) - math.pi
        else:
            self.error = self.target - current_value

        self.output = self.kp * self.error
        return self.output

    def set_target(self, target):
        self.target = target