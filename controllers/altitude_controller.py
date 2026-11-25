from controllers.cascaded_controller import CascadedGains, CascadedController
from config.drone_params import DroneParams

G = 9.80665  # Acceleration due to gravity (m/s^2)

class AltitudeController:
    """Controls the altitude (vertical position) of a drone using a cascaded PID loop."""
    def __init__(self, gains: CascadedGains, params: DroneParams, dt: float = 0.01):
        self.params = params
        
        # Calculate physics-based acceleration bounds once using drone params
        min_accel = (self.params.min_thrust / self.params.mass) - G
        max_accel = (self.params.max_thrust / self.params.mass) - G
        
        self.cascaded_loop = CascadedController(
            gains=gains,
            dt=dt,
            min_inner_out=min_accel,
            max_inner_out=max_accel
        )

    def compute(self, current_z, current_vz):
        pid_accel = self.cascaded_loop.compute(current_z, current_vz)
        
        # Convert acceleration output back to collective thrust force using drone mass
        total_thrust = self.params.mass * (G + pid_accel)
        return max(self.params.min_thrust, min(self.params.max_thrust, total_thrust))

    def set_target_altitude(self, target_z):
        self.cascaded_loop.set_target(target_z)

    def reset(self):
        """Resets the internal state of the controller."""
        self.cascaded_loop.reset()
        
    @property
    def target_z(self):
        """Expose outer loop target for telemetry."""
        return self.cascaded_loop.outer_controller.target
        
    @property
    def target_vz(self):
        """Expose inner loop target for telemetry."""
        return self.cascaded_loop.inner_controller.target