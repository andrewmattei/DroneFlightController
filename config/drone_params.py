from dataclasses import dataclass, field
import numpy as np
from controllers.cascaded_controller import CascadedGains

@dataclass
class DroneParams:
    """Physical specifications and airframe constants of the quadrotor."""
    # Mandatory physical specs (with default values matching Crazyflie 2.1)
    mass: float = 0.04338               # Total mass (kg)
    arm_length: float = 0.05            # Distance from CoM to motor center (m)
    min_thrust: float = 0.0             # Minimum collective thrust (N)
    max_thrust: float = 0.588           # Maximum collective thrust (N)
    
    # Moments of inertia [Ixx, Iyy, Izz] (kg*m^2) from MuJoCo XML diaginertia
    inertia: np.ndarray = field(
        default_factory=lambda: np.array([2.3951e-5, 2.3951e-5, 3.2347e-5])
    )
    
    # Motor offset coordinates [x, y] relative to CoM in body frame (m)
    motor_xy: np.ndarray = field(
        default_factory=lambda: np.array([
            [ 0.03536, -0.03536],  # Motor 0 (Front Right)
            [-0.03536, -0.03536],  # Motor 1 (Rear Right)
            [-0.03536,  0.03536],  # Motor 2 (Rear Left)
            [ 0.03536,  0.03536],  # Motor 3 (Front Left)
        ])
    )
    
    # Drag torque to thrust ratio (N*m / N)
    kappa: float = 0.00596

@dataclass
class FlightControlGains:
    """Tuning gains for all controller channels for a specific drone."""
    altitude: CascadedGains
    roll: CascadedGains
    pitch: CascadedGains
    yaw: CascadedGains