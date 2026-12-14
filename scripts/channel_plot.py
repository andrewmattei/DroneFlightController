import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np


def _plot_channel(
    ax: Axes,
    time: np.ndarray,
    actual: np.ndarray,
    target: float | np.ndarray,
    label: str,
    unit: str,
    color_act: str,
    color_err: str,
):
    """Renders tracking and error curves for an individual controller channel on a unified axis."""
    actual = np.asarray(actual)
    target_arr = (
        np.full_like(time, target) if np.isscalar(target) else np.asarray(target)
    )
    # Standard tracking error: e(t) = target(t) - actual(t)
    error = target_arr - actual

    # Target, Actual, and Error curves on a SINGLE unified axis
    (l_tgt,) = ax.plot(
        time,
        target_arr,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Target {label}",
    )

    (l_act,) = ax.plot(
        time, actual, color=color_act, linewidth=2, label=f"Actual {label}"
    )

    (l_err,) = ax.plot(
        time, error, color=color_err, linestyle="-.", linewidth=1.5, label=f"{label} Error"
    )

    ax.set_ylabel(f"{label} ({unit})", color="black")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.axhline(0, color="black", linestyle=":", alpha=0.4)

    lines = [l_tgt, l_act, l_err]
    ax.legend(lines, [str(line.get_label()) for line in lines], loc="upper right")
    ax.set_title(f"{label} Tracking Performance")


def plot_tracking_performance(
    time: np.ndarray,
    ch1_actual: np.ndarray,
    ch1_target: float | np.ndarray,
    ch1_label: str = "Position",
    ch1_unit: str = "m",
    ch2_actual: np.ndarray | None = None,
    ch2_target: float | np.ndarray | None = None,
    ch2_label: str = "Velocity",
    ch2_unit: str = "m/s",
    show: bool = True,
    save_path: str | None = None,
):
    """Plots tracking and error across one or two controller variables."""
    time = np.asarray(time)
    has_ch2 = ch2_actual is not None and ch2_target is not None

    if has_ch2:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        _plot_channel(
            ax1, time, ch1_actual, ch1_target, ch1_label, ch1_unit, "tab:blue", "tab:red"
        )
        _plot_channel(
            ax2, time, ch2_actual, ch2_target, ch2_label, ch2_unit, "tab:green", "tab:orange" # type: ignore
        ) 
        ax2.set_xlabel("Time (s)")
        axes = (ax1, ax2)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(10, 5))
        _plot_channel(
            ax1, time, ch1_actual, ch1_target, ch1_label, ch1_unit, "tab:blue", "tab:red"
        )
        ax1.set_xlabel("Time (s)")
        axes = (ax1,)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes



def plot_attitude_tracking(
    time: np.ndarray,
    roll_actual: np.ndarray,
    roll_target: np.ndarray,
    pitch_actual: np.ndarray,
    pitch_target: np.ndarray,
    yaw_actual: np.ndarray,
    yaw_target: np.ndarray,
    unit: str = "rad",
    show: bool = True,
):
    """Plot 3-axis attitude tracking (Roll, Pitch, Yaw) with target and actual traces."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    channels = [
        ("Roll Angle", roll_actual, roll_target, "tab:blue"),
        ("Pitch Angle", pitch_actual, pitch_target, "tab:green"),
        ("Yaw Angle", yaw_actual, yaw_target, "tab:purple"),
    ]

    for ax, (label, actual, target, actual_color) in zip(axes, channels):
        ax.plot(time, target, "k--", linewidth=1.3, label=f"Target {label}")
        ax.plot(time, actual, color=actual_color, linewidth=1.6, label=f"Actual {label}")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_ylabel(f"{label} ({unit})")
        ax.set_title(f"{label} Tracking Performance")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes

def plot_position_tracking(
    time: np.ndarray,
    x_actual: np.ndarray,
    x_target: np.ndarray,
    y_actual: np.ndarray,
    y_target: np.ndarray,
    z_actual: np.ndarray,
    z_target: np.ndarray,
    unit: str = "m",
    show: bool = True,
):
    """Plot 3-axis world position tracking (X, Y, Z) with target and actual traces."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    channels = [
        ("X Position", x_actual, x_target, "tab:blue"),
        ("Y Position", y_actual, y_target, "tab:green"),
        ("Z Altitude", z_actual, z_target, "tab:purple"),
    ]

    for ax, (label, actual, target, actual_color) in zip(axes, channels):
        ax.plot(time, target, "k--", linewidth=1.3, label=f"Target {label}")
        ax.plot(time, actual, color=actual_color, linewidth=1.6, label=f"Actual {label}")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_ylabel(f"{label} ({unit})")
        ax.set_title(f"{label} Tracking Performance")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()

    if show:
        plt.show()

    return fig, axes