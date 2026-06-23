"""
Shared physics post-processing for generated trajectories.
Applies velocity-vector clamping (speed + acceleration + direction) to ensure
physical realism regardless of the generation method.
"""
import math
import numpy as np

# Physics bounds (same as DiffSCTG)
MAX_SPEED = 15.0        # m/s
MAX_ACCEL = 3.0         # m/s²
MAX_DECEL = 6.0         # m/s²
DT = 0.1                # timestep
MAX_DV_ACCEL = MAX_ACCEL * DT   # 0.3 m/s velocity change per step
MAX_DV_DECEL = MAX_DECEL * DT   # 0.6 m/s velocity change per step


def clamp_trajectory_physics(
    trajectory: np.ndarray,
    dt: float = DT,
) -> np.ndarray:
    """
    Apply velocity-vector physics clamping to a generated trajectory.

    Args:
        trajectory: (T, D) array with layout:
            [ego_x, ego_y, ego_vx, ego_vy, ego_yaw,
             agent_x, agent_y, agent_vx, agent_vy, agent_yaw,
             rel_x, rel_y, rel_vx, rel_vy]
        dt: timestep in seconds

    Returns:
        Corrected trajectory with same shape and layout.
    """
    T = len(trajectory)
    result = trajectory.copy()

    max_dv_accel = MAX_ACCEL * dt
    max_dv_decel = MAX_DECEL * dt

    def clamp_vehicle(vx_col, vy_col, x_col, y_col, yaw_col):
        prev_vx = float(result[0, vx_col])
        prev_vy = float(result[0, vy_col])

        for i in range(T):
            raw_vx = float(result[i, vx_col])
            raw_vy = float(result[i, vy_col])

            # 1. Hard speed cap
            speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy)
            if speed > MAX_SPEED:
                scale = MAX_SPEED / speed
                raw_vx *= scale
                raw_vy *= scale

            # 2. Velocity vector change clamp
            dvx = raw_vx - prev_vx
            dvy = raw_vy - prev_vy
            dv = math.sqrt(dvx * dvx + dvy * dvy)

            prev_speed = math.sqrt(prev_vx * prev_vx + prev_vy * prev_vy)
            if prev_speed > 0.01 and dv > 1e-9:
                dv_along = (dvx * prev_vx + dvy * prev_vy) / prev_speed
                max_dv = max_dv_accel if dv_along > 0 else max_dv_decel
            else:
                max_dv = max_dv_accel

            if dv > max_dv:
                raw_vx = prev_vx + dvx * max_dv / dv
                raw_vy = prev_vy + dvy * max_dv / dv

            result[i, vx_col] = raw_vx
            result[i, vy_col] = raw_vy

            # 3. Reconstruct position from clamped velocity
            if i > 0:
                result[i, x_col] = result[i - 1, x_col] + raw_vx * dt
                result[i, y_col] = result[i - 1, y_col] + raw_vy * dt

            # 4. Update yaw
            speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy)
            new_yaw = math.atan2(raw_vy, raw_vx) if speed > 0.05 else (
                float(result[i - 1, yaw_col]) if i > 0 else float(result[i, yaw_col]))
            result[i, yaw_col] = new_yaw

            prev_vx = raw_vx
            prev_vy = raw_vy

    # Clamp ego vehicle: cols 0=x, 1=y, 2=vx, 3=vy, 4=yaw
    clamp_vehicle(vx_col=2, vy_col=3, x_col=0, y_col=1, yaw_col=4)

    # Clamp agent vehicle: cols 5=x, 6=y, 7=vx, 8=vy, 9=yaw
    clamp_vehicle(vx_col=7, vy_col=8, x_col=5, y_col=6, yaw_col=9)

    # Recompute relative features from clamped states
    for i in range(T):
        result[i, 10] = result[i, 0] - result[i, 5]   # rel_x
        result[i, 11] = result[i, 1] - result[i, 6]   # rel_y
        result[i, 12] = result[i, 2] - result[i, 7]   # rel_vx
        result[i, 13] = result[i, 3] - result[i, 8]   # rel_vy

    return result
