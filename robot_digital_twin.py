"""4-DOF robot arm digital twin: RRT planning, rigid-body dynamics and a
PD / PID / computed-torque comparison under payload and disturbance changes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEEDS = (11, 29, 47)
CONTROLLERS = ("PD + gravity", "PID + gravity", "Computed torque")
CONTROLLER_COLORS = ("tab:orange", "tab:green", "tab:blue")


@dataclass(frozen=True)
class RobotParameters:
    base_height_m: float = 0.18
    link_lengths_m: tuple[float, float, float] = (0.42, 0.34, 0.22)
    link_masses_kg: tuple[float, float, float] = (3.2, 2.3, 1.1)
    joint_lower_rad: tuple[float, float, float, float] = (
        -math.pi, math.radians(-70), math.radians(-125), math.radians(-110)
    )
    joint_upper_rad: tuple[float, float, float, float] = (
        math.pi, math.radians(100), math.radians(125), math.radians(110)
    )
    torque_limits_nm: tuple[float, float, float, float] = (82.0, 76.0, 54.0, 26.0)
    link_radius_m: float = 0.035
    viscous_friction_nm_s_rad: tuple[float, float, float, float] = (0.55, 0.42, 0.28, 0.16)
    coulomb_friction_nm: tuple[float, float, float, float] = (0.45, 0.36, 0.22, 0.12)


@dataclass(frozen=True)
class SphereObstacle:
    name: str
    center_m: tuple[float, float, float]
    radius_m: float


@dataclass(frozen=True)
class Scenario:
    name: str
    actual_payload_kg: float
    disturbance_nm: tuple[float, float, float, float]
    disturbance_start_s: float
    disturbance_end_s: float
    mass_scale: float = 1.0
    description: str = ""


ROBOT = RobotParameters()
LOWER = np.asarray(ROBOT.joint_lower_rad)
UPPER = np.asarray(ROBOT.joint_upper_rad)
TORQUE_LIMITS = np.asarray(ROBOT.torque_limits_nm)
LINK_MASSES = np.asarray(ROBOT.link_masses_kg)
VISCOUS = np.asarray(ROBOT.viscous_friction_nm_s_rad)
COULOMB = np.asarray(ROBOT.coulomb_friction_nm)
GRAVITY_M_S2 = 9.81
MODEL_PAYLOAD_KG = 0.50

OBSTACLES = (
    SphereObstacle("central_fixture", (0.48, -0.18, 0.54), 0.115),
    SphereObstacle("upper_fixture", (0.12, 0.42, 0.70), 0.095),
)

SCENARIOS = (
    Scenario("nominal", 0.50, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0,
             description="Matched payload with no external disturbance."),
    Scenario("heavy_payload", 2.00, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0,
             description="Four-times payload with a controller model fixed at 0.5 kg."),
    Scenario("torque_disturbance", 0.50, (8.0, -10.0, 7.0, -4.0), 4.0, 4.7,
             description="A 0.7-second multi-joint torque impulse."),
    Scenario("combined_stress", 2.00, (10.0, -13.0, 9.0, -5.0), 4.0, 4.9, 1.12,
             description="Heavy payload, inertia mismatch and a stronger disturbance."),
)


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def joint_points(q: np.ndarray) -> np.ndarray:
    """Return base, shoulder, elbow, wrist, and tool points."""
    q1, q2, q3, q4 = q
    points = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, ROBOT.base_height_m])]
    radial, z = 0.0, ROBOT.base_height_m
    for length, angle in zip(ROBOT.link_lengths_m, (q2, q2 + q3, q2 + q3 + q4)):
        radial += length * math.cos(angle)
        z += length * math.sin(angle)
        points.append(np.array([radial * math.cos(q1), radial * math.sin(q1), z]))
    return np.asarray(points)


def forward_kinematics(q: np.ndarray) -> tuple[np.ndarray, float]:
    return joint_points(q)[-1], float(q[1] + q[2] + q[3])


def link_com_positions(q: np.ndarray) -> np.ndarray:
    points = joint_points(q)
    return 0.5 * (points[1:4] + points[2:5])


def numerical_jacobian(function, q: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    baseline = np.asarray(function(q), dtype=float).reshape(-1)
    jacobian = np.empty((baseline.size, 4))
    for index in range(4):
        offset = np.zeros(4)
        offset[index] = epsilon
        plus = np.asarray(function(q + offset), dtype=float).reshape(-1)
        minus = np.asarray(function(q - offset), dtype=float).reshape(-1)
        jacobian[:, index] = (plus - minus) / (2.0 * epsilon)
    return jacobian


LINK_LENGTHS = np.asarray(ROBOT.link_lengths_m)
ROTOR_INERTIA = np.diag([0.11, 0.085, 0.052, 0.021])


def point_jacobians(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Jacobians of the three link centres of mass and the tool point.

    Base yaw + three pitch joints, so every point is (r cos q1, r sin q1, z).
    Returns (com_jacobians[3, 3, 4], tool_jacobian[3, 4]).
    """
    phi = np.cumsum(q[1:])
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    radial = np.concatenate([[0.0], np.cumsum(LINK_LENGTHS * cos_phi)])
    d_radial = np.zeros((4, 4))
    d_height = np.zeros((4, 4))
    for point in range(1, 4):
        for joint in range(1, 4):
            segments = range(joint - 1, point)
            d_radial[point, joint] = -sum(LINK_LENGTHS[k] * sin_phi[k] for k in segments)
            d_height[point, joint] = sum(LINK_LENGTHS[k] * cos_phi[k] for k in segments)
    c1, s1 = math.cos(q[0]), math.sin(q[0])
    jacobians = np.zeros((4, 3, 4))
    jacobians[:, 0, 0] = -radial * s1
    jacobians[:, 1, 0] = radial * c1
    jacobians[:, 0, 1:] = d_radial[:, 1:] * c1
    jacobians[:, 1, 1:] = d_radial[:, 1:] * s1
    jacobians[:, 2, 1:] = d_height[:, 1:]
    com_jacobians = 0.5 * (jacobians[:3] + jacobians[1:4])
    return com_jacobians, jacobians[3]


def mass_matrix(q: np.ndarray, payload_kg: float, mass_scale: float = 1.0) -> np.ndarray:
    com_jacobians, tool_jacobian = point_jacobians(q)
    matrix = ROTOR_INERTIA.copy()
    for mass, jacobian in zip(LINK_MASSES * mass_scale, com_jacobians):
        matrix += mass * jacobian.T @ jacobian
    matrix += payload_kg * tool_jacobian.T @ tool_jacobian
    matrix += np.eye(4) * 1e-3
    return matrix


def potential_energy(q: np.ndarray, payload_kg: float, mass_scale: float = 1.0) -> float:
    coms = link_com_positions(q)
    tool = forward_kinematics(q)[0]
    return float(
        GRAVITY_M_S2 * np.dot(LINK_MASSES * mass_scale, coms[:, 2])
        + GRAVITY_M_S2 * payload_kg * tool[2]
    )


def gravity_vector(q: np.ndarray, payload_kg: float, mass_scale: float = 1.0) -> np.ndarray:
    """Exact gradient of potential energy (analytic Jacobian z-rows)."""
    com_jacobians, tool_jacobian = point_jacobians(q)
    gravity = GRAVITY_M_S2 * payload_kg * tool_jacobian[2]
    for mass, jacobian in zip(LINK_MASSES * mass_scale, com_jacobians):
        gravity = gravity + GRAVITY_M_S2 * mass * jacobian[2]
    return gravity


def coriolis_vector(q: np.ndarray, qd: np.ndarray, payload_kg: float, mass_scale: float = 1.0) -> np.ndarray:
    """Exact Coriolis/centrifugal vector C(q, qd) qd from Christoffel symbols.

    c_i = sum_k (dM/dq_k qd)_i qd_k - 0.5 qd^T (dM/dq_i) qd. M does not depend
    on the base yaw angle, so dM/dq_1 = 0.
    """
    epsilon = 1e-6
    derivatives = np.zeros((4, 4, 4))
    for joint in range(1, 4):
        offset = np.zeros(4)
        offset[joint] = epsilon
        derivatives[joint] = (
            mass_matrix(q + offset, payload_kg, mass_scale)
            - mass_matrix(q - offset, payload_kg, mass_scale)
        ) / (2.0 * epsilon)
    m_dot = np.tensordot(qd, derivatives, axes=(0, 0))
    quadratic = np.array([qd @ derivatives[i] @ qd for i in range(4)])
    return m_dot @ qd - 0.5 * quadratic


def friction_vector(qd: np.ndarray) -> np.ndarray:
    return VISCOUS * qd + COULOMB * np.tanh(qd / 0.03)


def point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    segment = end - start
    denominator = float(np.dot(segment, segment))
    if denominator < 1e-12:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * segment)))


def configuration_clearance(q: np.ndarray) -> float:
    points = joint_points(q)
    clearance = np.inf
    for obstacle in OBSTACLES:
        center = np.asarray(obstacle.center_m)
        for start, end in zip(points[1:-1], points[2:]):
            gap = point_segment_distance(center, start, end) - obstacle.radius_m - ROBOT.link_radius_m
            clearance = min(clearance, gap)
    clearance = min(clearance, float(np.min(points[2:, 2]) - ROBOT.link_radius_m))
    return float(clearance)


PLANNING_JOINT_MARGIN_RAD = math.radians(10.0)


def configuration_is_valid(q: np.ndarray, safety_margin_m: float = 0.0, joint_margin_rad: float = 0.0) -> bool:
    return bool(
        np.all(q >= LOWER + joint_margin_rad) and np.all(q <= UPPER - joint_margin_rad)
        and configuration_clearance(q) >= safety_margin_m
    )


def edge_is_valid(start: np.ndarray, end: np.ndarray, safety_margin_m: float = 0.012) -> bool:
    steps = max(2, int(math.ceil(np.max(np.abs(end - start)) / math.radians(2.0))))
    return all(
        configuration_is_valid(q, safety_margin_m, PLANNING_JOINT_MARGIN_RAD)
        for q in np.linspace(start, end, steps)
    )


def solve_inverse_kinematics(position: np.ndarray, pitch: float, guess: np.ndarray) -> np.ndarray:
    guess = np.clip(guess, LOWER + 1e-6, UPPER - 1e-6)

    def residual(q: np.ndarray) -> np.ndarray:
        achieved, achieved_pitch = forward_kinematics(q)
        pitch_error = float(wrap_angle(achieved_pitch - pitch))
        return np.concatenate([achieved - position, [0.04 * pitch_error], 0.0002 * (q - guess)])

    solution = least_squares(
        residual, guess, bounds=(LOWER, UPPER), xtol=1e-11, ftol=1e-11,
        gtol=1e-11, max_nfev=800,
    )
    error = np.linalg.norm(forward_kinematics(solution.x)[0] - position)
    if not solution.success or error > 0.006:
        raise RuntimeError(f"Inverse kinematics failed with {error * 1000:.2f} mm error")
    return solution.x


def plan_rrt(start: np.ndarray, goal: np.ndarray, seed: int = 2026) -> np.ndarray:
    """Deterministic obstacle-aware RRT with collision-checked edges."""
    if not configuration_is_valid(start, 0.01) or not configuration_is_valid(goal, 0.01):
        raise ValueError("Start or goal configuration is not collision-free")
    if edge_is_valid(start, goal):
        return np.asarray([start, goal])

    rng = np.random.default_rng(seed)
    # A fast bridge search solves uncomplicated scenes before growing the tree.
    for _ in range(2500):
        bridge = rng.uniform(LOWER + PLANNING_JOINT_MARGIN_RAD, UPPER - PLANNING_JOINT_MARGIN_RAD)
        if edge_is_valid(start, bridge) and edge_is_valid(bridge, goal):
            return np.asarray([start, bridge, goal])

    nodes = [start.copy()]
    parents = [-1]
    scale = UPPER - LOWER
    for _ in range(12000):
        sample = goal if rng.random() < 0.20 else rng.uniform(LOWER + PLANNING_JOINT_MARGIN_RAD, UPPER - PLANNING_JOINT_MARGIN_RAD)
        node_array = np.asarray(nodes)
        distances = np.linalg.norm((node_array - sample) / scale, axis=1)
        nearest_index = int(np.argmin(distances))
        direction = sample - nodes[nearest_index]
        norm = float(np.linalg.norm(direction))
        if norm < 1e-9:
            continue
        candidate = nodes[nearest_index] + direction * min(1.0, math.radians(14.0) / norm)
        candidate = np.clip(candidate, LOWER, UPPER)
        if not edge_is_valid(nodes[nearest_index], candidate):
            continue
        nodes.append(candidate)
        parents.append(nearest_index)
        if np.linalg.norm(candidate - goal) < math.radians(24.0) and edge_is_valid(candidate, goal):
            nodes.append(goal.copy())
            parents.append(len(nodes) - 2)
            break
    else:
        raise RuntimeError("RRT did not find a collision-free route")

    indices = [len(nodes) - 1]
    while parents[indices[-1]] >= 0:
        indices.append(parents[indices[-1]])
    path = np.asarray([nodes[index] for index in reversed(indices)])

    # Deterministic shortcutting removes unnecessary RRT zigzags.
    shortcut_rng = np.random.default_rng(seed + 1)
    for _ in range(500):
        if len(path) <= 2:
            break
        first, second = sorted(shortcut_rng.choice(len(path), 2, replace=False))
        if second <= first + 1:
            continue
        if edge_is_valid(path[first], path[second]):
            path = np.vstack([path[: first + 1], path[second:]])
    return path


def reference_trajectory(path: np.ndarray, duration_s: float = 10.0, dt_s: float = 0.001):
    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    coordinates = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    coordinates /= coordinates[-1]
    interpolator = PchipInterpolator(coordinates, path, axis=0)
    time = np.arange(0.0, duration_s + 0.5 * dt_s, dt_s)
    tau = time / duration_s
    smooth_progress = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    q = interpolator(smooth_progress)
    qd = np.gradient(q, dt_s, axis=0, edge_order=2)
    qdd = np.gradient(qd, dt_s, axis=0, edge_order=2)
    return time, q, qd, qdd


START_POSITION = np.array([0.62, 0.18, 0.46])
GOAL_POSITION = np.array([0.34, -0.54, 0.61])
START_PITCH = math.radians(-18.0)
GOAL_PITCH = math.radians(-32.0)
START_GUESS = np.array([math.atan2(START_POSITION[1], START_POSITION[0]), 0.3, 0.6, -0.8])
JOINT_LIMIT_MARGIN_RAD = math.radians(15.0)


def joint_limit_margin(q: np.ndarray) -> float:
    return float(np.min(np.minimum(q - LOWER, UPPER - q)))


def solve_inverse_kinematics_max_margin(position: np.ndarray, pitch: float) -> np.ndarray:
    """Try both elbow branches and keep the collision-free solution farthest
    from the joint limits."""
    best, best_margin = None, -np.inf
    yaw = math.atan2(position[1], position[0])
    for q2 in np.radians([-40.0, 0.0, 30.0, 60.0, 90.0]):
        for q3 in np.radians([-110.0, -60.0, 0.0, 60.0, 110.0]):
            guess = np.array([yaw, q2, q3, pitch - q2 - q3])
            try:
                candidate = solve_inverse_kinematics(position, pitch, guess)
            except RuntimeError:
                continue
            if abs(float(wrap_angle(forward_kinematics(candidate)[1] - pitch))) > math.radians(1.0):
                continue
            if not configuration_is_valid(candidate, 0.02):
                continue
            margin = joint_limit_margin(candidate)
            if margin > best_margin:
                best, best_margin = candidate, margin
    if best is None or best_margin < JOINT_LIMIT_MARGIN_RAD:
        raise RuntimeError("No inverse-kinematics branch keeps the required joint-limit margin")
    return best


START_Q = solve_inverse_kinematics_max_margin(START_POSITION, START_PITCH)
GOAL_Q = solve_inverse_kinematics_max_margin(GOAL_POSITION, GOAL_PITCH)
PLANNED_PATH = plan_rrt(START_Q, GOAL_Q)
TIME_S, DESIRED_Q, DESIRED_QD, DESIRED_QDD = reference_trajectory(PLANNED_PATH)
DT_S = float(TIME_S[1] - TIME_S[0])
LOG_EVERY = 10  # log at 100 Hz; control and plant run at 1 kHz
DESIRED_XYZ = np.asarray([forward_kinematics(q)[0] for q in DESIRED_Q])
REFERENCE_MINIMUM_CLEARANCE_M = float(min(configuration_clearance(q) for q in DESIRED_Q))


def simulate(controller: str, scenario: Scenario, seed: int, omega_n: float = 20.0) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    q = DESIRED_Q[0] + rng.normal(0.0, math.radians(0.35), 4)
    qd = np.zeros(4)
    # Joint-space PD/PID gains in torque units (N m/rad, N m s/rad).
    kp = np.array([110.0, 120.0, 90.0, 55.0])
    kd = np.array([28.0, 30.0, 21.0, 13.0])
    # PID adds integral action with a 2 s integral time (ki = kp / 2).
    ki_torque = kp / 2.0
    # computed torque outer loop: wn = 20 rad/s, zeta = 1, same 2 s integral time
    kp_ct = np.full(4, omega_n**2)
    kd_ct = np.full(4, 2.0 * 1.0 * omega_n)
    ki_ct = kp_ct / 2.0
    integral_error = np.zeros(4)

    records: list[dict] = []
    collision_active = False
    collision_events = 0
    torque_saturated_steps = 0
    joint_limit_contact_steps = 0
    peak_joint_acceleration = 0.0
    minimum_limit_margin = np.inf

    for index, time in enumerate(TIME_S):
        measured_q = q + rng.normal(0.0, math.radians(0.025), 4)
        measured_qd = qd + rng.normal(0.0, math.radians(0.08), 4)
        position_error = DESIRED_Q[index] - measured_q
        position_error[0] = wrap_angle(position_error[0])
        velocity_error = DESIRED_QD[index] - measured_qd
        integral_error = np.clip(integral_error + position_error * DT_S, -0.45, 0.45)

        model_gravity = gravity_vector(measured_q, MODEL_PAYLOAD_KG)
        if controller in ("PD + gravity", "PID + gravity"):
            diagonal_inertia = np.diag(np.diag(mass_matrix(measured_q, MODEL_PAYLOAD_KG)))
            commanded_torque = (
                kp * position_error + kd * velocity_error + model_gravity
                + diagonal_inertia @ DESIRED_QDD[index]
            )
            if controller == "PID + gravity":
                commanded_torque = commanded_torque + ki_torque * integral_error
        elif controller == "Computed torque":
            model_mass = mass_matrix(measured_q, MODEL_PAYLOAD_KG)
            model_coriolis = coriolis_vector(measured_q, measured_qd, MODEL_PAYLOAD_KG)
            virtual_acceleration = (
                DESIRED_QDD[index] + kd_ct * velocity_error + kp_ct * position_error
                + ki_ct * integral_error
            )
            commanded_torque = model_mass @ virtual_acceleration + model_coriolis + model_gravity
        else:
            raise ValueError(controller)

        torque = np.clip(commanded_torque, -TORQUE_LIMITS, TORQUE_LIMITS)
        torque_saturated_steps += int(np.any(np.abs(commanded_torque) > TORQUE_LIMITS + 1e-9))

        disturbance = np.zeros(4)
        if scenario.disturbance_start_s <= time <= scenario.disturbance_end_s:
            disturbance = np.asarray(scenario.disturbance_nm)

        # plant: rigid-body dynamics, semi-implicit Euler at 1 kHz, joint limits are hard stops
        actual_mass = mass_matrix(q, scenario.actual_payload_kg, scenario.mass_scale)
        actual_coriolis = coriolis_vector(q, qd, scenario.actual_payload_kg, scenario.mass_scale)
        actual_gravity = gravity_vector(q, scenario.actual_payload_kg, scenario.mass_scale)
        qdd = np.linalg.solve(
            actual_mass,
            torque + disturbance - actual_coriolis - actual_gravity - friction_vector(qd),
        )
        peak_joint_acceleration = max(peak_joint_acceleration, float(np.max(np.abs(qdd))))
        qd = qd + qdd * DT_S
        q = q + qd * DT_S
        at_stop = (q < LOWER) | (q > UPPER)
        if np.any(at_stop):
            joint_limit_contact_steps += 1
            q = np.clip(q, LOWER, UPPER)
            qd = np.where(at_stop, 0.0, qd)
        minimum_limit_margin = min(minimum_limit_margin, joint_limit_margin(q))

        xyz = forward_kinematics(q)[0]
        desired_xyz = DESIRED_XYZ[index]
        if index % LOG_EVERY != 0 and index != len(TIME_S) - 1:
            clearance = configuration_clearance(q)
            colliding = clearance < 0.0
            if colliding and not collision_active:
                collision_events += 1
            collision_active = colliding
            continue
        clearance = configuration_clearance(q)
        colliding = clearance < 0.0
        if colliding and not collision_active:
            collision_events += 1
        collision_active = colliding

        row = {
            "time_s": time, "scenario": scenario.name, "controller": controller, "seed": seed,
            "desired_x_m": desired_xyz[0], "desired_y_m": desired_xyz[1], "desired_z_m": desired_xyz[2],
            "actual_x_m": xyz[0], "actual_y_m": xyz[1], "actual_z_m": xyz[2],
            "cartesian_error_mm": np.linalg.norm(xyz - desired_xyz) * 1000.0,
            "clearance_m": clearance,
        }
        for joint in range(4):
            row[f"joint_{joint + 1}_desired_deg"] = math.degrees(DESIRED_Q[index, joint])
            row[f"joint_{joint + 1}_actual_deg"] = math.degrees(q[joint])
            row[f"joint_{joint + 1}_torque_nm"] = torque[joint]
        records.append(row)

    table = pd.DataFrame(records)
    joint_desired = table[[f"joint_{j}_desired_deg" for j in range(1, 5)]].to_numpy()
    joint_actual = table[[f"joint_{j}_actual_deg" for j in range(1, 5)]].to_numpy()
    final_error = float(table.cartesian_error_mm.iloc[-1])
    rmse = float(np.sqrt(np.mean(table.cartesian_error_mm.to_numpy() ** 2)))
    # success: final error < 75 mm, tracking RMSE < 100 mm, no collision, no joint-stop contact
    success = bool(
        final_error < 75.0 and rmse < 100.0 and collision_events == 0
        and joint_limit_contact_steps == 0
    )
    metrics = {
        "scenario": scenario.name,
        "controller": controller,
        "seed": seed,
        "success": success,
        "cartesian_tracking_rmse_mm": rmse,
        "final_cartesian_error_mm": final_error,
        "joint_tracking_rmse_deg": float(np.sqrt(np.mean((joint_desired - joint_actual) ** 2))),
        "peak_absolute_torque_nm": float(np.max(np.abs(table[[f"joint_{j}_torque_nm" for j in range(1, 5)]].to_numpy()))),
        "torque_saturation_percent": 100.0 * torque_saturated_steps / len(TIME_S),
        "joint_limit_contact_percent": 100.0 * joint_limit_contact_steps / len(TIME_S),
        "minimum_joint_limit_margin_deg": math.degrees(minimum_limit_margin),
        "peak_joint_acceleration_rad_s2": peak_joint_acceleration,
        "minimum_clearance_m": float(table.clearance_m.min()),
        "collision_events": collision_events,
        "integrated_absolute_error_mm_s": float(np.trapezoid(table.cartesian_error_mm, table.time_s)),
    }
    return metrics, table


def create_figures(run_metrics: pd.DataFrame, all_timeseries: pd.DataFrame) -> None:
    representative = all_timeseries[
        (all_timeseries.scenario == "nominal") & (all_timeseries.seed == 11)
    ]
    fig = plt.figure(figsize=(15, 10))
    ax_path = fig.add_subplot(2, 2, 1, projection="3d")
    for obstacle in OBSTACLES:
        center = np.asarray(obstacle.center_m)
        u, v = np.mgrid[0:2*np.pi:24j, 0:np.pi:12j]
        x = center[0] + obstacle.radius_m * np.cos(u) * np.sin(v)
        y = center[1] + obstacle.radius_m * np.sin(u) * np.sin(v)
        z = center[2] + obstacle.radius_m * np.cos(v)
        ax_path.plot_surface(x, y, z, color="tab:red", alpha=0.25, linewidth=0)
    ax_path.plot(*DESIRED_XYZ.T, "k--", linewidth=2, label="Planned")
    for controller, color in zip(CONTROLLERS, CONTROLLER_COLORS):
        subset = representative[representative.controller == controller]
        ax_path.plot(subset.actual_x_m, subset.actual_y_m, subset.actual_z_m, color=color, label=controller)
    ax_path.set(title="Obstacle-Aware Tool Path", xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax_path.legend(fontsize=8)

    ax_error = fig.add_subplot(2, 2, 2)
    for controller, color in zip(CONTROLLERS, CONTROLLER_COLORS):
        subset = representative[representative.controller == controller]
        ax_error.plot(subset.time_s, subset.cartesian_error_mm, label=controller, color=color)
    ax_error.set(title="Nominal Cartesian Tracking", xlabel="Time (s)", ylabel="Error (mm)")
    ax_error.legend()

    ax_torque = fig.add_subplot(2, 2, 3)
    computed = representative[representative.controller == "Computed torque"]
    for joint in range(1, 5):
        ax_torque.plot(computed.time_s, computed[f"joint_{joint}_torque_nm"], label=f"J{joint}")
    ax_torque.set(title="Computed-Torque Inputs", xlabel="Time (s)", ylabel="Torque (N m)")
    ax_torque.legend(ncol=2)

    ax_clearance = fig.add_subplot(2, 2, 4)
    for controller, color in zip(CONTROLLERS, CONTROLLER_COLORS):
        subset = representative[representative.controller == controller]
        ax_clearance.plot(subset.time_s, subset.clearance_m * 1000, label=controller, color=color)
    ax_clearance.axhline(0, color="tab:red", linestyle="--", label="Collision boundary")
    ax_clearance.set(title="Link-to-Obstacle Clearance", xlabel="Time (s)", ylabel="Clearance (mm)")
    ax_clearance.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "planning_and_control_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    aggregate = run_metrics.groupby(["scenario", "controller"], as_index=False).agg(
        success_rate=("success", "mean"),
        rmse_mm=("cartesian_tracking_rmse_mm", "mean"),
        final_error_mm=("final_cartesian_error_mm", "mean"),
        saturation_percent=("peak_absolute_torque_nm", "mean"),
    )
    scenario_order = [scenario.name for scenario in SCENARIOS]
    x = np.arange(len(scenario_order))
    width = 0.26
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for offset, controller, color in zip((-width, 0.0, width), CONTROLLERS, CONTROLLER_COLORS):
        rows = aggregate.set_index(["scenario", "controller"])
        axes[0, 0].bar(x + offset, [100 * rows.loc[(s, controller), "success_rate"] for s in scenario_order], width, label=controller, color=color)
        axes[0, 1].bar(x + offset, [rows.loc[(s, controller), "rmse_mm"] for s in scenario_order], width, label=controller, color=color)
        axes[1, 0].bar(x + offset, [rows.loc[(s, controller), "final_error_mm"] for s in scenario_order], width, label=controller, color=color)
        axes[1, 1].bar(x + offset, [rows.loc[(s, controller), "saturation_percent"] for s in scenario_order], width, label=controller, color=color)
    titles = ("Success Rate", "Tracking RMSE", "Final Error", "Peak Joint Torque")
    ylabels = ("Success (%)", "RMSE (mm)", "Error (mm)", "Torque (N m)")
    for axis, title, ylabel in zip(axes.flat, titles, ylabels):
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, [s.replace("_", "\n") for s in scenario_order])
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "robustness_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    planned_clearance = np.array([configuration_clearance(q) for q in DESIRED_Q])
    axes[0].plot(TIME_S, planned_clearance * 1000, color="tab:green")
    axes[0].axhline(0, color="tab:red", linestyle="--")
    axes[0].set(title="Planned Route Clearance", xlabel="Time (s)", ylabel="Minimum clearance (mm)")
    pivot = run_metrics.pivot_table(index="scenario", columns="controller", values="minimum_clearance_m", aggfunc="mean") * 1000
    pivot.loc[scenario_order][list(CONTROLLERS)].plot.bar(ax=axes[1], color=list(CONTROLLER_COLORS))
    axes[1].axhline(0, color="tab:red", linestyle="--")
    axes[1].set(title="Executed Minimum Clearance", xlabel="Scenario", ylabel="Clearance (mm)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "collision_and_clearance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_animation(representative: pd.DataFrame) -> None:
    samples = np.linspace(0, len(representative) - 1, 55).astype(int)
    actual_joint_columns = [f"joint_{j}_actual_deg" for j in range(1, 5)]
    fig = plt.figure(figsize=(7, 6))
    axis = fig.add_subplot(111, projection="3d")
    writer = PillowWriter(fps=12)
    with writer.saving(fig, OUTPUT_DIR / "robot_digital_twin_demo.gif", dpi=95):
        for sample in samples:
            axis.clear()
            q = np.radians(representative.iloc[sample][actual_joint_columns].to_numpy(dtype=float))
            points = joint_points(q)
            axis.plot(points[:, 0], points[:, 1], points[:, 2], "o-", linewidth=4, color="tab:blue")
            axis.plot(DESIRED_XYZ[:, 0], DESIRED_XYZ[:, 1], DESIRED_XYZ[:, 2], "k--", alpha=0.45)
            for obstacle in OBSTACLES:
                center = np.asarray(obstacle.center_m)
                axis.scatter(*center, s=900 * obstacle.radius_m / 0.1, color="tab:red", alpha=0.45)
            axis.set(xlim=(-0.75, 0.8), ylim=(-0.8, 0.65), zlim=(0, 1.05), xlabel="x", ylabel="y", zlabel="z")
            axis.set_title(f"Computed Torque - Nominal - t={representative.iloc[sample].time_s:.1f} s")
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    print(f"RRT waypoints: {len(PLANNED_PATH)} | reference clearance: {REFERENCE_MINIMUM_CLEARANCE_M:.3f} m")
    metrics: list[dict] = []
    timeseries: list[pd.DataFrame] = []
    for scenario in SCENARIOS:
        for controller in CONTROLLERS:
            for seed in RANDOM_SEEDS:
                print(f"Running {scenario.name:20s} | {controller:16s} | seed {seed}")
                run_metrics, run_table = simulate(controller, scenario, seed)
                metrics.append(run_metrics)
                timeseries.append(run_table)

    run_metrics = pd.DataFrame(metrics)
    all_timeseries = pd.concat(timeseries, ignore_index=True)
    aggregate = run_metrics.groupby(["scenario", "controller"], as_index=False).agg(
        runs=("seed", "count"), success_rate=("success", "mean"),
        collision_rate=("collision_events", lambda values: float(np.mean(np.asarray(values) > 0))),
        cartesian_tracking_rmse_mean_mm=("cartesian_tracking_rmse_mm", "mean"),
        cartesian_tracking_rmse_std_mm=("cartesian_tracking_rmse_mm", "std"),
        final_cartesian_error_mean_mm=("final_cartesian_error_mm", "mean"),
        joint_tracking_rmse_mean_deg=("joint_tracking_rmse_deg", "mean"),
        peak_absolute_torque_mean_nm=("peak_absolute_torque_nm", "mean"),
        torque_saturation_mean_percent=("torque_saturation_percent", "mean"),
        minimum_clearance_mean_m=("minimum_clearance_m", "mean"),
        joint_limit_contact_mean_percent=("joint_limit_contact_percent", "mean"),
        minimum_joint_limit_margin_deg=("minimum_joint_limit_margin_deg", "min"),
    )

    run_metrics.to_csv(OUTPUT_DIR / "run_metrics.csv", index=False)
    aggregate.to_csv(OUTPUT_DIR / "scenario_controller_summary.csv", index=False)
    all_timeseries.to_csv(OUTPUT_DIR / "trajectory_all_runs.csv", index=False)
    pd.DataFrame(PLANNED_PATH, columns=[f"joint_{j}_rad" for j in range(1, 5)]).to_csv(
        OUTPUT_DIR / "planned_joint_path.csv", index=False
    )
    create_figures(run_metrics, all_timeseries)
    representative = all_timeseries[
        (all_timeseries.scenario == "nominal")
        & (all_timeseries.controller == "Computed torque")
        & (all_timeseries.seed == 11)
    ].reset_index(drop=True)
    create_animation(representative)

    print("Computed-torque gain sensitivity (heavy payload, seed 11)")
    heavy = next(scenario for scenario in SCENARIOS if scenario.name == "heavy_payload")
    sensitivity_rows = []
    for omega in (10.0, 15.0, 20.0, 30.0):
        result, _ = simulate("Computed torque", heavy, 11, omega_n=omega)
        sensitivity_rows.append({
            "natural_frequency_rad_s": omega,
            "final_cartesian_error_mm": result["final_cartesian_error_mm"],
            "cartesian_tracking_rmse_mm": result["cartesian_tracking_rmse_mm"],
            "peak_absolute_torque_nm": result["peak_absolute_torque_nm"],
            "success": result["success"],
        })
    gain_sensitivity = pd.DataFrame(sensitivity_rows)
    gain_sensitivity.to_csv(OUTPUT_DIR / "computed_torque_gain_sensitivity.csv", index=False)

    summary = {
        "scope": "4-DOF digital twin, obstacle-aware planning, exact rigid-body dynamics and model-based control",
        "robot": asdict(ROBOT),
        "obstacles": [asdict(obstacle) for obstacle in OBSTACLES],
        "planning": {
            "rrt_waypoints": len(PLANNED_PATH),
            "reference_minimum_clearance_m": REFERENCE_MINIMUM_CLEARANCE_M,
            "start_position_m": START_POSITION.tolist(),
            "goal_position_m": GOAL_POSITION.tolist(),
            "duration_s": float(TIME_S[-1]),
            "samples": len(TIME_S),
        },
        "benchmark": {
            "controllers": list(CONTROLLERS), "seeds": list(RANDOM_SEEDS),
            "scenarios": [asdict(scenario) for scenario in SCENARIOS],
            "total_runs": len(run_metrics),
            "overall_success_rate": float(run_metrics.success.mean()),
            "total_collision_events": int(run_metrics.collision_events.sum()),
            "mean_final_error_mm": {
                controller: float(run_metrics[run_metrics.controller == controller].final_cartesian_error_mm.mean())
                for controller in CONTROLLERS
            },
            "success_counts": {
                controller: f"{int(run_metrics[run_metrics.controller == controller].success.sum())}/"
                            f"{int((run_metrics.controller == controller).sum())}"
                for controller in CONTROLLERS
            },
            "total_joint_limit_contact_percent": float(run_metrics.joint_limit_contact_percent.sum()),
            "computed_torque_gains": {"natural_frequency_rad_s": 20.0, "damping_ratio": 1.0, "integral_time_s": 2.0},
            "pd_pid_gains_nm_per_rad": {"kp": [110.0, 120.0, 90.0, 55.0], "kd": [28.0, 30.0, 21.0, 13.0], "pid_integral_time_s": 2.0},
        },
        "computed_torque_gain_sensitivity": gain_sensitivity.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    assert REFERENCE_MINIMUM_CLEARANCE_M > 0.0
    assert len(run_metrics) == len(SCENARIOS) * len(CONTROLLERS) * len(RANDOM_SEEDS)
    assert run_metrics.collision_events.sum() == 0
    assert run_metrics[run_metrics.scenario == "nominal"].success.all()
    assert np.isfinite(run_metrics.peak_joint_acceleration_rad_s2).all()
    print("\nAll runs finished.")
    print(aggregate.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
