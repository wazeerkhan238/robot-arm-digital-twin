"""Check the dynamics model against finite differences and energy conservation."""

import math

import numpy as np

import robot_digital_twin as robot


def numerical_mass_matrix(q, payload):
    matrix = np.diag([0.11, 0.085, 0.052, 0.021])
    for link in range(3):
        jac = robot.numerical_jacobian(lambda a: robot.link_com_positions(a)[link], q)
        matrix += robot.LINK_MASSES[link] * jac.T @ jac
    jac = robot.numerical_jacobian(lambda a: robot.forward_kinematics(a)[0], q)
    return matrix + payload * jac.T @ jac + np.eye(4) * 1e-3


def numerical_gravity(q, payload):
    grad = np.empty(4)
    for i in range(4):
        e = np.zeros(4); e[i] = 1e-6
        grad[i] = (robot.potential_energy(q + e, payload) - robot.potential_energy(q - e, payload)) / 2e-6
    return grad


def energy_drift(payload=0.5, seconds=2.0, dt=2e-4):
    rng = np.random.default_rng(3)
    q = robot.START_Q.copy()
    qd = rng.normal(0.0, 0.8, 4)
    def energy(q, qd):
        return 0.5 * qd @ robot.mass_matrix(q, payload) @ qd + robot.potential_energy(q, payload)
    e0 = energy(q, qd)
    for _ in range(int(seconds / dt)):
        def f(q, qd):
            qdd = np.linalg.solve(robot.mass_matrix(q, payload),
                                  -robot.coriolis_vector(q, qd, payload) - robot.gravity_vector(q, payload))
            return qd, qdd
        k1 = f(q, qd); k2 = f(q + dt/2*k1[0], qd + dt/2*k1[1])
        k3 = f(q + dt/2*k2[0], qd + dt/2*k2[1]); k4 = f(q + dt*k3[0], qd + dt*k3[1])
        q = q + dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        qd = qd + dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    return abs(energy(q, qd) - e0) / max(abs(e0), 1.0)


def main() -> None:
    rng = np.random.default_rng(0)
    for _ in range(25):
        q = rng.uniform(robot.LOWER, robot.UPPER)
        assert np.allclose(robot.mass_matrix(q, 0.7), numerical_mass_matrix(q, 0.7), atol=1e-6)
        assert np.allclose(robot.gravity_vector(q, 0.7), numerical_gravity(q, 0.7), atol=1e-4)
        qd = rng.normal(0, 1.0, 4)
        assert abs(qd @ robot.coriolis_vector(q, qd, 0.7) - 0.5 * qd @ (
            sum(qd[k] * (robot.mass_matrix(q + np.eye(4)[k]*1e-6, 0.7) - robot.mass_matrix(q - np.eye(4)[k]*1e-6, 0.7)) / 2e-6 for k in range(4))
        ) @ qd) < 1e-5  # passivity: qd^T (Mdot - 2C) qd = 0
    drift = energy_drift()
    assert drift < 1e-4, f"energy drift {drift:.2e}"
    margin_start = math.degrees(robot.joint_limit_margin(robot.START_Q))
    margin_goal = math.degrees(robot.joint_limit_margin(robot.GOAL_Q))
    assert min(margin_start, margin_goal) >= 15.0
    assert np.all(robot.DESIRED_Q >= robot.LOWER + robot.PLANNING_JOINT_MARGIN_RAD - 1e-6)
    assert np.all(robot.DESIRED_Q <= robot.UPPER - robot.PLANNING_JOINT_MARGIN_RAD + 1e-6)
    print(f"Dynamics checks OK | energy drift {drift:.1e} | joint margins {margin_start:.1f} / {margin_goal:.1f} deg")


if __name__ == "__main__":
    main()
