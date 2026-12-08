"""Streamlit dashboard for the robot arm digital twin results."""

from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def load_results():
    summary = json.loads((OUTPUTS / "summary.json").read_text())
    runs = pd.read_csv(OUTPUTS / "run_metrics.csv")
    trajectory = pd.read_csv(OUTPUTS / "trajectory_all_runs.csv")
    return summary, runs, trajectory


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="4-DOF Robot Digital Twin", layout="wide")
    summary, runs, trajectory = load_results()
    st.title("4-DOF Robot-Arm Digital Twin and Control")
    st.caption("RRT planning, rigid-body dynamics and PD / PID / computed-torque control")

    benchmark = summary["benchmark"]
    columns = st.columns(4)
    columns[0].metric("Experiments", benchmark["total_runs"])
    columns[1].metric("Overall success", f'{benchmark["overall_success_rate"]:.0%}')
    columns[2].metric("Collision events", benchmark["total_collision_events"])
    columns[3].metric("Planned clearance", f'{summary["planning"]["reference_minimum_clearance_m"] * 1000:.0f} mm')

    scenario = st.sidebar.selectbox("Scenario", list(runs.scenario.unique()))
    controller = st.sidebar.selectbox("Controller", list(runs.controller.unique()))
    seed = st.sidebar.selectbox("Seed", sorted(runs.seed.unique()))
    selected_run = runs[(runs.scenario == scenario) & (runs.controller == controller) & (runs.seed == seed)].iloc[0]
    selected_trace = trajectory[(trajectory.scenario == scenario) & (trajectory.controller == controller) & (trajectory.seed == seed)]

    st.subheader("Selected run")
    run_columns = st.columns(4)
    run_columns[0].metric("Accepted", "Yes" if selected_run.success else "No")
    run_columns[1].metric("Tracking RMSE", f"{selected_run.cartesian_tracking_rmse_mm:.1f} mm")
    run_columns[2].metric("Final error", f"{selected_run.final_cartesian_error_mm:.1f} mm")
    run_columns[3].metric("Minimum clearance", f"{selected_run.minimum_clearance_m * 1000:.1f} mm")

    st.line_chart(selected_trace.set_index("time_s")[["cartesian_error_mm"]])
    joint_columns = [f"joint_{joint}_actual_deg" for joint in range(1, 5)]
    st.line_chart(selected_trace.set_index("time_s")[joint_columns])

    st.subheader("Benchmark results")
    st.image(str(OUTPUTS / "planning_and_control_comparison.png"), use_container_width=True)
    st.image(str(OUTPUTS / "robustness_benchmark.png"), use_container_width=True)
    st.image(str(OUTPUTS / "collision_and_clearance.png"), use_container_width=True)
    st.subheader("Replay")
    st.image(str(OUTPUTS / "robot_digital_twin_demo.gif"))

    with st.expander("Run-level data"):
        st.dataframe(runs, use_container_width=True)
    st.caption("Simulation results only (no physical robot).")


if __name__ == "__main__":
    main()

