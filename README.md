# 4-DOF Robot Arm Digital Twin

Python simulation of a 4-DOF robot arm (base yaw + three pitch joints) that carries a payload between two points while avoiding two obstacles. I built it to compare PD, PID and computed-torque control when the real payload or an external torque is different from what the controller expects.

My final-year project was a stepper-driven arm with no joint feedback, so I wanted to see in simulation how much a model-based controller actually helps.

![Replay of one run](outputs/robot_digital_twin_demo.gif)

## What's inside

- Forward and inverse kinematics (IK chooses the elbow branch farthest from the joint limits)
- Collision checking of every link against two spherical obstacles and the ground
- Joint-space RRT with path shortcutting and a 10° joint-limit margin
- Rigid-body dynamics: mass matrix, gravity, Coriolis/centrifugal terms, viscous + Coulomb friction, integrated at 1 kHz with joint limits as hard stops
- Three controllers: PD + gravity, PID + gravity, computed torque
- 4 scenarios × 3 controllers × 3 seeds = 36 runs

`check_dynamics.py` compares the analytic model with finite differences and checks energy conservation without friction (drift ~7e-11 over 2 s).

## Results

Final placement error in mm (mean of 3 seeds):

| Scenario | PD + gravity | PID + gravity | Computed torque |
|---|---:|---:|---:|
| Nominal (0.5 kg payload) | 0.5 | 1.5 | 1.3 |
| Heavy payload (2.0 kg, controller still assumes 0.5 kg) | 103.1 | 29.6 | 6.8 |
| Torque impulse (0.7 s) | 0.5 | 2.8 | 2.8 |
| Heavy payload + impulse | 120.9 | 33.2 | 8.8 |

- A run passes if the final error is < 75 mm, tracking RMSE < 100 mm and there is no collision or joint-stop contact
- Passed runs: computed torque 12/12, PID 12/12, PD 6/12
- No collisions in any run; minimum planned clearance to the obstacles is 134 mm

![Controller comparison](outputs/robustness_benchmark.png)

With the correct payload all three controllers are accurate to a few millimetres. With a payload four times heavier than expected, PD sags by about 10 cm, PID slowly recovers part of it, and computed torque stays below 1 cm because it uses the arm's dynamic model. PID also has integral action, so the gap between PID and computed torque comes from the model itself.

## Run it

```bash
pip install -r requirements.txt
python robot_digital_twin.py      # about 4-5 min on a CPU, results go to outputs/
python check_dynamics.py
```

Or open `robot_digital_twin.ipynb` in Google Colab.

Dashboard to browse each run:

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

## Files

| File | Contents |
|---|---|
| `robot_digital_twin.py` | kinematics, planning, dynamics, controllers, experiments, plots |
| `robot_digital_twin.ipynb` | notebook version with results |
| `app.py` | Streamlit dashboard |
| `outputs/` | run metrics, summary tables, figures, animation |
| `report/` | short project report (PDF) |

## Limitations

- Simulation only; nothing was tested on a physical robot
- Link masses, inertias and friction values are assumed, not identified from real hardware
- Obstacles are spheres and the path is planned once (no re-planning during motion)

## Copyright

© Wazeer Ahmed Khan. All rights reserved. See [LICENSE](LICENSE).
