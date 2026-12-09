# 6-DOF Flight Dynamics & Control Simulator

## Overview
A high-fidelity, 6-Degrees-of-Freedom (6-DOF) launch vehicle simulator written and visualised in Python using an object-oriented architecture. This project models the ascent profile of a single-stage rocket, integrating rigid-body rotational kinematics, shifting centers of mass and moments of inertia, and active Thrust Vector Control (TVC) to stabilise the vehicle against extreme aerodynamic disturbances. The default configuration models a single-stage Saturn V-scale launch vehicle.

## The Core Physics & Mathematical Framework

* **Numerical Integration (RK4):** The Integrator class advances a 14-element state vector $ \mathbf{Y} = [x, y, z, v_x, v_y, v_z, q_x, q_y, q_z, q_w, \omega_x, \omega_y, \omega_z, m] $ using a 4th-Order Runge-Kutta (RK4) scheme with variable-mass burnout handlingy.
* **Attitude Kinematics (Quaternions):** Rotational motion is integrated using scalar-last unit quaternions $\mathbf{q} = [q_x, q_y, q_z, q_w]$ to eliminate gimbal lock during vertical ascent, converting vectors between the rocket's Body Frame and the Earth-Centered Inertial (ECI) frame via quaternion conjugation.
* **Environment & Aerodynamics:** Translational dynamics are solved in the ECI frame using a WGS84 oblate spheroid Earth model, radial inverse-square gravity $\mathbf{g}(\mathbf{r})$, and a multi-layer atmospheric model for air density, pressure, local speed of sound, and Mach number. Drag ($C_D$), normal force gradient ($C_N$), and Center of Pressure ($\text{CoP}$) are evaluated dynamically from wind-tunnel lookup tables via 1D linear and clamped 2D bilinear interpolation.

### Visual Proof of Control: Significant Wind Shear Event

![Mission Control Telemetry](windshear_stabilisation.gif)

**Control system test:** Ten seconds after launch, the simulation injects a ~206 m/s lateral wind-shear gust ($190\text{ m/s}$ in $Y$ and $-80\text{ m/s}$ in $Z$ for $5\text{ s}$).

The dual-axis PID controller computes pitch and yaw attitude errors in the body frame and commands the engine nozzle to gimbal, generating the restorative torque required to prevent tumbling and keep the ascent vector aligned with the local radial vertical.

## Interpretation of Dashboard
The Matplotlib Mission Control dashboard (`see Figure above`) reads live simulation telemetry and renders situational awareness across four panels:

* **Left Panel (3D ECEF Trajectory):** Displays the WGS84 oblate spheroid Earth and the vehicle's Earth-Centered, Earth-Fixed (ECEF) flight path.
* **Middle Column (Kinematics):** Live plots of True Altitude above the local ellipsoid surface (top) and airspeed Mach Number (bottom).
* **Top Right (Attitude Indicator):** A localised ENU (East-North-Up) frame comparing the rocket's nose vector (red) against the local radial "up" vector (green).
* **Bottom Right (TVC Gimbal Angles):** A live plot of engine pitch and yaw gimbal deflections (rad). Spikes in this trace show the PID controller countering aerodynamic flipping torques.
* **Terminal Output:** Real-time telemetry readout of simulation time, remaining fuel mass, total vehicle mass, and true altitude.

## Project Structure & Usage

```text
Rocket_Project/
├── coeff_csv/
│   ├── approx_saturn_v_coeff.csv
│   └── approx_saturn_v_CoP_lookup.csv
└── oop_python_scripts/
    ├── main.py              # Entry point & initial state setup
    ├── data_classes.py      # Vehicle, PID, wind, simulation & CSV dataclasses
    ├── rocket.py            # Rigid-body dynamics, shifting CoG/MoI & aero forces
    ├── environment.py       # WGS84 ellipsoid, gravity, atmosphere & frame transforms
    ├── integrator.py        # 4th-Order Runge-Kutta (RK4) solver
    ├── PID_controller_2.py  # Dual-axis TVC attitude controller with anti-windup
    └── figure.py            # Real-time Mission Control dashboard & animation loop
```
## Running the simulation
### Dependencies
```bash
pip install numpy pandas scipy matplotlib
```
### Running
```bash
python oop_python_scripts/main.py
```
### Interactive Controls
Press Space or Enter in the figure window at any time to pause or resume the simulation
### Customising Parameters 
Edit the @dataclass defaults in data_classes.py (RocketProperties, GimbalProperties, Wind, AnimationProperties) to test different vehicle geometries, PID gains, wind-shear profiles, or integration timesteps.

## Future Scope
### 1. Multi-Stage Orbital Dynamics
The current physics engine accurately simulates a single-stage ascent under extreme aerodynamic stress (modeling the Saturn V S-IC stage). The immediate next step is to upgrade the RK4 integrator to handle discrete staging events. This involves modeling dynamic mass-shedding, recalculating sudden shifts in the vehicle's Center of Gravity (CG) and moment of inertia tensor, and implementing time-delayed ignition sequences for upper-stage engines to achieve full orbital insertion.

### 2. Advanced Closed-Loop Guidance Algorithms
Currently, the vehicle relies on a tuned PID controller strictly for attitude stabilisation (maintaining a radial ascent and fighting wind-shear). Future scope includes bridging this stabilisation system with advanced closed-loop orbital guidance algorithms—such as Powered Explicit Guidance (PEG) or Linear Tangent Guidance. This will allow the virtual flight computer to dynamically calculate and steer toward fuel-optimal trajectories for Low Earth Orbit (LEO) under changing atmospheric conditions.

### 3. High-Performance C++ Physics Engine (SITL)
Currently, the entire 6-DOF simulation—including the RK4 numerical integrator, lookup tables, and the live telemetry dashboard—runs natively in Python. To achieve true faster-than-real-time execution under heavy computational loads, the next step is to decouple the physics from the visualisation. The core flight dynamics engine and quaternion kinematics will be refactored into highly optimised C++. The existing Python architecture will be retained strictly for the UI (Mission Control dashboard), listening to the C++ backend via live UDP network sockets to establish an industry-standard Software-in-the-Loop (SITL) testing environment.

## Author
**Babikir Osman**
* [GitHub](https://github.com/RikibabManos)
* [LinkedIn](https://www.linkedin.com/in/babikir-osman-8a4261282)
