# Morris–Lecar Model: Applied Current (Case 1)

Numerical analysis of the reduced two-dimensional Morris–Lecar model for the barnacle giant muscle fibre, varying the applied current density while fixing the other parameters.

## Software

- Python 3.12 (reproduction environment: 3.12.16)
- NumPy, SciPy and Matplotlib (versions specified in requirements.txt)

## How to run

Open a terminal in the repository folder and create a virtual environment:

```sh
python -m venv .venv
```

On Windows PowerShell, use the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe morrislecar.py
```

On macOS/Linux:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python morrislecar.py
```

## Outputs

The ml_results directory contains the generated results. Running the script regenerates these files:

| Figure (PDF and PNG) | Contents |
|---|---|
| figure_01_sign_correction | Verification of V2 |
| figure_02_model_validation | Reproduction of published voltage traces |
| figure_03_time_series_and_lag | Voltage and potassium activation |
| figure_04_amplitude_frequency | Amplitude and frequency against current |
| figure_05_equilibrium_stability | Equilibrium branch and stability |
| figure_06_phase_portraits | Nullclines, vector fields and trajectories |
| figure_07_limit_cycle_attraction | Trajectories approaching a limit cycle |
| figure_08_bifurcation_diagram | Equilibrium and periodic-orbit branches |

CSV outputs: oscillation_properties.csv, equilibrium_stability.csv, phase_plane_trajectories.csv, periodic_orbit_branch.csv and bifurcation_points.csv.

## Verification

The expected bifurcation currents (in microamperes per square centimetre) are approximately 289.65157 (lower Hopf), 465.10498 (upper Hopf) and 289.64347 (fold of limit cycles). Small floating-point differences across platforms are possible. The code prints convergence checks, equilibrium residuals and shooting residuals.

## Reference

Morris, C. and Lecar, H. (1981). Voltage oscillations in the barnacle giant muscle fiber. Biophysical Journal, 35(1), 193–213. DOI: 10.1016/S0006-3495(81)84782-0.
