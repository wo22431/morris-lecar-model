"""Numerical analysis of the reduced Morris–Lecar model."""
from pathlib import Path
import csv

if __name__ == "__main__":
    print("Loading numerical and plotting libraries...", flush=True)

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import find_peaks

# Figure 9 parameters (Morris & Lecar, 1981), with V2 = +15.
C = 20.0
gCa, gK, gL = 4.0, 8.0, 2.0
VCa, VK, VL = 100.0, -70.0, -50.0
V1, V2, V3, V4 = 10.0, 15.0, -1.0, 14.5
lambda_bar = 1.0 / 15.0
OUT = Path(__file__).resolve().parent / "ml_results"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "figure.dpi": 120, "savefig.dpi": 300})

def M_inf(V, v2=V2):
    return 0.5 * (1 + np.tanh((V - V1) / v2))

def N_inf(V):
    return 0.5 * (1 + np.tanh((V - V3) / V4))

def lambda_N(V):
    return lambda_bar * np.cosh((V - V3) / (2 * V4))

def rhs(t, y, I, v2=V2):
    V, N = y
    dV = (I - gL * (V - VL)
          - gCa * M_inf(V, v2) * (V - VCa)
          - gK * N * (V - VK)) / C
    dN = lambda_N(V) * (N_inf(V) - N)
    return [dV, dN]

def simulate(I, v2=V2, end=3000, rtol=1e-9, atol=1e-11,
             max_step=0.5, initial_state=None):
    if initial_state is None:
        initial_state = (-50, N_inf(-50))
    t = np.linspace(0, end, int(round(end / 0.1)) + 1)
    sol = solve_ivp(rhs, (0, end), initial_state,
                    args=(I, v2), method="RK45", t_eval=t,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[0], sol.y[1]

def jacobian(V, N, v2=V2):
    dm = 1 / (2 * v2 * np.cosh((V - V1) / v2)**2)
    dn = 1 / (2 * V4 * np.cosh((V - V3) / V4)**2)
    q = lambda_N(V)
    dq = lambda_bar * np.sinh((V - V3) / (2 * V4)) / (2 * V4)
    return np.array([
        [(-gL - gCa*M_inf(V, v2) - gCa*dm*(V-VCa) - gK*N)/C,
         -gK*(V-VK)/C],
        [dq*(N_inf(V)-N) + q*dn, -q]
    ])

def equilibrium(I, v2=V2):
    v = brentq(lambda V: rhs(0, [V, N_inf(V)], I, v2)[0],
               -200, 200, xtol=1e-12)
    n = N_inf(v)
    return v, n, np.linalg.eigvals(jacobian(v, n, v2))

def steady_current(V):
    return (gL*(V-VL) + gCa*M_inf(V)*(V-VCa)
            + gK*N_inf(V)*(V-VK))

def steady_current_slope(V):
    dm = 1 / (2 * V2 * np.cosh((V-V1)/V2)**2)
    dn = 1 / (2 * V4 * np.cosh((V-V3)/V4)**2)
    return (gL + gCa*(M_inf(V) + dm*(V-VCa))
            + gK*(N_inf(V) + dn*(V-VK)))

def numerical_jacobian(V, N, I):
    state = np.array([V, N])
    h = 1e-5
    eye = np.eye(2)
    return np.column_stack([
        (np.asarray(rhs(0, state + h*d, I))
         - np.asarray(rhs(0, state - h*d, I))) / (2*h)
        for d in eye
    ])

def stability_type(eig, tol=1e-9):
    real = eig.real
    if np.any(np.abs(real) <= tol):
        return "Non-hyperbolic"
    if np.min(real) < 0 < np.max(real):
        return "Saddle"
    kind = "focus" if np.any(np.abs(eig.imag) > tol) else "node"
    return ("Stable " if np.max(real) < 0 else "Unstable ") + kind

def analyse_equilibria(currents):
    # Check the steady current is increasing over the admissible voltage range.
    voltages = np.linspace(-70, 100, 17001)
    print(f"Minimum sampled steady-current slope: "
          f"{np.min(steady_current_slope(voltages)):.8f}")
    print(f"Steady current at voltage bounds: "
          f"{steady_current(-70):.6f}, {steady_current(100):.6f}")

    sweep = np.unique(np.r_[np.linspace(0, 500, 501), currents])
    rows = []
    for I in sweep:
        v, n, eig = equilibrium(I)
        J = jacobian(v, n)
        eig = sorted(eig.astype(complex), key=lambda z: (z.real, z.imag))
        residual = np.linalg.norm(rhs(0, [v, n], I), ord=np.inf)
        error = np.max(np.abs(J - numerical_jacobian(v, n, I)))
        rows.append([I, v, n, eig[0].real, eig[0].imag,
                     eig[1].real, eig[1].imag, np.trace(J), np.linalg.det(J),
                     max(z.real for z in eig), stability_type(np.array(eig)),
                     residual, error])

    with (OUT / "equilibrium_stability.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["I_uA_cm2", "V_eq_mV", "N_eq", "eig1_real",
                         "eig1_imag", "eig2_real", "eig2_imag", "trace",
                         "determinant", "max_real_eigenvalue", "stability",
                         "residual_inf", "jacobian_max_abs_error"])
        writer.writerows(rows)

    print("\nEquilibrium stability:")
    print("I      V_eq       N_eq        eigenvalues                       type")
    for row in rows:
        I, v, n, a, b, c, d, _, _, _, kind, _, _ = row
        if I in currents:
            print(f"{I:3.0f}  {v:10.5f}  {n:.6f}  "
                  f"{a:+.6f}{b:+.6f}j  {c:+.6f}{d:+.6f}j  {kind}")
    print(f"Maximum equilibrium residual: {max(row[-2] for row in rows):.3e}")
    print(f"Maximum Jacobian discrepancy: {max(row[-1] for row in rows):.3e}")
    print(f"Minimum sampled determinant: {min(row[8] for row in rows):.6e}")

    I = np.array([row[0] for row in rows])
    V = np.array([row[1] for row in rows])
    alpha = np.array([row[9] for row in rows])
    stable = alpha < 0

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axs[0].plot(I, np.where(stable, V, np.nan), color="tab:blue",
                label="Stable", linewidth=2)
    axs[0].plot(I, np.where(~stable, V, np.nan), "--", color="tab:red",
                label="Unstable", linewidth=2)
    axs[0].set(ylabel="Equilibrium voltage (mV)", title="(a) Equilibrium location")
    axs[0].legend(frameon=False)
    axs[1].plot(I, alpha, color="black", linewidth=1.6)
    axs[1].axhline(0, color="0.5", linestyle="--", linewidth=1)
    axs[1].fill_between(I, 0, alpha, where=stable, interpolate=True,
                        color="tab:blue", alpha=0.18)
    axs[1].fill_between(I, 0, alpha, where=~stable, interpolate=True,
                        color="tab:red", alpha=0.18)
    axs[1].set(ylabel=r"Maximum real eigenvalue (ms$^{-1}$)",
               title="(b) Local stability")
    for ax in axs:
        ax.set(xlabel="Applied current (µA/cm²)", xlim=(0, 500))
        ax.grid(alpha=0.2)
    save_figure(fig, "figure_05_equilibrium_stability")

def oscillation_properties(t, V, N):
    # Analyse only the last 200 ms; finite-time classification is provisional.
    mask = t >= t[-1] - 200
    t, V, N = t[mask], V[mask], N[mask]
    A = np.ptp(V)
    vp, _ = find_peaks(V, prominence=0.01)
    npk, _ = find_peaks(N, prominence=0.0001)
    # Require several peaks with approximately constant peak heights.
    periodic = (len(vp) >= 3 and A > 0.01
                and np.ptp(V[vp]) < max(0.01, 0.01*A))
    if not periodic:
        return A, np.nan, np.nan, np.nan
    T = np.mean(np.diff(t[vp]))
    lag = [t[npk[npk > p][0]] - t[p]
           for p in vp if np.any(npk > p)]
    return A, T, 1000/T, np.mean(lag) if lag else np.nan

def save_figure(fig, filename):
    fig.savefig(OUT / (filename + ".pdf"), bbox_inches="tight")
    fig.savefig(OUT / (filename + ".png"), bbox_inches="tight")
    print(f"Saved {filename}.pdf and .png", flush=True)

def voltage_nullcline(V, I):
    return (I - gL*(V-VL) - gCa*M_inf(V)*(V-VCa)) / (gK*(V-VK))


def phase_background(ax, I, vlim, nlim, grid=(23, 15)):
    # Normalize arrows in axis-scaled coordinates.
    V, N = np.meshgrid(np.linspace(*vlim, grid[0]),
                       np.linspace(*nlim, grid[1]))
    dV, dN = rhs(0, [V, N], I)
    speed = np.hypot(dV/(vlim[1]-vlim[0]), dN/(nlim[1]-nlim[0]))
    speed = np.where(speed > 1e-15, speed, 1)
    ax.quiver(V, N, dV/speed, dN/speed, angles="xy", scale_units="xy",
              scale=35, color="0.75", width=0.0024, pivot="mid", zorder=1)
    v = np.linspace(*vlim, 1800)
    n = voltage_nullcline(v, I)
    n[(n < nlim[0]) | (n > nlim[1])] = np.nan
    ax.plot(v, n, color="tab:blue", lw=1.6, label=r"$\dot V=0$")
    ax.plot(v, N_inf(v), "--", color="tab:orange", lw=1.6,
            label=r"$\dot N=0$")
    ve, ne, eig = equilibrium(I)
    stable = np.max(eig.real) < 0
    ax.scatter(ve, ne, s=55, facecolors="black" if stable else "white",
               edgecolors="black", linewidths=1.5, zorder=8, clip_on=False,
               label="Stable equilibrium" if stable else "Unstable equilibrium")
    ax.set(xlim=vlim, ylim=nlim, xlabel="V (mV)", ylabel="N")
    return ve, ne


def phase_arrow(ax, V, N, index, stride=5, color="0.15"):
    if index + stride < len(V):
        ax.annotate("", xy=(V[index+stride], N[index+stride]),
                    xytext=(V[index], N[index]),
                    arrowprops=dict(arrowstyle="->", color=color,
                                    lw=1.4, mutation_scale=12), zorder=7)


def phase_portraits(data):
    print("Constructing phase portraits...", flush=True)
    currents = [0, 200, 400, 475]
    fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.5), layout="constrained")
    for ax, I in zip(axs.flat, currents):
        v, n = phase_background(ax, I, (-55, 65), (0, 1), grid=(27, 15))
        t, V, N = data[I]
        transient = t <= 200
        # An additional common initial condition makes the I=0 portrait visible.
        _, Valt, Nalt = simulate(I, end=200, initial_state=(-40, 0.2))
        ax.plot(Valt, Nalt, color="0.4", lw=1, alpha=0.75,
                label="Second trajectory")
        ax.plot(V[transient], N[transient], color="tab:green", lw=1.3,
                label="Trajectory from rest")
        for j in [20, 70, 140]:
            phase_arrow(ax, Valt, Nalt, j, stride=5, color="0.35")
        for j in [20, 70, 140]:
            phase_arrow(ax, V[transient], N[transient], j, stride=5,
                        color="tab:green")
        if I == 400:
            late = t >= 2800
            ax.plot(V[late], N[late], color="tab:purple", lw=2,
                    label="Attracting periodic orbit")
        ax.set_title(f"I = {I}: {stability_type(equilibrium(I)[2]).lower()}")
    # A shared legend avoids obscuring trajectories.
    handles, labels = [], []
    for ax in axs.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               frameon=False, fontsize=9)
    save_figure(fig, "figure_06_phase_portraits")

    I = 400
    ve, ne, _ = equilibrium(I)
    initial_states = {
        "Inside": (ve+0.05, ne),
        "Outside": (ve+17, ne),
    }
    runs = {name: simulate(I, initial_state=state)
            for name, state in initial_states.items()}
    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
    phase_background(ax, I, (-10, 25), (0.45, 0.95), grid=(21, 16))
    colors = {"Inside": "tab:green", "Outside": "tab:red"}
    rows = []
    for name, (t, V, N) in runs.items():
        color = colors[name]
        # The early transient shows outward or inward spiral motion.
        early = t <= 350
        ax.plot(V[early], N[early], color=color, alpha=0.75, lw=1,
                label=f"{name} trajectory")
        ax.scatter(V[0], N[0], marker="x", color=color, s=45, zorder=9)
        A, T, frequency, lag = oscillation_properties(t, V, N)
        late = t >= 2800
        rows.append([name, V[0], N[0], np.min(V[late]), np.max(V[late]),
                     np.min(N[late]), np.max(N[late]), A, T, frequency])
        print(f"I=400, {name}: V range [{np.min(V[late]):.5f}, "
              f"{np.max(V[late]):.5f}], N range [{np.min(N[late]):.5f}, "
              f"{np.max(N[late]):.5f}], period {T:.5f} ms")
        for j in ([1100, 1500, 1900] if name == "Inside" else [40, 95, 180]):
            phase_arrow(ax, V, N, j, stride=7, color=color)
    t, V, N = runs["Outside"]
    mask = t >= 2800
    peaks, _ = find_peaks(V[mask])
    Vcycle = V[mask][peaks[-2]:peaks[-1]+1]
    Ncycle = N[mask][peaks[-2]:peaks[-1]+1]
    ax.plot(Vcycle, Ncycle, color="tab:purple", lw=2.4,
            label="Late periodic orbit", zorder=6)
    for j in [int(len(Vcycle)*f) for f in (0.12, 0.45, 0.75)]:
        phase_arrow(ax, Vcycle, Ncycle, j, stride=8, color="tab:purple")
    ax.set_title("Attraction to a periodic orbit at I = 400 µA/cm²")
    fig.legend(frameon=False, fontsize=8, ncol=3, loc="outside lower center")
    save_figure(fig, "figure_07_limit_cycle_attraction")

    with (OUT / "phase_plane_trajectories.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["initial_position", "V_initial_mV", "N_initial",
                         "V_min_mV", "V_max_mV", "N_min", "N_max",
                         "amplitude_mV", "period_ms", "frequency_Hz"])
        writer.writerows(rows)


def equilibrium_trace(I):
    v, n, _ = equilibrium(I)
    return np.trace(jacobian(v, n))


def orbit_return(I, r, rtol=2e-12, atol=2e-14, max_step=1.5):
    # The section is V=V*, with dV/dt>0 and N=N*-r.
    v, n, _ = equilibrium(I)

    def augmented_rhs(t, y):
        dV, dN = rhs(t, y[:2], I)
        return dV, dN, np.trace(jacobian(*y[:2]))

    def section(t, y):
        return y[0] - v

    section.direction = 1
    # The first crossing is the initial point; stop at the next one.
    section.terminal = 2

    def voltage_extremum(t, y):
        return rhs(t, y[:2], I)[0]

    sol = solve_ivp(augmented_rhs, (0, 100), (v, n-r, 0.0),
                    method="DOP853", events=(section, voltage_extremum),
                    rtol=rtol, atol=atol, max_step=max_step)
    if (not sol.success or len(sol.t_events[0]) != 2
            or len(sol.y_events[1]) < 2):
        raise RuntimeError(f"Return map failed at I={I}, r={r}")
    final = sol.y_events[0][-1]
    extrema = sol.y_events[1][:, 0]
    return (n-final[1]-r, final[2], sol.t_events[0][-1],
            np.min(extrema), np.max(extrema))


def bifurcation_diagram(data):
    print("Continuing equilibria and periodic orbits...", flush=True)
    hopf1 = brentq(equilibrium_trace, 280, 300, xtol=1e-11)
    hopf2 = brentq(equilibrium_trace, 460, 475, xtol=1e-11)

    # Parameterise the lower branch by section displacement to traverse its fold.
    def current_for_radius(r):
        return brentq(lambda I: orbit_return(I, r)[0], 285, 310,
                      xtol=1e-10)

    def log_multiplier_at_radius(r):
        return orbit_return(current_for_radius(r), r)[1]

    r_fold = brentq(log_multiplier_at_radius, 0.01, 0.015, xtol=1e-11)
    I_fold = current_for_radius(r_fold)

    def orbit_row(I, r):
        res, log_mu, T, Vmin, Vmax = orbit_return(I, r)
        return [I, r, Vmin, Vmax, T, 1000/T, np.exp(log_mu), abs(res)]

    radii = np.unique(np.r_[np.linspace(0.0005, 0.05, 85), r_fold])
    lower = np.array([orbit_row(current_for_radius(r), r) for r in radii])
    # Continue the attracting branch in current away from the fold.
    currents = np.unique(np.r_[np.arange(294, 465, 2), 300, 350, 400,
                               450, 460, 465, hopf2-np.array([0.05, 0.01, 0.001, 0.0001])])
    upper = []
    for I in currents:
        r = brentq(lambda r: orbit_return(I, r)[0], 1e-5, 0.15,
                   xtol=1e-11)
        upper.append(orbit_row(I, r))
    upper = np.array(upper)

    unstable = lower[radii <= r_fold]
    stable = np.vstack([lower[radii >= r_fold], upper])
    fold_row = orbit_row(I_fold, r_fold)
    rows = np.vstack([lower, upper])
    with (OUT / "periodic_orbit_branch.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["I_uA_cm2", "section_displacement_N", "V_min_mV",
                         "V_max_mV", "period_ms", "frequency_Hz",
                         "nontrivial_Floquet_multiplier", "return_residual"])
        writer.writerows(rows)

    print(f"Maximum shooting residual: {np.max(rows[:, -1]):.3e}")
    print(f"Fold: I={I_fold:.10f}, r={r_fold:.9f}, multiplier={fold_row[6]:.10f}, "
          f"V extrema={fold_row[2]:.7f}, {fold_row[3]:.7f}")
    print(f"Coexistence width: {hopf1-I_fold:.10f}")
    print(f"Stable multiplier range (excluding fold): "
          f"{np.min(stable[1:,6]):.7f}, {np.max(stable[1:,6]):.7f}")
    print(f"Unstable multiplier range (excluding fold): "
          f"{np.min(unstable[:-1,6]):.7f}, {np.max(unstable[:-1,6]):.7f}")

    with (OUT / "bifurcation_points.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["event", "I_uA_cm2", "V_eq_mV", "N_eq",
                         "trace", "determinant", "dtrace_dI", "linear_period_ms",
                         "orbit_V_min_mV", "orbit_V_max_mV", "orbit_multiplier"])
        for name, I in [("Lower Hopf", hopf1), ("Upper Hopf", hopf2)]:
            v, n, _ = equilibrium(I)
            J = jacobian(v, n)
            dtrace = (equilibrium_trace(I+0.001)-equilibrium_trace(I-0.001))/0.002
            T = 2*np.pi/np.sqrt(np.linalg.det(J))
            writer.writerow([name, I, v, n, np.trace(J), np.linalg.det(J),
                             dtrace, T, v, v, 1.0])
            print(f"{name}: I={I:.10f}, V*={v:.8f}, N*={n:.8f}, "
                  f"det={np.linalg.det(J):.8f}, trace slope={dtrace:.8e}, "
                  f"linear period={T:.8f}")
        v, n, _ = equilibrium(I_fold)
        writer.writerow(["Fold of cycles", I_fold, v, n,
                         equilibrium_trace(I_fold), np.linalg.det(jacobian(v,n)),
                         "", "", fold_row[2], fold_row[3], fold_row[6]])

    # Independent refinement of a small-amplitude cycle, a large cycle and the fold.
    for I, r in [(I_fold, r_fold), (400, stable[np.argmin(abs(stable[:,0]-400)),1]),
                 (hopf2-0.001, upper[np.argmin(abs(upper[:,0]-(hopf2-0.001))),1])]:
        coarse = np.array(orbit_return(I, r))
        refined = np.array(orbit_return(I, r, rtol=2.3e-14, atol=2e-15, max_step=0.5))
        print(f"Refinement at I={I:.8f}: max difference in return data "
              f"{np.max(np.abs(coarse-refined)):.3e}")
    for I in (300, 400, 450):
        row = stable[np.argmin(abs(stable[:,0]-I))]
        t, V, N = data[I]
        A, T, _, _ = oscillation_properties(t,V,N)
        print(f"I={I}: shooting amplitude={row[3]-row[2]:.6f}, period={row[4]:.6f}; "
              f"time-series amplitude={A:.6f}, period={T:.6f}")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained",
                            gridspec_kw={"width_ratios": [1.3, 1]})
    bounds = [(0, 500), (I_fold-0.003, hopf1+0.003)]
    for ax, (left, right) in zip(axs, bounds):
        for lo, hi, style, color, label in [
            (0, hopf1, "-", "tab:blue", "Stable equilibrium"),
            (hopf1, hopf2, "--", "tab:blue", "Unstable equilibrium"),
            (hopf2, 500, "-", "tab:blue", None)]:
            a, b = max(left,lo), min(right,hi)
            if a <= b:
                x = np.linspace(a,b,250)
                ax.plot(x,[equilibrium(I)[0] for I in x],style,color=color,
                        lw=1.8,label=label)
        for branch, style, color, label in [
            (stable, "-", "tab:purple", "Attracting cycle extrema"),
            (unstable, "--", "tab:red", "Repelling cycle extrema")]:
            x, ymin, ymax = branch[:,0], branch[:,2], branch[:,3]
            if branch is stable:
                x = np.r_[x, hopf2]
                ymin = np.r_[ymin, equilibrium(hopf2)[0]]
                ymax = np.r_[ymax, equilibrium(hopf2)[0]]
            else:
                x = np.r_[hopf1, x]
                ymin = np.r_[equilibrium(hopf1)[0], ymin]
                ymax = np.r_[equilibrium(hopf1)[0], ymax]
            ax.plot(x,ymin,style,color=color,lw=1.7,label=label)
            ax.plot(x,ymax,style,color=color,lw=1.7)
        for I in (hopf1,hopf2):
            ax.scatter(I,equilibrium(I)[0],marker="o",facecolors="white",
                       edgecolors="black",s=38,zorder=6)
        ax.scatter([I_fold,I_fold],fold_row[2:4],marker="s",facecolors="white",
                   edgecolors="black",s=32,zorder=6)
        ax.set(xlim=(left,right),xlabel="Applied current (µA/cm²)",
               ylabel="Voltage (mV)")
        ax.grid(alpha=0.2)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    axs[0].set_title("(a) Global view over the current range")
    axs[1].set_title("(b) Magnified lower transition")
    axs[1].set_ylim(-5.5,2.5)
    axs[1].axvspan(I_fold,hopf1,color="tab:orange",alpha=0.12)
    axs[1].axvline(hopf1,color="0.4",ls=":",lw=1)
    axs[1].axvline(I_fold,color="0.4",ls=":",lw=1)
    axs[1].tick_params(axis="x",labelrotation=30)
    axs[1].locator_params(axis="x",nbins=4)
    axs[1].text(0.5,0.96,"Bistability",transform=axs[1].transAxes,
                ha="center",va="top",fontsize=9)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    save_figure(fig, "figure_08_bifurcation_diagram")


def main():
    currents = [0, 100, 200, 280, 300, 325, 350, 375, 400,
                425, 450, 460, 475, 500]
    print(f"Running {len(currents)} current simulations...", flush=True)
    data = {}
    for k, I in enumerate(currents, start=1):
        print(f"  [{k}/{len(currents)}] I = {I}", flush=True)
        data[I] = simulate(I)
    print("Computing oscillation properties...", flush=True)
    stats = {I: oscillation_properties(*data[I]) for I in currents}

    # Compare the two signs of V2 at I = 300.
    print("Comparing calcium activation parameters...", flush=True)
    negative_v2 = simulate(300, v2=-15)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    for ax, start, stop in zip(axs, [0, 2800], [200, 3000]):
        for result, label, style in [(data[300], "V2 = +15 mV", "-"),
                                     (negative_v2, "V2 = -15 mV", "--")]:
            t, V, _ = result
            mask = (t >= start) & (t <= stop)
            ax.plot(t[mask], V[mask], style, label=label)
        ax.set(xlabel="Time (ms)", ylabel="Voltage (mV)")
        ax.legend(frameon=False)
    axs[0].set_title("Initial response")
    axs[1].set_title("Long-time behaviour")
    fig.suptitle("Sign correction at I = 300 µA/cm²")
    save_figure(fig, "figure_01_sign_correction")
    for v2 in [15, -15]:
        v, n, eig = equilibrium(300, v2)
        print(f"V2={v2:+}: equilibrium V={v:.5f}, N={n:.5f}, eigenvalues={eig}")

    # Compare the voltage traces with Figure 9(a) of Morris-Lecar.
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for I, style in zip([100, 200, 400, 475], ["-", "--", "-.", ":"]):
        t, V, _ = data[I]
        mask = t <= 200
        ax.plot(t[mask], V[mask], style, label=f"I = {I}", linewidth=1.5)
    ax.set(xlabel="Time (ms)", ylabel="Membrane voltage (mV)",
           title="Reproduction of Morris and Lecar (1981), Figure 9(a)")
    ax.legend(title="µA/cm²", frameon=False)
    save_figure(fig, "figure_02_model_validation")

    # Check the sensitivity to the integration tolerances.
    print("Checking numerical convergence...", flush=True)
    t, V, N = simulate(400, end=2000)
    _, Vr, Nr = simulate(400, end=2000, rtol=1e-10,
                          atol=1e-12, max_step=0.25)
    print("\nMaximum differences after numerical refinement:")
    print(f"Voltage: {np.max(np.abs(V-Vr)):.3e} mV")
    print(f"Potassium activation: {np.max(np.abs(N-Nr)):.3e}")

    # Voltage and potassium activation for representative currents.
    fig = plt.figure(figsize=(10, 10), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.15])
    def paired_trace(ax, I, start, stop, relative=False):
        t, V, N = data[I]
        mask = (t >= start) & (t <= stop)
        x = t[mask] - start if relative else t[mask]
        line1, = ax.plot(x, V[mask], color="tab:blue", label="V")
        ax.set(xlabel="Time after window start (ms)" if relative else "Time (ms)",
               ylabel="V (mV)", ylim=(-55, 65) if not relative else None)
        ax.tick_params(axis="y", labelcolor="tab:blue")
        other = ax.twinx()
        line2, = other.plot(x, N[mask], "--", color="tab:orange", label="N")
        other.set(ylabel="N", ylim=(0, 1) if not relative else None)
        other.tick_params(axis="y", labelcolor="tab:orange")
        ax.set_title(f"I = {I} µA/cm²")
        ax.legend(handles=[line1, line2], frameon=False, loc="upper right")

    for k, I in enumerate([0, 200, 300, 400, 475, 500]):
        paired_trace(fig.add_subplot(gs[k//2, k%2]), I, 0, 200)
    ax = fig.add_subplot(gs[3, :])
    paired_trace(ax, 400, 2800, 2900, relative=True)
    ax.set_title(f"I = 400: steady oscillations, mean N lag = {stats[400][3]:.2f} ms")
    fig.suptitle("Temporal dynamics of voltage and potassium activation")
    save_figure(fig, "figure_03_time_series_and_lag")

    # Plot amplitude and frequency for sustained oscillations.
    oscillatory = [I for I in currents if np.isfinite(stats[I][1])]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, index, ylabel in zip(axs, [0, 2], ["Peak-to-peak amplitude (mV)",
                                               "Frequency (Hz)"]):
        ax.plot(oscillatory, [stats[I][index] for I in oscillatory], "o-")
        ax.set(xlabel="Applied current (µA/cm²)", ylabel=ylabel)
        ax.grid(alpha=0.2)
    save_figure(fig, "figure_04_amplitude_frequency")

    # Store numerical results.
    with (OUT / "oscillation_properties.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["I_uA_cm2", "late_voltage_range_mV", "period_ms",
                         "frequency_Hz", "lag_ms", "late_voltage_mean_mV"])
        print("\nI     amplitude     period     frequency     lag")
        for I in currents:
            A, T, freq, lag = stats[I]
            writer.writerow([I, A, T, freq, lag, np.mean(data[I][1][-2001:])])
            print(f"{I:3}  {A:10.4f}  {T:9.3f}  {freq:10.3f}  {lag:8.3f}")
    analyse_equilibria(currents)
    phase_portraits(data)
    bifurcation_diagram(data)
    print(f"\nFigures and CSV saved to: {OUT}")
    print("Analysis complete. Opening figure windows (close them to finish).", flush=True)
    plt.show()

if __name__ == "__main__":
    main()
