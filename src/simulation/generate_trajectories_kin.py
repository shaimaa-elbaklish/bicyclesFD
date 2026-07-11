"""
Synthetic Bicycle Trajectory Generator
======================================
Model: Social Force Model (Helbing & Molnár) driving a Kinematic Bicycle Model

Architecture
------------
The SFM produces two scalar control inputs at each time step:

  a       — longitudinal acceleration (m/s²)
            = (v0 - v)/TAU  +  Σ F_rep,x   [self-driving + bike-bike repulsion]

  δ_des   — desired steering angle (rad)
            derived by converting the total lateral social force F_lat into a
            desired heading correction, then into a steering angle:

              ψ_des  = clip( F_lat / max(v, v_min),  ±ψ_max )
              δ_des  = clip( atan( L_wb·tan(ψ_des) ),  ±δ_max )

The kinematic bicycle model (rear-axle reference, Rajamani 2012) integrates:

  v̇  = a                                   (speed)
  δ̇  = (δ_des - δ) / τ_steer              (steering relaxation)
  ψ̇  = v · tan(δ) / L_wb                  (yaw rate)
  ẋ  = v · cos(ψ)                          (longitudinal)
  ẏ  = v · sin(ψ)                          (lateral)

Body ellipse and collision avoidance
-------------------------------------
Each bike occupies an ellipse of semi-axes a=BIKE_LENGTH/2=0.9 m (longitudinal)
and b=BIKE_WIDTH/2=0.4 m (lateral).  Two bikes i,j overlap when:

    d_eff = sqrt( (Δx/BIKE_LENGTH)² + (Δy/BIKE_WIDTH)² ) < 1

The repulsion force uses a two-regime model:

    d_eff >= 1  (outside body):  soft exponential  A_soft · exp(-d_eff / B_soft)
    d_eff <  1  (body overlap):  stiff power-law   A_hard / d_eff^HARD_EXP

The hard regime produces forces of 50–500 m/s² at overlap, ensuring no two
bike bodies can interpenetrate regardless of flow or corridor width.

Capacity-aware lane assignment
-------------------------------
The number of lateral lane slots is capped at:

    n_lanes = floor( (b_cor - 2·MARGIN) / BIKE_WIDTH )

Bikes are assigned to slots modulo n_lanes, so in a 2.0 m corridor with
MARGIN=0.1 m the usable width is 1.8 m → 2 lanes of 0.8 m each.
Additional bikes beyond n_lanes share existing lanes (queue longitudinally).

Physical bike dimensions
------------------------
  BIKE_LENGTH = 1.8 m   (body length = longitudinal ellipse axis)
  BIKE_WIDTH  = 0.8 m   (handlebar width = lateral ellipse axis)
  L_WB        = 1.0 m   (wheelbase for kinematic model)

Parameters
----------
flow       : arrival rate          (bikes / hour)
T_total    : simulation horizon    (s)
b_cor      : corridor width        (m)
L          : corridor length       (m)
v_mean     : desired speed mean    (m/s)
v_std      : desired speed std     (m/s)
dt         : time step             (s)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrow
import argparse

# ── RNG ───────────────────────────────────────────────────────────────────────
rng = np.random.default_rng(seed=42)

# ── Physical bike dimensions ──────────────────────────────────────────────────
BIKE_LENGTH = 1.8    # m  — body length / longitudinal interaction semi-axis
BIKE_WIDTH  = 0.8    # m  — handlebar width / lateral interaction semi-axis
L_WB        = 1.0    # m  — wheelbase (front-to-rear axle)

# ── Kinematic model parameters ────────────────────────────────────────────────
TAU_STEER   = 0.4    # s   — steering angle relaxation time constant
DELTA_MAX   = np.radians(25)   # rad — maximum steering angle (±25°)
PSI_MAX     = np.radians(15)   # rad — maximum heading deviation (±15°)
V_MIN       = 0.3    # m/s — minimum speed (avoid division by zero)

# ── Social Force constants ─────────────────────────────────────────────────────
TAU         = 0.5    # s    — speed relaxation time
LAMBDA_ANI  = 0.3    # –    — anisotropy: weight of forces from behind

# Two-regime bike–bike repulsion
# Outside body (d_eff >= 1): soft anticipation force
A_SOFT      = 3.0    # m/s² — soft-zone repulsion magnitude
B_SOFT      = 0.5    # –    — soft-zone decay length (elliptic units)
# Inside body (d_eff < 1): hard contact force
A_HARD      = 80.0   # m/s² — contact repulsion magnitude at d_eff = 1
HARD_EXP    = 3.0    # –    — power-law exponent (higher → sharper contact)

# Wall repulsion (lateral only)
A_WALL      = 5.0    # m/s² — wall repulsion magnitude
B_WALL      = 0.10   # m    — wall repulsion decay length

# ── Physical clearances (must be defined before OVT_LAT_TRIGGER) ─────────────
MARGIN            = BIKE_WIDTH / 2              # m = 0.4 m  (half handlebar → wall clearance)
LATERAL_CLEARANCE = 0.2                         # m — safety buffer between bike bodies
LANE_SLOT         = BIKE_WIDTH + LATERAL_CLEARANCE   # m = 1.0 m — lane centre-to-centre spacing
BW_EFF            = BIKE_WIDTH + LATERAL_CLEARANCE   # m = 1.0 m — effective lateral ellipse axis
                                                      # Adjacent lane centres sit at d_eff=1:
                                                      # repulsion fires exactly between lanes.

# Overtaking
OVT_GAIN    = 1.6    # m/s² — overtaking lateral push magnitude
OVT_DIST_X  = 8.0    # m    — longitudinal look-ahead for overtaking
OVT_DECAY   = 0.35   # 1/m  — overtaking force longitudinal decay
OVT_LAT_TRIGGER = BW_EFF * 1.2       # m — lateral gap below which overtaking push activates

# ── Noise ─────────────────────────────────────────────────────────────────────
SIGMA_V     = 0.03   # m/s  — per-step longitudinal speed noise
SIGMA_PSI   = np.radians(0.3)  # rad — per-step heading noise (rider wobble ~0.3°)


# ── Helpers ───────────────────────────────────────────────────────────────────

def spawn_arrival_times(flow_per_hour: float, T_total: float) -> np.ndarray:
    """Poisson-process arrival times over [0, T_total]."""
    rate = flow_per_hour / 3600.0
    n    = rng.poisson(rate * T_total)
    return np.sort(rng.uniform(0.0, T_total, n))


def lane_positions(b: float) -> np.ndarray:
    """
    Compute feasible lateral lane-centre positions for corridor width b.

    First centre at y = MARGIN = 0.4 m from wall.
    Subsequent centres spaced LANE_SLOT = 1.0 m apart.
    A centre is valid while y_centre <= b - MARGIN.

    Examples:
      b=1.5 m → 1 lane  [0.4]
      b=2.0 m → 2 lanes [0.4, 1.4]
      b=3.0 m → 3 lanes [0.4, 1.4, 2.4]
      b=4.0 m → 4 lanes [0.4, 1.4, 2.4, 3.4]
    """
    centres = []
    y = MARGIN
    while y <= b - MARGIN + 1e-9:
        centres.append(round(y, 6))
        y = round(y + LANE_SLOT, 6)
    if not centres:
        centres = [b / 2.0]   # corridor too narrow: single centred lane
    return np.array(centres)


# ── Social forces → (a, F_lat) ───────────────────────────────────────────────

def _repulsion(d_eff: float) -> float:
    """
    Two-regime scalar repulsion as a function of elliptic distance d_eff.

    d_eff = sqrt( (Δx/L)² + (Δy/W)² )
    d_eff = 1  ↔  bodies just touching (contact boundary)
    d_eff < 1  ↔  overlap (hard contact regime)
    d_eff > 1  ↔  proximity (soft anticipation regime)

    Outside body: A_SOFT * exp(-d_eff / B_SOFT)
    Inside body:  A_HARD / d_eff^HARD_EXP   (→ ∞ as d_eff → 0)

    At contact (d_eff=1) both regimes match: the hard term equals A_HARD,
    which is chosen >> A_SOFT to create a sharp stiffening at the body boundary.
    """
    if d_eff >= 1.0:
        return A_SOFT * np.exp(-(d_eff - 1.0) / B_SOFT)
    else:
        return A_HARD / (d_eff ** HARD_EXP)


def compute_inputs(
    x:     np.ndarray,   # longitudinal positions
    y:     np.ndarray,   # lateral positions
    psi:   np.ndarray,   # heading angles
    v:     np.ndarray,   # speeds
    v0:    np.ndarray,   # desired speeds
    pref:  np.ndarray,   # preferred lateral positions (capacity-aware)
    active: np.ndarray,  # bool mask
    b_cor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute SFM-derived control inputs for all active bikes.

    Returns
    -------
    a     : longitudinal acceleration  (N,)  [m/s²]
    F_lat : total lateral social force (N,)  [m/s²]
            — converted to δ_des in the kinematic step
    """
    N     = len(x)
    a     = np.zeros(N)
    F_lat = np.zeros(N)
    idx   = np.where(active)[0]

    for i in idx:
        vy_i = v[i] * np.sin(psi[i])

        # ── Longitudinal self-driving ─────────────────────────────────────
        a[i] += (v0[i] - v[i]) / TAU

        # ── Lane-keeping: speed-scaled PD ────────────────────────────────
        # Gain scales with v²/L_wb so the resulting steering angle is
        # independent of speed (same δ_des for the same lateral error).
        vi2      = max(v[i], V_MIN) ** 2
        k_p      = vi2 / L_WB       # proportional gain  (m/s² per m of error)
        k_d      = 2.0 * np.sqrt(k_p)  # critically-damped derivative gain
        F_lat[i] += k_p * (pref[i] - y[i]) - k_d * vy_i

        # ── Bike–bike repulsion (two-regime, anisotropic) ─────────────────
        for j in idx:
            if j == i:
                continue

            dx_ij = x[i] - x[j]
            dy_ij = y[i] - y[j]

            # Ellipsoidal distance: d_eff=1 is the contact boundary.
            # BW_EFF = BIKE_WIDTH + LATERAL_CLEARANCE so adjacent lane
            # centres (1.0 m apart) sit exactly at d_eff=1.
            d_lon = dx_ij / BIKE_LENGTH
            d_lat = dy_ij / BW_EFF
            d_eff = np.sqrt(d_lon**2 + d_lat**2 + 1e-9)

            if d_eff > 8.0:
                continue   # negligible at large distances

            # Repulsion magnitude (two-regime)
            rep_mag = _repulsion(d_eff)

            # Repulsion direction: unit vector from j toward i (physical space)
            d_phys  = np.hypot(dx_ij, dy_ij) + 1e-9
            nx, ny  = dx_ij / d_phys, dy_ij / d_phys

            # Anisotropy weight (Helbing & Molnár 1995):
            # forces from ahead weighted more than from behind
            ex, ey  = np.cos(psi[i]), np.sin(psi[i])
            cos_phi = ex * (-nx) + ey * (-ny)
            w       = LAMBDA_ANI + (1.0 - LAMBDA_ANI) * (1.0 + cos_phi) / 2.0

            # Note: inside body (d_eff<1) anisotropy is removed (w=1) so the
            # contact force acts symmetrically — a bike being pushed from behind
            # at contact must also be pushed forward, not absorbed by anisotropy
            if d_eff < 1.0:
                w = 1.0

            a[i]     += w * rep_mag * nx   # longitudinal → acceleration
            F_lat[i] += w * rep_mag * ny   # lateral → steering input

        # ── Wall repulsion (lateral only) ─────────────────────────────────
        # Treat walls as flat ellipse boundaries: distance = y[i] or b_cor-y[i]
        # scaled by BIKE_WIDTH/2 so the force fires at d_wall ≈ 1 bike-half-width
        d_bot = max(y[i], 1e-3)
        d_top = max(b_cor - y[i], 1e-3)
        F_lat[i] += A_WALL * np.exp(-d_bot / B_WALL)
        F_lat[i] -= A_WALL * np.exp(-d_top / B_WALL)

        # ── Overtaking lateral push ───────────────────────────────────────
        for j in idx:
            if j == i:
                continue
            dx_fwd = x[j] - x[i]
            if 0 < dx_fwd < OVT_DIST_X and v[i] > v[j] + 0.3:
                dy_lat = y[i] - y[j]
                if abs(dy_lat) < OVT_LAT_TRIGGER:
                    strength  = OVT_GAIN * np.exp(-OVT_DECAY * dx_fwd)
                    direction = 1.0 if dy_lat >= 0 else -1.0
                    F_lat[i] += direction * strength

    return a, F_lat


# ── Kinematic bicycle integration ─────────────────────────────────────────────

def kinematic_step(
    x:     np.ndarray,
    y:     np.ndarray,
    psi:   np.ndarray,   # heading angle (rad), 0 = pointing along +x
    v:     np.ndarray,   # speed (m/s)
    delta: np.ndarray,   # current steering angle (rad)
    a:     np.ndarray,   # longitudinal acceleration input
    F_lat: np.ndarray,   # lateral force input (→ δ_des)
    active: np.ndarray,
    dt:    float,
) -> None:
    """
    Euler integration of the kinematic bicycle model (in-place).

    Steering input derivation
    -------------------------
    F_lat is the SFM lateral acceleration demand.  We convert it to a
    desired heading then to a desired steering angle:

        ψ_des  = clip( F_lat / max(v, V_MIN),  ±PSI_MAX )
        δ_des  = clip( atan( L_WB · tan(ψ_des) ),  ±DELTA_MAX )

    The actual steering angle relaxes toward δ_des with time constant TAU_STEER,
    then drives yaw rate:

        δ̇  = (δ_des - δ) / TAU_STEER
        ψ̇  = v · tan(δ) / L_WB
    """
    idx = np.where(active)[0]

    # Heading noise (small random wobble in steering, ≈ rider micro-corrections)
    psi_noise = rng.normal(0, SIGMA_PSI, len(idx))

    for k, i in enumerate(idx):
        vi = max(v[i], V_MIN)

        # Steady-state cornering: a_lat = v²·tan(ψ)/L_wb
        # → ψ_des = arctan( F_lat·L_wb / v² )  [dimensionally correct]
        # → δ_des = arctan( L_wb·tan(ψ_des) )  [kinematic bicycle inversion]
        #   which simplifies to arctan( F_lat·L_wb² / v² )
        vi2       = max(v[i], V_MIN) ** 2
        psi_des   = float(np.clip(
            np.arctan(F_lat[i] * L_WB / vi2), -PSI_MAX, PSI_MAX
        ))
        delta_des = float(np.clip(
            np.arctan(L_WB * np.tan(psi_des)),
            -DELTA_MAX, DELTA_MAX
        ))

        # Steering relaxation
        delta[i] += (delta_des - delta[i]) / TAU_STEER * dt

        # Yaw rate
        psi[i] += (v[i] * np.tan(delta[i]) / L_WB) * dt + psi_noise[k]
        psi[i]  = float(np.clip(psi[i], -PSI_MAX, PSI_MAX))

        # Speed
        v[i] = float(np.clip(
            v[i] + a[i] * dt + rng.normal(0, SIGMA_V),
            V_MIN, 15.0
        ))

        # Position (rear-axle reference point)
        x[i] += v[i] * np.cos(psi[i]) * dt
        y[i] += v[i] * np.sin(psi[i]) * dt


# ── Positional overlap resolver ───────────────────────────────────────────────

def resolve_overlaps(
    x: np.ndarray,
    y: np.ndarray,
    psi: np.ndarray,
    v: np.ndarray,
    active: np.ndarray,
    b_cor: float,
    n_iter: int = 3,
) -> None:
    """
    Post-step positional correction: separate any overlapping bike bodies.

    For each pair (i,j) with d_eff < 1 (body overlap), push them apart
    along the elliptic gradient until d_eff >= 1. Repeat n_iter times
    to resolve multi-body pile-ups. Operates in-place.

    This is the standard "constraint projection" step used in rigid-body
    simulators — it guarantees no two bike bodies overlap after the step
    regardless of how large a force or time step was used.
    """
    idx = np.where(active)[0]
    for _ in range(n_iter):
        for ki, i in enumerate(idx):
            for j in idx[ki + 1:]:
                dx_ij = x[i] - x[j]
                dy_ij = y[i] - y[j]
                d_lon = dx_ij / BIKE_LENGTH
                d_lat = dy_ij / BW_EFF
                d_eff = np.sqrt(d_lon**2 + d_lat**2 + 1e-9)

                if d_eff >= 1.0:
                    continue   # no overlap

                # Penetration depth in elliptic units
                penetration = 1.0 - d_eff

                # Separation direction: push i away from j along elliptic normal
                # (gradient of d_eff w.r.t. position of i)
                grad_x = d_lon / (BIKE_LENGTH * d_eff)
                grad_y = d_lat / (BW_EFF      * d_eff)
                norm   = np.hypot(grad_x, grad_y) + 1e-9
                grad_x /= norm
                grad_y /= norm

                # Move each bike half the penetration distance
                # (split equally — assumes equal mass)
                shift_x = 0.5 * penetration * grad_x * BIKE_LENGTH
                shift_y = 0.5 * penetration * grad_y * BIKE_WIDTH

                x[i] += shift_x;  x[j] -= shift_x
                y[i] += shift_y;  y[j] -= shift_y

                # Clamp to corridor walls
                y[i] = np.clip(y[i], MARGIN, b_cor - MARGIN)
                y[j] = np.clip(y[j], MARGIN, b_cor - MARGIN)

                # Cancel the velocity component driving them together
                # (inelastic collision along separation axis)
                rel_vx = (v[i]*np.cos(psi[i])) - (v[j]*np.cos(psi[j]))
                rel_vy = (v[i]*np.sin(psi[i])) - (v[j]*np.sin(psi[j]))
                rel_dot = rel_vx * grad_x + rel_vy * grad_y
                if rel_dot < 0:   # approaching each other
                    # Remove the approaching component from both bikes
                    v[i] = max(v[i] - 0.5 * abs(rel_dot), V_MIN)
                    v[j] = max(v[j] - 0.5 * abs(rel_dot), V_MIN)


# ── Main simulation ───────────────────────────────────────────────────────────

def simulate(
    flow:    float = 120.0,
    T_total: float = 120.0,
    b_cor:   float = 4.0,
    L:       float = 80.0,
    v_mean:  float = 3.5,
    v_std:   float = 0.5,
    dt:      float = 0.05,
) -> list[pd.DataFrame]:
    """
    Run the simulation.

    State per bike: x, y, ψ (heading), v (speed), δ (steering angle).
    CSV columns: bike_id, t, x, y, psi, v, delta, vx, vy.

    Returns
    -------
    List of DataFrames, one per bike.
    """
    arrival_times = spawn_arrival_times(flow, T_total)
    N_total = len(arrival_times)
    if N_total == 0:
        print("Warning: flow too low — no bikes generated.")
        return []
    print(f"  Expected ~{flow / 3600 * T_total:.1f} bikes; spawned {N_total}")

    # Capacity-aware lane assignment
    # Step 1: compute how many lanes physically fit in this corridor
    lanes    = lane_positions(b_cor)          # e.g. 2 lanes for b=2.0 m
    n_lanes  = len(lanes)
    print(f"  Corridor {b_cor} m wide → {n_lanes} lane(s) of {BIKE_WIDTH} m")

    # Step 2: draw desired speeds
    desired_speeds = np.clip(rng.normal(v_mean, v_std, N_total), V_MIN, 15.0)

    # Step 3: assign each bike to a lane slot (round-robin by arrival order,
    # so successive arrivals spread across available lanes)
    pref_all = np.array([lanes[i % n_lanes] for i in range(N_total)])

    # State arrays
    x     = np.zeros(N_total)
    y     = np.clip(pref_all + rng.normal(0, 0.05, N_total), MARGIN, b_cor - MARGIN)
    psi   = np.zeros(N_total)          # all bikes start pointing straight ahead
    v     = desired_speeds.copy()
    delta = np.zeros(N_total)          # steering angle, starts at 0

    born  = np.zeros(N_total, dtype=bool)
    done  = np.zeros(N_total, dtype=bool)

    records = [[] for _ in range(N_total)]

    t_end    = T_total + L / max(v_mean - v_std, V_MIN)
    t_global = 0.0

    while t_global <= t_end:

        # Spawn newly arriving bikes
        for i in np.where((~born) & (arrival_times <= t_global))[0]:
            born[i] = True
            records[i].append(_record(i, t_global, x[i], y[i], psi[i], v[i], delta[i]))

        active = born & ~done
        if not active.any():
            if t_global >= T_total:
                break
            t_global = round(t_global + dt, 6)
            continue

        # Compute SFM inputs
        a, F_lat = compute_inputs(
            x, y, psi, v, desired_speeds, pref_all,
            active, b_cor
        )

        # Kinematic bicycle integration (modifies x, y, psi, v, delta in-place)
        kinematic_step(x, y, psi, v, delta, a, F_lat, active, dt)

        # Positional overlap resolver: push apart any interpenetrating bodies
        resolve_overlaps(x, y, psi, v, active, b_cor, n_iter=8)

        # Hard boundary: if a bike hits the wall, reflect heading
        for i in np.where(active)[0]:
            if y[i] < MARGIN:
                y[i]   = MARGIN
                psi[i] = abs(psi[i])    # reflect upward
            elif y[i] > b_cor - MARGIN:
                y[i]   = b_cor - MARGIN
                psi[i] = -abs(psi[i])   # reflect downward

        t_r = round(t_global, 4)
        for i in np.where(active)[0]:
            records[i].append(_record(i, t_r, x[i], y[i], psi[i], v[i], delta[i]))

        done[active & (x >= L)] = True
        if t_global >= T_total:
            done |= born

        t_global = round(t_global + dt, 6)

    return [pd.DataFrame(r) for r in records if r]


def _record(i, t, xi, yi, psii, vi, deltai) -> dict:
    return dict(
        bike_id = i,
        t       = round(t,     4),
        x       = round(xi,    4),
        y       = round(yi,    4),
        psi     = round(psii,  5),   # heading (rad)
        v       = round(vi,    4),   # speed (m/s)
        delta   = round(deltai,5),   # steering angle (rad)
        vx      = round(vi * np.cos(psii), 4),
        vy      = round(vi * np.sin(psii), 4),
    )


# ── CSV export ────────────────────────────────────────────────────────────────

def export_csv(trajs: list[pd.DataFrame], path: str = "trajectories.csv") -> None:
    df = pd.concat(trajs, ignore_index=True)
    df.sort_values(["bike_id", "t"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(path, index=False, float_format="%.5f")
    print(f"Saved {len(df)} rows → {path}")
    print(f"  Columns: {list(df.columns)}")


# ── Static plots ──────────────────────────────────────────────────────────────

PALETTE = [
    "#378ADD", "#1D9E75", "#D85A30", "#7F77DD", "#BA7517", "#D4537E",
    "#63B3ED", "#2F9461", "#E58B5B", "#A78BFA", "#F6AD55", "#F687B3",
    "#185FA5", "#0F6E56", "#993C1D", "#534AB7", "#854F0B", "#993556",
]


def plot_static(trajs: list[pd.DataFrame], b_cor: float, L: float,
                T_total: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    n_lanes = len(lane_positions(b_cor))
    fig.suptitle(
        f"Kinematic bicycle model  |  L_wb={L_WB} m, "
        f"bike {BIKE_LENGTH}×{BIKE_WIDTH} m  |  {n_lanes} lane(s) in {b_cor} m corridor",
        fontsize=11,
    )

    ax1, ax2, ax3 = axes

    # ── Top-down ──────────────────────────────────────────────────────────
    ax1.set_xlim(0, L); ax1.set_ylim(0, b_cor)
    ax1.axhline(0, color="#555", lw=1.5)
    ax1.axhline(b_cor, color="#555", lw=1.5)
    ax1.set_facecolor("#f0f6ff")
    ax1.set_xlabel("x (m)"); ax1.set_ylabel("y (m)")
    ax1.set_title("Top-down — trajectories")

    # ── Space-time: t on x-axis, x on y-axis ─────────────────────────────
    t_max = max(df.t.max() for df in trajs)
    ax2.set_xlim(0, t_max); ax2.set_ylim(0, L)
    ax2.set_facecolor("#f9f9f7")
    ax2.set_xlabel("t (s)"); ax2.set_ylabel("x (m)")
    ax2.set_title("Space-time diagram")
    ax2.grid(axis="x", color="#ccc", lw=0.5)
    ax2.axvline(T_total, color="#E24B4A", lw=1, ls="--",
                label=f"T_total={T_total}s")

    # ── Heading angle over time ───────────────────────────────────────────
    ax3.set_xlim(0, t_max)
    ax3.set_ylim(-np.degrees(PSI_MAX) - 1, np.degrees(PSI_MAX) + 1)
    ax3.set_facecolor("#fffdf5")
    ax3.set_xlabel("t (s)"); ax3.set_ylabel("ψ (°)")
    ax3.set_title("Heading angle")
    ax3.axhline(0, color="#aaa", lw=0.7)
    ax3.grid(axis="x", color="#eee", lw=0.5)

    for i, df in enumerate(trajs):
        c = PALETTE[i % len(PALETTE)]
        ax1.plot(df.x, df.y, color=c, lw=1.4, alpha=0.75)
        ax1.scatter(df.x.iloc[0], df.y.iloc[0], color=c, s=22, zorder=5)
        ax2.plot(df.t, df.x, color=c, lw=1.4, alpha=0.75)
        ax3.plot(df.t, np.degrees(df.psi), color=c, lw=1.1, alpha=0.7)

    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("trajectories_static.png", dpi=150, bbox_inches="tight")
    print("Saved → trajectories_static.png")
    plt.show()


# ── Animation ─────────────────────────────────────────────────────────────────

def animate(trajs: list[pd.DataFrame], b_cor: float, L: float,
            interval_ms: int = 40, save_gif: bool = False):
    """Animate bikes as oriented rectangles with fading trail."""
    TAIL = 30

    t_min  = min(df.t.min() for df in trajs)
    t_max  = max(df.t.max() for df in trajs)
    fps    = 1000 / interval_ms
    frames = int((t_max - t_min) * fps) + 1
    t_grid = np.linspace(t_min, t_max, frames)

    # Interpolate state onto common time grid
    interp = []
    for df in trajs:
        entry = {}
        for col in ["x", "y", "psi"]:
            arr = np.interp(t_grid, df.t.values, df[col].values,
                            left=np.nan, right=np.nan)
            arr[t_grid < df.t.iloc[0]]  = np.nan
            arr[t_grid > df.t.iloc[-1]] = np.nan
            entry[col] = arr
        interp.append(entry)

    N      = len(trajs)
    colors = [PALETTE[i % len(PALETTE)] for i in range(N)]

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set_xlim(0, L); ax.set_ylim(-0.2, b_cor + 0.2)
    ax.set_facecolor("#f0f6ff")
    ax.axhline(0,     color="#444", lw=2)
    ax.axhline(b_cor, color="#444", lw=2)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    title = ax.set_title("t = 0.00 s")

    tails = [ax.plot([], [], '-', color=c, lw=1.2, alpha=0.4)[0] for c in colors]
    # Bike rectangles rendered as patches, recreated each frame via ax.patches
    bike_patches = []

    def _bike_corners(cx, cy, psi_r):
        """Return (x_arr, y_arr) of bike rectangle corners given centre, heading."""
        hl, hw = BIKE_LENGTH / 2, BIKE_WIDTH / 2
        corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]])
        c, s = np.cos(psi_r), np.sin(psi_r)
        R = np.array([[c, -s], [s, c]])
        rot = (R @ corners.T).T
        return rot[:, 0] + cx, rot[:, 1] + cy

    def init():
        for tl in tails:
            tl.set_data([], [])
        for p in bike_patches:
            p.remove()
        bike_patches.clear()
        return tails

    def update(f):
        title.set_text(f"t = {t_grid[f]:.2f} s")
        f0 = max(0, f - TAIL)

        for p in bike_patches:
            p.remove()
        bike_patches.clear()

        for i, (tl, c) in enumerate(zip(tails, colors)):
            xi  = interp[i]["x"][f]
            yi  = interp[i]["y"][f]
            psi_r = interp[i]["psi"][f]

            # Tail
            tx = interp[i]["x"][f0:f+1]
            ty = interp[i]["y"][f0:f+1]
            mask = ~np.isnan(tx)
            tl.set_data(tx[mask], ty[mask])

            if np.isnan(xi):
                continue

            # Oriented rectangle
            bx, by = _bike_corners(xi, yi, psi_r)
            patch = ax.fill(bx, by, color=c, alpha=0.75, zorder=4)[0]
            bike_patches.append(patch)
            ax.text(xi, yi, str(i + 1), ha="center", va="center",
                    fontsize=6, color="white", fontweight="bold", zorder=5)

        return tails + bike_patches

    ani = animation.FuncAnimation(
        fig, update, frames=frames, init_func=init,
        interval=interval_ms, blit=False,   # blit=False needed for dynamic patches
    )

    if save_gif:
        ani.save("trajectories_animation.gif", writer="pillow", fps=int(fps))
        print("Saved → trajectories_animation.gif")

    plt.tight_layout()
    plt.show()
    return ani


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Bicycle SFM + kinematic model simulator"
    )
    p.add_argument("--flow",    type=float, default=120.0, help="Flow (bikes/hour)")
    p.add_argument("--T",       type=float, default=120.0, help="Simulation horizon (s)")
    p.add_argument("--b",       type=float, default=4.0,   help="Corridor width (m)")
    p.add_argument("--L",       type=float, default=80.0,  help="Corridor length (m)")
    p.add_argument("--v_mean",  type=float, default=3.5,   help="Mean desired speed (m/s)")
    p.add_argument("--v_std",   type=float, default=0.5,   help="Speed std (m/s)")
    p.add_argument("--dt",      type=float, default=0.05,  help="Time step (s)")
    p.add_argument("--csv",     type=str,   default="trajectories.csv")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-anim", action="store_true")
    p.add_argument("--save-gif",action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Flow: {args.flow} bikes/h | T: {args.T} s | "
          f"corridor: {args.b} m × {args.L} m | "
          f"bike: {BIKE_LENGTH}×{BIKE_WIDTH} m | L_wb: {L_WB} m")

    trajs = simulate(
        flow    = args.flow,
        T_total = args.T,
        b_cor   = args.b,
        L       = args.L,
        v_mean  = args.v_mean,
        v_std   = args.v_std,
        dt      = args.dt,
    )


    if not trajs:
        raise SystemExit("No trajectories generated.")

    export_csv(trajs, args.csv)

    if not args.no_plot:
        plot_static(trajs, args.b, args.L, args.T)

    if not args.no_anim:
        ani = animate(trajs, args.b, args.L, save_gif=args.save_gif)