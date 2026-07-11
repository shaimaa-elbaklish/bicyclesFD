"""
Synthetic Bicycle Trajectory Generator
======================================
Model: Social Force Model (Helbing & Molnár) with
  - Desired-speed driving force
  - Anisotropic bike–bike repulsion using physical bike dimensions
  - Wall/boundary repulsion
  - Overtaking lateral push
  - Smooth lateral micro-motion (Ornstein–Uhlenbeck process around preferred lane)
  - Poisson-process flow spawning (bikes/hour → arrival times over T_total)

Physical bike dimensions (used in interaction ellipse)
-------------------------------------------------------
BIKE_LENGTH  = 1.8 m   (longitudinal axis of interaction ellipse)
BIKE_WIDTH   = 0.8 m   (handlebar width = lateral axis of interaction ellipse)

Lateral noise model
-------------------
Instead of additive Brownian noise on vy (which accumulates into a random walk),
we model lateral micro-wobble as an Ornstein–Uhlenbeck process that always
reverts to the preferred lane:

    dy_noise(t+dt) = -THETA_OU * y_noise * dt + SIGMA_OU * sqrt(dt) * xi

where y_noise = y - pref is the deviation from preferred lane.
This gives realistic small wiggles without drift.

Parameters
----------
flow     : arrival rate  (bikes / hour)
T_total  : simulation horizon (s)
b_cor    : corridor width (m)
L        : corridor length (m)
v_mean   : desired speed mean (m/s)
v_std    : desired speed std  (m/s)
sigma_ou : OU lateral noise amplitude (m/√s)  [replaces old sigma_y]
theta_ou : OU mean-reversion rate (1/s)        [controls wiggle frequency]
dt       : simulation time step (s)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import argparse

# ── RNG ───────────────────────────────────────────────────────────────────────
rng = np.random.default_rng(seed=42)

# ── Physical bike dimensions ──────────────────────────────────────────────────
BIKE_LENGTH = 1.8    # m  — longitudinal extent (interaction ellipse semi-axis)
BIKE_WIDTH  = 0.8    # m  — handlebar width     (interaction ellipse semi-axis)

# ── Social Force constants ─────────────────────────────────────────────────────
TAU         = 0.5    # relaxation time toward desired speed        (s)
A_REP       = 2.5    # repulsion magnitude between bikes           (m/s²)
B_REP       = 0.4    # repulsion decay length (in elliptic units)  (–)
LAMBDA_ANI  = 0.3    # anisotropy: weight of forces from behind    (–)
A_WALL      = 3.5    # wall repulsion magnitude                    (m/s²)
B_WALL      = 0.15   # wall repulsion decay length                 (m)
OVT_GAIN    = 1.4    # extra lateral push when overtaking          (m/s²)
OVT_DIST_X  = 8.0    # longitudinal look-ahead for overtaking      (m)
OVT_DECAY   = 0.35   # overtaking force longitudinal decay         (1/m)
SPEED_NOISE = 0.03   # per-step longitudinal speed noise std       (m/s)
MARGIN      = 0.25   # minimum clearance to wall                   (m)

# ── OU lateral wobble ─────────────────────────────────────────────────────────
# Bikes wiggle slightly around their preferred lane but do NOT drift.
# THETA_OU controls how quickly they snap back; SIGMA_OU controls wiggle size.
THETA_OU_DEFAULT = 2.0    # mean-reversion rate  (1/s)  — higher → tighter lane-keeping
SIGMA_OU_DEFAULT = 0.08   # noise amplitude      (m/√s) — typical bicycle sway ~2–5 cm

# Overtaking: minimum lateral clearance before a passing force fires
OVT_LAT_TRIGGER = BIKE_WIDTH * 1.5   # m


# ── Bike spawning from flow ───────────────────────────────────────────────────

def spawn_arrival_times(flow_per_hour: float, T_total: float) -> np.ndarray:
    """
    Generate Poisson-process arrival times over [0, T_total].

    Parameters
    ----------
    flow_per_hour : bikes / hour
    T_total       : simulation window (s)

    Returns
    -------
    Sorted array of arrival times (s), length ~ Poisson(flow_per_hour * T_total / 3600).
    """
    rate = flow_per_hour / 3600.0
    n = rng.poisson(rate * T_total)
    return np.sort(rng.uniform(0.0, T_total, n))


def lane_preferences(n: int, b: float) -> np.ndarray:
    """Evenly-spaced preferred lateral positions inside wall margins."""
    usable = b - 2 * MARGIN
    if n == 1:
        return np.array([b / 2.0])
    return MARGIN + np.linspace(0, usable, n)


# ── Social force computation ──────────────────────────────────────────────────

def social_forces(
    x:    np.ndarray,
    y:    np.ndarray,
    vx:   np.ndarray,
    vy:   np.ndarray,
    vx0:  np.ndarray,   # desired longitudinal speeds
    pref: np.ndarray,   # preferred lateral positions
    active: np.ndarray, # bool/int mask
    b_cor: float,
    A_REP: float = A_REP,
    B_REP: float = B_REP,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute total social-force accelerations (ax, ay) for all active bikes.

    Interaction ellipse
    -------------------
    The "closeness" between two bikes uses a physically-grounded ellipsoidal
    metric:

        d_eff = sqrt( (Δx / BIKE_LENGTH)² + (Δy / BIKE_WIDTH)² )

    so a lateral gap of BIKE_WIDTH (0.8 m) or a longitudinal gap of BIKE_LENGTH
    (1.8 m) both correspond to d_eff = 1 (contact boundary).  Repulsion is
    strong inside this ellipse and decays exponentially outside.

    Forces
    ------
    1. Self-driving  : relax vx → vx0,  vy → 0  with time constant TAU.
       (Lateral self-driving only zeroes vy; lane-seeking from OU process in
        integrate step.)
    2. Bike–bike     : anisotropic exponential repulsion (Helbing & Molnár 1995).
    3. Wall          : exponential normal repulsion from both walls.
    4. Overtaking    : extra lateral push when a faster bike is close behind
                       a slower one and they are not yet laterally separated.
    """
    N   = len(x)
    ax  = np.zeros(N)
    ay  = np.zeros(N)
    idx = np.where(active)[0]

    for i in idx:

        # ── 1. Self-driving ───────────────────────────────────────────────
        ax[i] += (vx0[i] - vx[i]) / TAU
        # Damp lateral velocity toward zero (lane seeking handled by OU step)
        ay[i] -= vy[i] / TAU

        # ── 2. Bike–bike repulsion ────────────────────────────────────────
        for j in idx:
            if j == i:
                continue

            dx_ij = x[i] - x[j]   # displacement j→i (positive = i is behind j)
            dy_ij = y[i] - y[j]

            # Ellipsoidal distance using physical bike dimensions
            d_lon = dx_ij / BIKE_LENGTH
            d_lat = dy_ij / BIKE_WIDTH
            d_eff = np.sqrt(d_lon ** 2 + d_lat ** 2 + 1e-9)

            if d_eff > 6.0:
                continue   # negligible interaction

            # Unit repulsion vector in physical space (j→i direction)
            d_phys = np.hypot(dx_ij, dy_ij) + 1e-9
            nx = dx_ij / d_phys
            ny = dy_ij / d_phys

            # Anisotropy: interactions ahead matter more than those behind
            spd_i  = np.hypot(vx[i], vy[i]) + 1e-9
            ex, ey = vx[i] / spd_i, vy[i] / spd_i
            cos_phi = ex * (-nx) + ey * (-ny)   # angle to "toward-j" direction
            w = LAMBDA_ANI + (1.0 - LAMBDA_ANI) * (1.0 + cos_phi) / 2.0

            rep = w * A_REP * np.exp(-d_eff / B_REP)
            ax[i] += rep * nx
            ay[i] += rep * ny

        # ── 3. Wall repulsion ─────────────────────────────────────────────
        ay[i] += A_WALL * np.exp(-max(y[i],              1e-3) / B_WALL)
        ay[i] -= A_WALL * np.exp(-max(b_cor - y[i],      1e-3) / B_WALL)

        # ── 4. Overtaking lateral push ────────────────────────────────────
        for j in idx:
            if j == i:
                continue
            dx_fwd = x[j] - x[i]          # positive → j is ahead
            if 0 < dx_fwd < OVT_DIST_X and vx[i] > vx[j] + 0.3:
                dy_lat = y[i] - y[j]
                if abs(dy_lat) < OVT_LAT_TRIGGER:
                    strength  = OVT_GAIN * np.exp(-OVT_DECAY * dx_fwd)
                    direction = 1.0 if dy_lat >= 0 else -1.0
                    ay[i]    += direction * strength

    return ax, ay


# ── Main simulation ───────────────────────────────────────────────────────────

def simulate(
    flow:     float = 120.0,   # bikes / hour
    T_total:  float = 120.0,   # simulation horizon (s)
    b_cor:    float = 4.0,
    L:        float = 80.0,
    v_mean:   float = 3.5,
    v_std:    float = 0.5,
    sigma_ou: float = SIGMA_OU_DEFAULT,
    theta_ou: float = THETA_OU_DEFAULT,
    dt:       float = 0.05,
    A_REP:    float = A_REP,
    B_REP:    float = B_REP,
) -> list[pd.DataFrame]:
    """
    Run the simulation.

    Lateral noise model (Ornstein–Uhlenbeck)
    -----------------------------------------
    At each step the lateral deviation  δ = y - pref  evolves as:

        δ(t+dt) = δ(t) * exp(-theta_ou * dt)
                  + sigma_ou * sqrt((1 - exp(-2*theta_ou*dt)) / (2*theta_ou)) * ξ

    This is the exact OU discretisation (no Euler approximation).
    It guarantees that  E[δ] → 0  and  Var[δ] → sigma_ou²/(2*theta_ou),
    so bikes stay near their preferred lane with small, bounded wobble.

    Returns
    -------
    List of DataFrames, one per bike, columns [bike_id, t, x, y, vx, vy].
    """

    arrival_times = spawn_arrival_times(flow, T_total)
    N_total = len(arrival_times)
    if N_total == 0:
        print("Warning: flow too low — no bikes generated.")
        return []
    print(f"  Expected ~{flow / 3600 * T_total:.1f} bikes; spawned {N_total}")

    # Rank-based lane assignment: faster riders take the outer lane
    desired_speeds = np.clip(rng.normal(v_mean, v_std, N_total), 0.5, 15.0)
    rank     = np.argsort(np.argsort(desired_speeds))   # rank 0 = slowest
    pref_all = lane_preferences(N_total, b_cor)[rank]

    # OU exact discretisation coefficients (constant per run)
    ou_decay = np.exp(-theta_ou * dt)
    ou_std   = sigma_ou * np.sqrt((1.0 - np.exp(-2.0 * theta_ou * dt)) / (2.0 * theta_ou))

    # State
    x    = np.zeros(N_total)
    y    = np.clip(pref_all + rng.normal(0, 0.05, N_total), MARGIN, b_cor - MARGIN)
    vx   = desired_speeds.copy()
    vy   = np.zeros(N_total)
    born = np.zeros(N_total, dtype=bool)
    done = np.zeros(N_total, dtype=bool)

    records = [[] for _ in range(N_total)]

    t_end    = T_total + L / max(v_mean - v_std, 0.5)
    t_global = 0.0

    while t_global <= t_end:

        # Spawn newly arriving bikes
        for i in np.where((~born) & (arrival_times <= t_global))[0]:
            born[i] = True
            records[i].append(dict(
                bike_id=i, t=round(t_global, 4),
                x=0.0, y=round(y[i], 4),
                vx=round(vx[i], 4), vy=0.0,
            ))

        active = born & ~done
        if not active.any():
            if t_global >= T_total:
                break
            t_global = round(t_global + dt, 6)
            continue

        # ── Social force step ──────────────────────────────────────────────
        ax, ay = social_forces(x, y, vx, vy, desired_speeds, pref_all,
                               active, b_cor, A_REP=A_REP, B_REP=B_REP)

        n_act = active.sum()

        # Longitudinal integration (Euler + small noise)
        vx[active] = np.clip(
            vx[active] + ax[active] * dt
            + rng.normal(0, SPEED_NOISE, n_act),
            0.1, 15.0,
        )
        x[active] += vx[active] * dt

        # Lateral integration: deterministic social force + exact OU wobble
        # 1. Apply social force and lateral velocity to y
        vy[active] += ay[active] * dt
        y[active]  += vy[active] * dt

        # 2. OU mean-reversion wobble around preferred lane
        #    δ(t+dt) = δ(t)*exp(-θ·dt) + σ_OU·noise
        delta          = y[active] - pref_all[active]
        delta_new      = delta * ou_decay + ou_std * rng.normal(0, 1, n_act)
        y[active]      = pref_all[active] + delta_new

        # 3. Hard boundary
        y[active] = np.clip(y[active], MARGIN, b_cor - MARGIN)

        # Damp lateral velocity so it doesn't accumulate (social force sets direction,
        # OU handles position; vy is only used for social force anisotropy calc)
        vy[active] *= 0.3

        t_r = round(t_global, 4)
        for i in np.where(active)[0]:
            records[i].append(dict(
                bike_id=i, t=t_r,
                x=round(x[i], 4), y=round(y[i], 4),
                vx=round(vx[i], 4), vy=round(vy[i], 4),
            ))

        done[active & (x >= L)] = True
        if t_global >= T_total:
            done |= born   # truncate remaining bikes

        t_global = round(t_global + dt, 6)

    return [pd.DataFrame(r) for r in records if r]


# ── CSV export ────────────────────────────────────────────────────────────────

def export_csv(trajs: list[pd.DataFrame], path: str = "trajectories.csv") -> None:
    df = pd.concat(trajs, ignore_index=True)
    df.sort_values(["bike_id", "t"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"Saved {len(df)} rows → {path}")


# ── Static plots ──────────────────────────────────────────────────────────────

PALETTE = [
    "#378ADD", "#1D9E75", "#D85A30", "#7F77DD", "#BA7517", "#D4537E",
    "#63B3ED", "#2F9461", "#E58B5B", "#A78BFA", "#F6AD55", "#F687B3",
    "#185FA5", "#0F6E56", "#993C1D", "#534AB7", "#854F0B", "#993556",
]


def plot_static(trajs: list[pd.DataFrame], b_cor: float, L: float,
                T_total: float) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Synthetic bicycle trajectories  |  bike: {BIKE_LENGTH}×{BIKE_WIDTH} m  "
        f"|  SFM + OU lateral model",
        fontsize=11,
    )

    # ── Top-down ──────────────────────────────────────────────────────────
    ax1.set_xlim(0, L)
    ax1.set_ylim(0, b_cor)
    ax1.axhline(0,     color="#555", lw=1.5)
    ax1.axhline(b_cor, color="#555", lw=1.5)
    ax1.set_facecolor("#f0f6ff")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("Top-down view")

    # ── Space-time: x-axis = time, y-axis = longitudinal position ─────────
    t_max = max(df.t.max() for df in trajs)
    ax2.set_xlim(0, t_max)
    ax2.set_ylim(0, L)
    ax2.set_facecolor("#f9f9f7")
    ax2.set_xlabel("t (s)")           # time on x-axis
    ax2.set_ylabel("x (m)")           # position on y-axis
    ax2.set_title("Space-time diagram")
    ax2.grid(axis="x", color="#ccc", lw=0.5)
    ax2.axvline(T_total, color="#E24B4A", lw=1, ls="--",
                label=f"T_total = {T_total} s")

    for i, df in enumerate(trajs):
        c = PALETTE[i % len(PALETTE)]
        ax1.plot(df.x, df.y,  color=c, lw=1.4, alpha=0.75)
        ax1.scatter(df.x.iloc[0], df.y.iloc[0], color=c, s=22, zorder=5)
        ax2.plot(df.t, df.x,  color=c, lw=1.4, alpha=0.75)   # t on x, x on y

    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("trajectories_static.png", dpi=150, bbox_inches="tight")
    print("Saved → trajectories_static.png")
    plt.show()


# ── Animation ─────────────────────────────────────────────────────────────────

def animate(trajs: list[pd.DataFrame], b_cor: float, L: float,
            interval_ms: int = 40, save_gif: bool = False):
    """Animate bikes moving through the corridor with fading tail."""
    TAIL = 30

    t_min  = min(df.t.min() for df in trajs)
    t_max  = max(df.t.max() for df in trajs)
    fps    = 1000 / interval_ms
    frames = int((t_max - t_min) * fps) + 1
    t_grid = np.linspace(t_min, t_max, frames)

    xs, ys = [], []
    for df in trajs:
        xi = np.interp(t_grid, df.t.values, df.x.values, left=np.nan, right=np.nan)
        yi = np.interp(t_grid, df.t.values, df.y.values, left=np.nan, right=np.nan)
        xi[t_grid < df.t.iloc[0]]  = np.nan
        yi[t_grid < df.t.iloc[0]]  = np.nan
        xi[t_grid > df.t.iloc[-1]] = np.nan
        yi[t_grid > df.t.iloc[-1]] = np.nan
        xs.append(xi)
        ys.append(yi)
    xs = np.array(xs)
    ys = np.array(ys)

    N      = len(trajs)
    colors = [PALETTE[i % len(PALETTE)] for i in range(N)]

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.set_xlim(0, L)
    ax.set_ylim(-0.15, b_cor + 0.15)
    ax.set_facecolor("#f0f6ff")
    ax.axhline(0,     color="#444", lw=2)
    ax.axhline(b_cor, color="#444", lw=2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    title = ax.set_title("t = 0.00 s")

    dots  = [ax.plot([], [], 'o', color=c, ms=7,   zorder=5)[0] for c in colors]
    tails = [ax.plot([], [], '-', color=c, lw=1.2, alpha=0.45)[0] for c in colors]

    def init():
        for d, tl in zip(dots, tails):
            d.set_data([], [])
            tl.set_data([], [])
        return dots + tails

    def update(f):
        title.set_text(f"t = {t_grid[f]:.2f} s")
        f0 = max(0, f - TAIL)
        for i, (d, tl) in enumerate(zip(dots, tails)):
            xi, yi = xs[i, f], ys[i, f]
            if np.isnan(xi):
                d.set_data([], [])
                tl.set_data([], [])
            else:
                d.set_data([xi], [yi])
                tx, ty = xs[i, f0:f+1], ys[i, f0:f+1]
                mask = ~np.isnan(tx)
                tl.set_data(tx[mask], ty[mask])
        return dots + tails

    ani = animation.FuncAnimation(
        fig, update, frames=frames, init_func=init,
        interval=interval_ms, blit=True,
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
        description="Bicycle SFM simulator — flow-based, physical dimensions, OU lateral model"
    )
    p.add_argument("--flow",      type=float, default=120.0,
                   help="Arrival flow (bikes/hour)")
    p.add_argument("--T",         type=float, default=120.0,
                   help="Simulation horizon (s)")
    p.add_argument("--b",         type=float, default=4.0,
                   help="Corridor width (m)")
    p.add_argument("--L",         type=float, default=80.0,
                   help="Corridor length (m)")
    p.add_argument("--v_mean",    type=float, default=3.5,
                   help="Mean desired speed (m/s)")
    p.add_argument("--v_std",     type=float, default=0.5,
                   help="Speed std (m/s)")
    p.add_argument("--sigma_ou",  type=float, default=SIGMA_OU_DEFAULT,
                   help="OU lateral noise amplitude (m/√s)")
    p.add_argument("--theta_ou",  type=float, default=THETA_OU_DEFAULT,
                   help="OU mean-reversion rate (1/s) — higher = tighter lane keeping")
    p.add_argument("--dt",        type=float, default=0.05,
                   help="Time step (s)")
    p.add_argument("--csv",       type=str,   default="trajectories.csv")
    p.add_argument("--no-plot",   action="store_true")
    p.add_argument("--no-anim",   action="store_true")
    p.add_argument("--save-gif",  action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Flow: {args.flow} bikes/h | T: {args.T} s | "
          f"corridor: {args.b} m × {args.L} m | "
          f"bike: {BIKE_LENGTH} m × {BIKE_WIDTH} m (L×W)")

    trajs = simulate(
        flow     = args.flow,
        T_total  = args.T,
        b_cor    = args.b,
        L        = args.L,
        v_mean   = args.v_mean,
        v_std    = args.v_std,
        sigma_ou = args.sigma_ou,
        theta_ou = args.theta_ou,
        dt       = args.dt,
    )

    if not trajs:
        raise SystemExit("No trajectories generated.")

    export_csv(trajs, args.csv)

    if not args.no_plot:
        plot_static(trajs, args.b, args.L, args.T)

    if not args.no_anim:
        ani = animate(trajs, args.b, args.L, save_gif=args.save_gif)