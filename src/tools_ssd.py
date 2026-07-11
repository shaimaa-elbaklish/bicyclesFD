"""
The Bicycle Fundamental Diagram: Empirical Insights into Bicycle Flow for Sustainable Urban Mobility
-------------------------------------------
Authors:        Shaimaa K. El-Baklish, Ying-Chuan Ni, Kevin Riehl, Anastasios Kouvelas, Michail A. Makridis
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2025
Submitted to:   JOURNAL
-------------------------------------------
"""

# #############################################################################
# IMPORTS
# #############################################################################
import sys
import ast
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import defaultdict
from dataclasses import dataclass

from _constants import CRB_Config

# #############################################################################
# FUNCTIONS
# #############################################################################
def _get_logger(debug: bool) -> logging.Logger:
    """
    Return a logger configured to DEBUG level when debug=True,
    WARNING otherwise. Call once at the start of each public function.
    """
    logger = logging.getLogger(__name__)
    level = logging.DEBUG if debug else logging.WARNING
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            '[%(levelname)s] %(name)s — %(message)s'
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def compute_ssd_pseudo_states(
    df: pd.DataFrame,
    num_sectors: int = 5,
    dt: float = 4.0,
    lane_width: float = 1.0,
    config: dataclass = None,
    TTD_USE_POLAR: bool = False,
    max_ttd_m_per_frame: float = 0.5,
) -> pd.DataFrame:
    """
    Compute pseudo-traffic states using static spatial discretization (SSD).
 
    The circular track is partitioned into ``num_sectors`` angular sectors.
    Each sector crossed with a time bin of duration ``dt`` defines a fixed
    Eulerian space-time cell with volume
 
        V = Δx · Δy · ΔT   [m · m · s]
 
    where
        Δx  = arc length along the lane centreline   (= R_c · Δθ,  m)
        Δy  = lane width in the radial direction      (m)
        ΔT  = temporal bin width                      (s)
 
    Edie's generalized definitions are then applied cell-by-cell:
 
        κ  = TTT / V      [bicycles / km / m]   (spatial density)
        q  = TTD / V      [bicycles / h / m]    (flow)
        v  = TTD / TTT    [km / h]              (space-mean speed)
 
    All time quantities are accumulated in **seconds** and converted to hours
    only when computing V-normalised quantities.  All distance quantities are
    accumulated in **metres** and converted to kilometres only then.
 
    Tracking-error detection
    ------------------------
    At 25 fps the frame interval is 0.04 s.  A per-frame displacement cap of
    ``max_ttd_m_per_frame`` [m/frame] corresponds to a speed threshold
 
        v_max = max_ttd_m_per_frame × fps   [m/s]
 
    Any (vehicle, cell) contribution whose implied speed TTD/TTT exceeds
    ``v_max`` is considered a tracking artefact.  The cell is **kept** but
    marked ``Flagged = True`` so it can be excluded downstream when
    aggregating into the FD.  The flag is set if **any** contributing vehicle
    exceeds the threshold (conservative: one bad trajectory contaminates the
    whole cell's TTT/TTD sums).
 
    Parameters
    ----------
    df : pd.DataFrame
        Bicycle trajectories.  Required columns:
          - ``Vehicle_ID``          unique bicycle identifier
          - ``Frame_ID``            frame index (used for sorting)
          - ``Global_Time``         timestamp [s]
          - ``Lane_X``              radial coordinate [m]  (lane filter)
          - ``Polar_X``             angular position [rad]
          - ``Distance_Travelled``  cumulative odometer [m]
        If ``TTD_USE_POLAR=True``, also requires:
          - ``Polar_X_Int``         cumulative arc angle [rad]
          - ``Polar_Y``             radial position [m]
    num_sectors : int, optional
        Number of equal angular sectors along the track.  Default 5.
    dt : float, optional
        Temporal bin width [s].  Default 4.0.
    lane_width : float, optional
        Radial extent of the lane [m].  Default 1.0.
    config : dataclass, optional
        Track configuration object.  Must expose ``circle_outer_radius`` [m].
        Defaults to ``CRB_Config`` if ``None``.
    TTD_USE_POLAR : bool, optional
        If ``True``, compute TTD from cumulative polar arc (``Polar_X_Int``)
        scaled by the mean radial position inside the cell.
        If ``False`` (default), use ``Distance_Travelled`` directly.
    max_ttd_m_per_frame : float, optional
        Per-frame displacement threshold [m/frame] for tracking-error
        detection.  Contributions with implied speed above
        ``max_ttd_m_per_frame × 25 fps`` are flagged.  Default 0.5
        (= 12.5 m/s = 45 km/h, well above any realistic cycling speed).
 
    Returns
    -------
    ts_df : pd.DataFrame
        One row per (time bin, sector) cell.  Columns:
 
        - ``Global_Time_Bin``  pandas Interval (time bin)
        - ``Polar_X_Bin``      pandas Interval (angular sector)
        - ``Vehicle_IDs``      list of bicycle IDs that contributed
        - ``Num_Bicycles``     len(Vehicle_IDs)
        - ``TTT_s``            total time travelled inside cell [s]
        - ``TTD_m``            total distance travelled inside cell [m]
        - ``Volume``           cell volume Δx·Δy·ΔT [m·m·s]
        - ``Area``             cell area Δx·ΔT [m·s]
        - ``Speed``            space-mean speed v = TTD/TTT [km/h]
        - ``Density``          κ = TTT/V × 1000 [bicycles/km/m]
        - ``Flow``             q = TTD/V × 3600 [bicycles/h/m]
        - ``Flagged``          True if ≥1 contributor exceeded the
                               tracking-error speed threshold
 
    Notes
    -----
    TTT and TTD are computed from the *observed* first and last position of
    each bicycle inside a cell.  For cyclists who cross a cell boundary
    between consecutive frames, this slightly underestimates the true travel
    time and distance (boundary-clipping approximation).  Interpolation to
    exact crossing times would improve accuracy but requires sub-frame
    position data.
    """
    if config is None:
        config = CRB_Config()
 
    FPS = config.sampling_freq  # camera frame rate [frames/s]
 
    # ------------------------------------------------------------------
    # 1.  Geometry of one cell
    #     Δx  = arc length along lane centreline [m]
    #     Δy  = lane width                       [m]
    #     ΔT  = temporal bin width               [s]
    #     V   = Δx · Δy · ΔT                    [m · m · s]
    # ------------------------------------------------------------------
    R_outer = config.circle_outer_radius          # [m]
    R_inner = R_outer - lane_width                # [m]
    R_c     = 0.5 * (R_outer + R_inner)           # centreline radius [m]
 
    delta_theta = 2.0 * np.pi / num_sectors       # angular span of one sector [rad]
    delta_x_m   = R_c * delta_theta               # arc length [m]
    delta_y_m   = lane_width                      # radial width [m]
    delta_T_s   = dt                              # temporal width [s]
 
    volume = delta_x_m * delta_y_m * delta_T_s   # [m · m · s]
    area   = delta_x_m * delta_T_s               # [m · s]
 
    # Tracking-error speed threshold [m/s]
    v_max_ms = max_ttd_m_per_frame * FPS
 
    # ------------------------------------------------------------------
    # 2.  Filter to lane, sort, bin
    # ------------------------------------------------------------------
    subdf = df.copy()
    subdf = subdf.sort_values(by=["Vehicle_ID", "Frame_ID"], ascending=True)
    subdf = subdf.reset_index(drop=True)
 
    # Keep only bicycles within the lane radial band
    subdf = subdf[subdf["Lane_X"] >= R_inner]
 
    # Temporal bins (half-open intervals [t_k, t_k+dt))
    t_max = df["Global_Time"].max()
    time_edges = np.arange(0.0, t_max + dt, dt)
    subdf["Time_Bin"] = pd.cut(subdf["Global_Time"], bins=time_edges)
 
    # Angular sector bins (half-open intervals [θ_k, θ_k+Δθ))
    angle_edges = np.linspace(0.0, 2.0 * np.pi, num_sectors + 1)
    subdf["Polar_X_Bin"] = pd.cut(subdf["Polar_X"], bins=angle_edges)
 
    # ------------------------------------------------------------------
    # 3.  Accumulate TTT and TTD per (time_bin, sector, vehicle)
    # ------------------------------------------------------------------
    # ttt_acc[time_bin][polar_bin] -> float [s]
    # ttd_acc[time_bin][polar_bin] -> float [m]
    # veh_acc[time_bin][polar_bin] -> list of vehicle IDs
    # flag_acc[time_bin][polar_bin] -> bool (True if any contributor flagged)
    ttt_acc  = defaultdict(lambda: defaultdict(float))
    ttd_acc  = defaultdict(lambda: defaultdict(float))
    veh_acc  = defaultdict(lambda: defaultdict(list))
    flag_acc = defaultdict(lambda: defaultdict(bool))
 
    grouped = subdf.groupby(
        by=["Time_Bin", "Polar_X_Bin", "Vehicle_ID"], observed=True
    )
 
    for (time_bin, polar_bin, veh_id), group in grouped:
        if len(group) <= 1:
            # Single observation: cannot estimate travel time or distance
            continue
 
        # --- TTT: time spent inside cell [s] ----------------------------
        # Approximation: time between first and last observed frame in cell.
        # Underestimates true TTT when cyclist enters/exits between frames.
        ttt = group["Global_Time"].max() - group["Global_Time"].min()
 
        # --- TTD: distance covered inside cell [m] ----------------------
        if TTD_USE_POLAR:
            # Arc travelled = Δ(cumulative angle) × mean radial position.
            # Requires Polar_X_Int to be a *cumulative* arc angle [rad],
            # not a wrapped instantaneous angle.
            delta_arc_angle = (
                group["Polar_X_Int"].max() - group["Polar_X_Int"].min()
            )
            mean_radius = group["Polar_Y"].mean()          # [m]
            ttd = delta_arc_angle * mean_radius            # [m]
        else:
            ttd = (
                group["Distance_Travelled"].max()
                - group["Distance_Travelled"].min()
            )                                              # [m]
 
        # --- Tracking-error flag ----------------------------------------
        # Implied speed for this (vehicle, cell) contribution [m/s].
        # Flags the cell if the contribution exceeds the per-frame
        # displacement threshold (one bad trajectory contaminates the cell).
        implied_speed_ms = ttd / ttt if ttt > 0 else np.nan
        is_flagged = (
            not np.isnan(implied_speed_ms)
        ) and (
            implied_speed_ms > v_max_ms
        )
 
        ttt_acc[time_bin][polar_bin]  += ttt
        ttd_acc[time_bin][polar_bin]  += ttd
        veh_acc[time_bin][polar_bin].append(veh_id)
        flag_acc[time_bin][polar_bin] |= is_flagged
 
    # ------------------------------------------------------------------
    # 4.  Assemble output DataFrame
    # ------------------------------------------------------------------
    records = []
    for time_bin, sector_dict in ttt_acc.items():
        for polar_bin, ttt in sector_dict.items():
            ttd     = ttd_acc[time_bin][polar_bin]
            vehs    = veh_acc[time_bin][polar_bin]
            flagged = flag_acc[time_bin][polar_bin]
 
            # Space-mean speed [km/h]
            speed   = (ttd / ttt) * 3.6        if ttt    > 0 else np.nan
            # Density [bicycles/km/m]:  κ = TTT[s] / V[m²·s] × 1000
            density = (ttt / volume) * 1000.0  if volume > 0 else np.nan
            # Flow [bicycles/h/m]:      q = TTD[m] / V[m²·s] × 3600
            flow    = (ttd / volume) * 3600.0  if volume > 0 else np.nan
 
            records.append(
                {
                    "Global_Time_Bin": time_bin,
                    "Polar_X_Bin":     polar_bin,
                    "Vehicle_IDs":     vehs,
                    "Num_Bicycles":    len(vehs),
                    "TTT_s":           ttt,     # [s]
                    "TTD_m":           ttd,     # [m]
                    "Volume":          volume,  # [m·m·s]
                    "Area":            area,    # [m·s]
                    "Speed":           speed,   # [km/h]
                    "Density":         density, # [bicycles/km/m]
                    "Flow":            flow,    # [bicycles/h/m]
                    "Flagged":         flagged, # True if ≥1 contributor exceeded v_max
                }
            )
 
    ts_df = pd.DataFrame(records)
    return ts_df

