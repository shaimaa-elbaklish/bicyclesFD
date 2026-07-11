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
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from shapely.geometry import Point, Polygon
from pedpy import WalkableArea, MeasurementArea, Cutoff
from pedpy import compute_individual_voronoi_polygons, compute_voronoi_density
from pedpy import compute_individual_speed, compute_voronoi_speed
from pedpy import compute_intersecting_polygons
from pedpy import SpeedCalculation, plot_measurement_setup

from _constants import CRB_Config

# #############################################################################
# INTERNAL HELPERS
# #############################################################################

def _prepare_data_pedpy(
    df: pd.DataFrame,
    lane_width: float,
    config,
) -> pd.DataFrame:
    """
    Filter trajectories to lane radial band and reformat for pedpy.

    Returns
    -------
    pd.DataFrame
        Columns: id (int), frame (int), x, y, z.
    """
    df = df[df["Polar_Y"] >= config.circle_outer_radius - lane_width]
    df = df[df["Polar_Y"] <= config.circle_outer_radius]
    df = df[["Vehicle_ID", "Frame_ID", "Cartesian_X", "Cartesian_Y"]].copy()
    df = df.rename(columns={
        "Frame_ID":   "frame",
        "Cartesian_X": "x",
        "Cartesian_Y": "y",
    })
    df["id"] = df["Vehicle_ID"].str.split("_").apply(lambda x: int(x[-1]))
    df = df.drop(columns=["Vehicle_ID"])
    df["z"] = 1.1   # average bicycle height [m]
    return df[["id", "frame", "x", "y", "z"]]


def _define_measurement_setup(
    num_sectors: int,
    lane_width: float,
    outer_radius: float = 15.1,
) -> tuple:
    """
    Build annular walkable area and angular sector measurement areas.

    Returns
    -------
    walkable_area : WalkableArea
    measurement_areas : list[MeasurementArea]
    """
    center       = Point(0, 0)
    inner_radius = outer_radius - lane_width

    outer_ring = center.buffer(outer_radius, quad_segs=64)
    inner_ring = center.buffer(inner_radius, quad_segs=64)
    walkable_area_poly = Polygon(
        outer_ring.exterior.coords,
        holes=[inner_ring.exterior.coords],
    )
    walkable_area = WalkableArea(walkable_area_poly)

    r_max  = outer_radius + 5.0
    thetas = np.linspace(0.0, 2.0 * np.pi, num_sectors + 1)
    measurement_areas = []
    for i in range(num_sectors):
        theta1, theta2 = thetas[i], thetas[i + 1]
        wedge = Polygon([
            (inner_radius * np.cos(theta1), inner_radius * np.sin(theta1)),
            (inner_radius * np.cos(theta2), inner_radius * np.sin(theta2)),
            (r_max        * np.cos(theta2), r_max        * np.sin(theta2)),
            (r_max        * np.cos(theta1), r_max        * np.sin(theta1)),
        ])
        sector_poly = outer_ring.intersection(wedge)
        measurement_areas.append(MeasurementArea(sector_poly))

    return walkable_area, measurement_areas


def _flag_tracking_errors(
    individual_speed: pd.DataFrame,
    fps: float,
    max_ttd_m_per_frame: float,
) -> set:
    """
    Return set of frame indices where any cyclist exceeds the speed threshold.

    A single erroneous trajectory distorts the entire Voronoi tessellation
    at that frame, so flagging is done at the frame level.
    """
    v_max_ms = max_ttd_m_per_frame * fps
    bad      = individual_speed[individual_speed["speed"] > v_max_ms]
    return set(bad["frame"].unique())


def _sector_states_no_cutoff(
    individual_clean: pd.DataFrame,
    individual_joined_clean: pd.DataFrame,
    traj,
    walkable_area: WalkableArea,
    measurement_areas: list,
    fps: float,
) -> pd.DataFrame:
    """
    Compute per-(sector, frame) density and speed WITHOUT cutoff.

    Method
    ------
    Density : compute_voronoi_density + ratio trick
              κ_MA(t) = Σ|A_i ∩ MA| / |MA_true|          [bic/m²]
    Speed   : compute_voronoi_speed   + ratio trick
              v_MA(t) = Σ(|A_i ∩ MA|·v_i) / |MA_true|    [m/s]
              (pedpy divides by |MA_convex|; ratio corrects to |MA_true|)

    Returns
    -------
    pd.DataFrame
        Columns: frame, Time_s, Sector, Density_m2, Speed_ms, Cutoff.
    """
    true_sector_area = walkable_area.polygon.area / len(measurement_areas)
    records = []

    for sector_idx, ma in enumerate(measurement_areas):
        density_ma, intersecting = compute_voronoi_density(
            individual_voronoi_data=individual_clean,
            measurement_area=ma,
        )
        speed_ma = compute_voronoi_speed(
            traj_data=traj,
            individual_voronoi_intersection=intersecting,
            individual_speed=individual_joined_clean,
            measurement_area=ma,
        )
        density_ma = density_ma.reset_index()
        speed_ma   = speed_ma.reset_index()

        sector_df = density_ma.merge(speed_ma, on="frame", how="inner")
        sector_df = sector_df.rename(columns={
            "density": "Density_m2",
            "speed":   "Speed_ms",
        })

        # Ratio correction: replace |MA_convex| with |MA_true|
        ratio = ma.polygon.area / true_sector_area
        sector_df["Density_m2"] *= ratio
        sector_df["Speed_ms"]   *= ratio

        sector_df["Sector"] = sector_idx
        sector_df["Cutoff"] = False
        records.append(sector_df)

    all_frames = pd.concat(records, ignore_index=True)
    all_frames = all_frames.dropna(subset=["Density_m2", "Speed_ms"])
    all_frames["Time_s"] = all_frames["frame"] / fps
    return all_frames[["frame", "Time_s", "Sector", "Density_m2", "Speed_ms", "Cutoff"]]


def _sector_states_with_cutoff(
    individual_clean: pd.DataFrame,
    individual_joined_clean: pd.DataFrame,
    walkable_area: WalkableArea,
    measurement_areas: list,
    fps: float,
) -> pd.DataFrame:
    """
    Compute per-(sector, frame) density and speed WITH cutoff.

    Method
    ------
    Density : Σ(|A_i ∩ MA| · κ_i) / |MA_true|            [bic/m²]
              where κ_i = 1/A_i from pedpy density column
    Speed   : Σ(|A_i ∩ MA| · v_i) / Σ|A_i ∩ MA|         [m/s]
              (true area-weighted average; unbiased denominator)

    Both computed manually from compute_intersecting_polygons so that
    the cutoff-bounded cell areas are used consistently.

    Returns
    -------
    pd.DataFrame
        Columns: frame, Time_s, Sector, Density_m2, Speed_ms, Cutoff.
    """
    true_sector_area = walkable_area.polygon.area / len(measurement_areas)
    records = []

    for sector_idx, ma in enumerate(measurement_areas):
        intersecting = compute_intersecting_polygons(
            individual_voronoi_data=individual_clean,
            measurement_area=ma,
        )
        intersecting["intersection_area"] = intersecting["intersection"].apply(
            lambda p: p.area if p is not None else 0.0
        )

        # Merge density (κ_i = 1/A_i) and speed
        intersecting_data = (
            intersecting
            .merge(individual_clean[["id", "frame", "density"]],
                   on=["id", "frame"], how="inner")
            .merge(individual_joined_clean[["id", "frame", "speed"]],
                   on=["id", "frame"], how="inner")
        )

        def _agg(group):
            total_w = group["intersection_area"].sum()   # Σ|A_i ∩ MA| [m²]
            if total_w == 0:
                return pd.Series({"Density_m2": np.nan, "Speed_ms": np.nan})
            # Density: Σ(|A_i ∩ MA| · κ_i) / |MA_true|  [bic/m²]
            kappa = (group["intersection_area"] * group["density"]).sum() / true_sector_area
            # Speed: Σ(|A_i ∩ MA| · v_i) / Σ|A_i ∩ MA|  [m/s]
            v     = (group["intersection_area"] * group["speed"]).sum() / total_w
            return pd.Series({"Density_m2": kappa, "Speed_ms": v})

        sector_df = (
            intersecting_data
            .groupby("frame")[["intersection_area", "density", "speed"]]
            .apply(_agg)
            .reset_index()
        )
        sector_df["Sector"] = sector_idx
        sector_df["Cutoff"] = True
        records.append(sector_df)

    all_frames = pd.concat(records, ignore_index=True)
    all_frames = all_frames.dropna(subset=["Density_m2", "Speed_ms"])
    all_frames["Time_s"] = all_frames["frame"] / fps
    return all_frames[["frame", "Time_s", "Sector", "Density_m2", "Speed_ms", "Cutoff"]]


# #############################################################################
# PUBLIC FUNCTION
# #############################################################################

def compute_voronoi_frame_states(
    df: pd.DataFrame,
    num_sectors: int = 5,
    lane_width: float = 1.0,
    config=None,
    fps: float = 25.0,
    frame_step: int = 1,
    max_ttd_m_per_frame: float = 0.5,
) -> pd.DataFrame:
    """
    Compute per-(sector, frame) Voronoi traffic states — both without and
    with cutoff — returning a single DataFrame with a ``Cutoff`` flag column.

    Two variants are computed and concatenated:

    Without cutoff (``Cutoff=False``)
    ----------------------------------
    Voronoi cells extend freely across the walkable area.  Density and speed
    are computed via pedpy's ``compute_voronoi_density`` and
    ``compute_voronoi_speed`` with a ratio correction to replace the convex
    MA polygon area with the true annular sector area:

        κ_MA(t) = Σ|A_i ∩ MA| / |MA_true|          [bic/m²]
        v_MA(t) = Σ(|A_i ∩ MA|·v_i) / |MA_true|    [m/s]

    With cutoff (``Cutoff=True``)
    ------------------------------
    Voronoi cells are bounded by a cutoff radius r = (1.8+1)/2 m, preventing
    isolated cyclists from generating unrealistically large cells.  Density
    and speed are computed manually from intersection polygon areas:

        κ_MA(t) = Σ(|A_i ∩ MA| · κ_i) / |MA_true|  [bic/m²]
        v_MA(t) = Σ(|A_i ∩ MA| · v_i) / Σ|A_i ∩ MA| [m/s]

    Tracking-error frames (any cyclist exceeding ``max_ttd_m_per_frame × fps``
    [m/s]) are excluded from both variants before tessellation.

    Parameters
    ----------
    df : pd.DataFrame
        Raw bicycle trajectories.  Required columns:
          Vehicle_ID, Frame_ID, Cartesian_X, Cartesian_Y,
          Polar_Y [m].
    num_sectors : int, optional
        Number of equal angular sectors.  Default 5.
    lane_width : float, optional
        Radial lane width [m].  Default 1.0.
    config : optional
        Track configuration exposing ``circle_outer_radius`` [m].
        Defaults to ``CRB_Config`` if None.
    fps : float, optional
        Camera frame rate [frames/s].  Default 25.0.
    frame_step : int, optional
        Frame step for ``compute_individual_speed``.  Default 1.
    max_ttd_m_per_frame : float, optional
        Per-frame displacement threshold [m/frame] for tracking-error
        detection.  Default 0.5 (= 12.5 m/s at 25 fps).

    Returns
    -------
    pd.DataFrame
        One row per (sector, frame, cutoff variant).  Columns:
          - frame        : int
          - Time_s       : float   [s]
          - Sector       : int     (0-based)
          - Density_m2   : float   κ_MA(t)  [bic/m²]
          - Speed_ms     : float   v_MA(t)  [m/s]
          - Density      : float   κ_MA(t)  [bic/km/m]
          - Speed        : float   v_MA(t)  [km/h]
          - Flow         : float   q_MA(t) = κ·v  [bic/h/m]
          - Cutoff       : bool    False = no cutoff, True = with cutoff
    """
    if config is None:
        config = CRB_Config()

    from pedpy import TrajectoryData

    # ------------------------------------------------------------------
    # 1.  Prepare pedpy objects
    # ------------------------------------------------------------------
    walkable_area, measurement_areas = _define_measurement_setup(
        num_sectors, lane_width, config.circle_outer_radius
    )
    traj_df = _prepare_data_pedpy(df, lane_width, config)
    traj    = TrajectoryData(data=traj_df, frame_rate=fps)

    # ------------------------------------------------------------------
    # 2.  Individual speed (shared by both variants)
    # ------------------------------------------------------------------
    individual_speed = compute_individual_speed(
        traj_data=traj,
        frame_step=frame_step,
        compute_velocity=False,
        speed_calculation=SpeedCalculation.BORDER_SINGLE_SIDED,
    )

    # ------------------------------------------------------------------
    # 3.  Flag and remove tracking-error frames
    # ------------------------------------------------------------------
    flagged_frames = _flag_tracking_errors(individual_speed, fps, max_ttd_m_per_frame)
    if flagged_frames:
        n_flagged = len(flagged_frames)
        n_total   = individual_speed["frame"].nunique()
        print(
            f"[Voronoi] {n_flagged}/{n_total} frames flagged "
            f"({100*n_flagged/n_total:.1f}%) — threshold "
            f"{max_ttd_m_per_frame} m/frame = {max_ttd_m_per_frame*fps:.1f} m/s."
        )

    # ------------------------------------------------------------------
    # 4.  Voronoi tessellation WITHOUT cutoff
    # ------------------------------------------------------------------
    try:
        individual_no_cutoff = compute_individual_voronoi_polygons(
            traj_data=traj, walkable_area=walkable_area
        )
    except IndexError:
        plt.figure()
        plot_measurement_setup(
            walkable_area=walkable_area, traj=traj,
            traj_alpha=0.5, traj_width=1,
            measurement_areas=measurement_areas,
            ma_line_width=2, ma_alpha=0.5,
        ).set_aspect("equal")
        plt.title("Degenerate frame — IndexError (no cutoff)")
        plt.show()
        sys.exit(1)

    ind_clean_nc = individual_no_cutoff[
        ~individual_no_cutoff["frame"].isin(flagged_frames)
    ]
    ind_spd_clean = individual_speed[
        ~individual_speed["frame"].isin(flagged_frames)
    ]
    # joined for pedpy speed computation
    ind_joined_nc = ind_clean_nc.merge(
        ind_spd_clean[["id", "frame", "speed"]], on=["id", "frame"], how="inner"
    )

    states_no_cutoff = _sector_states_no_cutoff(
        individual_clean=ind_clean_nc,
        individual_joined_clean=ind_joined_nc,
        traj=traj,
        walkable_area=walkable_area,
        measurement_areas=measurement_areas,
        fps=fps,
    )

    # ------------------------------------------------------------------
    # 5.  Voronoi tessellation WITH cutoff
    # ------------------------------------------------------------------
    try:
        individual_cutoff = compute_individual_voronoi_polygons(
            traj_data=traj, walkable_area=walkable_area,
            cut_off=Cutoff(radius=(1.8 + 1.0) / 2, quad_segments=1)
        )
    except IndexError:
        plt.figure()
        plot_measurement_setup(
            walkable_area=walkable_area, traj=traj,
            traj_alpha=0.5, traj_width=1,
            measurement_areas=measurement_areas,
            ma_line_width=2, ma_alpha=0.5,
        ).set_aspect("equal")
        plt.title("Degenerate frame — IndexError (with cutoff)")
        plt.show()
        sys.exit(1)

    ind_clean_c = individual_cutoff[
        ~individual_cutoff["frame"].isin(flagged_frames)
    ]
    ind_joined_c = ind_clean_c.merge(
        ind_spd_clean[["id", "frame", "speed"]], on=["id", "frame"], how="inner"
    )

    states_cutoff = _sector_states_with_cutoff(
        individual_clean=ind_clean_c,
        individual_joined_clean=ind_joined_c,
        walkable_area=walkable_area,
        measurement_areas=measurement_areas,
        fps=fps,
    )

    # ------------------------------------------------------------------
    # 6.  Combine, convert units, compute flow
    # ------------------------------------------------------------------
    all_states = pd.concat([states_no_cutoff, states_cutoff], ignore_index=True)
    all_states = all_states.sort_values(["Cutoff", "Sector", "frame"]).reset_index(drop=True)

    # q(t) = κ(t) · v(t) computed in SI before unit conversion
    all_states["Flow_ms"]  = all_states["Density_m2"] * all_states["Speed_ms"]  # [bic/m/s]
    all_states["Density"]  = all_states["Density_m2"] * 1000.0                  # [bic/km/m]
    all_states["Speed"]    = all_states["Speed_ms"]   * 3.6                     # [km/h]
    all_states["Flow"]     = all_states["Flow_ms"]    * 3600.0                  # [bic/h/m]

    return all_states[[
        "frame", "Time_s", "Sector", "Cutoff",
        "Density_m2", "Speed_ms",
        "Density", "Speed", "Flow",
    ]]


def compute_voronoi_line_frame_states(
    df: pd.DataFrame,
    num_sectors: int = 5,
    lane_width: float = 1.0,
    config=None,
    fps: float = 25.0,
    frame_step: int = 1,
    max_ttd_m_per_frame: float = 0.5,
) -> pd.DataFrame:
    """
    Compute per-(sector, frame) Voronoi traffic states using measurement
    lines at the exit boundary of each sector.
 
    Uses pedpy's ``compute_line_density``, ``compute_line_speed``, and
    ``compute_line_flow`` at a radial line placed at the exit angle θ₂ of
    each sector.  Only cyclists moving in the forward direction (species +1)
    contribute.
 
    Formulas (per frame, per line)
    --------------------------------
    Density : κ_l(t) = Σ_i (1/A_i(t)) · (w_i(t)/w)       [1/m²]
    Speed   : v_l(t) = Σ_i (v_i·n_l)  · (w_i(t)/w)       [m/s]
    Flow    : q_l(t) = Σ_i (v_i·n_l)  · (1/A_i(t)) · (w_i(t)/w)  [1/s/m]
 
    where:
        w      = lane width (line length)                  [m]
        w_i(t) = length of intersection of V_i(t) with line [m]
        v_i·n_l = speed component orthogonal to the line   [m/s]
 
    The measurement line for sector s is the radial line at exit angle
    θ₂ = (s+1) · 2π/N, spanning [R_inner, R_outer] in Cartesian coordinates.
 
    Note: ``compute_individual_speed`` must use ``compute_velocity=True``
    since the line functions need the full velocity vector for v_i·n_l.
 
    Parameters
    ----------
    df : pd.DataFrame
        Raw bicycle trajectories.  Required columns:
          Vehicle_ID, Frame_ID, Cartesian_X, Cartesian_Y, Polar_Y [m].
    num_sectors : int, optional
        Number of equal angular sectors.  Default 5.
    lane_width : float, optional
        Radial lane width [m].  Default 1.0.
    config : optional
        Track configuration exposing ``circle_outer_radius`` [m].
    fps : float, optional
        Camera frame rate [frames/s].  Default 25.0.
    frame_step : int, optional
        Frame step for ``compute_individual_speed``.  Default 1.
    max_ttd_m_per_frame : float, optional
        Per-frame displacement threshold [m/frame] for tracking-error
        detection.  Default 0.5.
 
    Returns
    -------
    pd.DataFrame
        One row per (sector, frame).  Columns:
          - frame        : int
          - Time_s       : float   [s]
          - Sector       : int     (0-based, line at exit of this sector)
          - Density_m2   : float   κ_l(t)  [bic/m²]
          - Speed_ms     : float   v_l(t)  [m/s]
          - Flow_ms      : float   q_l(t)  [bic/m/s]
          - Density      : float   κ_l(t)  [bic/km/m]
          - Speed        : float   v_l(t)  [km/h]
          - Flow         : float   q_l(t)  [bic/h/m]
    """
    if config is None:
        config = CRB_Config()
 
    from pedpy import (
        TrajectoryData, MeasurementLine,
        compute_line_density, compute_line_speed, compute_line_flow,
        compute_species,
    )
    from shapely.geometry import LineString
 
    R_outer = config.circle_outer_radius       # [m]
    R_inner = R_outer - lane_width             # [m]
 
    # ------------------------------------------------------------------
    # 1.  Prepare pedpy trajectory object
    # ------------------------------------------------------------------
    walkable_area, _ = _define_measurement_setup(
        num_sectors, lane_width, R_outer
    )
    traj_df = _prepare_data_pedpy(df, lane_width, config)
    traj    = TrajectoryData(data=traj_df, frame_rate=fps)
 
    # ------------------------------------------------------------------
    # 2.  Individual speed WITH velocity vector (required for line funcs)
    # ------------------------------------------------------------------
    individual_speed_vec = compute_individual_speed(
        traj_data=traj,
        frame_step=frame_step,
        compute_velocity=True,               # velocity vector needed
        speed_calculation=SpeedCalculation.BORDER_SINGLE_SIDED,
    )
 
    # Also compute scalar speed for tracking-error flagging
    individual_speed_scalar = compute_individual_speed(
        traj_data=traj,
        frame_step=frame_step,
        compute_velocity=False,
        speed_calculation=SpeedCalculation.BORDER_SINGLE_SIDED,
    )
 
    # ------------------------------------------------------------------
    # 3.  Flag and remove tracking-error frames
    # ------------------------------------------------------------------
    flagged_frames = _flag_tracking_errors(
        individual_speed_scalar, fps, max_ttd_m_per_frame
    )
    if flagged_frames:
        n_flagged = len(flagged_frames)
        n_total   = individual_speed_scalar["frame"].nunique()
        print(
            f"[Voronoi line] {n_flagged}/{n_total} frames flagged "
            f"({100*n_flagged/n_total:.1f}%) — threshold "
            f"{max_ttd_m_per_frame} m/frame = {max_ttd_m_per_frame*fps:.1f} m/s."
        )
 
    # ------------------------------------------------------------------
    # 4.  Voronoi tessellation (no cutoff)
    # ------------------------------------------------------------------
    try:
        individual = compute_individual_voronoi_polygons(
            traj_data=traj, walkable_area=walkable_area,
        )
    except IndexError:
        plt.figure()
        plot_measurement_setup(
            walkable_area=walkable_area, traj=traj,
            traj_alpha=0.5, traj_width=1,
            ma_line_width=2, ma_alpha=0.5,
        ).set_aspect("equal")
        plt.title("Degenerate frame — IndexError (line states)")
        plt.show()
        sys.exit(1)
 
    # Remove flagged frames
    individual_clean    = individual[~individual["frame"].isin(flagged_frames)]
    speed_vec_clean     = individual_speed_vec[
        ~individual_speed_vec["frame"].isin(flagged_frames)
    ]
 
    # ------------------------------------------------------------------
    # 5.  Per sector: define exit line, compute species, density/speed/flow
    # ------------------------------------------------------------------
    thetas = np.linspace(0.0, 2.0 * np.pi, num_sectors + 1)
    records = []
 
    for sector_idx in range(num_sectors):
        # Exit boundary angle for this sector
        theta2 = thetas[sector_idx + 1]
 
        # Radial line at θ₂ from R_inner to R_outer (Cartesian)
        # Negate Y to match Cartesian_Y pointing down convention
        p_inner = (R_inner * np.cos(theta2), -R_inner * np.sin(theta2))
        p_outer = (R_outer * np.cos(theta2), -R_outer * np.sin(theta2))
        line    = MeasurementLine(LineString([p_inner, p_outer]))
 
        # Species: sign of velocity · normal at first cell-line intersection
        # Pass full species (both directions) to line functions — pedpy
        # requires the full species DataFrame for internal consistency.
        # Forward direction (+1) is extracted from output columns afterwards.
        species = compute_species(
            trajectory_data=traj,
            individual_voronoi_polygons=individual_clean,
            measurement_line=line,
            frame_step=frame_step,
        )
 
        # Line density [bic/m²] — use p_sp+1 column for forward direction
        density_line = compute_line_density(
            individual_voronoi_polygons=individual_clean,
            measurement_line=line,
            species=species,
        )
 
        # Line speed [m/s] — use s_sp+1 column for forward direction
        speed_line = compute_line_speed(
            individual_voronoi_polygons=individual_clean,
            measurement_line=line,
            individual_speed=speed_vec_clean,
            species=species,
        )
 
        # Line flow [bic/m/s] — use j_sp+1 column for forward direction
        flow_line = compute_line_flow(
            individual_voronoi_polygons=individual_clean,
            measurement_line=line,
            individual_speed=speed_vec_clean,
            species=species,
        )
 
        # Reset index (frame is index in pedpy returns)
        # Use species +1 columns only (forward-moving cyclists)
        density_line = density_line.reset_index()[["frame", "p_sp+1"]].rename(
            columns={"p_sp+1": "Density_m2"}
        )
        speed_line = speed_line.reset_index()[["frame", "s_sp+1"]].rename(
            columns={"s_sp+1": "Speed_ms"}
        )
        flow_line = flow_line.reset_index()[["frame", "j_sp+1"]].rename(
            columns={"j_sp+1": "Flow_ms"}
        )
 
        sector_df = (
            density_line
            .merge(speed_line, on="frame", how="inner")
            .merge(flow_line,  on="frame", how="inner")
        )
        sector_df["Sector"] = sector_idx
        records.append(sector_df)
 
    # ------------------------------------------------------------------
    # 6.  Combine and convert units
    # ------------------------------------------------------------------
    all_frames = pd.concat(records, ignore_index=True)
    all_frames = all_frames.dropna(subset=["Density_m2", "Speed_ms", "Flow_ms"])
    all_frames["Time_s"] = all_frames["frame"] / fps
 
    all_frames["Density"] = all_frames["Density_m2"] * 1000.0   # [bic/km/m]
    all_frames["Speed"]   = all_frames["Speed_ms"]   * 3.6      # [km/h]
    all_frames["Flow"]    = all_frames["Flow_ms"]    * 3600.0   # [bic/h/m]
 
    return all_frames[[
        "frame", "Time_s", "Sector",
        "Density_m2", "Speed_ms", "Flow_ms",
        "Density", "Speed", "Flow",
    ]].sort_values(["Sector", "frame"]).reset_index(drop=True)
