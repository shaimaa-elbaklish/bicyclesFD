"""
Platoon-BFD: Platoon-based Bicycle Fundamental Diagram
-------------------------------------------------------
Authors:        Shaimaa K. El-Baklish, Ying-Chuan Ni, Kevin Riehl,
                Anastasios Kouvelas, Michail A. Makridis
Organization:   ETH Zürich, Switzerland
                IVT - Institute for Transportation Planning and Systems
Development:    2025
-------------------------------------------------------

Estimates pseudo-traffic states (density, flow, speed) from ego-centric
forward platoons on a circular track, following the PFD formulation of
Edie (1963) extended to 2D (longitudinal × lateral).

For each ego cyclist i at each frame t:
  1. Identify forward lateral-band members within [Δθ_min, Δθ_max]
  2. Split into sub-platoons at longitudinal gaps > Δθ_gap
  3. Ego belongs to the first (rearmost) sub-platoon
  4. Compute platoon geometry at t and t+δt (Option C: ego-anchored)
  5. Compute space-time area and pseudo-states
  6. Convert to bic/km/m, bic/h/m, km/h
"""

# =============================================================================
# IMPORTS
# =============================================================================
import numpy as np
import pandas as pd

from tools_data import compute_lane_coordinates

# =============================================================================
# MAIN FUNCTION
# =============================================================================
def compute_platoon_states(
    df: pd.DataFrame,
    # --- Lateral band ---
    w_sublane: float = 1.25,               # lateral band width [m]
    tol: float = 0.1,                      # lateral noise tolerance [m]
    # --- Angular thresholds (radians) ---
    dtheta_min: float = 0.1 * np.pi / 180, # min angular separation [rad]
                                            # ~0.1 deg: only excludes exact
                                            # duplicates, NOT the 5 deg used
                                            # in leader-follower search
    dtheta_gap: float = 7.0 * np.pi / 180, # gap threshold to break platoon
    dtheta_max: float = 60.0 * np.pi / 180,# max forward platoon extent
    # --- Physical constants ---
    l_b: float = 1.8,                      # bicycle length [m]
    w_b: float = 1.0,                      # bicycle width [m]
    frame_rate: float = 25.0,              # [fps]
) -> pd.DataFrame:
    """
    Compute ego-centric platoon-based pseudo-traffic states for each
    cyclist at each frame.
 
    Parameters
    ----------
    df : pd.DataFrame
        Trajectory data. Required columns:
          'Vehicle_ID'  — unique cyclist identifier
          'Frame_ID'    — integer frame number
          'Global_Time' — timestamp [s]
          'Polar_X_Int' — unwrapped cumulative angle [rad], monotonic
                          per cyclist (from compute_lane_coordinates())
          'Polar_X'     — wrapped angle in [0, 2π] [rad]
          'Polar_Y'     — radial distance from circle centre [m]
          'v_Vel'       — speed [m/s]
 
    w_sublane : float
        Lateral band width [m]. A cyclist j is a band candidate if
        |Polar_Y_j - Polar_Y_ego| <= w_sublane/2 + tol.
 
    tol : float
        Lateral noise tolerance [m]. Default: 0.1.
 
    dtheta_min : float
        Minimum forward angular separation [rad] for platoon candidates.
        Prevents pairing with cyclists at identical Polar_X_Int.
        Default: 0.1 deg (intentionally small — contrast with the 5 deg
        minimum used in leader-follower pair identification).
 
    dtheta_gap : float
        Angular gap [rad] that terminates platoon extension. When the gap
        between consecutive forward members exceeds this value, the platoon
        stops. Default: 7 deg (~1.5 m arc at mean radius 13 m).
 
    dtheta_max : float
        Maximum forward angular extent of platoon from ego [rad].
        Matches polarX_max_threshold in leader-follower search.
        Default: 60 deg.
 
    l_b : float
        Bicycle length [m]. Added to observed platoon angular extent to
        give effective platoon length (accounts for frontmost cyclist's
        physical extent). Default: 1.8 m.
 
    w_b : float
        Bicycle width [m]. Added to observed lateral spread for effective
        platoon width. Default: 1.0 m.
 
    frame_rate : float
        Data acquisition frequency [fps]. Default: 25.
 
    Returns
    -------
    pd.DataFrame
        One row per (Vehicle_ID, Frame_ID). Columns:
          'Vehicle_ID', 'Frame_ID', 'Global_Time'
          'Density'    [bic/km/m]
          'Flow'       [bic/h/m]
          'Speed'      [km/h]
          'N_platoon'  number of platoon members at t (including ego)
          'l_p_t'      effective platoon length at t [m]
          'W_t'        effective platoon width at t [m]
          'Platoon_IDs' list of Vehicle_IDs in platoon at t
 
    Notes
    -----
    Singleton platoons (N=1):
        density = 1000 / (l_b * w_b) bic/km/m  (well-defined, no fallback)
 
    Last frame of each video part:
        t+δt does not exist → dx_i = 0 for all members → flow = speed = 0.
        These observations survive the density-bin aggregation only if
        enough non-zero-flow observations share the same density bin.
        The N_o_min filter in aggregate_platoon_fd() handles this.
    """
 
    dt       = 1.0 / frame_rate
    lat_half = w_sublane / 2.0 + tol
 
    # ------------------------------------------------------------------
    # Validate required columns
    # ------------------------------------------------------------------
    required = {'Vehicle_ID', 'Frame_ID', 'Global_Time',
                'Polar_X_Int', 'Polar_X', 'Polar_Y', 'v_Vel'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {missing}. "
            f"Run compute_lane_coordinates() first to add 'Polar_X_Int'."
        )
 
    # ------------------------------------------------------------------
    # Sort within each frame by Polar_X_Int (rear → front).
    # Polar_X_Int is unwrapped and monotonic per cyclist — sorting by it
    # within a frame gives unambiguous longitudinal ordering.
    # ------------------------------------------------------------------
    df = df.copy().sort_values(
        ['Frame_ID', 'Polar_X_Int']
    ).reset_index(drop=True)
 
    frame_groups = {
        fid: grp.reset_index(drop=True)
        for fid, grp in df.groupby('Frame_ID')
    }
    all_frames = sorted(frame_groups.keys())
 
    records = []
 
    # ------------------------------------------------------------------
    # Main loop: frame → ego cyclist
    # ------------------------------------------------------------------
    for fid in all_frames:
        grp_t  = frame_groups[fid]
        grp_t1 = frame_groups.get(fid + 1, None)
 
        # t+δt lookup: Vehicle_ID → row dict
        t1_lookup = (
            grp_t1.set_index('Vehicle_ID')[
                ['Polar_X_Int', 'Polar_X', 'Polar_Y']
            ].to_dict('index')
            if grp_t1 is not None else {}
        )
 
        for _, ego in grp_t.iterrows():
 
            ego_id    = ego['Vehicle_ID']
            ego_pxint = ego['Polar_X_Int']  # unwrapped [rad]
            ego_px    = ego['Polar_X']       # wrapped [rad], arc length use
            ego_py    = ego['Polar_Y']
            ego_time  = ego['Global_Time']
 
            # ----------------------------------------------------------
            # STEP 2: Lateral band
            # ----------------------------------------------------------
            band = grp_t[
                (grp_t['Vehicle_ID'] != ego_id) &
                ((grp_t['Polar_Y'] - ego_py).abs() <= lat_half)
            ].copy()
 
            # ----------------------------------------------------------
            # STEP 3: Forward window using Polar_X_Int
            # No wrap needed: forward cyclists have Polar_X_Int_j > ego.
            # ----------------------------------------------------------
            band['dtheta'] = band['Polar_X_Int'] - ego_pxint
            band = band[
                (band['dtheta'] >= dtheta_min) &
                (band['dtheta'] <= dtheta_max)
            ].sort_values('dtheta').reset_index(drop=True)
 
            # ----------------------------------------------------------
            # STEP 4: Gap-based platoon splitting
            # Walk forward; stop at first inter-member gap > dtheta_gap.
            # ----------------------------------------------------------
            p_ids   = [ego_id]
            p_py    = [ego_py]
            p_pxint = [ego_pxint]
            p_px    = [ego_px]
 
            prev = 0.0
            for _, m in band.iterrows():
                if m['dtheta'] - prev > dtheta_gap:
                    break
                p_ids.append(m['Vehicle_ID'])
                p_py.append(m['Polar_Y'])
                p_pxint.append(m['Polar_X_Int'])
                p_px.append(m['Polar_X'])
                prev = m['dtheta']
 
            N = len(p_ids)
 
            # ----------------------------------------------------------
            # STEP 5: Platoon geometry at t
            # ----------------------------------------------------------
            pxint_t = np.array(p_pxint)
            py_t    = np.array(p_py)
            r_t     = py_t.mean()
 
            # Angular extent is always >= 0 (Polar_X_Int is monotonic)
            l_p_t = (pxint_t.max() - ego_pxint) * r_t + l_b
            W_t   = min(py_t.max() - py_t.min() + w_b, w_sublane + 2*tol)
 
            if N == 1:
                l_p_t, W_t = l_b, w_b
 
            # ----------------------------------------------------------
            # STEP 6: Platoon geometry at t+δt (Option C: ego-anchored)
            # Polar_X_Int difference is always positive (unwrapped).
            # ----------------------------------------------------------
            pxint_t1 = []
            py_t1    = []
            dx_arr   = []
 
            for mid, mpxint, mpy in zip(p_ids, p_pxint, p_py):
                if mid in t1_lookup:
                    mpxint1 = t1_lookup[mid]['Polar_X_Int']
                    mpy1    = t1_lookup[mid]['Polar_Y']
                    dx      = (mpxint1 - mpxint) * (mpy + mpy1) / 2.0
                else:
                    mpxint1, mpy1, dx = mpxint, mpy, 0.0
 
                pxint_t1.append(mpxint1)
                py_t1.append(mpy1)
                dx_arr.append(dx)
 
            pxint_t1 = np.array(pxint_t1)
            py_t1    = np.array(py_t1)
            dx_arr   = np.array(dx_arr)
 
            r_t1      = py_t1.mean()
            ego_pxi1  = pxint_t1[0]   # ego always index 0
 
            l_p_t1 = (pxint_t1.max() - ego_pxi1) * r_t1 + l_b
            W_t1   = min(py_t1.max() - py_t1.min() + w_b, w_sublane + 2*tol)
 
            if N == 1:
                l_p_t1, W_t1 = l_b, w_b
 
            # ----------------------------------------------------------
            # STEP 7: Space-time area (trapezoidal, independent dims)
            # ----------------------------------------------------------
            A = ((l_p_t + l_p_t1) / 2.0) * ((W_t + W_t1) / 2.0) * dt
 
            # ----------------------------------------------------------
            # STEP 8: Pseudo-states → traffic engineering units
            # ----------------------------------------------------------
            sum_dx = dx_arr.sum()
 
            kappa = (N * dt / A) * 1000.0          # bic/km/m
            q     = (sum_dx / A) * 3600.0          # bic/h/m
            v     = (sum_dx / (N * dt)) * 3.6      # km/h
 
            records.append({
                'Vehicle_ID':  ego_id,
                'Frame_ID':    fid,
                'Global_Time': ego_time,
                'Density':     kappa,
                'Flow':        q,
                'Speed':       v,
                'N_platoon':   N,
                'l_p_t':       l_p_t,
                'W_t':         W_t,
                'Platoon_IDs': p_ids,
            })
 
    return pd.DataFrame(records)

# =============================================================================
# AGGREGATION  (identical to BFD pipeline, eq. 7)
# =============================================================================
def aggregate_platoon_fd(
    df: pd.DataFrame,
    delta_kappa: float = 0.3,
    max_density: float = 400.0,
    min_obs: int = 50,
) -> pd.DataFrame:
    """
    Aggregate pseudo-states into FD points using density bins.

    Parameters
    ----------
    df : pd.DataFrame
        Output of compute_platoon_states().
    delta_kappa : float
        Density bin width [bic/km/m]. Default: 0.3.
    max_density : float
        Maximum density to consider [bic/km/m]. Default: 400.
    min_obs : int
        Minimum observations per bin (N_o,min). Default: 50.

    Returns
    -------
    pd.DataFrame
        Aggregated FD with columns:
        'Density_Bin', 'Density', 'Flow', 'Speed', 'N_obs'
    """
    bins        = np.arange(0, max_density + delta_kappa, delta_kappa)
    bin_centers = np.arange(0, max_density, delta_kappa) + delta_kappa / 2.0

    df = df.copy()
    df['Density_Bin'] = pd.cut(
        df['Density'], bins=bins, labels=bin_centers
    ).astype(float)

    agg = (
        df.groupby('Density_Bin')[['Density', 'Flow', 'Speed']]
        .agg(['mean', 'count'])
        .reset_index()
    )
    agg.columns = ['Density_Bin',
                   'Density', 'Density_n',
                   'Flow',    'Flow_n',
                   'Speed',   'Speed_n']
    agg = agg[agg['Flow_n'] >= min_obs].copy()
    agg = agg.rename(columns={'Flow_n': 'N_obs'})
    agg = agg.drop(columns=['Density_n', 'Speed_n'])
    return agg


# =============================================================================
# SENSITIVITY ANALYSIS HELPER
# =============================================================================
def platoon_sensitivity(
    df: pd.DataFrame,
    w_sublane_list: list = [1.0, 1.25, 1.5],
    dtheta_gap_list: list = [5, 7, 10],    # degrees
    **kwargs,
) -> pd.DataFrame:
    """
    Sweep (w_sublane, dtheta_gap) parameter grid. Returns summary stats
    for stability analysis — analogous to NUM_SECTORS sweep for Voronoi.
 
    Parameters
    ----------
    df : pd.DataFrame
        Trajectory data (must include Polar_X_Int).
    w_sublane_list : list of float
        Lateral band widths to test [m].
    dtheta_gap_list : list of int/float
        Gap thresholds to test [degrees].
    **kwargs
        Forwarded to compute_platoon_states().
 
    Returns
    -------
    pd.DataFrame with columns:
        'w_sublane', 'dtheta_gap_deg',
        'mean_density', 'p99_density', 'max_density',
        'mean_flow', 'mean_N_platoon', 'n_obs'
    """
    records = []
    total   = len(w_sublane_list) * len(dtheta_gap_list)
 
    for i, (ws, dg) in enumerate(
        (ws, dg)
        for ws in w_sublane_list
        for dg in dtheta_gap_list
    ):
        print(f"  [{i+1}/{total}] w_sublane={ws}m, dtheta_gap={dg}°")
        result = compute_platoon_states(
            df, w_sublane=ws,
            dtheta_gap=dg * np.pi / 180,
            **kwargs
        )
        records.append({
            'w_sublane':      ws,
            'dtheta_gap_deg': dg,
            'mean_density':   result['Density'].mean(),
            'p99_density':    result['Density'].quantile(0.99),
            'max_density':    result['Density'].max(),
            'mean_flow':      result['Flow'].mean(),
            'mean_N_platoon': result['N_platoon'].mean(),
            'n_obs':          len(result),
        })
 
    return pd.DataFrame(records)

# =============================================================================
# TEST
# =============================================================================
import gc
import matplotlib.pyplot as plt
from _constants import CRB_Config


CRB_Config = CRB_Config()
COMPUTE_PSEUDO_STATES = True
SUBLANE_WIDTH = 1.25
# for voronoi
NUM_SECTORS = 20
# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 25    # for aggregated mean
MAX_DENSITY   = 400
# lane configurations
LANE_CONFIGS  = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


if COMPUTE_PSEUDO_STATES:
    pfd_df_all_X = None
    for video in CRB_Config.videos:
        print(f"... Processing video {video}.")
        counter = 0
        for part in CRB_Config.video_parts_X[video]:
            df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
            df = compute_lane_coordinates(df)
            
            pfd_df = compute_platoon_states(
                df, w_sublane=SUBLANE_WIDTH
            )
            pfd_df["Video"] = video
            pfd_df["Video_Part"] = part
            
            if pfd_df_all_X is None:
                pfd_df_all_X = pfd_df.copy()
            else:
                pfd_df_all_X = pd.concat((pfd_df_all_X, pfd_df))
            
            del pfd_df
            counter += 1
            print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
    gc.collect()    
    
    pfd_df_all_X.to_csv("../data/CRB_PseudoTrafficStates_ALLVideos_P1.txt", index=False) 
else:
    pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_ALLVideos_P1.txt") 


df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

df = pfd_df_all_X.copy()
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg = aggregate_platoon_fd(
        df_lane, delta_kappa=DELTA, max_density=MAX_DENSITY, min_obs=MIN_OBS_AGG
    )
    axes[col].scatter(agg['Density'], agg['Flow'],
                      color='black', s=10, alpha=0.5,
                      label='Platoon BFD', zorder=4)
    
    # df_lane = df_voronoi[df_voronoi['Lane_Config'] == label]
    # agg = aggregate_platoon_fd(df_lane)
    # axes[col].scatter(agg['Density'], agg['Flow'],
    #                   color='red', s=10, alpha=0.5,
    #                   label='Voronoi', zorder=4)

    axes[col].set_xlabel('Density [bic/km/m]')
    axes[col].set_ylabel('Flow [bic/h/m]')
    axes[col].set_title(f'{label}', fontweight='bold')
    axes[col].legend(fontsize=8)
    axes[col].set_xlim([0, MAX_DENSITY])
    axes[col].set_ylim(bottom=0)
    
    col = col + 1

fig.suptitle(
    'Platoon BFD versus Voronoi',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
plt.show()