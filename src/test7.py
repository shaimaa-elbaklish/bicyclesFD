"""
Quantifying Bicycle Flow Efficiency: Inference of the Fundamental Diagram from Experimental Observations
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
import os
import gc
import sys
import random
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from shapely import wkt
from outliers import smirnov_grubbs as grubbs
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

# # CONSTANT for BFD
# from _log_config import create_log_file
# create_log_file(logfile = "../logs/TEST6_CRB_FD_Analysis.log")
# from _log_config import logger, enable_logging_overwrite
# enable_logging_overwrite()

from _constants import CRB_Config
from tools_data import compute_lane_coordinates

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# lane configurations
LANE_CONFIGS  = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}

# Neighborhood Parameters:
K_max       = 2      # Maximum number of neighbors
R_y         = 1.5    # Elliptical Radius in lateral direction  (m)
R_x_deg_min = 60     # Minimum Elliptical Radius in longitudinal direction (deg)

# #############################################################################
# METHODS
# #############################################################################
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def define_neighbourhood(df_in,
                         R_x_rad=np.pi/3,
                         R_y=1.0,
                         K_max=5):
    """
    Problem 1: Define neighbourhood for each ego cyclist at each timestep.
    
    Parameters
    ----------
    df_in : pd.DataFrame
        Must contain: Global_Time, Vehicle_ID, Polar_X, Polar_Y, Lane_Y_Outer
    R_x_rad : float or None
        Longitudinal half-axis of ellipse in radians.
        If None, uses adaptive cap: max(pi/3, 1.5 * 2pi/(N-1))
    R_y : float
        Lateral half-axis of ellipse in metres. Default 1.0m
    K_max : int
        Maximum number of forward neighbours including virtual leader. Default 5
        
    Returns
    -------
    df : pd.DataFrame
        Original dataframe with added columns:
        'virtual_leader', 'neighbours', 'N_i', 'dx_max', 'dy_max'
    """
    # Initialise output columns
    df = df_in.copy()
    df['virtual_leader'] = pd.NA
    df['neighbours'] = pd.NA
    df['N_i'] = 0
    df['dx_max'] = pd.NA
    df['dy_max'] = pd.NA

    grouped = df.groupby('Global_Time')
    
    for t, group_df in grouped:
        if len(group_df) <= 1:
            continue
        
        # Adaptive cap if R_x_rad not specified
        N_cyclists = len(group_df)
        if R_x_rad is None:
            r_x = max(np.pi/3, 1.5 * 2*np.pi / (N_cyclists - 1))
        else:
            r_x = R_x_rad
        
        # Sort by cumulative distance
        group_df = group_df.sort_values(
            by='Lane_Y_Outer', ascending=True
        ).reset_index(drop=False)  # keep original index for writing back
        
        for idx, row in group_df.iterrows():
            # Rotate so ego is at position 0
            rotated = pd.concat(
                (group_df.iloc[idx:], group_df.iloc[:idx]),
                ignore_index=True
            )
            others = rotated[rotated['Vehicle_ID'] != row['Vehicle_ID']].copy()
            
            # Angular difference — always positive in (0, 2pi]
            others['d_angular'] = others['Polar_X'] - row['Polar_X']
            others['d_angular'] = others['d_angular'].apply(
                lambda x: 2*np.pi + x if x <= 0 else x
            )
            
            # Lateral distance
            others['d_lateral'] = (others['Polar_Y'] - row['Polar_Y']).abs()
            
            # Elliptical filter
            mask = (
                (others['d_angular'] / r_x)**2 +
                (others['d_lateral'] / R_y)**2
            ) <= 1
            others = others[mask]
            
            if others.empty:
                continue  # N_i stays 0
            
            # # OLD: Sort ascending by d_angular, keep K_max
            # others = others.sort_values('d_angular').head(K_max)
            # # Virtual leader = last row (most ahead)
            # virtual_leader = others.iloc[-1]
            
            # # NEW: sort by elliptical distance
            # others['e_dist'] = (others['d_angular'] / r_x)**2 + (others['d_lateral'] / R_y)**2
            # others = others.sort_values('e_dist').head(K_max)
            
            # Convert angular distance to metres for selection metric
            others['d_angular_m'] = others['d_angular'] * 0.5 * (
                row['Polar_Y'] + others['Polar_Y']
            )  # arc length
            R_x_sel_m = 1.0 + 0.8*12/3.6
            R_y_sel_m = 0.5 + 0.06*12/3.6
            others['e_dist_sel'] = (
                (others['d_angular_m'] / R_x_sel_m)**2 +
                (others['d_lateral']   / R_y_sel_m)**2
            )
            others = others.sort_values('e_dist_sel').head(K_max)
            
            # Virtual leader = most longitudinally ahead among selected
            virtual_leader = others.loc[others['d_angular'].idxmax()]
            
            # dx_max in metres
            dx_max = virtual_leader['d_angular'] * 0.5 * (
                row['Polar_Y'] + virtual_leader['Polar_Y']
            )
            
            # dy_max — full lateral spread including ego
            all_polar_y = others['Polar_Y'].tolist() + [row['Polar_Y']]
            dy_max = max(all_polar_y) - min(all_polar_y)
            
            # N_i = neighbours - virtual leader + ego
            N_i = len(others) - 1 + 1
            
            # Write back using original index
            orig_idx = row['index']
            df.loc[orig_idx, 'virtual_leader'] = virtual_leader['Vehicle_ID']
            df.loc[orig_idx, 'neighbours'] = ','.join(
                map(str, others['Vehicle_ID'].tolist())
            )
            df.loc[orig_idx, 'N_i'] = N_i
            df.loc[orig_idx, 'dx_max'] = dx_max
            df.loc[orig_idx, 'dy_max'] = dy_max
    
    return df


def compute_nbfd(df: pd.DataFrame, lane_width: float,
                 config=CRB_Config,
                 max_ttd_m_per_frame:float = 0.6) -> pd.DataFrame:
    """
    Problem 2: Compute NBFD traffic states using vectorised operations.
    Follows same structure as compute_pseudo_states_pfd_N2.
    
    Parameters
    ----------
    df : pd.DataFrame
        Output of define_neighbourhood(), must contain:
        Vehicle_ID, Frame_ID, Global_Time, Polar_X, Polar_X_Int, Polar_Y,
        Lane_Y, Lane_X, N_i, dx_max, dy_max, virtual_leader, neighbours
    lane_width : float
        Lane width in metres
    config : CRB_Config
        Experiment configuration
    """
    subdf = df.copy()
    subdf = subdf.sort_values(by=['Vehicle_ID', 'Frame_ID'], ascending=True)
    subdf = subdf.reset_index(drop=True)

    # Round to reduce numerical noise
    subdf['Polar_X_Int'] = subdf['Polar_X_Int'].round(4)
    subdf['Polar_Y']     = subdf['Polar_Y'].round(2)
    subdf['dx_max']      = pd.to_numeric(subdf['dx_max'], errors='coerce').round(2)
    subdf['dy_max']      = pd.to_numeric(subdf['dy_max'], errors='coerce').round(2)

    # Shift to get next frame values per vehicle
    subdf[['Next_Polar_X_Int', 'Next_Polar_Y', 'Next_Lane_Y']] = (
        subdf.groupby('Vehicle_ID')[['Polar_X_Int', 'Polar_Y', 'Lane_Y']].shift(-1)
    )
    subdf[['Next_dx_max', 'Next_dy_max']] = (
        subdf.groupby('Vehicle_ID')[['dx_max', 'dy_max']].shift(-1)
    )
    subdf[['Next_N_i', 'Next_virtual_leader', 'Next_neighbours']] = (
        subdf.groupby('Vehicle_ID')[['N_i', 'virtual_leader', 'neighbours']].shift(-1)
    )

    # Drop last frame (no next frame available) and rows with no neighbourhood
    subdf = subdf.drop(subdf[subdf['Frame_ID'] == subdf['Frame_ID'].max()].index)
    df_lookup = subdf.copy()
    subdf = subdf[subdf['N_i'] > 0]  # skip no-neighbourhood rows
    
    # Drop rows where neighbourhood composition changes between t0 and t1
    def neighbourhood_changed(row):
        if pd.isna(row['neighbours']) or pd.isna(row['Next_neighbours']):
            return True
        # Sort neighbour lists for order-invariant comparison
        nb_t0 = set(str(row['neighbours']).split(','))
        nb_t1 = set(str(row['Next_neighbours']).split(','))
        # vl_t0 = str(row['virtual_leader'])
        # vl_t1 = str(row['Next_virtual_leader'])
        return (nb_t0 != nb_t1) # or (vl_t0 != vl_t1)
    
    changed_mask = subdf.apply(neighbourhood_changed, axis=1)
    
    n_before = len(subdf)
    subdf_before = subdf.copy()
    subdf = subdf[~changed_mask]
    n_after = len(subdf)
    print(f"Neighbourhood consistency filter:")
    print(f"  Dropped:   {n_before - n_after} ({100*(n_before-n_after)/n_before:.1f}%)")
    print(f"  Remaining: {n_after} ({100*n_after/n_before:.1f}%)")
    
    # Report by N_i to check if drop rate varies with neighbourhood size
    print(f"\nDrop rate by N_i:")
    drop_by_ni = (pd.DataFrame({'N_i': subdf_before['N_i'],  
                                 'changed': changed_mask})
                  .groupby('N_i')['changed']
                  .agg(['sum', 'count', 'mean'])
                  .rename(columns={'sum': 'dropped', 
                                   'count': 'total',
                                   'mean': 'drop_rate'}))
    drop_by_ni['drop_rate'] = drop_by_ni['drop_rate'].map('{:.1%}'.format)
    print(drop_by_ni)
    # sys.exit(1)
    
    subdf = subdf.dropna(subset=['Next_Polar_X_Int', 'dx_max', 'dy_max'])

    # Lane filter
    subdf = subdf[subdf['Lane_X'] >= config.circle_outer_radius - lane_width]
    subdf = subdf.dropna()

    FPS = config.sampling_freq
    avg_bike_length   = 1.8  # m
    avg_bike_width    = 0.8  # m
    lateral_clearance = 0.1  # m

    # --- TTD: ego distance travelled ---
    subdf['TTD_ego_m'] = (subdf['Next_Lane_Y'] - subdf['Lane_Y']).abs()  # m

    # --- TTD neighbours: need sum of Lane_Y differences for all non-virtual-leader neighbours ---
    # This is the one part that cannot be fully vectorised due to variable neighbour lists
    # We handle it efficiently using a pre-built Lane_Y lookup
    lane_y_lookup = df_lookup.set_index(['Global_Time', 'Vehicle_ID'])['Lane_Y'].to_dict()
    next_lane_y_lookup = df_lookup.set_index(['Global_Time', 'Vehicle_ID'])['Next_Lane_Y'].to_dict()

    def compute_TTD_neighbours(row):
        """
        Sum TTD for all neighbours excluding virtual leader.
        Returns:
            ttd_m        : float, total TTD in m
            ttd_dict_m    : dict {vehicle_id: ttd_metres}, individual TTDs for flagging
            tracking_error: bool, True if any TTD exceeds max_ttd_per_frame
        """
        if pd.isna(row['neighbours']):
            return 0.0, {}, False
        t = row['Global_Time']
        vl = str(row['virtual_leader'])
        neighbour_ids = [n for n in row['neighbours'].split(',') if n != vl]
        ttd_m     = 0.0
        ttd_dict_m = {}
        tracking_error = False
        for nid in neighbour_ids:
            try:
                ly0 = lane_y_lookup[(t, nid)]
                ly1 = next_lane_y_lookup[(t, nid)]
                ttd = abs(ly1 - ly0)
                ttd_dict_m[nid] = ttd
                ttd_m += ttd
                if ttd > max_ttd_m_per_frame:
                    tracking_error = True
            except KeyError:
                continue
        return ttd_m, ttd_dict_m, tracking_error
    
    # Apply and unpack
    results = subdf.apply(compute_TTD_neighbours, axis=1)
    subdf['TTD_neighbours_m']    = results.apply(lambda x: x[0])
    subdf['TTD_neighbours_m_dict']  = results.apply(lambda x: x[1])  # dict per row
    subdf['Tracking_Error_nb'] = results.apply(lambda x: x[2])
    
    
    # Ego tracking error flag
    subdf['Tracking_Error_ego'] = (subdf['TTD_ego_m'] > max_ttd_m_per_frame)

    # Combined flag: True if ANY cyclist in neighbourhood has tracking error
    subdf['Tracking_Error'] = subdf['Tracking_Error_ego'] | subdf['Tracking_Error_nb']
    
    subdf['TTD_m'] = subdf['TTD_ego_m'] + subdf['TTD_neighbours_m']

    # --- TTT: N_i * dt ---
    dt  = 1 / FPS  # seconds
    subdf['TTT_s'] = subdf['N_i'] * dt  # seconds
    
    # # --- Consistent next dx_max and dy_max ---
    # next_polar_x_int_lookup = df_lookup.set_index(['Global_Time', 'Vehicle_ID'])['Next_Polar_X_Int'].to_dict()
    # next_polar_y_lookup = df_lookup.set_index(['Global_Time', 'Vehicle_ID'])['Next_Polar_Y'].to_dict()
    
    # def compute_next_dx_dy(row):
    #     t = row['Global_Time']
    #     vl_id = row['virtual_leader']  # from t0
    #     ego_t1_px = row['Next_Polar_X_Int']
    #     ego_t1_py = row['Next_Polar_Y']
    #     # Look up VL position at t1
    #     vl_next_px = next_polar_x_int_lookup.get((t, vl_id), np.nan)
    #     vl_next_py = next_polar_y_lookup.get((t, vl_id), np.nan)
    #     if np.isnan(vl_next_px) or np.isnan(vl_next_py):
    #         return np.nan, np.nan
    #     # Recompute dx_t1 using t0 VL at t1 position
    #     d_ang_t1 = vl_next_px - ego_t1_px
    #     if d_ang_t1 <= 0:
    #         d_ang_t1 += 2*np.pi
    #     dx_t1 = d_ang_t1 * 0.5 * (ego_t1_py + vl_next_py) + avg_bike_length
        
    #     # Similarly for dy_t1 — use t0 neighbours positions at t1
    #     all_py_t1 = [ego_t1_py]
    #     for nid in row['neighbours'].split(','):
    #         n_next_py = next_polar_y_lookup.get((t, nid), np.nan)
    #         if not np.isnan(n_next_py):
    #             all_py_t1.append(n_next_py)
    #     dy_t1 = max(all_py_t1) - min(all_py_t1) + avg_bike_width + lateral_clearance
    #     return dx_t1, dy_t1
    
    # --- Physical size corrections ---
    subdf['dx_t0']  = subdf['dx_max']  + avg_bike_length
    subdf['dy_t0']  = subdf['dy_max']  + avg_bike_width + lateral_clearance
    subdf['dx_t1']  = subdf['Next_dx_max']  + avg_bike_length
    subdf['dy_t1']  = subdf['Next_dy_max']  + avg_bike_width + lateral_clearance
    # results = subdf.apply(compute_next_dx_dy, axis=1)
    # subdf['dx_t1']    = results.apply(lambda x: x[0])
    # subdf['dy_t1']  = results.apply(lambda x: x[1])
    # subdf = subdf.dropna()

    # Midpoint: interpolate positions then recompute dx, dy
    subdf['dx_mid'] = (subdf['dx_t0'] + subdf['dx_t1']) / 2.0
    subdf['dy_mid'] = (subdf['dy_t0'] + subdf['dy_t1']) / 2.0

    # --- Simpson integration for Volume ---
    subdf['Volume'] = dt * (
        subdf['dx_t0'] * subdf['dy_t0'] +
        subdf['dx_t1'] * subdf['dy_t1'] +
        4 * subdf['dx_mid'] * subdf['dy_mid']
    ) / 6.0                                                      # s.m²
    subdf['Volume'] = subdf['Volume'].astype(np.float64).clip(lower=0)
    subdf = subdf[subdf['Volume'] > 0]

    # --- Traffic states ---
    # Traffic states in SI
    subdf['Density_si'] = subdf['TTT_s'] / subdf['Volume']        # bic/m²
    subdf['Flow_si']    = subdf['TTD_m'] / subdf['Volume']        # bic/m/s
    subdf['Speed_si']   = subdf['Flow_si'] / subdf['Density_si']  # m/s
    
    # Convert to standard units
    subdf['Density'] = subdf['Density_si'] * 1000           # bic/km/m
    subdf['Flow']    = subdf['Flow_si']    * 3600           # bic/h/m
    subdf['Speed']   = subdf['Speed_si']   * 3.6            # km/h

    # --- Output columns ---
    subdf = subdf[[
        'Global_Time', 'Vehicle_ID', 'virtual_leader', 'neighbours',
        'N_i', 'dx_max', 'dy_max',
        'Density_si', 'Flow_si', 'Speed_si',
        'Density', 'Flow', 'Speed',
        'Volume', 'TTT_s', 'TTD_m',
        'dx_t0', 'dx_mid', 'dx_t1',
        'dy_t0', 'dy_mid', 'dy_t1',
        'TTD_ego_m', 'TTD_neighbours_m', 'TTD_neighbours_m_dict', 
        'Tracking_Error', 'Tracking_Error_ego', 'Tracking_Error_nb', 
        'Polar_Y', 'Polar_X'
    ]]

    subdf = subdf.dropna()
    return subdf


def aggregate_fd(df, max_density, delta, min_obs):
    bins = np.arange(0, max_density + delta, delta)
    bin_centers = np.arange(0, max_density, delta) + delta / 2
    df = df.copy()
    df['Density_Bin'] = pd.cut(df['Density'], bins=bins, labels=bin_centers).astype(float)
    agg = (df.groupby(['Lane_Config', 'Density_Bin'])[['Flow', 'Speed']]
         .agg(['mean', 'std', 'count'])
         .reset_index())
    agg.columns = ['Lane_Config', 'Density_Bin',
                   'Flow_mean', 'Flow_std', 'Flow_count',
                   'Speed_mean', 'Speed_std', 'Speed_count']
    agg['Flow_sem'] = agg['Flow_std'] / np.sqrt(agg['Flow_count'])
    agg['Speed_sem'] = agg['Speed_std'] / np.sqrt(agg['Speed_count'])
    agg = agg[agg['Flow_count'] >= min_obs]   
    return agg


def compute_nbhd_accel_state(nbfd_df_all: pd.DataFrame,
                              K_max: int,
                              R_y: float,
                              R_x_rad: float = np.pi/3,
                              threshold: float = 0.2) -> pd.DataFrame:
    """
    Compute weighted neighbourhood acceleration state for each NBFD observation.
    
    Parameters
    ----------
    nbfd_df_all : pd.DataFrame
        Combined NBFD dataframe with all videos and parts
    K_max : int
        Maximum number of neighbours (used in filename)
    R_y : float
        Lateral half-axis (used in filename)
    R_x_rad : float
        Longitudinal half-axis in radians. Default pi/3
    threshold : float
        Acceleration threshold in m/s² for classification. Default 0.2
        
    Returns
    -------
    nbfd_df_all : pd.DataFrame
        Input dataframe with added columns:
        'a_nbhd_weighted', 'Accel_State', 'v_nbhd_mean'
    """
    nbfd_df_all = nbfd_df_all.copy()
    nbfd_df_all['a_nbhd_weighted'] = np.nan
    nbfd_df_all['v_nbhd_mean']     = np.nan

    # Process per video and video part
    for (video, part), group in nbfd_df_all.groupby(['Video', 'Video_Part']):
        
        # Load trajectory file for this video/part
        traj_path = f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt"
        try:
            df_traj = pd.read_csv(traj_path)
        except FileNotFoundError:
            print(f"Trajectory file not found: {traj_path}")
            continue
        
        # Build lookups from trajectory file
        accel_lookup = (df_traj.set_index(['Global_Time', 'Vehicle_ID'])
                               ['v_Accel'].to_dict())
        speed_lookup = (df_traj.set_index(['Global_Time', 'Vehicle_ID'])
                               ['v_Vel'].to_dict())
        # Pre-build position lookup for elliptical distance computation
        polar_x_lookup = (df_traj.set_index(['Global_Time', 'Vehicle_ID'])
                                  ['Polar_X'].to_dict())
        polar_y_lookup = (df_traj.set_index(['Global_Time', 'Vehicle_ID'])
                                  ['Polar_Y'].to_dict())
        
        def compute_row_accel_fast(row):
            t  = row['Global_Time']
            vl = str(row['virtual_leader'])
        
            ego_id    = row['Vehicle_ID']
            ego_accel = accel_lookup.get((t, ego_id), np.nan)
            ego_speed = speed_lookup.get((t, ego_id), np.nan)
            ego_px    = polar_x_lookup.get((t, ego_id), np.nan)
            ego_py    = polar_y_lookup.get((t, ego_id), np.nan)
        
            if np.isnan(ego_accel):
                return np.nan, np.nan
        
            weighted_accels = [1.0 * ego_accel]
            weighted_speeds = [1.0 * ego_speed]
            weights         = [1.0]
        
            if pd.notna(row['neighbours']):
                for nid in row['neighbours'].split(','):
                    if nid == vl:
                        continue
                    try:
                        nid_int = int(nid)
                    except ValueError:
                        continue
        
                    # All lookups O(1)
                    n_px = polar_x_lookup.get((t, nid_int), np.nan)
                    n_py = polar_y_lookup.get((t, nid_int), np.nan)
                    a_j  = accel_lookup.get((t, nid_int), np.nan)
                    v_j  = speed_lookup.get((t, nid_int), np.nan)
        
                    if any(np.isnan(x) for x in [n_px, n_py, a_j, v_j]):
                        continue
        
                    # # Elliptical distance
                    # d_angular = n_px - ego_px
                    # if d_angular <= 0:
                    #     d_angular += 2 * np.pi
                    # d_lateral = abs(n_py - ego_py)
                    # e_dist    = (d_angular / R_x_rad)**2 + (d_lateral / R_y)**2
        
                    # if e_dist > 1:
                    #     continue
                
                    # w_j = (1.0 - e_dist)
                
                    # Elliptical distance
                    R_x_sel_m = 1.0 + 0.8*12/3.6  
                    R_y_sel_m = 0.5 + 0.06*12/3.6
                    d_angular = n_px - ego_px
                    if d_angular <= 0:
                        d_angular += 2 * np.pi
                    d_lateral = abs(n_py - ego_py)
                    d_angular_m = d_angular * 0.5 * (ego_py + n_py)
                    e_dist    = (d_angular_m / R_x_sel_m)**2 + (d_lateral / R_y_sel_m)**2
        
                    w_j = 1.0 / (1.0 + e_dist)
                    weighted_accels.append(w_j * a_j)
                    weighted_speeds.append(w_j * v_j)
                    weights.append(w_j)
        
            total_weight = sum(weights)
            return sum(weighted_accels)/total_weight, sum(weighted_speeds)/total_weight

        # Apply per row in this video/part group
        results = group.apply(compute_row_accel_fast, axis=1)
        a_vals  = results.apply(lambda x: x[0])
        v_vals  = results.apply(lambda x: x[1])

        nbfd_df_all.loc[a_vals.index, 'a_nbhd_weighted'] = a_vals
        nbfd_df_all.loc[v_vals.index, 'v_nbhd_mean']     = v_vals

    # --- Classification ---
    nbfd_df_all['Accel_State'] = pd.cut(
        nbfd_df_all['a_nbhd_weighted'],
        bins=[-np.inf, -threshold, threshold, np.inf],
        labels=['Decelerating', 'Stable', 'Accelerating']
    )

    # --- Report ---
    print(f"Accel_State distribution:")
    print(nbfd_df_all['Accel_State'].value_counts())
    print(f"\nNaN in a_nbhd_weighted: {nbfd_df_all['a_nbhd_weighted'].isna().sum()}")
    print(f"\na_nbhd_weighted stats:")
    print(nbfd_df_all['a_nbhd_weighted'].describe())

    return nbfd_df_all


def get_longest_continuous_segment(df_single, dt=0.04):
    """
    Extract the longest continuous time segment where
    Global_Time increments by dt with no gaps.
    
    Parameters
    ----------
    df_single : pd.DataFrame
        Single cyclist dataframe sorted by Global_Time
    dt : float
        Expected time increment in seconds. Default 0.04 (25 FPS)
    
    Returns
    -------
    pd.DataFrame
        Longest continuous segment
    """
    df_single = df_single.sort_values('Global_Time').reset_index(drop=True)
    
    # Identify gaps: time difference deviates from expected dt
    df_single['dt'] = df_single['Global_Time'].diff()
    df_single['gap'] = (df_single['dt'] - dt).abs() > dt * 0.5  # 50% tolerance
    
    # Assign segment ID
    df_single['segment_id'] = df_single['gap'].cumsum()
    
    # Find longest segment
    segment_lengths = df_single.groupby('segment_id').size()
    longest_id = segment_lengths.idxmax()
    
    longest = df_single[df_single['segment_id'] == longest_id].copy()
    longest = longest.drop(columns=['dt', 'gap', 'segment_id'])
    
    print(f"Number of segments: {df_single['segment_id'].nunique()}")
    # print(f"Segment lengths: {segment_lengths.to_dict()}")
    print(f"Longest segment: ID={longest_id}, "
          f"length={len(longest)}, "
          f"duration={len(longest)*dt:.2f}s, "
          f"t=[{longest['Global_Time'].min():.2f}, "
          f"{longest['Global_Time'].max():.2f}]")
    
    return longest


def compute_nbfd_accel(nbfd_df_all: pd.DataFrame,
                       threshold: float = 0.2,
                       FPS: float = 25.0) -> pd.DataFrame:
    nbfd_df_all = nbfd_df_all.copy()
    nbfd_df_all['dt_next']     = np.nan
    nbfd_df_all['v_nbfd_next'] = np.nan
    nbfd_df_all['a_nbfd']      = np.nan
    nbfd_df_all['Accel_State'] = pd.NA

    dt_expected = 1 / FPS
    dt_tolerance = dt_expected * 0.5

    for (video, part), group in nbfd_df_all.groupby(['Video', 'Video_Part']):
        idx = group.index
        
        # Sort within group — must use index to write back correctly
        group = group.sort_values(['Vehicle_ID', 'Global_Time'])

        # dt to next row per cyclist
        group['dt_next'] = (group.groupby('Vehicle_ID')['Global_Time']
                                  .diff(-1).abs())

        # Next speed per cyclist
        group['v_nbfd_next'] = (group.groupby('Vehicle_ID')['Speed']
                                      .shift(-1))

        # Valid dt mask
        valid_dt = (group['dt_next'] - dt_expected).abs() <= dt_tolerance

        # Acceleration
        group['a_nbfd'] = np.where(
            valid_dt,
            (group['v_nbfd_next'] - group['Speed']) / dt_expected / 3.6,
            np.nan
        )

        # Write back using original index
        nbfd_df_all.loc[group.index, 'dt_next']     = group['dt_next']
        nbfd_df_all.loc[group.index, 'v_nbfd_next'] = group['v_nbfd_next']
        nbfd_df_all.loc[group.index, 'a_nbfd']      = group['a_nbfd']

    # Classification
    nbfd_df_all['Accel_State'] = pd.cut(
        nbfd_df_all['a_nbfd'],
        bins=[-np.inf, -threshold, threshold, np.inf],
        labels=['Decelerating', 'Stable', 'Accelerating']
    )

    # Report
    n_total   = len(nbfd_df_all)
    n_valid   = nbfd_df_all['a_nbfd'].notna().sum()
    n_invalid = nbfd_df_all['a_nbfd'].isna().sum()
    print(f"Total rows:        {n_total}")
    print(f"Valid a_nbfd:      {n_valid} ({100*n_valid/n_total:.1f}%)")
    print(f"Invalid (gap/end): {n_invalid} ({100*n_invalid/n_total:.1f}%)")
    print(f"\nAccel_State distribution:")
    print(nbfd_df_all['Accel_State'].value_counts())

    return nbfd_df_all

# #############################################################################
# MAIN: Compute Pseudo-states
# #############################################################################
pfd_df_all_X = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        if not os.path.exists(f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt"):
            df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
            df = compute_lane_coordinates(df)
            
            # ── NEW: compute and clip acceleration ────────────────────────────
            grouped_vel = df.groupby(by='Vehicle_ID')
            df['v_Accel'] = (grouped_vel['v_Vel']
                             .diff(1)
                             .shift(-1)
                             .fillna(0) * CRB_Config.sampling_freq)
            # Clip using Grubbs-derived bounds
            outlier_idx = []
            for bike_id in df['Vehicle_ID'].unique():
                subdf_tmp = df[df['Vehicle_ID'] == bike_id].copy()
                outs = grubbs.two_sided_test_outliers(
                    subdf_tmp['v_Accel'].to_numpy(), alpha=0.05)
                for out in outs:
                    outlier_idx.append(
                        subdf_tmp[subdf_tmp['v_Accel'] == out].index.values[0])
            df_filtered_tmp = df.drop(index=outlier_idx)
            max_accel = df_filtered_tmp['v_Accel'].max()
            max_decel = df_filtered_tmp['v_Accel'].min()
            df['v_Accel'] = df['v_Accel'].clip(lower=max_decel, upper=max_accel)
            # ── END NEW ───────────────────────────────────────────────────────
            
            df = define_neighbourhood(
                df, R_x_rad=max(R_x_deg_min, 1.5*360/(df['Vehicle_ID'].nunique()-1))*np.pi/180, 
                R_y=R_y, K_max=K_max
            )
            
            df.to_csv(f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt", index=False)
        else:
            df = pd.read_csv(f"../data/crb_traj/{video}_{part}_N2_Kmax{K_max}_Ry{R_y}.txt")
        
        # # Sanity checks
        # print(f"Number of cyclists on track = {df['Vehicle_ID'].nunique()}")
        # print(f"N_i = 0 (no neighbourhood): {(df['N_i'] == 0).sum()} ({100*(df['N_i']==0).mean():.1f}%)")
        # print(f"N_i = 1 (BFD equivalent):   {(df['N_i'] == 1).sum()} ({100*(df['N_i']==1).mean():.1f}%)")
        # print(f"N_i >= 2 (true neighbourhood): {(df['N_i'] >= 2).sum()} ({100*(df['N_i']>=2).mean():.1f}%)")
        # print(f"N_i = K_max (full):          {(df['N_i'] == 5).sum()} ({100*(df['N_i']==5).mean():.1f}%)")
        # print(df['N_i'].value_counts().sort_index())
        
        pfd_df = compute_nbfd(df, lane_width=CRB_Config.video_lane_widths[video], config=CRB_Config)
        pfd_df["Video"] = video
        pfd_df["Video_Part"] = part
        
        # # Sanity checks
        # print(f"NBFD computed: {len(pfd_df)} rows ({100*len(pfd_df)/len(df):.1f}%)")
        # print(f"NBFD_k: mean={pfd_df['Density'].mean():.3f}, max={pfd_df['Density'].max():.3f}")
        # print(f"NBFD_q: mean={pfd_df['Flow'].mean():.3f}, max={pfd_df['Flow'].max():.3f}")
        # print(f"NBFD_v: mean={pfd_df['Speed'].mean():.3f}, max={pfd_df['Speed'].max():.3f}")
        
        if pfd_df_all_X is None:
            pfd_df_all_X = pfd_df.copy()
        else:
            pfd_df_all_X = pd.concat((pfd_df_all_X, pfd_df))
        
        del pfd_df
        counter += 1
        print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.\n\n")
gc.collect()    

# #############################################################################
# MAIN: FD Aggregation and Plotting
# #############################################################################
# Voronoi
NUM_SECTORS = 20
df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# NBFD
df = pfd_df_all_X.copy()
df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
df = df[~df['Tracking_Error']]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
                   color='black', s=10, alpha=0.5,
                   label='NBFD', zorder=4)
    
    df_lane = df_voronoi[df_voronoi['Lane_Config'] == label]
    agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
                   color='red', s=10, alpha=0.5,
                   label='Voronoi', zorder=4)

    axes[col].set_xlabel('Density [bic/km/m]')
    axes[col].set_ylabel('Flow [bic/h/m]')
    axes[col].set_title(f'{label}', fontweight='bold')
    axes[col].legend(fontsize=8)
    axes[col].set_xlim([0, MAX_DENSITY])
    axes[col].set_ylim([0, 3000])
    
    col = col + 1

fig.suptitle(f'Neighborhood BFD with Kmax = {K_max} and Ry = {R_y}', fontweight='bold', fontsize=13)
fig.tight_layout()
plt.show()

from test7_calibration import (calibrate_fd, compute_gof,
                             compare_models, bootstrap_fd_bins,
                             plot_fit_and_residuals)

for lane, df_lane in df.groupby('Lane_Config'):
    agg  = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    init = {'k_cr': 120} # if 'Inner' in lane else {'k_cr': 80}

    # ---- Item 1: model comparison ----
    summary, fits = compare_models(agg, init=init)
    print(f"\n{lane}")
    print(summary[['n_params','aic','delta_aic','bic','delta_bic',
                   'nrmse_q','r2_q','nrmse_v','r2_v']].round(4))

    # Pick the winning model: smallest AIC (or set to 'wu' if you want
    # to keep Wu regardless for cross-lane consistency)
    best_model = summary['aic'].idxmin()
    print(f"AIC winner: {best_model}")

    # ---- Item 2: bootstrap CIs ----
    # Use Wu's k_cr as the stratification boundary for ALL models in this lane,
    # so bootstrap distributions are directly comparable across models.
    strat = fits['wu'].params['k_cr'].value

    boot, boot_summary, boot_info = bootstrap_fd_bins(
        agg,
        model='wu',                # change to best_model if you prefer
        n_boot=1000,
        init=init,
        strat_kappa=strat,
        seed=42,
        progress=True,
    )
    print(f"\nBootstrap CIs ({lane}, Wu):")
    print(boot_summary.round(4))
    print(f"strat_kappa={boot_info['strat_kappa']:.2f}, "
          f"n_ff={boot_info['n_ff']}, n_cg={boot_info['n_cg']}, "
          f"failures={boot_info['n_fail']}/{1000}")

    # ---- Diagnostic plot for Wu ----
    plot_fit_and_residuals(fits['wu'], title=f"{lane} — Wu fit")
    sys.exit(1)
    
sys.exit(1)



colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
for label, color in colors.items():
    df_lane = df[df['Lane_Config'] == label].copy()
    df_lane['dx_max'] = df_lane['dx_max'] + 2.0
    df_lane['dy_max'] = df_lane['dy_max'] + 1.0
    
    # Assign density bins
    bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
    bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
    df_lane['Density_Bin'] = pd.cut(
        df_lane['Density'], bins=bins,
        labels=bin_centers).astype(float)
    
    # Filter bins with enough observations
    counts = df_lane.groupby('Density_Bin')[['dx_max', 'dy_max']].count()
    valid_bins = counts[counts['dx_max'] >= MIN_OBS_AGG].index
    
    stats = (df_lane[df_lane['Density_Bin'].isin(valid_bins)]
             .groupby('Density_Bin')[['dx_max', 'dy_max']]
             .agg(['mean', 'std', 
                   lambda x: x.quantile(0.25),
                   lambda x: x.quantile(0.75)])
             .reset_index())
    
    # Flatten column names
    stats.columns = ['Density_Bin',
                     'dx_mean', 'dx_std', 'dx_q25', 'dx_q75',
                     'dy_mean', 'dy_std', 'dy_q25', 'dy_q75']
    
    # --- Row 0: dx_max ---
    # Mean ± std
    axes[0, 0].plot(stats['Density_Bin'], stats['dx_mean'], 
                    'o-', markersize=3, color=color, label=label)
    axes[0, 0].fill_between(stats['Density_Bin'],
                            stats['dx_mean'] - stats['dx_std'],
                            stats['dx_mean'] + stats['dx_std'],
                            alpha=0.2, color=color)
    
    # IQR
    axes[0, 1].plot(stats['Density_Bin'], 
                    stats['dx_q75'] - stats['dx_q25'],
                    'o-', markersize=3, color=color, label=label)
    
    # --- Row 1: dy_max ---
    # Mean ± std
    axes[1, 0].plot(stats['Density_Bin'], stats['dy_mean'],
                    'o-', markersize=3, color=color, label=label)
    axes[1, 0].fill_between(stats['Density_Bin'],
                            stats['dy_mean'] - stats['dy_std'],
                            stats['dy_mean'] + stats['dy_std'],
                            alpha=0.2, color=color)
    
    # IQR
    axes[1, 1].plot(stats['Density_Bin'],
                    stats['dy_q75'] - stats['dy_q25'],
                    'o-', markersize=3, color=color, label=label)

# Reference lines
axes[0, 0].axhline(1.8, color='gray', linestyle='--', 
                    linewidth=0.8, label='l_bike = 1.8m')
axes[1, 0].axhline(1.0, color='gray', linestyle='--',
                    linewidth=0.8, label='w_bike + clearance = 1.0m')

# Labels
axes[0, 0].set_ylabel('dx_max (m)')
axes[0, 0].set_title('dx_max — mean ± std')
axes[0, 0].legend(fontsize=9, frameon=False)

axes[0, 1].set_ylabel('IQR of dx_max (m)')
axes[0, 1].set_title('dx_max — lateral spread (IQR)')
axes[0, 1].legend(fontsize=9, frameon=False)

axes[1, 0].set_ylabel('dy_max (m)')
axes[1, 0].set_title('dy_max — mean ± std')
axes[1, 0].legend(fontsize=9, frameon=False)

axes[1, 1].set_ylabel('IQR of dy_max (m)')
axes[1, 1].set_title('dy_max — lateral spread (IQR)')
axes[1, 1].legend(fontsize=9, frameon=False)

for ax in axes[1, :]:
    ax.set_xlabel('Density (bic/km/m)')

for ax in axes.flat:
    ax.set_xlim(0, MAX_DENSITY)
    ax.set_ylim(0)
    ax.grid(True, linewidth=0.4, alpha=0.5)

fig.suptitle(f'dx_max and dy_max distribution per density bin — NBFD with Kmax = {K_max} and Ry = {R_y}',
             fontweight='bold', fontsize=13)
plt.tight_layout()
plt.show()



df = compute_nbhd_accel_state(df, K_max=K_max, R_y=R_y, threshold=0.1)
# df = compute_nbfd_accel(df, threshold=0.1)

# Plot 1a — Acceleration state distribution per density bin (stacked bar)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, lane in zip(axes, LANE_CONFIGS.keys()):
    df_lane = df[df['Lane_Config'] == lane]
    # Assign density bins
    bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
    bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
    df_lane['Density_Bin'] = pd.cut(
        df_lane['Density'], bins=bins,
        labels=bin_centers).astype(float)
    
    state_counts = (df_lane.groupby(['Density_Bin', 'Accel_State'])
                             .size()
                             .unstack(fill_value=0)
                             .reset_index())
    
    # Ensure all three state columns exist
    for col in ['Decelerating', 'Stable', 'Accelerating']:
        if col not in state_counts.columns:
            state_counts[col] = 0

    # Total observations per bin
    state_counts['Total'] = (state_counts['Decelerating'] +
                             state_counts['Stable'] +
                             state_counts['Accelerating'])

    # Identify valid and invalid bins
    valid = state_counts[state_counts['Total'] >= MIN_OBS_AGG].copy()
    invalid = state_counts[state_counts['Total'] < MIN_OBS_AGG].copy()

    # Normalise valid bins to fraction
    for col in ['Decelerating', 'Stable', 'Accelerating']:
        valid[col] = valid[col] / valid['Total']

    # --- Shade ALL invalid bins (too few obs or missing entirely) ---
    # Build full set of expected bins
    all_bins = pd.Series(bin_centers, name='Density_Bin')
    valid_bin_set = set(valid['Density_Bin'].values)
    
    # Find contiguous gap segments for cleaner shading
    gap_bins = all_bins[~all_bins.isin(valid_bin_set)].values
    
    if len(gap_bins) > 0:
        # Group contiguous gap bins into segments
        gap_segments = []
        seg_start = gap_bins[0]
        seg_end   = gap_bins[0]
        
        for b in gap_bins[1:]:
            if b - seg_end <= DELTA * 1.5:  # contiguous
                seg_end = b
            else:
                gap_segments.append((seg_start, seg_end))
                seg_start = b
                seg_end   = b
        gap_segments.append((seg_start, seg_end))
        
        for seg_start, seg_end in gap_segments:
            ax.axvspan(seg_start - DELTA/2, seg_end + DELTA/2,
                       color='lightgray', alpha=0.4, linewidth=0,
                       label='Insufficient data' if seg_start == gap_segments[0][0] else '')

    # --- Stackplot: split into contiguous valid segments ---
    valid['gap'] = (valid['Density_Bin'].diff() > DELTA * 1.5)
    segment_id = valid['gap'].cumsum()
    
    first_segment = True
    for seg, seg_data in valid.groupby(segment_id):
        labels = (['Decelerating', 'Stable', 'Accelerating'] 
                  if first_segment else [None, None, None])
        ax.stackplot(seg_data['Density_Bin'],
                     seg_data['Decelerating'],
                     seg_data['Stable'],
                     seg_data['Accelerating'],
                     labels=labels,
                     colors=['#d62728', '#aec7e8', '#1f77b4'],
                     alpha=0.85)
        first_segment = False

    ax.axhline(0.5, color='gray', linestyle='--',
               linewidth=0.8, label='0.5 reference')
    ax.set_xlabel('Density [bic/km/m]')
    ax.set_ylabel('Fraction')
    ax.set_xlim(0, MAX_DENSITY)
    ax.set_ylim(0, 1)
    ax.set_title(f'{lane} — state fraction per density bin')
    ax.xaxis.set_major_locator(plt.MultipleLocator(50))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(10))
    ax.grid(True, linewidth=0.4, alpha=0.5, axis='x')

    if ax == axes[1]:
        ax.legend(fontsize=9, frameon=False, loc='upper right')
fig.tight_layout()
    

# Plot 1b — Mean acceleration per density bin
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, lane in zip(axes, LANE_CONFIGS.keys()):
    df_lane = df[df['Lane_Config'] == lane]
    
    # Assign density bins
    bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
    bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
    df_lane['Density_Bin'] = pd.cut(
        df_lane['Density'], bins=bins,
        labels=bin_centers).astype(float)
    
    stats = (df_lane.groupby('Density_Bin')['a_nbhd_weighted'] #['a_nbfd']
                      .agg(['mean', 'std', 'count'])
                      .reset_index())
    stats = stats[stats['count'] >= MIN_OBS_AGG]
    
    ax.plot(stats['Density_Bin'], stats['mean'], 'o-', markersize=3)
    ax.fill_between(stats['Density_Bin'],
                    stats['mean'] - stats['std'],
                    stats['mean'] + stats['std'],
                    alpha=0.2)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8,
               label='Zero mean (symmetry)')
    ax.axhline(0.1, color='red', linestyle=':', linewidth=0.8)
    ax.axhline(-0.1, color='red', linestyle=':', linewidth=0.8)
    ax.set_xlabel('Density [bic/km/m]')
    ax.set_ylabel('Mean acceleration [m/s²]')
    ax.set_title(f'{lane} — mean acceleration per density bin')
    ax.legend(fontsize=9)
fig.tight_layout()


# Plot 2a — FD coloured by acceleration state
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
state_styles = {
    'Accelerating': {'color': '#1f77b4', 'marker': '^', 'zorder': 3},
    'Stable':       {'color': '#2ca02c', 'marker': 'o', 'zorder': 2},
    'Decelerating': {'color': '#d62728', 'marker': 'v', 'zorder': 1},
}
for ax, lane in zip(axes, LANE_CONFIGS.keys()):
    df_lane = df[df['Lane_Config'] == lane]
    agg = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)
    
    for state, style in state_styles.items():
        sub = aggregate_fd(df_lane[df_lane['Accel_State'] == state],
                           MAX_DENSITY, 5*DELTA, MIN_OBS_AGG)
        ax.scatter(sub['Density_Bin'], sub['Flow_mean'],
                   c=style['color'], marker=style['marker'],
                   s=10, alpha=0.8, zorder=style['zorder'],
                   label=state)
    
    # # Overlay full aggregated FD for reference
    # ax.scatter(agg['Density_Bin'], agg['Flow_mean'],
    #            color='k', s=12, alpha=0.5, label='Aggregated')
    
    ax.set_xlabel('Density [bic/km/m]')
    ax.set_ylabel('Flow [bic/h/m]')
    ax.set_title(f'{lane} — FD by acceleration state')
    ax.set_xlim(0, MAX_DENSITY)
    ax.set_ylim(0)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9, frameon=False)
fig.tight_layout()


# Plot 2b — Hysteresis width per density bin
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
state_colors = {
    'Accelerating': '#1f77b4',
    'Stable':       '#2ca02c',
    'Decelerating': '#d62728',
}
col = 0
for lane in LANE_CONFIGS.keys():
    if col == 0:
        video = 'DJI_20240906104511_0007_D.MP4'
        part  = 'PART_23X'
        bike_id = 'BICYCLE_6'
        dt_start, dt_end = -5, -1 #-25, -20
    else:
        video = 'DJI_20240906110027_0011_D.MP4'
        part  = 'PART_2345X'
        bike_id = 'BICYCLE_1'
        dt_start, dt_end = -5, -1.5
        # bike_id = 'BICYCLE_12'
        # dt_start, dt_end = -15, -12.68

    # --- Shared data ---
    df_lane   = df[df['Lane_Config'] == lane]
    agg_all   = aggregate_fd(df_lane, MAX_DENSITY, DELTA, MIN_OBS_AGG)

    # Per-state aggregation for Option C
    agg_by_state = {}
    for state in state_colors:
        sub = df_lane[df_lane['Accel_State'] == state]
        if len(sub) > 0:
            agg_s = aggregate_fd(sub, MAX_DENSITY, DELTA, MIN_OBS_AGG)
            if len(agg_s) > 0:
                agg_by_state[state] = agg_s

    # Single cyclist longest continuous segment
    df_single = df[(df['Video']      == video) &
                   (df['Video_Part'] == part)  &
                   (df['Vehicle_ID'] == bike_id)
                  ].copy().sort_values('Global_Time')
    df_single = get_longest_continuous_segment(df_single, dt=0.04)
    mid_time = df_single['Global_Time'].median()
    df_single = df_single[(df_single['Global_Time'] >= mid_time + dt_start) &
                          (df_single['Global_Time'] <= mid_time + dt_end)]

    # ============================================================
    # Row 0 — Option A: single cyclist trajectory
    # ============================================================
    ax_a = axes[col]

    # Aggregated FD background
    ax_a.scatter(agg_all['Density_Bin'], agg_all['Flow_mean'],
                 color='k', s=12, alpha=0.3, zorder=1)

    # Gray connecting line for temporal continuity
    ax_a.plot(df_single['Density'], df_single['Flow'],
              color='gray', linewidth=1, alpha=0.4, zorder=2)

    # Coloured line segments by state
    x      = df_single['Density'].values
    y      = df_single['Flow'].values
    states = df_single['Accel_State'].values

    segments_by_state = {state: [] for state in state_colors}
    for i in range(len(df_single) - 1):
        state = states[i]
        if state in segments_by_state:
            segments_by_state[state].append(
                [(x[i], y[i]), (x[i+1], y[i+1])]
            )

    for state, color in state_colors.items():
        segs = segments_by_state[state]
        if len(segs) == 0:
            continue
        lc = LineCollection(segs, colors=color, linewidth=1.5,
                            alpha=0.8, zorder=3, label=state)
        ax_a.add_collection(lc)

    # Start and end markers
    ax_a.scatter(df_single['Density'].iloc[0],
                 df_single['Flow'].iloc[0],
                 color='black', s=60, marker='o',
                 zorder=5)
    ax_a.scatter(df_single['Density'].iloc[-1],
                 df_single['Flow'].iloc[-1],
                 color='black', s=60, marker='s',
                 zorder=5)

    ax_a.set_xlim(0, MAX_DENSITY)
    ax_a.set_ylim(0)
    ax_a.set_xlabel('Density [bic/km/m]')
    ax_a.set_ylabel('Flow [bic/h/m]')
    ax_a.set_title(f'{lane}\nOption A — single cyclist ({bike_id}, {part})')
    ax_a.grid(True, linewidth=0.4, alpha=0.5)

    if col == 0:
        handles = (
            [Line2D([0], [0], color=c, linewidth=2, label=s)
             for s, c in state_colors.items()] +
            [Line2D([0], [0], color='gray', linewidth=1,
                    alpha=0.5, label='Trajectory'),
             Line2D([0], [0], color='k', marker='o', linestyle='None',
                    markersize=6, alpha=0.3, label='Aggregated FD'),
             Line2D([0], [0], color='black', marker='o', linestyle='None',
                    markersize=6, label='Start'),
             Line2D([0], [0], color='black', marker='s', linestyle='None',
                    markersize=6, label='End')]
        )
        ax_a.legend(handles=handles, fontsize=9,
                    frameon=False, loc='upper right')

    if col == 0:
        ax_a.legend(fontsize=9, frameon=False, loc='upper right')

    col += 1

fig.suptitle('Hysteresis analysis — individual trajectory',
             fontweight='bold', fontsize=13)
fig.tight_layout()

