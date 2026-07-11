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
import lmfit as lm
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Tuple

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


def compute_bfd_pseudo_states(
        df: pd.DataFrame, 
        lane_width: float,
        config=CRB_Config,
        max_ttd_m_per_frame:float = 0.5,
        remove_neighborhood_change: bool = True,
        log: logging.Logger = None,
) -> pd.DataFrame:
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
    if log is None:
        log = _get_logger(debug=True)
        log.debug('=== BFD Pseudo-States Computation ===')
    else:
        log.section('=== BFD Pseudo-States Computation ===')
    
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
            return True, True
        # Sort neighbour lists for order-invariant comparison
        nb_t0 = set(str(row['neighbours']).split(','))
        nb_t1 = set(str(row['Next_neighbours']).split(','))
        vl_t0 = str(row['virtual_leader'])
        vl_t1 = str(row['Next_virtual_leader'])
        return (nb_t0 != nb_t1), (vl_t0 != vl_t1)
    
    changed_mask = subdf.apply(neighbourhood_changed, axis=1)
    subdf['neighbours_changed']     = changed_mask.apply(lambda x: x[0])
    subdf['virtual_leader_changed'] = changed_mask.apply(lambda x: x[1])
    
    if remove_neighborhood_change:
        changed_mask = subdf['neighbours_changed'] # neighborhood change only; not necessarily who is leader
        n_before = len(subdf)
        subdf_before = subdf.copy()
        subdf = subdf[~changed_mask]
        n_after = len(subdf)
        log.debug(f"Neighbourhood consistency filter:")
        log.debug(f"  Dropped:   {n_before - n_after} ({100*(n_before-n_after)/n_before:.1f}%)")
        log.debug(f"  Remaining: {n_after} ({100*n_after/n_before:.1f}%)")
        
        # Report by N_i to check if drop rate varies with neighbourhood size
        log.debug(f"\nDrop rate by N_i:")
        drop_by_ni = (pd.DataFrame({'N_i': subdf_before['N_i'],  
                                     'changed': changed_mask})
                      .groupby('N_i')['changed']
                      .agg(['sum', 'count', 'mean'])
                      .rename(columns={'sum': 'dropped', 
                                       'count': 'total',
                                       'mean': 'drop_rate'}))
        drop_by_ni['drop_rate'] = drop_by_ni['drop_rate'].map('{:.1%}'.format)
        log.debug(drop_by_ni.to_string())
    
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
    subdf['TTD_neighbours_m']      = results.apply(lambda x: x[0])
    subdf['TTD_neighbours_m_dict'] = results.apply(lambda x: x[1])  # dict per row
    subdf['Tracking_Error_nb']     = results.apply(lambda x: x[2])
    
    
    # Ego tracking error flag
    subdf['Tracking_Error_ego'] = (subdf['TTD_ego_m'] > max_ttd_m_per_frame)

    # Combined flag: True if ANY cyclist in neighbourhood has tracking error
    subdf['Tracking_Error'] = subdf['Tracking_Error_ego'] | subdf['Tracking_Error_nb']
    
    subdf['TTD_m'] = subdf['TTD_ego_m'] + subdf['TTD_neighbours_m']

    # --- TTT: N_i * dt ---
    dt  = 1 / FPS  # seconds
    subdf['TTT_s'] = subdf['N_i'] * dt  # seconds
    
    # --- Physical size corrections ---
    subdf['dx_t0']  = subdf['dx_max']  + avg_bike_length
    subdf['dy_t0']  = subdf['dy_max']  + avg_bike_width + lateral_clearance
    subdf['dx_t1']  = subdf['Next_dx_max']  + avg_bike_length
    subdf['dy_t1']  = subdf['Next_dy_max']  + avg_bike_width + lateral_clearance

    # Midpoint: interpolate positions then recompute dx, dy
    subdf['dx_mid'] = (subdf['dx_t0'] + subdf['dx_t1']) / 2.0
    subdf['dy_mid'] = (subdf['dy_t0'] + subdf['dy_t1']) / 2.0

    # --- Simpson integration for Volume ---
    subdf['Volume'] = dt * (
        subdf['dx_t0'] * subdf['dy_t0'] +
        subdf['dx_t1'] * subdf['dy_t1'] +
        4 * subdf['dx_mid'] * subdf['dy_mid']
    ) / 6.0                                                         # s.m²
    subdf['Volume'] = subdf['Volume'].astype(np.float64).clip(lower=0)
    subdf = subdf[subdf['Volume'] > 0]
    
    # --- Area for longitudinal related traffic variables ---
    subdf['Area'] = dt * (subdf['dx_t0']  + subdf['dx_t1']) / 2.0   # s.m
    # subdf['Area'] = subdf['Area'].astype(np.float64).clip(lower=0)
    # subdf = subdf[subdf['Area'] > 0]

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
        'Volume', 'Area', 'TTT_s', 'TTD_m',
        'dx_t0', 'dx_mid', 'dx_t1',
        'dy_t0', 'dy_mid', 'dy_t1',
        'TTD_ego_m', 'TTD_neighbours_m', 'TTD_neighbours_m_dict', 
        'Tracking_Error', 'Tracking_Error_ego', 'Tracking_Error_nb', 
        'neighbours_changed', 'virtual_leader_changed', 
        'Polar_Y', 'Polar_X' #, 'v_Vel'
    ]]

    subdf = subdf.dropna()
    if 'leader_problem' in df.columns:
        subdf = subdf.merge(
            df[['Global_Time', 'Vehicle_ID', 'virtual_leader', 'leader_problem', 'v_Vel', 'v_Accel']],
            on=['Global_Time', 'Vehicle_ID', 'virtual_leader'],
            how='left'
        )
    
    return subdf


def aggregate_fd(df, max_density, delta, min_obs):
    bins = np.arange(0, max_density + delta, delta)
    # bin_centers = np.arange(0, max_density, delta) + delta / 2
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    df = df.copy()
    df['Density_Bin'] = pd.cut(
        df['Density'], bins=bins, labels=bin_centers, include_lowest=True
    ).astype(float)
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
                              polarX_max_threshold_deg = 60,
                              threshold: float = 0.1) -> pd.DataFrame:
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
    polarX_max_threshold_deg: float
        Visibility region maximum threshold for K_max=1 special case 
        (used in filename). Default 60.
    threshold : float
        Acceleration threshold in m/s² for classification. Default 0.1
        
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
        if K_max == 1:
            traj_path = f"../data/crb_traj/{video}_{part}_LF_VisThreshold{polarX_max_threshold_deg}.txt"
        else:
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

    return nbfd_df_all