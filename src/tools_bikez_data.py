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
import sys
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from scipy.integrate import cumulative_trapezoid
from sklearn.neighbors import KernelDensity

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


def determine_leader(df_in, bike_width, min_longitudinal_dist, max_lookahead_dist, max_lane_width):
    df = df_in.copy()
    df[['virtual_leader', 'neighbours', 'dx_max', 'dy_max']] = pd.NA
    df['N_i'] = 0
    df["leader_problem"] = pd.NA
    
    
    grouped = df.groupby(by=['time', 'Centerline_ID'])
    for (t, c_id), group_df in grouped:
        if len(group_df) <= 1:
            continue
        group_df = group_df.sort_values(by='Position_Longitudinal', ascending=True).reset_index()
        for idx, row in group_df.iterrows():
            possible_leaders = group_df[group_df['Position_Longitudinal'] >= row['Position_Longitudinal']].copy()
            possible_leaders = possible_leaders[group_df['veh_id'] != row['veh_id']]
            if possible_leaders.empty:
                continue
            # print(row['veh_id'], possible_leaders.empty, len(possible_leaders))
            possible_leaders['Lateral_Diff'] = (possible_leaders['Position_Lateral'] - row['Position_Lateral']).abs()
            possible_leaders['Longitudinal_Diff'] = possible_leaders['Position_Longitudinal'] - row['Position_Longitudinal']
            
            # Problem (1)
            possible_leaders['Condition'] = (possible_leaders['Lateral_Diff'] <= 0.5*bike_width) & \
                (possible_leaders['Longitudinal_Diff'] >= min_longitudinal_dist)
            prec_idx = possible_leaders['Condition'].idxmax()
            prob_num = 1
            if possible_leaders.loc[prec_idx, 'Longitudinal_Diff'] > max_lookahead_dist:
                # Go to problem (2)
                possible_leaders['Combined_Dist'] = possible_leaders['Lateral_Diff']/max_lane_width + \
                                                    possible_leaders['Longitudinal_Diff']/max_lookahead_dist + \
                                                    1000*(possible_leaders['Longitudinal_Diff'] <= min_longitudinal_dist)
                prec_idx = possible_leaders['Combined_Dist'].idxmin()
                prob_num = 2
            
            group_df.loc[idx, "virtual_leader"] = group_df.loc[prec_idx, "veh_id"]
            space_hdwy = (group_df.loc[prec_idx, "Position_Longitudinal"] - group_df.loc[idx, "Position_Longitudinal"])
            speed = group_df.loc[idx, "Speed_Longitudinal"]
            if speed < 0:
                speed = group_df.loc[idx, "speed_ekf"]
            # time_hdwy = space_hdwy / (speed/3.6) # speed from km/h to m/s
            # cart_space_hdwy = np.sqrt((group_df.loc[prec_idx, "x_ekf"] - group_df.loc[idx, "x_ekf"])**2 + (group_df.loc[prec_idx, "y_ekf"] - group_df.loc[idx, "y_ekf"])**2)
            
            df.loc[row['index'], "virtual_leader"] = group_df.loc[idx, "virtual_leader"]
            df.loc[row['index'], "dx_max"] = space_hdwy
            # df.loc[row['index'], "Time_Hdwy"] = time_hdwy
            group_df.loc[idx, "dx_max"] = space_hdwy
            group_df.loc[idx, "dy_max"] = abs(group_df.loc[prec_idx, "Position_Lateral"] - group_df.loc[idx, "Position_Lateral"])
            # df.loc[row['index'], "Cartesian_Space_Hdwy"] = cart_space_hdwy
            df.loc[row['index'], "dy_max"] = abs(group_df.loc[prec_idx, "Position_Lateral"] - group_df.loc[idx, "Position_Lateral"])
            df.loc[row['index'], "neighbours"] = group_df.loc[idx, "virtual_leader"]
            df.loc[row['index'], "N_i"] = 1
            df.loc[row['index'], "leader_problem"] = prob_num
            
    return df


def define_neighbourhood(df_in,
                         R_x_m=10.0,
                         R_y_m=1.0,
                         K_max=5):
    """
    Problem 1: Define neighbourhood for each ego cyclist at each timestep.
    
    Parameters
    ----------
    df_in : pd.DataFrame
        Must contain: time, veh_id, Position_Longitudinal, Position_Lateral,
                      Centerline_ID
    R_x_m : float
        Longitudinal half-axis of ellipse in metres.
    R_y_m : float
        Lateral half-axis of ellipse in metres. Default 1.0m
    K_max : int
        Maximum number of forward neighbours including virtual leader. Default 5
        
    Returns
    -------
    df : pd.DataFrame
        Original dataframe with added columns:
        'virtual_leader', 'neighbours', 'N_i', 'dx_max', 'dy_max'
    """
    df = df_in.copy()
    df['virtual_leader'] = pd.NA
    df['neighbours']     = pd.NA
    df['N_i']            = 0
    df['dx_max']         = pd.NA
    df['dy_max']         = pd.NA

    grouped = df.groupby(['time', 'Centerline_ID'])

    for (t, c_id), group_df in grouped:
        if len(group_df) <= 1:
            continue

        group_df = group_df.sort_values(
            by='Position_Longitudinal', ascending=True
        ).reset_index(drop=False)  # keep original index for writing back

        for idx, row in group_df.iterrows():

            others = group_df[group_df['veh_id'] != row['veh_id']].copy()

            # Longitudinal and lateral distances
            others['d_longitudinal'] = others['Position_Longitudinal'] - row['Position_Longitudinal']
            others['d_lateral']      = (others['Position_Lateral'] - row['Position_Lateral']).abs()

            # Forward only
            others = others[others['d_longitudinal'] > 0]
            if others.empty:
                continue

            # Elliptical filter — both axes in metres
            mask = (
                (others['d_longitudinal'] / R_x_m)**2 +
                (others['d_lateral']      / R_y_m)**2
            ) <= 1
            others = others[mask]

            if others.empty:
                continue

            # Safety ellipse ranking — select K_max closest
            R_x_sel_m = 1.0 + 0.8 * 12 / 3.6
            R_y_sel_m = 0.5 + 0.06 * 12 / 3.6
            others['e_dist_sel'] = (
                (others['d_longitudinal'] / R_x_sel_m)**2 +
                (others['d_lateral']      / R_y_sel_m)**2
            )
            others = others.sort_values('e_dist_sel').head(K_max)

            # Virtual leader = most longitudinally ahead among selected
            virtual_leader = others.loc[others['d_longitudinal'].idxmax()]

            # dx_max: longitudinal distance to virtual leader in metres
            dx_max = virtual_leader['d_longitudinal']

            # dy_max: full lateral spread including ego
            all_lateral = others['Position_Lateral'].tolist() + [row['Position_Lateral']]
            dy_max = max(all_lateral) - min(all_lateral)

            # N_i = neighbours - virtual leader + ego
            N_i = len(others) - 1 + 1

            orig_idx = row['index']
            df.loc[orig_idx, 'virtual_leader'] = virtual_leader['veh_id']
            df.loc[orig_idx, 'neighbours']     = ','.join(
                map(str, others['veh_id'].tolist())
            )
            df.loc[orig_idx, 'N_i']    = N_i
            df.loc[orig_idx, 'dx_max'] = dx_max
            df.loc[orig_idx, 'dy_max'] = dy_max

    return df


def compute_bfd_pseudo_states(
        df: pd.DataFrame, 
        lane_width: float,
        remove_neighborhood_change: bool = True,
        log: logging.Logger = None,
        in_bike_lane: bool = True,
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
    subdf = subdf.sort_values(by=['veh_id', 'time'], ascending=True)
    subdf = subdf.reset_index(drop=True)

    # Shift to get next frame values per vehicle
    subdf[['Next_Position_Longitudinal', 'Next_Position_Lateral']] = (
        subdf.groupby('veh_id')[['Position_Longitudinal', 'Position_Lateral']].shift(-1)
    )
    subdf[['Next_x_ekf', 'Next_y_ekf']] = (
        subdf.groupby('veh_id')[['x_ekf', 'y_ekf']].shift(-1)
    )
    subdf[['Next_dx_max', 'Next_dy_max']] = (
        subdf.groupby('veh_id')[['dx_max', 'dy_max']].shift(-1)
    )
    subdf[['Next_N_i', 'Next_virtual_leader', 'Next_neighbours']] = (
        subdf.groupby('veh_id')[['N_i', 'virtual_leader', 'neighbours']].shift(-1)
    )

    # Drop last frame per vehicle (vehicles may have different recording ranges)
    last_frame_per_vehicle = subdf.groupby('veh_id')['time'].transform('max')
    subdf = subdf[subdf['time'] != last_frame_per_vehicle]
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
    
    subdf = subdf.dropna(subset=['Next_Position_Longitudinal', 'dx_max', 'dy_max'])

    # Lane filter
    if in_bike_lane:
        subdf = subdf[subdf["In_Bike_Lane"]]

    FPS = 25.0
    avg_bike_length   = 1.8  # m
    avg_bike_width    = 0.8  # m
    lateral_clearance = 0.1  # m

    # --- TTD: ego distance travelled ---
    subdf['TTD_ego_m'] = (subdf['Next_Position_Longitudinal'] - subdf['Position_Longitudinal']).abs()  # m

    # --- TTD neighbours: need sum of Lane_Y differences for all non-virtual-leader neighbours ---
    # This is the one part that cannot be fully vectorised due to variable neighbour lists
    # We handle it efficiently using a pre-built Lane_Y lookup
    # lane_y_lookup = df_lookup.set_index(['time', 'veh_id'])['Position_Longitudinal'].to_dict()
    # next_lane_y_lookup = df_lookup.set_index(['time', 'veh_id'])['Next_Position_Longitudinal'].to_dict()
    pos_lookup      = df_lookup.set_index(['time', 'veh_id'])[['x_ekf', 'y_ekf']].apply(tuple, axis=1).to_dict()
    next_pos_lookup = df_lookup.set_index(['time', 'veh_id'])[['Next_x_ekf', 'Next_y_ekf']].apply(tuple, axis=1).to_dict()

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
        t = row['time']
        vl = str(row['virtual_leader'])
        neighbour_ids = [n for n in str(row['neighbours']).split(',') if n != vl]
        ttd_m     = 0.0
        ttd_dict_m = {}
        for nid in neighbour_ids:
            try:
                # ly0 = lane_y_lookup[(t, nid)]
                # ly1 = next_lane_y_lookup[(t, nid)]
                # ttd = abs(ly1 - ly0)
                x0, y0 = pos_lookup[(t, nid)]
                x1, y1 = next_pos_lookup[(t, nid)]
                ttd = np.sqrt((x1 - x0)**2 + (y1 - y0)**2)
                ttd_dict_m[nid] = ttd
                ttd_m += ttd
            except KeyError:
                continue
        return ttd_m, ttd_dict_m
    
    # Apply and unpack
    results = subdf.apply(compute_TTD_neighbours, axis=1)
    subdf['TTD_neighbours_m']      = results.apply(lambda x: x[0])
    subdf['TTD_neighbours_m_dict'] = results.apply(lambda x: x[1])  # dict per row
    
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
        'time', 'veh_id', 'virtual_leader', 'neighbours',
        'N_i', 'dx_max', 'dy_max',
        'Density_si', 'Flow_si', 'Speed_si',
        'Density', 'Flow', 'Speed',
        'Volume', 'Area', 'TTT_s', 'TTD_m',
        'dx_t0', 'dx_mid', 'dx_t1',
        'dy_t0', 'dy_mid', 'dy_t1',
        'TTD_ego_m', 'TTD_neighbours_m', 'TTD_neighbours_m_dict', 
        'neighbours_changed', 'virtual_leader_changed', 
        'Position_Lateral', 'Position_Longitudinal',
        'Bike_Lane_ID', 'Centerline_ID'
    ]]

    subdf = subdf.dropna()
    if 'leader_problem' in df.columns:
        subdf = subdf.merge(
            df[['time', 'veh_id', 'virtual_leader', 'leader_problem', 'speed_ekf', 'a_ekf']],
            on=['time', 'veh_id', 'virtual_leader'],
            how='left'
        )
    
    return subdf