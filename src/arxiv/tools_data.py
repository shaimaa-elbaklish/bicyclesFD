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
import numpy as np
import pandas as pd

from dataclasses import dataclass

from _constants import CRB_Config


# #############################################################################
# FUNCTIONS: CRB Dataset
# #############################################################################
def compute_lane_coordinates(df: pd.DataFrame, config: dataclass = CRB_Config) -> pd.DataFrame:
    """
    This function computes the lane cooridnates for a given trajectory dataframe.
    The following columns are added to the dataframe:
        - Polar_X_Int: The continual Polar_X [rad], i.e. does not restart every 2*pi.
        - Lane_X: The radial distance to bicycle [m].
        - Lane_Y_Outer: The longitudinal distance [m], based on outer circle radius.
        - Lane_Y: The longitudinal distance [m], based on actual radial distance of bicycle (i.e. Lane_X).
        - Distance_Travelled: The total distance travelled [m], i.e. includes both lateral and longitunal motions.

    Parameters
    ----------
    df : pd.DataFrame
        The bicycles' trajectories (includes polar coordinates).

    Returns
    -------
    df_mod : pd.DataFrame
        The bicycles' trajectories (includes lane coordinates).

    """
    df_mod = None
    unique_bikes = df["Vehicle_ID"].unique()
    for bike_id in unique_bikes:
        bike_df = df[df["Vehicle_ID"] == bike_id].copy()
        if not bike_df["Frame_ID"].is_monotonic_increasing:
            bike_df = bike_df.sort_values(by="Frame_ID", ascending=True)
        bike_df = bike_df.reset_index().drop(columns="index")
        bike_df["Polar_X_diff"] = bike_df["Polar_X"].diff()
        bike_df.loc[bike_df["Polar_X_diff"]<=-1e-03, "Polar_X_diff"] += 2*np.pi
        bike_df.loc[0, "Polar_X_diff"] = bike_df.loc[0, "Polar_X"]
        bike_df["Polar_X_Int"] = bike_df["Polar_X_diff"].cumsum()    
        bike_df["Lane_X"] = bike_df["Polar_Y"]
        bike_df["Lane_Y_Outer"] = bike_df["Polar_X"]*config.circle_outer_radius
        
        bike_df["Cartesian_X_diff"] = bike_df["Cartesian_X"].diff()
        bike_df["Cartesian_Y_diff"] = bike_df["Cartesian_Y"].diff()
        bike_df["Cartesian_diff"] = np.sqrt(bike_df["Cartesian_X_diff"]**2 + bike_df["Cartesian_Y_diff"]**2)
        bike_df["Distance_Travelled"] = bike_df["Cartesian_diff"].cumsum()

        bike_df["Lane_Y"] = bike_df["Polar_X_diff"] * bike_df["Polar_Y"]
        bike_df["Lane_Y"] = bike_df["Lane_Y"].cumsum()
        
        bike_df = bike_df.drop(columns=["Polar_X_diff", "Cartesian_diff",
                                        "Cartesian_X_diff", "Cartesian_Y_diff"])
        if df_mod is None:
            df_mod = bike_df.copy()
        else:
            df_mod = pd.concat((df_mod, bike_df))
    
    df_mod = df_mod.sort_values(by=["Vehicle_ID", "Frame_ID"], ascending=True)
    df_mod = df_mod.reset_index().drop(columns="index")
    return df_mod


def determine_leader(df, polarX_min_threshold: float = 5*np.pi/180, polarX_max_threshold: float = 60*np.pi/180, 
                     polarY_threshold: float = 0.4, max_lane_width: float = 3.75):
    """
    This function determines the most viable leader for each bicycle.

    Parameters
    ----------
    df : pd.DataFrame
        The bicycles trajectories.
    polarX_min_threshold : float, optional
        The minimum threshold for the visibility region. The default is 5*np.pi/180.
    polarX_max_threshold : float, optional
        The maximum threshold for the visibility region.. The default is 60*np.pi/180.
    polarY_threshold : float, optional
        The lateral coincidence region. The default is 0.4.
    max_lane_width : float, optional
        Maximum lane width set for the CRB experiment. The default is 3.75.

    Returns
    -------
    df : TYPE
        The bicycles trajectories with 'Preceding', 'Time_Hdwy', and 'Space_Hdwy' columns added.

    """
    df[["Preceding", "Space_Hdwy", "Time_Hdwy", "Polar_Y_Dist"]] = pd.NA
    df[["Cartesian_Space_Hdwy", "Cartesian_Time_Hdwy"]] = pd.NA
    grouped = df.groupby(by=['Global_Time'])
    for (t,), group_df in grouped:
        if len(group_df) <= 1:
            continue
        group_df = group_df.sort_values(by='Lane_Y_Outer').reset_index()
        group_df["Polar_X_Quad"] = group_df["Polar_X"].apply(lambda x: x if x <= np.pi else x-2*np.pi)
        for idx, row in group_df.iterrows():
            prec_idx = (idx+1)%len(group_df)
            polarY_diff = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
            polarX_diff = abs(group_df.loc[prec_idx, "Polar_X_Quad"] - group_df.loc[idx, "Polar_X_Quad"])
            
            if polarX_diff < polarX_min_threshold:
                prec_idx = (idx+2)%len(group_df)
                polarY_diff = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
                polarX_diff = abs(group_df.loc[prec_idx, "Polar_X_Quad"] - group_df.loc[idx, "Polar_X_Quad"])
                        
            if polarY_diff > polarY_threshold:
                polarX_diff2 = abs(group_df.loc[(prec_idx+1)%len(group_df), "Polar_X_Quad"] - group_df.loc[idx, "Polar_X_Quad"])
                polarY_diff2 = abs(group_df.loc[(prec_idx+1)%len(group_df), "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
                if polarY_diff2 <= polarY_threshold and polarX_diff2 <= polarX_max_threshold:
                    prec_idx = (prec_idx+1)%len(group_df)
                    polarX_diff = polarX_diff2
                    polarY_diff = polarY_diff2
                elif polarX_diff2 <= polarX_max_threshold:
                    dist = polarY_diff/max_lane_width + 2*polarX_diff/np.pi
                    dist2 = polarY_diff2/max_lane_width + 2*polarX_diff2/np.pi
                    if dist2 < dist:
                        prec_idx = (prec_idx+1)%len(group_df)
                        polarX_diff = polarX_diff2
                        polarY_diff = polarY_diff2
            
            group_df.loc[idx, "Preceding"] = group_df.loc[prec_idx, "Vehicle_ID"]
            space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] - group_df.loc[idx, "Polar_X"])
            if prec_idx < idx:
                space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] + 2*np.pi - group_df.loc[idx, "Polar_X"])
            space_hdwy = space_hdwy_polar * 0.5 * (group_df.loc[prec_idx, "Polar_Y"] + group_df.loc[idx, "Polar_Y"])
            cart_space_hdwy = np.sqrt((group_df.loc[prec_idx, "Cartesian_X"] - group_df.loc[idx, "Cartesian_X"])**2 + (group_df.loc[prec_idx, "Cartesian_Y"] - group_df.loc[idx, "Cartesian_Y"])**2)
            time_hdwy = space_hdwy / group_df.loc[idx, "v_Vel"]
            df.loc[row['index'], "Preceding"] = group_df.loc[idx, "Preceding"]
            df.loc[row['index'], "Space_Hdwy"] = space_hdwy
            df.loc[row['index'], "Cartesian_Space_Hdwy"] = cart_space_hdwy
            df.loc[row['index'], "Time_Hdwy"] = time_hdwy
            df.loc[row['index'], "Cartesian_Time_Hdwy"] = cart_space_hdwy / group_df.loc[idx, "v_Vel"]
            df.loc[row['index'], "Polar_Y_Dist"] = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
    return df


def determine_leader_Hoogendoorn(df, polarX_min_threshold: float = 5*np.pi/180,
                     polarY_threshold: float = 0.4):
    """
    This function determines the most viable leader for each bicycle.

    Parameters
    ----------
    df : pd.DataFrame
        The bicycles trajectories.
    polarX_min_threshold : float, optional
        The minimum threshold for the visibility region. The default is 5*np.pi/180.
    polarY_threshold : float, optional
        The lateral coincidence region. The default is 0.4.

    Returns
    -------
    df : TYPE
        The bicycles trajectories with 'Preceding', 'Time_Hdwy', and 'Space_Hdwy' columns added.

    """
    df[["Preceding", "Space_Hdwy", "Time_Hdwy", "Polar_Y_Dist"]] = pd.NA
    df[["Cartesian_Space_Hdwy", "Cartesian_Time_Hdwy"]] = pd.NA
    grouped = df.groupby(by=['Global_Time'])
    for (t,), group_df in grouped:
        if len(group_df) <= 1:
            continue
        group_df = group_df.sort_values(by='Lane_Y_Outer', ascending=True).reset_index()
        group_df["Polar_X_Quad"] = group_df["Polar_X"].apply(lambda x: x if x <= np.pi else x-2*np.pi)
        for idx, row in group_df.iterrows():
            possible_leaders = pd.concat((group_df.iloc[idx:], group_df.iloc[:idx]), ignore_index=False)
            possible_leaders = possible_leaders[group_df['Vehicle_ID'] != row['Vehicle_ID']]
            possible_leaders['Polar_Y_Diff'] = (possible_leaders['Polar_Y'] - row['Polar_Y']).abs()
            possible_leaders['Polar_X_Diff'] = possible_leaders['Polar_X'] - row['Polar_X']
            possible_leaders['Polar_X_Diff'] = possible_leaders['Polar_X_Diff'].apply(lambda x: 2*np.pi+x if x <= 0 else x)
            possible_leaders['Condition'] = (possible_leaders['Polar_Y_Diff'] <= polarY_threshold) & \
                (possible_leaders['Polar_X_Diff'] >= polarX_min_threshold)
            prec_idx = possible_leaders['Condition'].idxmax()
            group_df.loc[idx, "Preceding"] = group_df.loc[prec_idx, "Vehicle_ID"]
            space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] - group_df.loc[idx, "Polar_X"])
            if prec_idx < idx:
                space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] + 2*np.pi - group_df.loc[idx, "Polar_X"])
            space_hdwy = space_hdwy_polar * 0.5 * (group_df.loc[prec_idx, "Polar_Y"] + group_df.loc[idx, "Polar_Y"])
            time_hdwy = space_hdwy / group_df.loc[idx, "v_Vel"]
            cart_space_hdwy = np.sqrt((group_df.loc[prec_idx, "Cartesian_X"] - group_df.loc[idx, "Cartesian_X"])**2 + (group_df.loc[prec_idx, "Cartesian_Y"] - group_df.loc[idx, "Cartesian_Y"])**2)
            df.loc[row['index'], "Preceding"] = group_df.loc[idx, "Preceding"]
            df.loc[row['index'], "Space_Hdwy"] = space_hdwy
            df.loc[row['index'], "Time_Hdwy"] = time_hdwy
            group_df.loc[idx, "Space_Hdwy"] = space_hdwy
            df.loc[row['index'], "Cartesian_Space_Hdwy"] = cart_space_hdwy
            df.loc[row['index'], "Cartesian_Time_Hdwy"] = cart_space_hdwy / group_df.loc[idx, "v_Vel"]
            df.loc[row['index'], "Polar_Y_Dist"] = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
            
    return df


def determine_leader_V2(df, polarX_min_threshold: float = 5*np.pi/180, polarX_max_threshold: float = 60*np.pi/180, 
                     polarY_threshold: float = 0.4, max_lane_width: float = 3.75):
    """
    This function determines the most viable leader for each bicycle.

    Parameters
    ----------
    df : pd.DataFrame
        The bicycles trajectories.
    polarX_min_threshold : float, optional
        The minimum threshold for the visibility region. The default is 5*np.pi/180.
    polarX_max_threshold : float, optional
        The maximum threshold for the visibility region.. The default is 60*np.pi/180.
    polarY_threshold : float, optional
        The lateral coincidence region. The default is 0.4.
    max_lane_width : float, optional
        Maximum lane width set for the CRB experiment. The default is 3.75.

    Returns
    -------
    df : TYPE
        The bicycles trajectories with 'Preceding', 'Time_Hdwy', and 'Space_Hdwy' columns added.

    """
    df[["Preceding", "Space_Hdwy", "Time_Hdwy", "Polar_Y_Dist"]] = pd.NA
    df[["Cartesian_Space_Hdwy", "Cartesian_Time_Hdwy"]] = pd.NA
    df["Leader_Problem"] = pd.NA
    grouped = df.groupby(by=['Global_Time'])
    for (t,), group_df in grouped:
        if len(group_df) <= 1:
            continue
        group_df = group_df.sort_values(by='Lane_Y_Outer', ascending=True).reset_index()
        group_df["Polar_X_Quad"] = group_df["Polar_X"].apply(lambda x: x if x <= np.pi else x-2*np.pi)
        for idx, row in group_df.iterrows():
            possible_leaders = pd.concat((group_df.iloc[idx:], group_df.iloc[:idx]), ignore_index=False)
            possible_leaders = possible_leaders[group_df['Vehicle_ID'] != row['Vehicle_ID']]
            possible_leaders['Polar_Y_Diff'] = (possible_leaders['Polar_Y'] - row['Polar_Y']).abs()
            possible_leaders['Polar_X_Diff'] = possible_leaders['Polar_X'] - row['Polar_X']
            possible_leaders['Polar_X_Diff'] = possible_leaders['Polar_X_Diff'].apply(lambda x: 2*np.pi+x if x <= 0 else x)
            # Problem (1)
            possible_leaders['Condition'] = (possible_leaders['Polar_Y_Diff'] <= polarY_threshold) & \
                (possible_leaders['Polar_X_Diff'] >= polarX_min_threshold)
            prec_idx = possible_leaders['Condition'].idxmax()
            prob_num = 1
            if possible_leaders.loc[prec_idx, 'Polar_X_Diff'] > polarX_max_threshold:
                # Go to problem (2)
                if not possible_leaders['Condition'].any():
                    prob_num = 22 # Failure Mode B: No Lateral Match
                else:
                    prob_num = 21 # Failure Mode A: Angular Cap
                possible_leaders['Combined_Dist'] = possible_leaders['Polar_Y_Diff']/max_lane_width + \
                                                    2*possible_leaders['Polar_X_Diff']/np.pi + \
                                                    1000*(possible_leaders['Polar_X_Diff'] <= polarX_min_threshold)
                prec_idx = possible_leaders['Combined_Dist'].idxmin()
                # prob_num = 2
                
            group_df.loc[idx, "Preceding"] = group_df.loc[prec_idx, "Vehicle_ID"]
            space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] - group_df.loc[idx, "Polar_X"])
            if prec_idx < idx:
                space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] + 2*np.pi - group_df.loc[idx, "Polar_X"])
            space_hdwy = space_hdwy_polar * 0.5 * (group_df.loc[prec_idx, "Polar_Y"] + group_df.loc[idx, "Polar_Y"])
            time_hdwy = space_hdwy / group_df.loc[idx, "v_Vel"]
            cart_space_hdwy = np.sqrt((group_df.loc[prec_idx, "Cartesian_X"] - group_df.loc[idx, "Cartesian_X"])**2 + (group_df.loc[prec_idx, "Cartesian_Y"] - group_df.loc[idx, "Cartesian_Y"])**2)
            df.loc[row['index'], "Preceding"] = group_df.loc[idx, "Preceding"]
            df.loc[row['index'], "Leader_Problem"] = prob_num
            df.loc[row['index'], "Space_Hdwy"] = space_hdwy
            df.loc[row['index'], "Time_Hdwy"] = time_hdwy
            group_df.loc[idx, "Space_Hdwy"] = space_hdwy
            df.loc[row['index'], "Cartesian_Space_Hdwy"] = cart_space_hdwy
            df.loc[row['index'], "Cartesian_Time_Hdwy"] = cart_space_hdwy / group_df.loc[idx, "v_Vel"]
            df.loc[row['index'], "Polar_Y_Dist"] = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
            
    return df


def determine_leader_V3(
    df,
    # --- Longitudinal leader thresholds (unchanged from V2) ---
    polarX_min_threshold: float = 5 * np.pi / 180,
    polarX_max_threshold: float = 60 * np.pi / 180,
    polarY_threshold: float = 0.4,
    # --- Lateral partner thresholds (new) ---
    lateral_polarX_window_fwd: float = 10 * np.pi / 180,  # assymmetric, ahead of ego
    lateral_polarX_window_bwd: float = 5 * np.pi / 180,   # assymmetric, behind ego
    # --- Physical constants ---
    w_b: float = 0.8,           # cyclist handlebar width [m]
    outer_radius: float = 15.1, # outer wall radius [m]
    max_lane_width: float = 3.75,
):
    """
    Determines the most viable longitudinal leader AND lateral partners
    (inner/outer) for each bicycle, then computes an effective lateral width
    from the lateral partners (with wall fallbacks).

    Parameters
    ----------
    df : pd.DataFrame
        Bicycle trajectories. Must contain:
        'Global_Time', 'Vehicle_ID', 'Polar_X', 'Polar_Y',
        'Cartesian_X', 'Cartesian_Y', 'v_Vel'.

    polarX_min_threshold : float
        Minimum angular separation for a valid longitudinal leader [rad].
        Default: 5 deg. Prevents pairing with cyclists at the same position.

    polarX_max_threshold : float
        Maximum angular separation for problem (1) longitudinal leader [rad].
        Default: 60 deg. Defines the forward visibility cone.

    polarY_threshold : float
        Maximum lateral (radial) distance for problem (1) leader [m].
        Default: 0.4 m (= w_b / 2).

    lateral_polarX_window : float
        Half-width of the symmetric angular window for lateral partner search [rad].
        Cyclists within ± this angle are considered lateral neighbors.
        Default: 30 deg. Deliberately separate from polarX_max_threshold so
        longitudinal and lateral searches can be tuned independently.

    w_b : float
        Cyclist handlebar width [m]. Added to effective width to account for
        physical body extent. Default: 0.8 m.

    outer_radius : float
        Outer wall radius of the circular track [m]. Default: 15.0 m.

    max_lane_width : float
        Maximum lane width for problem (2) normalization [m]. Default: 3.75 m.

    Returns
    -------
    df : pd.DataFrame
        Input dataframe with the following columns added:
        Longitudinal leader:
          'Preceding'          — Vehicle_ID of the longitudinal leader
          'Leader_Problem'     — 1 if problem (1) was feasible, 2 otherwise
          'Space_Hdwy'         — longitudinal space headway [m]
          'Time_Hdwy'          — longitudinal time headway [s]
          'Cartesian_Space_Hdwy' — Euclidean space headway [m]
          'Cartesian_Time_Hdwy'  — Euclidean time headway [s]
          'Polar_Y_Dist'       — lateral distance to longitudinal leader [m]
        Lateral partners:
          'Lateral_Inner_ID'   — Vehicle_ID of nearest inner lateral partner
          'Lateral_Outer_ID'   — Vehicle_ID of nearest outer lateral partner
          'Delta_Y_Inner'      — half-gap to inner partner (or wall) [m]
          'Delta_Y_Outer'      — half-gap to outer partner (or wall) [m]
          'Effective_Width'    — Delta_Y_Inner + Delta_Y_Outer + w_b [m]

    Notes
    -----
    Lateral partner search
    ~~~~~~~~~~~~~~~~~~~~~~
    For each ego cyclist i, candidates are all other cyclists whose absolute
    angular separation |Polar_X_diff| <= lateral_polarX_window (symmetric,
    so both ahead and behind are included). The nearest cyclist with
    Polar_Y < ego defines the inner partner; the nearest with Polar_Y > ego
    defines the outer partner.

    Wall fallbacks
    ~~~~~~~~~~~~~~
    If no inner partner exists within the window, the inner half-gap is set
    to the ego's distance to the inner wall:
        delta_y_inner = Polar_Y_ego - (outer_radius - max_lane_width)
    If no outer partner exists, the outer half-gap is set to:
        delta_y_outer = outer_radius - Polar_Y_ego
    In both cases the full gap is used (not halved) because one boundary is
    a hard wall rather than a shared midpoint.
    """

    inner_radius = outer_radius - max_lane_width

    # Initialise output columns
    df[["Preceding", "Space_Hdwy", "Time_Hdwy", "Polar_Y_Dist"]] = pd.NA
    df[["Cartesian_Space_Hdwy", "Cartesian_Time_Hdwy"]] = pd.NA
    df["Leader_Problem"] = pd.NA
    df[["Lateral_Inner_ID", "Lateral_Outer_ID"]] = pd.NA
    df[["Delta_Y_Inner", "Delta_Y_Outer", "Effective_Width"]] = pd.NA

    grouped = df.groupby("Global_Time")

    for t, group_df in grouped:
        if len(group_df) <= 1:
            continue

        group_df = (
            group_df
            .sort_values("Lane_Y_Outer", ascending=True)
            .reset_index()          # preserves original df index in column 'index'
        )

        # Wrap Polar_X into [-pi, pi] quadrant for signed arithmetic
        group_df["Polar_X_Quad"] = group_df["Polar_X"].apply(
            lambda x: x if x <= np.pi else x - 2 * np.pi
        )

        for idx, row in group_df.iterrows():

            others = group_df[group_df["Vehicle_ID"] != row["Vehicle_ID"]].copy()

            # ------------------------------------------------------------------
            # Angular differences (always positive for longitudinal, signed for
            # lateral)
            # ------------------------------------------------------------------
            others["Polar_X_Diff"] = others["Polar_X"] - row["Polar_X"]
            # Forward-only: wrap negatives to positive (longitudinal leader)
            others["Polar_X_Diff_Fwd"] = others["Polar_X_Diff"].apply(
                lambda x: 2 * np.pi + x if x <= 0 else x
            )
            # Symmetric: absolute value (lateral partner)
            others["Polar_X_Diff_Abs"] = others["Polar_X_Diff_Fwd"].apply(
                lambda x: 2 * np.pi - x if x > np.pi else x
            )

            others["Polar_Y_Diff"] = (others["Polar_Y"] - row["Polar_Y"]).abs()

            # ==================================================================
            # LONGITUDINAL LEADER  (problems 1 & 2 — unchanged logic from V2)
            # ==================================================================
            # Problem (1): laterally coincident leader within visibility cone
            cond_p1 = (
                (others["Polar_Y_Diff"] <= polarY_threshold) &
                (others["Polar_X_Diff_Fwd"] >= polarX_min_threshold)
            )
            others["Condition_P1"] = cond_p1

            prec_idx = others["Condition_P1"].idxmax()
            prob_num = 1

            if others.loc[prec_idx, "Polar_X_Diff_Fwd"] > polarX_max_threshold:
                # Problem (2): relax lateral constraint, minimise combined distance
                others["Combined_Dist"] = (
                    others["Polar_Y_Diff"] / max_lane_width
                    + 2 * others["Polar_X_Diff_Fwd"] / np.pi
                    + 1000 * (others["Polar_X_Diff_Fwd"] <= polarX_min_threshold)
                )
                prec_idx = others["Combined_Dist"].idxmin()
                prob_num = 2

            # Write longitudinal leader results
            orig_idx = row["index"]
            df.loc[orig_idx, "Preceding"]           = others.loc[prec_idx, "Vehicle_ID"]
            df.loc[orig_idx, "Leader_Problem"]       = prob_num

            space_hdwy_polar = others.loc[prec_idx, "Polar_X_Diff_Fwd"]
            space_hdwy = space_hdwy_polar * 0.5 * (
                others.loc[prec_idx, "Polar_Y"] + row["Polar_Y"]
            )
            time_hdwy  = space_hdwy / row["v_Vel"] if row["v_Vel"] > 0 else np.nan
            cart_space_hdwy = np.sqrt(
                (others.loc[prec_idx, "Cartesian_X"] - row["Cartesian_X"]) ** 2
                + (others.loc[prec_idx, "Cartesian_Y"] - row["Cartesian_Y"]) ** 2
            )

            df.loc[orig_idx, "Space_Hdwy"]           = space_hdwy
            df.loc[orig_idx, "Time_Hdwy"]            = time_hdwy
            df.loc[orig_idx, "Cartesian_Space_Hdwy"] = cart_space_hdwy
            df.loc[orig_idx, "Cartesian_Time_Hdwy"]  = cart_space_hdwy / row["v_Vel"] if row["v_Vel"] > 0 else np.nan
            df.loc[orig_idx, "Polar_Y_Dist"]         = others.loc[prec_idx, "Polar_Y_Diff"]

            # # ==================================================================
            # # LATERAL PARTNERS  (new — symmetric angular window)
            # # ==================================================================
            # lat_candidates = others[
            #     others["Polar_X_Diff_Abs"] <= lateral_polarX_window
            # ].copy()

            # # --- Inner partner (Polar_Y < ego, i.e. closer to circle centre) ---
            # inner_cands = lat_candidates[lat_candidates["Polar_Y"] < row["Polar_Y"]]
            # if len(inner_cands) > 0:
            #     inner_idx = inner_cands["Polar_Y_Diff"].idxmin()
            #     delta_y_inner = inner_cands.loc[inner_idx, "Polar_Y_Diff"] / 2.0
            #     df.loc[orig_idx, "Lateral_Inner_ID"] = inner_cands.loc[inner_idx, "Vehicle_ID"]
            # else:
            #     # Fallback: distance to inner wall (full gap, no halving)
            #     delta_y_inner = row["Polar_Y"] - inner_radius
            #     df.loc[orig_idx, "Lateral_Inner_ID"] = pd.NA

            # # --- Outer partner (Polar_Y > ego, i.e. closer to outer wall) ---
            # outer_cands = lat_candidates[lat_candidates["Polar_Y"] > row["Polar_Y"]]
            # if len(outer_cands) > 0:
            #     outer_idx = outer_cands["Polar_Y_Diff"].idxmin()
            #     delta_y_outer = outer_cands.loc[outer_idx, "Polar_Y_Diff"] / 2.0
            #     df.loc[orig_idx, "Lateral_Outer_ID"] = outer_cands.loc[outer_idx, "Vehicle_ID"]
            # else:
            #     # Fallback: distance to outer wall (full gap, no halving)
            #     delta_y_outer = outer_radius - row["Polar_Y"]
            #     df.loc[orig_idx, "Lateral_Outer_ID"] = pd.NA

            # # Clamp to non-negative (cyclists very slightly outside track bounds)
            # delta_y_inner = max(delta_y_inner, 0.0)
            # delta_y_outer = max(delta_y_outer, 0.0)

            # df.loc[orig_idx, "Delta_Y_Inner"]    = delta_y_inner
            # df.loc[orig_idx, "Delta_Y_Outer"]    = delta_y_outer
            # df.loc[orig_idx, "Effective_Width"]  = delta_y_inner + delta_y_outer + w_b
            
            # ==================================================================
            # LATERAL PARTNERS
            # ==================================================================
            # Exclude longitudinal leader from lateral candidates
            prec_id = others.loc[prec_idx, "Vehicle_ID"]
            lat_pool = others[others["Vehicle_ID"] != prec_id].copy()
            
            for side in ("inner", "outer"):
                # Correct-side filter: inner = Polar_Y < ego, outer = Polar_Y > ego
                if side == "inner":
                    side_pool = lat_pool[lat_pool["Polar_Y"] <= row["Polar_Y"]]
                else:
                    side_pool = lat_pool[lat_pool["Polar_Y"] > row["Polar_Y"]]
            
                partner_id = pd.NA
                delta_y    = None
            
                # --- Step 1: Forward search ---
                fwd = side_pool[side_pool["Polar_X_Diff_Fwd"] <= lateral_polarX_window_fwd]
                if len(fwd) > 0:
                    best       = fwd.loc[fwd["Polar_X_Diff_Fwd"].idxmin()]
                    partner_id = best["Vehicle_ID"]
                    delta_y    = best["Polar_Y_Diff"] / 2.0
            
                # --- Step 2: Backward search (fallback) ---
                if partner_id is pd.NA:
                    bwd = side_pool[
                        (side_pool["Polar_X_Diff_Fwd"]  > lateral_polarX_window_fwd) &
                        (side_pool["Polar_X_Diff_Abs"] <= lateral_polarX_window_bwd)
                    ]
                    if len(bwd) > 0:
                        best       = bwd.loc[bwd["Polar_X_Diff_Abs"].idxmin()]
                        partner_id = best["Vehicle_ID"]
                        delta_y    = best["Polar_Y_Diff"] / 2.0
            
                # --- Step 3: Wall fallback ---
                if partner_id is pd.NA:
                    if side == "inner":
                        delta_y = row["Polar_Y"] - inner_radius
                    else:
                        delta_y = outer_radius - row["Polar_Y"]
            
                # # Clamp to non-negative (cyclists very slightly outside track bounds)
                # delta_y = max(delta_y, 0.0)
            
                # Write results
                if side == "inner":
                    df.loc[orig_idx, "Lateral_Inner_ID"] = partner_id
                    df.loc[orig_idx, "Delta_Y_Inner"]    = delta_y
                else:
                    df.loc[orig_idx, "Lateral_Outer_ID"] = partner_id
                    df.loc[orig_idx, "Delta_Y_Outer"]    = delta_y
            
            df.loc[orig_idx, "Effective_Width"] = (
                max(0, df.loc[orig_idx, "Delta_Y_Inner"])
                + max(0, df.loc[orig_idx, "Delta_Y_Outer"])
                + w_b
            )

    return df