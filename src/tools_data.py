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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from scipy.integrate import cumulative_trapezoid
from sklearn.neighbors import KernelDensity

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


def determine_leader_Hoogendoorn(df_in, polarX_min_threshold: float = 5*np.pi/180,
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
        The bicycles trajectories with new columns added:
        'virtual_leader', 'neighbours', 'N_i', 'dx_max', 'dy_max', 'leader_problem'

    """
    df = df_in.copy()
    df[['virtual_leader', 'neighbours', 'dx_max', 'dy_max']] = pd.NA
    df['N_i'] = 0
    df["leader_problem"] = pd.NA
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
            group_df.loc[idx, "virtual_leader"] = group_df.loc[prec_idx, "Vehicle_ID"]
            space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] - group_df.loc[idx, "Polar_X"])
            if prec_idx < idx:
                space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] + 2*np.pi - group_df.loc[idx, "Polar_X"])
            space_hdwy = space_hdwy_polar * 0.5 * (group_df.loc[prec_idx, "Polar_Y"] + group_df.loc[idx, "Polar_Y"])
            df.loc[row['index'], "virtual_leader"] = group_df.loc[idx, "virtual_leader"]
            df.loc[row['index'], "neighbours"] = group_df.loc[idx, "virtual_leader"]
            df.loc[row['index'], "N_i"] = 1
            df.loc[row['index'], "leader_problem"] = 1
            df.loc[row['index'], "dx_max"] = space_hdwy
            group_df.loc[idx, "dx_max"] = space_hdwy
            df.loc[row['index'], "dy_max"] = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
            
    return df


def determine_leader(df_in, polarX_min_threshold: float = 5*np.pi/180, polarX_max_threshold: float = 60*np.pi/180, 
                     polarY_threshold: float = 0.4, max_lane_width: float = 3.75):
    """
    This function determines the most viable leader for each bicycle.

    Parameters
    ----------
    df_in : pd.DataFrame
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
        The bicycles trajectories with new columns added:
        'virtual_leader', 'neighbours', 'N_i', 'dx_max', 'dy_max', 'leader_problem'

    """
    df = df_in.copy()
    df[['virtual_leader', 'neighbours', 'dx_max', 'dy_max']] = pd.NA
    df['N_i'] = 0
    df["leader_problem"] = pd.NA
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
            # if possible_leaders.loc[prec_idx, 'Polar_X_Diff'] > polarX_max_threshold:
            if (not possible_leaders['Condition'].any()) or \
                (possible_leaders.loc[prec_idx, 'Polar_X_Diff'] > polarX_max_threshold):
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
                
            group_df.loc[idx, "virtual_leader"] = group_df.loc[prec_idx, "Vehicle_ID"]
            space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] - group_df.loc[idx, "Polar_X"])
            if prec_idx < idx:
                space_hdwy_polar = (group_df.loc[prec_idx, "Polar_X"] + 2*np.pi - group_df.loc[idx, "Polar_X"])
            space_hdwy = space_hdwy_polar * 0.5 * (group_df.loc[prec_idx, "Polar_Y"] + group_df.loc[idx, "Polar_Y"])
            df.loc[row['index'], "virtual_leader"] = group_df.loc[idx, "virtual_leader"]
            df.loc[row['index'], "neighbours"] = group_df.loc[idx, "virtual_leader"]
            df.loc[row['index'], "N_i"] = 1
            df.loc[row['index'], "leader_problem"] = prob_num
            df.loc[row['index'], "dx_max"] = space_hdwy
            df.loc[row['index'], "dy_max"] = abs(group_df.loc[prec_idx, "Polar_Y"] - group_df.loc[idx, "Polar_Y"])
    return df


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


# #############################################################################
# FUNCTIONS: Solve Integral Equation Iteratively
# #############################################################################
def solve_iterative_grid_adaptive(h, f_vals, A, lam, 
                                  phi0=None, 
                                  max_iter=2000, 
                                  tol=1e-8,
                                  relax_min=0.05,
                                  relax_max=1.0,
                                  relax_factor=0.7,
                                  verbose=True):
    """
    Solve integral equation:
        r1(h) = (A*lam/phi) * exp(-lam*h) * ∫_0^h (f(τ) - r1(τ)) dτ
    s.t.    phi = ∫_0^∞ (f(s) - r1(s)) ds

    Parameters
    ----------
    h : ndarray
        Grid for h (1D, increasing).
    f_vals : ndarray
        Values of f(h) at the grid points.
    A, lam : floats
        Parameters in the equation.
    phi0 : float, optional
        Initial guess for phi. If None, computed from f - r1.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance (on residuals).
    relax_min, relax_max : floats
        Min/max relaxation factors.
    relax_factor : float
        Factor to reduce relaxation when residual increases.
    verbose : bool
        Print convergence messages.

    Returns
    -------
    phi : float
        Normalization constant.
    r1 : ndarray
        Approximated r1(h).
    history : dict
        Iteration history with residuals and relax values.
    """

    # initial guess: exponential form (not scaled by phi yet)
    r1 = A * lam * np.exp(-lam * h)

    # initial phi
    phi = phi0 if phi0 is not None else np.trapezoid(f_vals - r1, h)

    relax = 0.5
    history = {"iter": [], "res_r1": [], "res_phi": [], "relax": []}

    for it in range(max_iter):
        # compute cumulative integral of (f - r1) up to each h
        diff = f_vals - r1
        cum_int = cumulative_trapezoid(diff, h, initial=0)

        # compute updated r1
        r1_new = (A * lam / phi) * np.exp(-lam * h) * cum_int

        # updated phi
        phi_new = np.trapezoid(f_vals - r1_new, h)

        # residuals
        res_r1 = np.max(np.abs(r1_new - r1))
        res_phi = np.abs(phi_new - phi)

        # store history
        history["iter"].append(it)
        history["res_r1"].append(res_r1)
        history["res_phi"].append(res_phi)
        history["relax"].append(relax)

        # check convergence
        if res_r1 < tol and res_phi < tol:
            if verbose:
                print(f"Converged in {it} iterations.")
            return phi_new, r1_new, history

        # relaxation update
        if it > 0 and res_r1 > history["res_r1"][-2]:
            relax = max(relax * relax_factor, relax_min)
        else:
            relax = min(relax / relax_factor, relax_max)

        # relaxed update
        r1 = relax * r1_new + (1 - relax) * r1
        phi = relax * phi_new + (1 - relax) * phi
        
        if verbose and it % 2 == 0:
            print(f"Iteration {it}/{max_iter}: res_phi={res_phi:.2f} and res_r1={res_r1:.2f}")
    
    if verbose:
        print("Did not converge.")
    return phi, r1, history
    

def plot_history(history):
    iters = history["iter"]
    res_r1 = history["res_r1"]
    res_phi = history["res_phi"]
    relax_vals = history["relax"]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))

    # Residual for r1
    axs[0].semilogy(iters, res_r1, marker="o")
    axs[0].set_title("Residual for r1")
    axs[0].set_xlabel("Iteration")
    axs[0].set_ylabel("max |Δr1|")

    # Residual for phi
    axs[1].semilogy(iters, res_phi, marker="o", color="orange")
    axs[1].set_title("Residual for phi")
    axs[1].set_xlabel("Iteration")
    axs[1].set_ylabel("|Δphi|")

    # Relaxation parameter
    axs[2].plot(iters, relax_vals, marker="o", color="green")
    axs[2].set_title("Relaxation parameter")
    axs[2].set_xlabel("Iteration")
    axs[2].set_ylabel("relax")

    plt.tight_layout()
    plt.show()