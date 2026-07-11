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
import pickle
import warnings
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import lmfit as lm
import pandas as pd
import matplotlib.pyplot as plt

from _logger import Logger
from tools_bikez_data import determine_leader, define_neighbourhood
from tools_bikez_data import compute_bfd_pseudo_states
from tools_bfd import aggregate_fd
from tools_fd_calibration import calibrate_fd
from tools_fd_calibration import _branch_split_kappa


# #############################################################################
# CONSTANTS
# #############################################################################
seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

data_root = "C:/Users/ShaimaaElBaklish/OneDrive - ETH Zurich/BikeZ-June-D3/arxiv/"
date = "2025-06-16"
intersection, code = "D3", "E"
all_timeslots = [f"AM{i}" for i in range(1, 7)]
all_timeslots += ['PM2', 'PM3', 'PM4', 'PM5', 'PM6']
XY_2056_Bounds = [(2682700, 2682860), (1247820, 1247960)]
X_2056_offset = XY_2056_Bounds[0][0]
Y_2056_offset = XY_2056_Bounds[1][0]

# Parameters
min_longitudinal_dist = 0.25 # m
max_lookahead_dist = 50.0 # m
bike_width = 1.0 # m
max_lane_width = 3.0 # m

K_max = 1
R_x_m = max_lookahead_dist
R_y_m = bike_width

# #############################################################################
# MAIN: Compute Pseudo-Traffic States
# #############################################################################
override_save = False
pfd_df_all = None
counter = 0
for timeslot in all_timeslots:
    if K_max == 1:
        traj_filename = f"../data/bikez_d3_traj/{date}_{intersection}_{timeslot}_{code}_LF_VisThreshold{max_lookahead_dist}.txt"
        if override_save or not os.path.exists(traj_filename):
            # trajectories after EKF and Lane Coordinate Transformation
            filename = f"trajectories_bikes_{date}_{intersection}_{timeslot}_{code}-1-ekf-lane.csv"
            df = pd.read_csv(data_root + f"{filename}")
            df = df.dropna()
            
            # Extract Leader-Follower Pairs
            df = determine_leader(df, bike_width, min_longitudinal_dist, max_lookahead_dist, max_lane_width)
            df.to_csv(traj_filename, index=False)
        else:
            df = pd.read_csv(traj_filename)
    else:
        traj_filename = f"../data/bikez_d3_traj/{date}_{intersection}_{timeslot}_{code}_N2_Kmax{K_max}_Ry{R_y_m}_Rx{R_x_m}.txt"
        if override_save or not os.path.exists(traj_filename):
            # trajectories after EKF and Lane Coordinate Transformation
            filename = f"trajectories_bikes_{date}_{intersection}_{timeslot}_{code}-1-ekf-lane.csv"
            df = pd.read_csv(data_root + f"{filename}")
            df = df.dropna()
            
            # Extract Leader-Follower Pairs
            df = define_neighbourhood(df, R_x_m, R_y_m, K_max)
            df.to_csv(traj_filename, index=False)
        else:
            df = pd.read_csv(traj_filename)    
    
    # BFD method
    pfd_df = compute_bfd_pseudo_states(
        df, lane_width=2.5, in_bike_lane=True
    )
    pfd_df['timeslot'] = timeslot
    pfd_df['date'] = date
    if pfd_df_all is None:
        pfd_df_all = pfd_df.copy()
    else:
        pfd_df_all = pd.concat((pfd_df_all, pfd_df), ignore_index=True)
    del df, pfd_df
    
    counter += 1
    print(f'Finished {counter}/{len(all_timeslots)} files.')
gc.collect()
# sys.exit(1)

# #############################################################################
# MAIN: Aggregate and Plot FDs
# #############################################################################
unique_bike_lanes = ['S_SB', 'W_WB', 'S_NB', 'W_EB'] # 'N_SB'
bike_lane_width_dict = {
    'S_NB': 3.5, 
    'S_SB': 1.5,
    # 'N_SB': 1.5, 
    'W_EB': 1.5, 
    'W_WB': 1.8, 
}
agg_params_dict = {
    'S_NB': (1, 50, 'plum', 'purple'), 
    'S_SB': (1, 50, 'lightcoral', 'maroon'),
    # 'N_SB': (0.3, 50, 'tab:red'), 
    'W_EB': (1, 50, 'mediumseagreen', 'darkgreen'), 
    'W_WB': (1, 50, 'skyblue', 'midnightblue'), 
}

df = pfd_df_all.copy()
df['Lane_Config'] = df['Bike_Lane_ID']

fig, axs = plt.subplots(1, 2, figsize=(8, 4)) 
for bl in unique_bike_lanes:
    # print()
    # print(f"Bike Lane ID = {bl}")
    bl_pfd_df = df[df['Bike_Lane_ID'] == bl].copy()
    if bl == 'S_NB':
        bl_pfd_df = bl_pfd_df[bl_pfd_df['Position_Longitudinal'] <= bl_pfd_df['Position_Longitudinal'].max() - 3.0]
    # if bl == 'W_EB':
    #     bl_pfd_df = bl_pfd_df[bl_pfd_df['Position_Longitudinal'] <= bl_pfd_df['Position_Longitudinal'].max() - 1]
    lw = bike_lane_width_dict[bl]
    
    bw, min_obs, scol, lcol = agg_params_dict[bl]
    agg_df = aggregate_fd(bl_pfd_df, 400, bw, min_obs)
    
    axs[0].scatter(agg_df['Density_Bin'], agg_df['Flow_mean'], color=scol, alpha=0.5,
                   label=f"{bl} ($lw$ = {lw} m)")
    axs[1].scatter(agg_df['Density_Bin'], agg_df['Speed_mean'], color=scol, alpha=0.5,
                   label=f"{bl} ($lw$ = {lw} m)")

axs[0].set(xlim=[0, 400], xlabel='Density [bic/km/m]',
           ylim=[0, 3000], ylabel='Flow [bic/h/m]')
axs[1].set(xlim=[0, 400], xlabel='Density [bic/km/m]',
           ylim=[0, 25], ylabel='Speed [km/h]')
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, bbox_to_anchor=(0.5, -0.05), loc='lower center', ncol=4, bbox_transform=fig.transFigure)
fig.tight_layout()
fig.savefig("../figures/BikeZ_BFD_D3.pdf", dpi=300, bbox_inches='tight')
fig.savefig("../figures/BikeZ_BFD_D3.png", dpi=300, bbox_inches='tight')
plt.show()



