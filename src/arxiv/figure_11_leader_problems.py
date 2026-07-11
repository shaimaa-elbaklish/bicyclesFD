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
import gc
import sys
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _log_config import create_log_file
create_log_file(logfile = "../logs/CRB_FD_Analysis_Leader.log")
from _log_config import logger, enable_logging_overwrite
enable_logging_overwrite()

from _constants import CRB_Config
from tools_bfd import aggregate_fd

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# for aggregation
DELTA = 0.3
MIN_OBS = 50


# #############################################################################
# METHODS
# #############################################################################
def aggregate_FD(ts_df, max_density=180.0, bin_width=0.3, min_observations=15):
    ts_df['Density_Bin'] = pd.cut(x=ts_df['Density'], bins=np.arange(0, max_density, bin_width))
    agg_df = ts_df.groupby(["Density_Bin"], observed=False).agg({
        "Density": "mean", 
        "Flow": "mean",
        "Speed": "mean",
        "Density_Bin": "count",
        "Leader_Problem": lambda x: x.mode().iloc[0] if not x.mode().empty else None
    })
    agg_df = agg_df.rename(
        columns={"Density_Bin": "Num_Observations"}
    )
    agg_df = agg_df.dropna()
    print(agg_df["Num_Observations"].min(), agg_df["Num_Observations"].max())
    print(agg_df["Num_Observations"].mean(), agg_df["Num_Observations"].median())
    agg_df = agg_df[agg_df["Num_Observations"] >= min_observations]
    return agg_df


# #############################################################################
# MAIN: Figure 1
# #############################################################################
pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V2.txt") 
# LANE WIDTH 2.5 METERS
video_set = CRB_Config.videos[:-3]
pfd_df_2p5 = pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)]
# pfd_df_2p5['Density'] = pfd_df_2p5['Density'] * 2.5
# pfd_df_2p5['Flow'] = pfd_df_2p5['Flow'] * 2.5
grouped = pfd_df_2p5.groupby("Leader_Problem").size().reset_index(name="count")

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].pie(
    grouped["count"],
    labels=grouped["Leader_Problem"],
    autopct="%1.1f%%",
    startangle=90
)
axs[0].set_title("Lane Width = 2.5 m")

# LANE WIDTH 3.75 METERS
video_set = CRB_Config.videos[-3:]
pfd_df_3p75 = pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)]
# pfd_df_3p75['Density'] = pfd_df_3p75['Density'] * 3.75
# pfd_df_3p75['Flow'] = pfd_df_3p75['Flow'] * 3.75
grouped = pfd_df_3p75.groupby("Leader_Problem").size().reset_index(name="count")

axs[1].pie(
    grouped["count"],
    labels=grouped["Leader_Problem"],
    autopct="%1.1f%%",
    startangle=90
)
axs[1].set_title("Lane Width = 3.75 m")
fig.suptitle("Distribution by Leader_Problem", fontweight='bold')
fig.tight_layout()


# #############################################################################
# MAIN: Figure 2
# #############################################################################
agg_df_2p5 = aggregate_FD(pfd_df_2p5, max_density=400.0, 
                          bin_width=DELTA, min_observations=MIN_OBS)
# agg_df_2p5['Density'] = agg_df_2p5['Density'] / 2.5
# agg_df_2p5['Flow'] = agg_df_2p5['Flow'] / 2.5

agg_df_3p75 = aggregate_FD(pfd_df_3p75, max_density=400.0, 
                          bin_width=DELTA, min_observations=MIN_OBS)
# agg_df_3p75['Density'] = agg_df_3p75['Density'] / 3.75
# agg_df_3p75['Flow'] = agg_df_3p75['Flow'] / 3.75

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
tmp_df = agg_df_2p5[agg_df_2p5['Leader_Problem'] == 1]
axs[0].scatter(tmp_df['Density'], tmp_df['Flow'], label='Leader Problem 1 Majority')
tmp_df = agg_df_2p5[agg_df_2p5['Leader_Problem'] == 2]
axs[0].scatter(tmp_df['Density'], tmp_df['Flow'], label='Leader Problem 2 Majority')
axs[0].set_title("Lane Width = 2.5 m")
axs[0].set_xlabel("Density [bic/km/m]")
axs[0].set_ylabel("Flow [bic/h/m]")
axs[0].set_ylim([0, 2000])

tmp_df = agg_df_3p75[agg_df_3p75['Leader_Problem'] == 1]
axs[1].scatter(tmp_df['Density'], tmp_df['Flow'], label='Leader Problem 1 Majority')
tmp_df = agg_df_3p75[agg_df_3p75['Leader_Problem'] == 2]
axs[1].scatter(tmp_df['Density'], tmp_df['Flow'], label='Leader Problem 2 Majority')
axs[1].set_title("Lane Width = 3.75 m")
axs[1].set_xlabel("Density [bic/km/m]")
axs[1].set_ylabel("Flow [bic/h/m]")
axs[1].set_ylim([0, 2000])
axs[1].legend()

fig.suptitle("BFDs by Leader_Problem", fontweight='bold')
fig.tight_layout()

# #############################################################################
# MAIN: Figure 3
# #############################################################################
agg_df_2p5 = aggregate_FD(pfd_df_2p5[pfd_df_2p5['Leader_Problem'] == 1], max_density=180.0, 
                          bin_width=DELTA, min_observations=MIN_OBS)

agg_df_3p75 = aggregate_FD(pfd_df_3p75[pfd_df_3p75['Leader_Problem'] == 1], max_density=180.0, 
                          bin_width=DELTA, min_observations=MIN_OBS)

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].scatter(agg_df_2p5['Density'], agg_df_2p5['Flow'])
axs[0].set_title("Lane Width = 2.5 m")
axs[0].set_xlabel("Density [bic/km/m]")
axs[0].set_ylabel("Flow [bic/h/m]")
axs[0].set_ylim([0, 2000])

axs[1].scatter(agg_df_3p75['Density'], agg_df_3p75['Flow'])
axs[1].set_title("Lane Width = 3.75 m")
axs[1].set_xlabel("Density [bic/km/m]")
axs[1].set_ylabel("Flow [bic/h/m]")
axs[1].set_ylim([0, 2000])

fig.suptitle("BFDs for Leader_Problem 1 only", fontweight='bold')
fig.tight_layout()


# #############################################################################
# MAIN: Figure 4
# #############################################################################
pfd_df_2p5['Sublane_Bin'] = pd.cut(x=pfd_df_2p5['Polar_Y'], 
                                   bins=np.arange(CRB_Config.circle_outer_radius-2.5, CRB_Config.circle_outer_radius+1, 1))
pfd_df_2p5 = pfd_df_2p5.dropna()
grouped = pfd_df_2p5.groupby(by=['Sublane_Bin'])

fig, axs = plt.subplots(1, 2, figsize=(8, 4))

for (sublane,), group_df in grouped:
    group_df['Density'] = group_df['Density'] * 2.5
    group_df['Flow'] = group_df['Flow'] * 2.5
    agg_df = aggregate_FD(group_df[group_df['Leader_Problem'] == 1], 
                          max_density=400.0, bin_width=DELTA*2.5, min_observations=MIN_OBS)
    axs[0].scatter(agg_df['Density'], agg_df['Flow'], label=f"Sublane {sublane}", alpha=0.75)
axs[0].set_title("Lane Width = 2.5 m")
axs[0].set_xlabel("Density [bic/km]")
axs[0].set_ylabel("Flow [bic/h]")
axs[0].set_ylim([0, 4000])
axs[0].legend()

pfd_df_3p75['Sublane_Bin'] = pd.cut(x=pfd_df_3p75['Polar_Y'], 
                                   bins=np.arange(CRB_Config.circle_outer_radius-3.75, CRB_Config.circle_outer_radius+1, 1))
pfd_df_3p75 = pfd_df_3p75.dropna()
grouped = pfd_df_3p75.groupby(by=['Sublane_Bin'])
for (sublane,), group_df in grouped:
    group_df['Density'] = group_df['Density'] * 3.75
    group_df['Flow'] = group_df['Flow'] * 3.75
    agg_df = aggregate_FD(group_df[group_df['Leader_Problem'] == 1], 
                          max_density=400.0, bin_width=DELTA*3.75, min_observations=MIN_OBS)
    axs[1].scatter(agg_df['Density'], agg_df['Flow'], label=f"Sublane {sublane}", alpha=0.75)
axs[1].set_title("Lane Width = 3.75 m")
axs[1].set_xlabel("Density [bic/km]")
axs[1].set_ylabel("Flow [bic/h]")
axs[1].set_ylim([0, 4000])
axs[1].legend()

fig.suptitle("BFDs per sublane with Leader Problem 1 only", fontweight='bold')
fig.tight_layout()
sys.exit(1)

# #############################################################################
# MAIN: Figure 5
# #############################################################################
# calculate longitudinal overlaps
grouped = pfd_df_2p5.groupby(by=['Video', 'Video_Part', 'Global_Time'])
long_overlaps = 0
for (vid, vid_part, t), group_df in grouped:
    group_df['Polar_X_Min'] = group_df['Polar_X'] - 5*np.pi/180
    group_df.loc[group_df['Polar_X_Min'] < 0, 'Polar_X_Min'] += 2*np.pi
    group_df['Polar_X_Max'] = group_df['Polar_X'] + 5*np.pi/180
    group_df.loc[group_df['Polar_X_Max'] > 2*np.pi, 'Polar_X_Max'] -= 2*np.pi
    
    x = group_df["Polar_X"].to_numpy()
    mins = group_df["Polar_X_Min"].to_numpy()
    maxs = group_df["Polar_X_Max"].to_numpy()
    inside = (
        (x[:, None] >= mins[None, :]) &
        (x[:, None] <= maxs[None, :])
    )
    # remove self-count
    np.fill_diagonal(inside, False)
    
    if inside.sum() > 0:
        long_overlaps += 1
        # print(inside.sum(axis=1))
        # print(group_df[['Vehicle_IDs', 'Polar_X', 'Polar_X_Min', 'Polar_X_Max']])
        # sys.exit(1)
total_timesteps = pfd_df_2p5[["Video", "Video_Part", "Global_Time"]].drop_duplicates().shape[0]
    
agg_df_2p5 = aggregate_FD(pfd_df_2p5[pfd_df_2p5['Leader_Problem'] == 1], max_density=180.0, 
                          bin_width=DELTA, min_observations=MIN_OBS)
agg_df_2p5['Density'] = agg_df_2p5['Density'] * (1 + long_overlaps/total_timesteps)
agg_df_2p5['Flow'] = agg_df_2p5['Flow'] * (1 + long_overlaps/total_timesteps)

fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].scatter(agg_df_2p5['Density'], agg_df_2p5['Flow'])
axs[0].set_title(f"Lane Width = 2.5 m, Factor = {long_overlaps/total_timesteps:.3f}")
axs[0].set_xlabel("Density [bic/km/m]")
axs[0].set_ylabel("Flow [bic/h/m]")
axs[0].set_ylim([0, 4000])


# calculate longitudinal overlaps
grouped = pfd_df_3p75.groupby(by=['Video', 'Video_Part', 'Global_Time'])
long_overlaps = 0
for (vid, vid_part, t), group_df in grouped:
    group_df['Polar_X_Min'] = group_df['Polar_X'] - 5*np.pi/180
    group_df.loc[group_df['Polar_X_Min'] < 0, 'Polar_X_Min'] += 2*np.pi
    group_df['Polar_X_Max'] = group_df['Polar_X'] + 5*np.pi/180
    group_df.loc[group_df['Polar_X_Max'] > 2*np.pi, 'Polar_X_Max'] -= 2*np.pi
    
    x = group_df["Polar_X"].to_numpy()
    mins = group_df["Polar_X_Min"].to_numpy()
    maxs = group_df["Polar_X_Max"].to_numpy()
    inside = (
        (x[:, None] >= mins[None, :]) &
        (x[:, None] <= maxs[None, :])
    )
    # remove self-count
    np.fill_diagonal(inside, False)
    
    if inside.sum() > 0:
        long_overlaps += 1
        # print(inside.sum(axis=1))
        # print(group_df[['Vehicle_IDs', 'Polar_X', 'Polar_X_Min', 'Polar_X_Max']])
        # sys.exit(1)
total_timesteps = pfd_df_3p75[["Video", "Video_Part", "Global_Time"]].drop_duplicates().shape[0]
    
agg_df_3p75 = aggregate_FD(pfd_df_3p75[pfd_df_3p75['Leader_Problem'] == 1], max_density=180.0, 
                          bin_width=DELTA, min_observations=MIN_OBS)
agg_df_3p75['Density'] = agg_df_3p75['Density'] * (1 + long_overlaps/total_timesteps)
agg_df_3p75['Flow'] = agg_df_3p75['Flow'] * (1 + long_overlaps/total_timesteps)

axs[1].scatter(agg_df_3p75['Density'], agg_df_3p75['Flow'])
axs[1].set_title(f"Lane Width = 3.75 m, Factor = {long_overlaps/total_timesteps:.3f}")
axs[1].set_xlabel("Density [bic/km/m]")
axs[1].set_ylabel("Flow [bic/h/m]")
axs[1].set_ylim([0, 4000])

fig.suptitle("BFDs for Leader_Problem 1 only + Scaling", fontweight='bold')
fig.tight_layout()
