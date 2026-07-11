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
warnings.simplefilter('ignore', RuntimeWarning) # Ignore all RuntimeWarnings
warnings.simplefilter('ignore', UserWarning) # Ignore all UserWarning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from outliers import smirnov_grubbs as grubbs

# CONSTANT for BFD
USE_HEADWAY_HOOGENDOORN = False
from _log_config import create_log_file
if USE_HEADWAY_HOOGENDOORN:
    create_log_file(logfile = "../logs/CRB_FD_Analysis_Hoogendoorn.log")
else:
    create_log_file(logfile = "../logs/CRB_FD_Analysis.log")
from _log_config import logger, enable_logging_overwrite
enable_logging_overwrite()

from _constants import CRB_Config
from tools_data import compute_lane_coordinates
from tools_data import determine_leader, determine_leader_V2, determine_leader_Hoogendoorn
from tools_bfd import compute_pseudo_states_pfd_N2
from tools_bfd import aggregate_fd

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()
COMPUTE_PSEUDO_STATES = True

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# for aggregation
DELTA = 0.3
MIN_OBS = 50

# #############################################################################
# MAIN: Computing PFD Pseudo-States by Video
# #############################################################################
if COMPUTE_PSEUDO_STATES:
    pfd_df_all_X = None
    for video in CRB_Config.videos:
        print(f"... Processing video {video}.")
        counter = 0
        for part in CRB_Config.video_parts_X[video]:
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
            
            if USE_HEADWAY_HOOGENDOORN:
                df = determine_leader_Hoogendoorn(df)
            else:
                df = determine_leader_V2(df)
            pfd_df = compute_pseudo_states_pfd_N2(df, CRB_Config.video_lane_widths[video], config=CRB_Config)
            pfd_df["Density"] = pfd_df["Density"]/CRB_Config.video_lane_widths[video]
            pfd_df["Flow"] = pfd_df["Flow"]/CRB_Config.video_lane_widths[video]
            pfd_df["Video"] = video
            pfd_df["Video_Part"] = part
            
            # ── NEW: classify acceleration state ─────────────────────────────
            TOL = 0.1  # m/s^2, consistent with Analysis 2
            pfd_df['Accel_State'] = 'neutral'
            pfd_df.loc[pfd_df['v_Accel'] >  TOL, 'Accel_State'] = 'accel'
            pfd_df.loc[pfd_df['v_Accel'] < -TOL, 'Accel_State'] = 'decel'
            # ── END NEW ───────────────────────────────────────────────────────
            
            if pfd_df_all_X is None:
                pfd_df_all_X = pfd_df.copy()
            else:
                pfd_df_all_X = pd.concat((pfd_df_all_X, pfd_df))
            
            del pfd_df
            counter += 1
            print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
    gc.collect()    
    
    if USE_HEADWAY_HOOGENDOORN:
        pfd_df_all_X.to_csv("../data/CRB_PseudoTrafficStates_Hoogendoorn_ALLVideos_V2.txt", index=False)
    else:
        pfd_df_all_X.to_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V2.txt", index=False) 
else:
    if USE_HEADWAY_HOOGENDOORN:
        pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_Hoogendoorn_ALLVideos_V2.txt")
    else:
        pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V2.txt") 
sys.exit(1)

# #############################################################################
# MAIN: PFD Analysis by Videos with SAME lane width
# #############################################################################
logger.info("... NOW, PROCESSING ALL VIDEOS WITH LANE WIDTH = 2.5 METERS")
video_set = CRB_Config.videos[:-3]
# Estimate Jam Denisty
if USE_HEADWAY_HOOGENDOORN:
    jam_density_est = None
else:
    tmp_df = pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)]
    tmp_df['v_Vel'] = tmp_df['Space_Hdwy'] / tmp_df['Time_Hdwy']
    tmp_df = tmp_df[tmp_df['v_Vel'].abs() <= 0.1]
    jam_density_est = 1000/tmp_df['Space_Hdwy'].median() / 2.5

logger.info("BFD (i.e. Proposed Method)")
_, fig = aggregate_fd(pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)], 
                      max_density=200, bin_width=DELTA, min_observations=MIN_OBS, 
                      FD_form="ExpFD", loss_fn="HuberLoss", 
                      show_pseudo_states=False, log_results=True)
if USE_HEADWAY_HOOGENDOORN:
    fig.savefig("../figures/BFD_Hoogendoorn_ExpFD_LaneWidth_2p5.pdf", dpi=300, bbox_inches='tight')
else:
    fig.savefig("../figures/BFD_ExpFD_LaneWidth_2p5.pdf", dpi=300, bbox_inches='tight')
fig.suptitle("[BFD] Videos with Lane Width = 2.5 m - Exponential FD")
fig.tight_layout()
# plt.close(fig)
_, fig1 = aggregate_fd(pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)], 
                      max_density=200, bin_width=DELTA, min_observations=MIN_OBS, 
                      FD_form="WuFD", loss_fn="HuberLoss", 
                      show_pseudo_states=False, log_results=True,
                      jam_density=jam_density_est, k_cong_ratio=0.85)
if USE_HEADWAY_HOOGENDOORN:
    fig1.savefig("../figures/BFD_Hoogendoorn_WuFD_LaneWidth_2p5.pdf", dpi=300, bbox_inches='tight')
else:
    fig1.savefig("../figures/BFD_WuFD_LaneWidth_2p5.pdf", dpi=300, bbox_inches='tight')
fig1.suptitle("[BFD] Videos with Lane Width = 2.5 m - Wu's FD")
fig1.tight_layout()
fig1.savefig("../figures/BFD_WuFD_LaneWidth_2p5.png", dpi=300, bbox_inches='tight')
# plt.close(fig)



logger.info("... NOW, PROCESSING ALL VIDEOS WITH LANE WIDTH = 3.75 METERS")
video_set = CRB_Config.videos[-3:]
# Estimate Jam Density
if USE_HEADWAY_HOOGENDOORN:
    jam_density_est = None
else:
    tmp_df = pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)]
    tmp_df['v_Vel'] = tmp_df['Space_Hdwy'] / tmp_df['Time_Hdwy']
    tmp_df = tmp_df[tmp_df['v_Vel'].abs() <= 0.1]
    jam_density_est = 1000/tmp_df['Space_Hdwy'].median() / 3.75

logger.info("BFD (i.e. Proposed Method)")
_, fig = aggregate_fd(pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)], 
                      max_density=200, bin_width=DELTA, min_observations=MIN_OBS, 
                      FD_form="ExpFD", loss_fn="HuberLoss", 
                      show_pseudo_states=False, log_results=True)
if USE_HEADWAY_HOOGENDOORN:
    fig.savefig("../figures/BFD_Hoogendoorn_ExpFD_LaneWidth_3p75.pdf", dpi=300, bbox_inches='tight')
else:
    fig.savefig("../figures/BFD_ExpFD_LaneWidth_3p75.pdf", dpi=300, bbox_inches='tight')
fig.suptitle("[BFD] Videos with Lane Width = 3.75 m - Exponential FD")
fig.tight_layout()
# plt.close(fig)
_, fig2 = aggregate_fd(pfd_df_all_X[pfd_df_all_X['Video'].isin(video_set)], 
                      max_density=500, bin_width=DELTA, min_observations=MIN_OBS, 
                      FD_form="WuFD", loss_fn="HuberLoss", 
                      show_pseudo_states=False, log_results=True, 
                      jam_density=jam_density_est, k_cong_ratio=0.85)
if USE_HEADWAY_HOOGENDOORN:
    fig2.savefig("../figures/BFD_Hoogendoorn_WuFD_LaneWidth_3p75.pdf", dpi=300, bbox_inches='tight')
else:
    fig2.savefig("../figures/BFD_WuFD_LaneWidth_3p75.pdf", dpi=300, bbox_inches='tight')
fig2.suptitle("[BFD] Videos with Lane Width = 3.75 m - Wu's FD")
fig2.tight_layout()
fig2.savefig("../figures/BFD_WuFD_LaneWidth_3p75.png", dpi=300, bbox_inches='tight')
# plt.close(fig)



# #############################################################################
# MAIN: Combined Figure
# #############################################################################
fig3, newaxs = plt.subplots(2, 2, figsize=(8, 8), sharex=True)

axs = fig1.get_axes()
line_free_pfd = axs[0].lines[0].get_xydata()
line_cong_pfd = axs[0].lines[1].get_xydata()
scatter_pfd = axs[0].collections[0].get_offsets()
newaxs[0, 0].scatter(scatter_pfd[:, 0], scatter_pfd[:, 1], color='tab:blue', alpha=0.75, label="Aggregated")
newaxs[0, 0].plot(line_free_pfd[:, 0], line_free_pfd[:, 1], color="blue", linestyle="dashed", linewidth=2, label="Free-Flow FD")
newaxs[0, 0].plot(line_cong_pfd[:, 0], line_cong_pfd[:, 1], color="red", linestyle="dashed", linewidth=2, label="Congested FD")
newaxs[0, 0].set_title('2.5-m Lane Width', fontweight='bold')

line_free_pfd = axs[1].lines[0].get_xydata()
line_cong_pfd = axs[1].lines[1].get_xydata()
scatter_pfd = axs[1].collections[0].get_offsets()
newaxs[1, 0].scatter(scatter_pfd[:, 0], scatter_pfd[:, 1], color='tab:blue', alpha=0.75, label="Aggregated")
newaxs[1, 0].plot(line_free_pfd[:, 0], line_free_pfd[:, 1], color="blue", linestyle="dashed", linewidth=2, label="Free-Flow FD")
newaxs[1, 0].plot(line_cong_pfd[:, 0], line_cong_pfd[:, 1], color="red", linestyle="dashed", linewidth=2, label="Congested FD")


axs = fig2.get_axes()
line_free_pfd = axs[0].lines[0].get_xydata()
line_cong_pfd = axs[0].lines[1].get_xydata()
scatter_pfd = axs[0].collections[0].get_offsets()
newaxs[0, 1].scatter(scatter_pfd[:, 0], scatter_pfd[:, 1], color='tab:blue', alpha=0.75, label="Aggregated")
newaxs[0, 1].plot(line_free_pfd[:, 0], line_free_pfd[:, 1], color="blue", linestyle="dashed", linewidth=2, label="Free-Flow FD")
newaxs[0, 1].plot(line_cong_pfd[:, 0], line_cong_pfd[:, 1], color="red", linestyle="dashed", linewidth=2, label="Congested FD")
newaxs[0, 1].set_title('3.75-m Lane Width', fontweight='bold')

line_free_pfd = axs[1].lines[0].get_xydata()
line_cong_pfd = axs[1].lines[1].get_xydata()
scatter_pfd = axs[1].collections[0].get_offsets()
newaxs[1, 1].scatter(scatter_pfd[:, 0], scatter_pfd[:, 1], color='tab:blue', alpha=0.75, label="Aggregated")
newaxs[1, 1].plot(line_free_pfd[:, 0], line_free_pfd[:, 1], color="blue", linestyle="dashed", linewidth=2, label="Free-Flow FD")
newaxs[1, 1].plot(line_cong_pfd[:, 0], line_cong_pfd[:, 1], color="red", linestyle="dashed", linewidth=2, label="Congested FD")

newaxs[0, 0].set(xlim=[0, 200], ylim=[0, 2000], xlabel="Density [bic/km/m]", ylabel="Flow [bic/h/m]")
newaxs[0, 1].set(xlim=[0, 200], ylim=[0, 2000], xlabel="Density [bic/km/m]", ylabel="Flow [bic/h/m]")

newaxs[1, 0].set(xlim=[0, 200], ylim=[0, 20], xlabel="Density [bic/km/m]", ylabel="Speed [km/h]")
newaxs[1, 1].set(xlim=[0, 200], ylim=[0, 20], xlabel="Density [bic/km/m]", ylabel="Speed [km/h]")

newaxs[1, 1].legend(loc='upper right')
#h, l = newaxs[0, 0].get_legend_handles_labels()
#fig3.legend(h, l, bbox_to_anchor=(0.5, -0.05), loc='lower center', ncol=3, bbox_transform=fig3.transFigure)
fig3.tight_layout()

if USE_HEADWAY_HOOGENDOORN:
    fig3.savefig("../figures/BFD_Hoogendoorn_WuFD_ALL.pdf", dpi=300, bbox_inches='tight')
else:
    fig3.savefig("../figures/BFD_WuFD_ALL.pdf", dpi=300, bbox_inches='tight')

plt.show()


