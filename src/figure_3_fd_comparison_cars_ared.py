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
import lmfit as lm
import pandas as pd
import matplotlib.pyplot as plt

from outliers import smirnov_grubbs as grubbs

from _logger import Logger
from _constants import CRB_Config, ARED_Config
from tools_data import compute_lane_coordinates
from tools_data import determine_leader
from tools_bfd import compute_bfd_pseudo_states
from tools_bfd import aggregate_fd
from tools_fd_calibration import calibrate_fd

# #############################################################################
# CONSTANTS
# #############################################################################
CRB_Config = CRB_Config()

seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)

# lane configurations
LANE_CONFIGS  = {
    'Lane Width = 2.5 m':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Lane Width = 3.75 m': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}

# Leader-Follower Pair Parameters:
polarY_threshold         = 0.5    # Half width in lateral direction  (m)
polarX_max_threshold_deg = 60     # Visibility range in longitudinal direction (deg)

# for aggregation
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# Logger
log = None #Logger("17-05-2026", "CRB_FD_AggregationSensitivity")

# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 11   # axis tick labels
FS_LEGEND  = 10   # legend entries

OCCUPANCIES = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]          # passengers per car
CAR_LENGTHS_M = {'Short': 6.0, 'Nominal': 6.5, 'Long': 7.0}
BIKE_LENGTHS_M = {'Short': 2.3, 'Nominal': 2.8, 'Long': 3.3}
SCENARIOS = [  # (title, car length key, bicycle length key)
    ('(i) Least Favorable to Bicycles', 'Long', 'Short'),
    ('(ii) Nominal', 'Nominal', 'Nominal'),
    ('(iii) Most Favorable to Bicycles', 'Short', 'Long'),
]

# #############################################################################
# METHODS
# #############################################################################
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def plot_calibrated_fd(res, ax_q, color, dk_cg, dk_ff):
    params = res.params
    v_f   = float(params['v_f'].value)
    delta = float(params['delta'].value)
    k_cr  = float(params['k_cr'].value)
    v_cr  = float(params['v_cr'].value)
    w_    = float(params['w'].value)
    k_j   = float(params['k_j'].value)
    # Analytic peak of the free-flow Wu curve
    if (v_f - v_cr) < 1e-3:
        k_peak = k_cr
        q_peak     = k_cr * v_cr
    else:
        k_peak = k_cr * (v_f / ((v_f - v_cr) * (1 + delta))) ** (1.0 / delta)
        q_peak = k_peak * (v_f - (v_f - v_cr) * (k_peak / k_cr) ** delta)
    kappa = np.linspace(0.01, k_j, 400)
    v_ff = v_f - (v_f - v_cr) * (kappa / k_cr)**delta
    q_ff = np.maximum(0, kappa *  v_ff)
    
    q_cg = np.maximum(0, -w_ * (kappa - k_j))
    v_cg = q_cg / kappa
    
    cg_mask = (kappa >= max(k_cr, k_peak)-dk_cg)
    ax_q.plot(kappa[cg_mask], q_cg[cg_mask], '--', color=color, lw=1.6, zorder=5)
    
    cg_mask = (kappa >= max(k_cr, k_peak)+dk_ff)
    ax_q.plot(kappa[~cg_mask], q_ff[~cg_mask], '--', color=color, lw=1.6, zorder=5)
    return ax_q
    

def compute_pseudo_states_pfd_N2(df, FPS=25.0, NGSIM_flag=False):  
    subdf = df.copy()
    subdf = subdf.sort_values(by=['Vehicle_ID', 'Frame_ID'], ascending=True)
    subdf = subdf.reset_index().drop(columns='index')
    subdf[['Next_Lane_X', 'Next_Space_Hdwy']] = subdf.groupby('Vehicle_ID')[['Lane_X', 'Space_Hdwy']].shift(-1)
    if NGSIM_flag:
        subdf = subdf[(subdf['Preceding'] > 0) & (subdf['Space_Hdwy'] > 0) & ((subdf['Next_Space_Hdwy'] > 0))]
        subdf = subdf[(subdf['v_Class'] == 2) & (subdf['Direction'] == 2) & (subdf['Num_Lanes'] == 1)]
        subdf = subdf[(subdf['Lane_ID'] >= 1)]
    else:
        subdf = subdf.drop(subdf[subdf["Frame_ID"]==subdf["Frame_ID"].max()].index)
    subdf = subdf.dropna()
    
    num_vehicles = 2
    avg_veh_length = 4.5 # m 
    grouped = subdf[["Global_Time", "Vehicle_ID", "Preceding", "Lane_X", "Next_Lane_X", "Space_Hdwy", "Next_Space_Hdwy"]].copy()
    grouped["TTT"] =  (1/FPS) * (num_vehicles-1) / 3600.0 # hour
    grouped["x0"] = grouped["Lane_X"]
    grouped["xt"] = grouped["Next_Lane_X"]
    grouped["xL0"] = grouped["x0"] + grouped["Space_Hdwy"]
    grouped["xLt"] = grouped["xt"] + grouped["Next_Space_Hdwy"]
    grouped["TTD"] = abs(grouped["xt"]-grouped["x0"]) / 1000.0 # km
    grouped["TTD"] = np.round(grouped["TTD"], decimals=6)
    grouped["Area"] = 0.5*(1/FPS/3600.0)*(abs(grouped["xL0"]-grouped["x0"]) + abs(grouped["xLt"]-grouped["xt"]) + 2*avg_veh_length)/1000.0
    grouped["Area"] = grouped["Area"].astype(np.float64).clip(lower=0)
    grouped = grouped[grouped['Area'] > 0]
    grouped["Density"] = grouped["TTT"] / grouped["Area"]
    grouped["Flow"] = grouped["TTD"] / grouped["Area"]
    grouped["Speed"] = grouped["Flow"] / grouped["Density"]
    grouped["Vehicle_IDs"] = grouped[["Preceding", "Vehicle_ID"]].values.tolist()
    
    grouped = grouped[["Global_Time", "Vehicle_IDs", "Density", "Flow", "Speed", "TTT", "TTD"]]
    
    grouped = grouped.dropna()
    return grouped


def peak_capacity(agg_df, top_frac=0.05):
    """Average peak capacity: mean of the highest binned flows."""
    flow = agg_df['Flow'].dropna().sort_values(ascending=False)
    n = max(3, int(np.ceil(top_frac * len(flow))))
    return flow.iloc[:n].mean()


def occupancy_sensitivity(car_df, bike_dfs, top_frac=0.05):
    """Test A: passenger capacity of cars relative to bicycles."""
    c_car = peak_capacity(car_df, top_frac)
    rows = []
    for name, bike_df in bike_dfs.items():
        c_bike = peak_capacity(bike_df, top_frac)
        row = {'Bicycles': name, 'Top fraction': top_frac,
               'C_car [veh/h]': c_car, 'C_bike [bic/h]': c_bike}
        row.update({f'Np={o}': o * c_car / c_bike for o in OCCUPANCIES})
        row['Break-even Np'] = c_bike / c_car
        rows.append(row)
    return pd.DataFrame(rows)


def space_sensitivity(car_df, bike_dfs):
    """Test B: maximum space utilization = maximum density x length."""
    k_car = car_df['Density'].max()
    rows = [{'Mode': 'Cars', 'Max density [1/km]': k_car,
             **{k: k_car * L / 1000 for k, L in CAR_LENGTHS_M.items()}}]
    for name, bike_df in bike_dfs.items():
        k_bike = bike_df['Density'].max()
        rows.append({'Mode': f'Bicycles, {name}', 'Max density [1/km]': k_bike,
                     **{k: k_bike * L / 1000 for k, L in BIKE_LENGTHS_M.items()}})
    out = pd.DataFrame(rows)
    out['Least favorable ratio'] = out['Short'] / out.loc[0, 'Long']
    out.loc[0, 'Least favorable ratio'] = np.nan
    return out


def plot_space_sensitivity(car_df, bike_dfs, v0_car, v0_bike=12.0, savepath=None):
    """Scaled flow-density FDs for different assumed vehicle lengths."""
    bike_colors = {'2.5 m': 'tab:blue', '3.75 m': 'tab:orange'}
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)

    for ax, (title, car_key, bike_key) in zip(axs, SCENARIOS):
        L_car, L_bike = CAR_LENGTHS_M[car_key], BIKE_LENGTHS_M[bike_key]

        for name, bike_df in bike_dfs.items():
            x = bike_df['Density'] * L_bike / 1000
            y = bike_df['Flow'] * L_bike / 1000 / v0_bike
            ax.scatter(x, y, s=18, alpha=0.3, color=bike_colors[name],
                       label=f'Bicycles ($lw$ = {name})')
            ax.axvline(x.max(), ls='--', lw=1.2, color=bike_colors[name])

        x = car_df['Density'] * L_car / 1000
        y = car_df['Flow'] * L_car / 1000 / v0_car
        ax.scatter(x, y, s=18, alpha=0.5, color='tab:green', label='Cars')
        ax.axvline(x.max(), ls='--', lw=1.2, color='tab:green')

        # ax.set_title(f'{title}\nCars {L_car} m, bicycles {L_bike} m',
        #              fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=24)
        ax.text(0.5, 1.03,
                rf'$L_0^{{\mathrm{{car}}}}$ = {L_car} m, '
                rf'$L_0^{{\mathrm{{bic}}}}$ = {L_bike} m',
                transform=ax.transAxes, ha='center', va='bottom', fontsize=11)
        ax.set_xlabel('Scaled Density, $l_0 \\kappa$', fontsize=12)
        ax.tick_params(labelsize=11)

    axs[0].set_ylabel('Scaled Flow, $\\frac{l_0}{v_0} q$', fontsize=12)
    axs[0].set_xlim(0, 1.25)
    axs[0].set_ylim(0, 1.1)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=11,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
    return fig

# #############################################################################
# MAIN: Compute Pseudo-States for Leader-Follower Pair
# #############################################################################
override_save = False
pfd_df_Kmax = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        if log is not None:
            log.section(f'=== VIDEO/PART = {video}_{part} ===')
        traj_filename = f"../data/crb_traj/{video}_{part}_LF_VisThreshold{polarX_max_threshold_deg}.txt"
        if override_save or not os.path.exists(traj_filename):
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
            
            num_bikes = df['Vehicle_ID'].nunique()
            df = determine_leader(
                df, polarX_max_threshold=polarX_max_threshold_deg*np.pi/180,
                #polarX_max_threshold=max(polarX_max_threshold_deg, 1.5*360/(num_bikes-1))*np.pi/180,
                polarY_threshold=polarY_threshold, 
                max_lane_width=CRB_Config.video_lane_widths[video]
            )
            
            df.to_csv(traj_filename, index=False)
        else:
            df = pd.read_csv(traj_filename)
        
        pfd_df = compute_bfd_pseudo_states(
            df, lane_width=CRB_Config.video_lane_widths[video], 
            config=CRB_Config, log=log
        )
        pfd_df["Video"] = video
        pfd_df["Video_Part"] = part
        
        if pfd_df_Kmax is None:
            pfd_df_Kmax = pfd_df.copy()
        else:
            pfd_df_Kmax = pd.concat((pfd_df_Kmax, pfd_df))
        
        del pfd_df
        counter += 1
        print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
gc.collect() 

# sys.exit(1)

# #############################################################################
# MAIN: Process ARED Dataset
# #############################################################################
ared_pfd_df_all = None
for i in range(len(ARED_Config.traj_filenames)):
    df = pd.read_csv(f"{ARED_Config.data_root}/{ARED_Config.traj_filenames[i]}")
    df_mod = None
    unique_vehicles = df['veh_id'].unique()
    veh_length = {}
    for veh_id in unique_vehicles:
        veh_df = df[df['veh_id'] == veh_id].copy()
        veh_df = veh_df.sort_values(by='timestamp', ascending=True)
        veh_df['distance_travelled'] = np.cumsum(veh_df['cam_velocity'] / ARED_Config.sampling_freq)
        veh_length[veh_id] = veh_df['length'].iloc[0]
        if df_mod is None:
            df_mod = veh_df.copy()
        else:
            df_mod = pd.concat((df_mod, veh_df), ignore_index=True)
    df = df_mod
    
    first_veh_idx = df.loc[df['timestamp'] == df['timestamp'].min(), 'cam_distance'].idxmin()
    veh_id = df.loc[first_veh_idx, 'veh_id']
    init_offset = {}
    init_offset[veh_id] = 0
    prev_offset = 0
    unique_vehicles = set(unique_vehicles)
    while len(unique_vehicles) >= 1:
        veh_df = df[(df['timestamp'] == df['timestamp'].min()) & (df['veh_id'] == veh_id)].copy()
        prec_veh_id = veh_df['leader_id'].iloc[0]
        if prec_veh_id == df.loc[first_veh_idx, 'veh_id']:
            break
        init_offset[prec_veh_id] = prev_offset + veh_df['cam_leader_gap'].iloc[0] + veh_length[prec_veh_id]
        prev_offset = init_offset[prec_veh_id]
        veh_id = prec_veh_id
        unique_vehicles = unique_vehicles - set([veh_id])
    df['offset'] = df['veh_id'].map(init_offset)
    df['position'] = df['distance_travelled'] + df['offset']
    df['position'] = df['position'].round(decimals=4)
    # df['position'] = df['position'].round(decimals=4).mod(ARED_Config.track_circumference)
    
    df['Frame_ID'] = df['timestamp'] * ARED_Config.sampling_freq
    df['Frame_ID'] = df['Frame_ID'].round(decimals=0).astype(int)
    df['leader_length'] = df['leader_id'].map(veh_length)
    df['Space_Hdwy'] = df['cam_leader_gap'] + df['leader_length']
    df.loc[df['cam_leader_gap'] < 0, 'Space_Hdwy'] += ARED_Config.track_circumference
    df = df.rename(columns={
        'veh_id': 'Vehicle_ID', 'position': 'Lane_X', 'timestamp': 'Global_Time', 'leader_id': 'Preceding'
    })
    ared_pfd_df = compute_pseudo_states_pfd_N2(df, FPS=ARED_Config.sampling_freq)
    ared_pfd_df['exp_id'] = df['exp_id'].iloc[0]
    if ared_pfd_df_all is None:
        ared_pfd_df_all = ared_pfd_df.copy()
    else:
        ared_pfd_df_all = pd.concat((ared_pfd_df_all, ared_pfd_df), ignore_index=True)
ared_pfd_df_all['Lane_Config'] = 'ARED'

fig, axs = plt.subplots(1, 2, figsize=(8, 4))

exp_set = [s.split('.')[0] for s in ARED_Config.traj_filenames[:5]]
car_agg_df = aggregate_fd(ared_pfd_df_all[ared_pfd_df_all['exp_id'].isin(exp_set)], 
                          max_density=180.0, delta=0.3, min_obs=50)
axs[0].scatter(car_agg_df['Density_Bin'], car_agg_df['Flow_mean'], label='Instruction I', alpha=0.75)
axs[1].scatter(car_agg_df['Density_Bin'], car_agg_df['Speed_mean'], label='Instruction I', alpha=0.75)

exp_set = [s.split('.')[0] for s in ARED_Config.traj_filenames[-3:]]
car_agg_df = aggregate_fd(ared_pfd_df_all[ared_pfd_df_all['exp_id'].isin(exp_set)], 
                          max_density=180.0, delta=0.3, min_obs=50)
axs[0].scatter(car_agg_df['Density_Bin'], car_agg_df['Flow_mean'], label='Instruction II', alpha=0.5)
axs[1].scatter(car_agg_df['Density_Bin'], car_agg_df['Speed_mean'], label='Instruction II', alpha=0.5)

car_agg_df = aggregate_fd(ared_pfd_df_all, max_density=180.0, delta=0.3, min_obs=50)
axs[0].scatter(car_agg_df['Density_Bin'], car_agg_df['Flow_mean'], label='ALL', alpha=0.25)
axs[1].scatter(car_agg_df['Density_Bin'], car_agg_df['Speed_mean'], label='ALL', alpha=0.25)

axs[0].set_xlabel('Density [veh/km]')
axs[0].set_ylabel('Flow [veh/h]')
axs[0].legend()
axs[0].set_ylim([0, 2000])
axs[1].set_xlabel('Density [veh/km]')
axs[1].set_ylabel('Speed [km/h]')
axs[1].set_ylim([0, 30])
fig.tight_layout()
# sys.exit(1)

exp_set = [s.split('.')[0] for s in ARED_Config.traj_filenames[-3:]]
car_agg_df = aggregate_fd(ared_pfd_df_all[ared_pfd_df_all['exp_id'].isin(exp_set)], 
                          max_density=180.0, delta=0.3, min_obs=50)
    
# #############################################################################
# MAIN: Recompute Longitudinal-Oriented Variables for CRB data
# #############################################################################
df_crb = pfd_df_Kmax.copy()
df_crb['Lane_Config'] = df_crb.apply(assign_lane, axis=1)
df_crb = df_crb[df_crb['Lane_Config'].notna()]
df_crb = df_crb[~df_crb['Tracking_Error']]

df_crb['Density'] = 1000.0 * df_crb['TTT_s'] / df_crb['Area']   # bic/m² -> bic/km/m
df_crb['Flow']    = 3600.0 * df_crb['TTD_m'] / df_crb['Area']   # bic/m/s -> bic/h/m
df_crb['Speed']   = df_crb['Flow'] / df_crb['Density']          # km/h

# 2.5 m lane width
bike_agg_df_outer = aggregate_fd(df_crb[df_crb['Lane_Config'] == 'Lane Width = 2.5 m'], 
                                 MAX_DENSITY, DELTA, MIN_OBS_AGG)

# 3.75 m lane width
bike_agg_df_inner = aggregate_fd(df_crb[df_crb['Lane_Config'] == 'Lane Width = 3.75 m'], 
                                 MAX_DENSITY, DELTA, MIN_OBS_AGG)

# #############################################################################
# MAIN: Transformations + Plot Comparisons
# #############################################################################
car_agg_df = car_agg_df.rename(columns={
    'Density_Bin': 'Density', 'Flow_mean': 'Flow', 'Speed_mean': 'Speed'
})
bike_agg_df_outer = bike_agg_df_outer.rename(columns={
    'Density_Bin': 'Density', 'Flow_mean': 'Flow', 'Speed_mean': 'Speed'
})
bike_agg_df_inner = bike_agg_df_inner.rename(columns={
    'Density_Bin': 'Density', 'Flow_mean': 'Flow', 'Speed_mean': 'Speed'
})


# PASSENGER EFFICIENCY
car_agg_df['Density_Eff_Max'] = car_agg_df['Density'] * 4
car_agg_df['Flow_Eff_Max'] = car_agg_df['Flow'] * 4
car_agg_df['Speed_Eff_Max'] = car_agg_df['Speed']

car_agg_df['Density_Eff_Avg'] = car_agg_df['Density'] * 1.5
car_agg_df['Flow_Eff_Avg'] = car_agg_df['Flow'] * 1.5
car_agg_df['Speed_Eff_Avg'] = car_agg_df['Speed']

car_agg_df['Density_Eff_Opt'] = car_agg_df['Density'] * 2.5
car_agg_df['Flow_Eff_Opt'] = car_agg_df['Flow'] * 2.5
car_agg_df['Speed_Eff_Opt'] = car_agg_df['Speed']

# SPACE UTILITY
v0_car, d0_car = 25.0, (4.5 + 2)/1000.0
v0_bike, d0_bike = 12.0, (1.8 + 1)/1000.0

car_agg_df['Density_Scaled'] = car_agg_df['Density'] * d0_car
car_agg_df['Flow_Scaled'] = car_agg_df['Flow'] * d0_car / v0_car
car_agg_df['Speed_Scaled'] = car_agg_df['Speed'] / v0_car

bike_agg_df_outer['Density_Scaled'] = bike_agg_df_outer['Density'] * d0_bike
bike_agg_df_outer['Flow_Scaled'] = bike_agg_df_outer['Flow'] * d0_bike / v0_bike
bike_agg_df_outer['Speed_Scaled'] = bike_agg_df_outer['Speed'] / v0_bike

bike_agg_df_inner['Density_Scaled'] = bike_agg_df_inner['Density'] * d0_bike
bike_agg_df_inner['Flow_Scaled'] = bike_agg_df_inner['Flow'] * d0_bike / v0_bike
bike_agg_df_inner['Speed_Scaled'] = bike_agg_df_inner['Speed'] / v0_bike


# Sensitivity Tables
bike_dfs = {'2.5 m': bike_agg_df_outer, '3.75 m': bike_agg_df_inner}
sens_a = pd.concat([occupancy_sensitivity(car_agg_df, bike_dfs, f)
                    for f in (0.05, 0.10)], ignore_index=True)
sens_b = space_sensitivity(car_agg_df, bike_dfs)
print(sens_a.round(2).to_string(index=False))
print(sens_b.round(2).to_string(index=False))


# PLOTTING
fig, axs = plt.subplots(2, 3, figsize=(3*4, 2*4))

fs_labels, fs_ticks, fs_title = 12, 12, 14
b_col_2p5, b_col_3p75 = 'tab:blue', 'tab:orange'
c_col_1, c_col_1p5, c_col_2p5, c_col_4 = 'tab:green', 'tab:red', 'tab:purple', 'tab:brown'


# ORIGINAL
axs[0, 0].scatter(bike_agg_df_outer['Density'], bike_agg_df_outer['Flow'], label='Bicycles ($lw$ = 2.5 m)', alpha=0.25, color=b_col_2p5)
axs[0, 0].scatter(bike_agg_df_inner['Density'], bike_agg_df_inner['Flow'], label='Bicycles ($lw$ = 3.75 m)', alpha=0.25, color=b_col_3p75)
axs[0, 0].scatter(car_agg_df['Density'], car_agg_df['Flow'], label='Cars ($N_p$ = 1)', alpha=0.5, color=c_col_1)
axs[0, 0].set_xlabel('Density [km$^{-1}$]', fontsize=fs_labels)
axs[0, 0].set_ylabel('Flow [h$^{-1}$]', fontsize=fs_labels)
axs[0, 0].set_ylim([0, 3500])
axs[0, 0].set_xlim([0, 400])
axs[0, 0].set_yticks(np.linspace(0, 3000, 4))
axs[0, 0].set_title('(a) Original Data', fontweight='bold', fontsize=fs_title)
axs[0, 0].tick_params(axis='both', labelsize=fs_ticks)

axs[1, 0].scatter(bike_agg_df_outer['Density'], bike_agg_df_outer['Speed'], label='Bicycles ($lw$ = 2.5 m)', alpha=0.25, color=b_col_2p5)
axs[1, 0].scatter(bike_agg_df_inner['Density'], bike_agg_df_inner['Speed'], label='Bicycles ($lw$ = 3.75 m)', alpha=0.25, color=b_col_3p75)
axs[1, 0].scatter(car_agg_df['Density'], car_agg_df['Speed'], label='Cars ($N_p$ = 1)', alpha=0.5, color=c_col_1)
axs[1, 0].set_xlabel('Density [km$^{-1}$]', fontsize=fs_labels)
axs[1, 0].set_ylabel('Speed [km/h]', fontsize=fs_labels)
axs[1, 0].set_ylim([0, 30])
axs[1, 0].set_xlim([0, 400])
axs[1, 0].tick_params(axis='both', labelsize=fs_ticks)


# PASSENGER EFFICIENCY
axs[0, 1].scatter(bike_agg_df_outer['Density'], bike_agg_df_outer['Flow'], label='Bicycles ($lw$ = 2.5 m)', alpha=0.25, color=b_col_2p5)
axs[0, 1].scatter(bike_agg_df_inner['Density'], bike_agg_df_inner['Flow'], label='Bicycles ($lw$ = 3.75 m)', alpha=0.25, color=b_col_3p75)
axs[0, 1].scatter(car_agg_df['Density_Eff_Max'], car_agg_df['Flow_Eff_Max'], label='Cars ($N_p$ = 4)', alpha=0.5, color=c_col_4)
axs[0, 1].scatter(car_agg_df['Density_Eff_Opt'], car_agg_df['Flow_Eff_Opt'], label='Cars ($N_p$ = 2.5)', alpha=0.5, color=c_col_2p5)
axs[0, 1].scatter(car_agg_df['Density_Eff_Avg'], car_agg_df['Flow_Eff_Avg'], label='Cars ($N_p$ = 1.5)', alpha=0.5, color=c_col_1p5)
axs[0, 1].set_xlabel('Density, $\\kappa$ [passengers/km]', fontsize=fs_labels)
axs[0, 1].set_ylabel('Flow, $q$ [passengers/h]', fontsize=fs_labels)
axs[0, 1].set_ylim([0, 5500])
axs[0, 1].set_yticks(np.linspace(0, 5000, 6))
axs[0, 1].set_title('(b) Passenger Efficiency Perspective', fontweight='bold', fontsize=fs_title)
axs[0, 1].tick_params(axis='both', labelsize=fs_ticks)

axs[1, 1].scatter(bike_agg_df_outer['Density'], bike_agg_df_outer['Speed'], label='Bicycles ($lw$ = 2.5 m)', alpha=0.25, color=b_col_2p5)
axs[1, 1].scatter(bike_agg_df_inner['Density'], bike_agg_df_inner['Speed'], label='Bicycles ($lw$ = 3.75 m)', alpha=0.25, color=b_col_3p75)
axs[1, 1].scatter(car_agg_df['Density_Eff_Max'], car_agg_df['Speed_Eff_Max'], label='Cars ($N_p$ = 4)', alpha=0.5, color=c_col_4)
axs[1, 1].scatter(car_agg_df['Density_Eff_Opt'], car_agg_df['Speed_Eff_Opt'], label='Cars ($N_p$ = 2.5)', alpha=0.5, color=c_col_2p5)
axs[1, 1].scatter(car_agg_df['Density_Eff_Avg'], car_agg_df['Speed_Eff_Avg'], label='Cars ($N_p$ = 1.5)', alpha=0.5, color=c_col_1p5)
axs[1, 1].set_xlabel('Density, $\\kappa$ [passengers/km]', fontsize=fs_labels)
axs[1, 1].set_ylabel('Speed, $v$ [km/h]', fontsize=fs_labels)
axs[1, 1].set_ylim([0, 30])
axs[1, 1].tick_params(axis='both', labelsize=fs_ticks)


# SPACE UTILITY
axs[0, 2].scatter(bike_agg_df_outer['Density_Scaled'], bike_agg_df_outer['Flow_Scaled'], label='Bicycles ($lw$ = 2.5 m)', alpha=0.25, color=b_col_2p5)
axs[0, 2].scatter(bike_agg_df_inner['Density_Scaled'], bike_agg_df_inner['Flow_Scaled'], label='Bicycles ($lw$ = 3.75 m)', alpha=0.25, color=b_col_3p75)
axs[0, 2].scatter(car_agg_df['Density_Scaled'], car_agg_df['Flow_Scaled'], label='Cars ($N_p$ = 1)', alpha=0.5, color=c_col_1)
axs[0, 2].set_xlabel('Scaled Density, $l_0 \\kappa$', fontsize=fs_labels)
axs[0, 2].set_ylabel('Scaled Flow, $\\frac{l_0}{v_0} q$', fontsize=fs_labels)
axs[0, 2].set_ylim([0, 1.0])
axs[0, 2].set_xticks(np.arange(0, 1.01, 0.2))
axs[0, 2].set_title('(c) Space Utility Perspective', fontweight='bold', fontsize=fs_title)
axs[0, 2].tick_params(axis='both', labelsize=fs_ticks)

axs[1, 2].scatter(bike_agg_df_outer['Density_Scaled'], bike_agg_df_outer['Speed_Scaled'], label='Bicycles ($lw$ = 2.5 m)', alpha=0.25, color=b_col_2p5)
axs[1, 2].scatter(bike_agg_df_inner['Density_Scaled'], bike_agg_df_inner['Speed_Scaled'], label='Bicycles ($lw$ = 3.75 m)', alpha=0.25, color=b_col_3p75)
axs[1, 2].scatter(car_agg_df['Density_Scaled'], car_agg_df['Speed_Scaled'], label='Cars ($N_p$ = 1)', alpha=0.5, color=c_col_1)
axs[1, 2].set_xlabel('Scaled Density, $l_0 \\kappa $', fontsize=fs_labels)
axs[1, 2].set_ylabel('Scaled Speed, $\\frac{v}{v_0}$', fontsize=fs_labels)
axs[1, 2].set_ylim([0, 1.3])
axs[1, 2].set_xticks(np.arange(0, 1.01, 0.2))
axs[1, 2].tick_params(axis='both', labelsize=fs_ticks)


h, l = axs[0, 1].get_legend_handles_labels()
h2, l2 = axs[0, 0].get_legend_handles_labels()
h, l = h + [h2[-1]], l + [l2[-1]]
fig.legend(h, l, bbox_to_anchor=(0.5, -0.08), loc='lower center', ncol=3, bbox_transform=fig.transFigure, fontsize=fs_ticks)
fig.tight_layout()
fig.savefig('../figures/BFD_CarsComparison_ARED.pdf', dpi=300, bbox_inches='tight')
plt.show()


plot_space_sensitivity(car_agg_df, bike_dfs, v0_car=25.0,
                       savepath='../figures/Sensitivity_SpaceUtility_ARED.pdf')
plt.show()