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
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib import gridspec
from statsmodels.tsa.stattools import acf
from outliers import smirnov_grubbs as grubbs


from _constants import CRB_Config
CRB_Config = CRB_Config()

# #############################################################################
# METHODS
# #############################################################################
def compute_settling_time(acf_vals, lags_s, threshold):
    """
    Settling time = last lag at which |ACF| exceeds threshold,
    after which ACF remains within the band.
    Uses a 'last exceedance' approach: scan from the end backwards
    to find the last lag where |ACF| > threshold.
    Returns the lag in seconds after that point.
    """
    # ── NEW: scan from end of ACF backwards ───────────────────────────────
    exceeded = np.where(np.abs(acf_vals) > threshold)[0]
    if len(exceeded) == 0:
        # Never exceeds threshold — already settled from lag 0
        return 0.0
    last_exceed_idx = exceeded[-1]
    if last_exceed_idx + 1 >= len(lags_s):
        # Still exceeding at last computed lag — settling time > window
        return lags_s[-1]
    # Settling time = lag just after last exceedance
    return lags_s[last_exceed_idx + 1]


def compute_settling_time_from_mean(acf_mean, lags_s, threshold):
    """
    Compute settling time from the MEAN ACF across cyclists.
    Settling = last lag where |mean ACF| exceeds threshold,
    using the 'last exceedance' approach on the smooth mean curve.
    """
    exceeded = np.where(np.abs(acf_mean[1:]) > threshold)[0]
    if len(exceeded) == 0:
        return lags_s[1]
    last_exceed_idx = exceeded[-1] + 1  # +1 because we skipped lag-0
    if last_exceed_idx + 1 >= len(lags_s):
        return lags_s[-1]
    return lags_s[last_exceed_idx + 1]


def segment_into_laps(subdf, angle_col='Polar_X', wrap_threshold=np.pi):
    """
    Split a cyclist's trajectory into individual laps based on 
    angle wraparound in Polar_X (0 to 2pi circular track).
    
    A lap boundary is detected when the angle difference between 
    consecutive frames is strongly negative (wraparound from ~2pi to ~0).
    
    wrap_threshold: negative diff below -wrap_threshold signals a lap boundary.
    pi is conservative — true wraparound diff should be close to -2pi.
    """
    angles = subdf[angle_col].to_numpy()
    diffs  = np.diff(angles)
    
    # Wraparound occurs when diff is strongly negative
    lap_boundaries = np.where(diffs < -wrap_threshold)[0] + 1
    
    # Split acceleration signal at lap boundaries
    accel = subdf['v_Accel'].to_numpy()
    laps  = np.split(accel, lap_boundaries)
    
    return laps


def extract_run_lengths(accel_signal, tol):
    """
    Extract run lengths (in frames) for acceleration and deceleration bouts.
    
    A run is a maximal consecutive sequence of frames where:
    - accel_signal > +tol  -> acceleration run
    - accel_signal < -tol  -> deceleration run
    - |accel_signal| <= tol -> neutral, terminates any active run
    
    Returns:
        accel_runs  : list of acceleration run lengths in frames
        decel_runs  : list of deceleration run lengths in frames
    """
    accel_runs = []
    decel_runs = []
    
    current_run_length = 0
    current_run_type   = None  # 'accel', 'decel', or None
    
    for a in accel_signal:
        if a > tol:
            if current_run_type == 'accel':
                # Continue acceleration run
                current_run_length += 1
            else:
                # Save previous run if any
                if current_run_type == 'decel' and current_run_length > 0:
                    decel_runs.append(current_run_length)
                # Start new acceleration run
                current_run_type   = 'accel'
                current_run_length = 1
        elif a < -tol:
            if current_run_type == 'decel':
                # Continue deceleration run
                current_run_length += 1
            else:
                # Save previous run if any
                if current_run_type == 'accel' and current_run_length > 0:
                    accel_runs.append(current_run_length)
                # Start new deceleration run
                current_run_type   = 'decel'
                current_run_length = 1
        else:
            # Neutral frame — terminate active run
            if current_run_type == 'accel' and current_run_length > 0:
                accel_runs.append(current_run_length)
            elif current_run_type == 'decel' and current_run_length > 0:
                decel_runs.append(current_run_length)
            current_run_type   = None
            current_run_length = 0
    
    # Save final run if signal ends mid-run
    if current_run_type == 'accel' and current_run_length > 0:
        accel_runs.append(current_run_length)
    elif current_run_type == 'decel' and current_run_length > 0:
        decel_runs.append(current_run_length)
    
    return accel_runs, decel_runs

# #############################################################################
# MAIN: Load data file
# #############################################################################
video = 'DJI_20240906103036_0003_D.MP4'
part = 'PART_2X'

# #############################################################################
# MAIN R1: (ANALYSIS 1) Autocorrelation of acceleration time series per cyclist
#                       SINGLE VIDEO
# #############################################################################
# PARAMETERS
ACF_WINDOW_SECONDS = 6.0
max_lags = int(ACF_WINDOW_SECONDS * CRB_Config.sampling_freq)
MIN_SIGNAL_LENGTH = max_lags + 10
# ───── Settling time definition ──────────────────────────────────────────────
# ACF is considered settled when it enters and stays within ±SETTLE_THRESHOLD.
# We use the 95% white-noise confidence band: 1.96 / sqrt(N_signal).
# Since N varies per cyclist, we use a conservative fixed threshold here,
# and also compute a per-cyclist threshold for the precise estimate.
SETTLE_FIXED_THRESHOLD = 0.1   # conservative fixed band (adjust if needed)
SETTLE_CONF_LEVEL = 1.96       # 95% confidence multiplier

df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
grouped = df.groupby(by='Vehicle_ID')
df['v_Accel'] = grouped['v_Vel'].diff(1).shift(-1).fillna(0) * CRB_Config.sampling_freq

# remove outliers for accelerations
outlier_idx = []
unique_bicycles = df['Vehicle_ID'].unique()
for bike_id in unique_bicycles:
    subdf = df[df['Vehicle_ID'] == bike_id].copy()
    outs = grubbs.two_sided_test_outliers(subdf['v_Accel'].to_numpy(), alpha=0.05)
    for out in outs:
        outlier_idx.append(subdf[subdf['v_Accel'] == out].index.values[0])

df_filtered = df.drop(index=outlier_idx)
max_accel = df_filtered['v_Accel'].max()
max_decel = df_filtered['v_Accel'].min()
df_filtered = df.copy()
df_filtered['v_Accel'] = df_filtered['v_Accel'].clip(lower=max_decel, upper=max_accel)

acf_all = []  # store ACF per cyclist

for bike_id in unique_bicycles:
    subdf = df_filtered[df_filtered['Vehicle_ID'] == bike_id].copy()
    accel_signal = subdf['v_Accel'].to_numpy()
    
    if len(accel_signal) > max_lags + 2:  # need sufficient length
        acf_vals = acf(accel_signal, nlags=max_lags, fft=True)
        acf_all.append(acf_vals)

acf_all = np.array(acf_all)  # shape: (n_cyclists, max_lags+1)
acf_mean = np.mean(acf_all, axis=0)
acf_std = np.std(acf_all, axis=0)
lags = np.arange(0, max_lags + 1)

# Convert lags to seconds
lags_seconds = lags / CRB_Config.sampling_freq

fig, axs = plt.subplots(1, 2, figsize=(12, 4))

# Left: Mean ACF with std band
axs[0].axhline(0, color='gray', linestyle='--', linewidth=0.8)
axs[0].fill_between(lags_seconds, 
                     acf_mean - acf_std, 
                     acf_mean + acf_std, 
                     alpha=0.3, label='±1 std across cyclists')
axs[0].plot(lags_seconds, acf_mean, color='blue', linewidth=1.5, 
            label='Mean ACF')
axs[0].set_xlabel('Lag [s]')
axs[0].set_ylabel('Autocorrelation')
axs[0].set_title('Mean ACF of Acceleration Signal\n(all cyclists)', 
                  fontweight='bold')
axs[0].legend()

# Right: Individual ACF per cyclist (light lines + mean on top)
for acf_vals in acf_all:
    axs[1].plot(lags_seconds, acf_vals, color='blue', 
                alpha=0.2, linewidth=0.8)
axs[1].plot(lags_seconds, acf_mean, color='blue', 
            linewidth=2, label='Mean ACF')
axs[1].axhline(0, color='gray', linestyle='--', linewidth=0.8)
axs[1].set_xlabel('Lag [s]')
axs[1].set_ylabel('Autocorrelation')
axs[1].set_title('ACF per Cyclist\n(after outlier removal)', 
                  fontweight='bold')
axs[1].legend()

fig.tight_layout()

# #############################################################################
# MAIN R1: (ANALYSIS 1) Autocorrelation of acceleration time series per cyclist
#                       ALL VIDEOS
# #############################################################################
lags_seconds = np.arange(0, max_lags + 1) / CRB_Config.sampling_freq

# 2.5 meters lane width
video_set_inner      = CRB_Config.videos[:-3]
acf_inner            = []
zero_crossing_inner  = []
settling_time_inner  = []
signal_lengths_inner = []

# 3.75 meters lane width
video_set_outer      = CRB_Config.videos[-3:]
acf_outer            = []
zero_crossing_outer  = []
settling_time_outer  = []
signal_lengths_outer = []

for video in CRB_Config.videos:
    for part in CRB_Config.video_parts_X[video]:
        # Load data
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        grouped = df.groupby(by='Vehicle_ID')
        df['v_Accel'] = (grouped['v_Vel']
                         .diff(1)
                         .shift(-1)
                         .fillna(0) * CRB_Config.sampling_freq)

        # Remove outliers per cyclist — consistent with Figure 3
        outlier_idx = []
        for bike_id in df['Vehicle_ID'].unique():
            subdf = df[df['Vehicle_ID'] == bike_id].copy()
            outs = grubbs.two_sided_test_outliers(
                subdf['v_Accel'].to_numpy(), alpha=0.05)
            for out in outs:
                outlier_idx.append(
                    subdf[subdf['v_Accel'] == out].index.values[0])
        df_filt = df.drop(index=outlier_idx)
        max_accel = df_filt['v_Accel'].max()
        max_decel = df_filt['v_Accel'].min()
        df_filt = df.copy()
        df_filt['v_Accel'] = df_filt['v_Accel'].clip(lower=max_decel, upper=max_accel)
        
        if video in video_set_inner:
            acf_store = acf_inner
            zc_store  = zero_crossing_inner
            st_store  = settling_time_inner
            sl_store  = signal_lengths_inner
        elif video in video_set_outer:
            acf_store = acf_outer
            zc_store  = zero_crossing_outer
            st_store  = settling_time_outer
            sl_store  = signal_lengths_outer
        else:
            print(f"Warning: part '{part}' does not match lane tags. Skipping.")
            continue

        # Compute ACF per cyclist
        for bike_id in df_filt['Vehicle_ID'].unique():
            subdf = df_filt[df_filt['Vehicle_ID'] == bike_id]
            accel_signal = subdf['v_Accel'].to_numpy()

            if len(accel_signal) < MIN_SIGNAL_LENGTH:
                continue

            acf_vals = acf(accel_signal, nlags=max_lags, fft=True)
            acf_store.append(acf_vals)
            sl_store.append(len(accel_signal))
            
            # Per-cyclist confidence threshold (95% white noise band)
            conf_threshold = SETTLE_CONF_LEVEL / np.sqrt(len(accel_signal))

            # Zero-crossing lag (first lag where ACF <= 0), with interpolation
            for lag_idx in range(1, len(acf_vals)):
                if acf_vals[lag_idx] <= 0:
                    lag_s = (
                        lags_seconds[lag_idx - 1]
                        + (lags_seconds[lag_idx] - lags_seconds[lag_idx - 1])
                        * acf_vals[lag_idx - 1]
                        / (acf_vals[lag_idx - 1] - acf_vals[lag_idx])
                    )
                    zc_store.append(lag_s)
                    break
            
            # Settling time using per-cyclist confidence threshold
            st = compute_settling_time(
                acf_vals[1:],          # skip lag-0 (always 1.0)
                lags_seconds[1:],
                conf_threshold
            )
            st_store.append(st)
acf_inner = np.array(acf_inner)
acf_outer = np.array(acf_outer)

# Summary statistics
print("=" * 65)
print("ACF Temporal Symmetry Analysis — Summary")
print("=" * 65)

for label, acf_arr, zc_list, st_list, sl_list in [
    ("Inner lane (2.5 m)",  acf_inner, zero_crossing_inner, settling_time_inner, signal_lengths_inner),
    ("Outer lane (3.75 m)", acf_outer, zero_crossing_outer, settling_time_outer, signal_lengths_outer),
]:
    acf_mean   = np.mean(acf_arr, axis=0)
    trough_lag = lags_seconds[np.argmin(acf_mean)]
    trough_val = np.min(acf_mean)
    zc_mean, zc_std = np.mean(zc_list), np.std(zc_list)
    st_mean, st_std = np.mean(st_list), np.std(st_list)   # ── NEW

    # ── Settling time from mean ACF ────────────────────────────────────────
    # Use mean signal length across cyclists for confidence threshold
    mean_n = np.mean(sl_list)
    conf_threshold = SETTLE_CONF_LEVEL / np.sqrt(mean_n)
    st = compute_settling_time_from_mean(acf_mean, lags_seconds, conf_threshold)

    print(f"\n{label}:")
    print(f"  Cyclist trajectories used  : {len(acf_arr)}")
    print(f"  Mean zero-crossing lag     : {zc_mean:.3f} +/- {zc_std:.3f} s")
    print(f"  Mean trough lag            : {trough_lag:.3f} s")
    print(f"  Mean trough ACF value      : {trough_val:.3f}")
    print(f"  Settling time (mean ACF)   : {st:.3f} s")

print("=" * 65)

# Plotting
fig = plt.figure(figsize=(12, 8))
gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.32)

configs = [
    (acf_inner, "Inner Lane (2.5 m)",  
     zero_crossing_inner, settling_time_inner, signal_lengths_inner, 0),
    (acf_outer, "Outer Lane (3.75 m)", 
     zero_crossing_outer, settling_time_outer, signal_lengths_outer, 1),
]

for acf_arr, lane_label, zc_list, st_list, sl_list, row in configs:

    acf_mean   = np.mean(acf_arr, axis=0)
    acf_std    = np.std(acf_arr,  axis=0)
    trough_lag = lags_seconds[np.argmin(acf_mean)]
    zc_mean    = np.mean(zc_list)
    # Settling time from mean ACF
    mean_n = np.mean(sl_list)
    conf_threshold_plot = SETTLE_CONF_LEVEL / np.sqrt(mean_n)
    st_mean = compute_settling_time_from_mean(
        acf_mean, lags_seconds, conf_threshold_plot)

    # Left: Mean ACF + std band
    ax_l = fig.add_subplot(gs[row, 0])
    ax_l.axhline(0, color='gray', linestyle='--', linewidth=0.8)

    ax_l.fill_between(
        lags_seconds,
        acf_mean - acf_std,
        acf_mean + acf_std,
        alpha=0.3, color='steelblue',
        label='±1 std across cyclists'
    )
    ax_l.plot(lags_seconds, acf_mean,
              color='steelblue', linewidth=2, label='Mean ACF')
    
    # Confidence band shading
    ax_l.axhspan(-conf_threshold_plot, conf_threshold_plot, 
                 alpha=0.2, color='green',
                 label=f'95% white-noise band (±{conf_threshold_plot:.2f})')
    
    ax_l.axvline(zc_mean, color='red', linestyle=':', linewidth=1.2,
                 label=f'Zero-crossing: {zc_mean:.2f} s')
    ax_l.axvline(trough_lag, color='orange', linestyle=':', linewidth=1.2,
                 label=f'Trough: {trough_lag:.2f} s')

    # Settling time annotation
    ax_l.axvline(st_mean, color='green', linestyle=':', linewidth=1.2,
                 label=f'Settling time: {st_mean:.2f} s')

    ax_l.set_xlabel('Lag [s]')
    ax_l.set_ylabel('Autocorrelation')
    ax_l.set_title(f'Mean ACF — {lane_label}', fontweight='bold')
    ax_l.legend(fontsize=7.5)
    ax_l.set_xlim([0, ACF_WINDOW_SECONDS])
    ax_l.set_ylim([-0.55, 1.05])

    # Right: Individual ACF lines + mean
    ax_r = fig.add_subplot(gs[row, 1])
    ax_r.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    for acf_vals in acf_arr:
        ax_r.plot(lags_seconds, acf_vals,
                  color='steelblue', alpha=0.1, linewidth=0.8)
    ax_r.plot(lags_seconds, acf_mean,
              color='steelblue', linewidth=2, label='Mean ACF')
    ax_r.axhspan(-conf_threshold_plot, conf_threshold_plot,
                 alpha=0.2, color='green')
    ax_r.axvline(st_mean, color='green', linestyle=':', linewidth=1.5,
                 label=f'Mean settling: {st_mean:.2f} s')   # ── NEW
    ax_r.set_xlabel('Lag [s]')
    ax_r.set_ylabel('Autocorrelation')
    ax_r.set_title(f'ACF per Cyclist — {lane_label}', fontweight='bold')
    ax_r.legend(fontsize=7.5)
    ax_r.set_xlim([0, ACF_WINDOW_SECONDS])
    ax_r.set_ylim([-0.55, 1.05])

fig.suptitle(
    'Temporal Symmetry of Acceleration Signal\n'
    'Autocorrelation Function (ACF) — All Videos',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
# fig.savefig('../figures/Accel_ACF_temporal_symmetry_ALLvideos.pdf',
#             dpi=300, bbox_inches='tight')
# fig.savefig('../figures/Accel_ACF_temporal_symmetry_ALLvideos.png',
#             dpi=300, bbox_inches='tight')
# print("\nFigure saved.")
plt.show()

# #############################################################################
# MAIN R1: (ANALYSIS 1) Autocorrelation of acceleration time series per cyclist
#                       ALL VIDEOS, SEGMENTED LAPS
# #############################################################################
# 2.5 meters lane width
video_set_inner      = CRB_Config.videos[:-3]
acf_inner            = []
zero_crossing_inner  = []
settling_time_inner  = []
signal_lengths_inner = []

# 3.75 meters lane width
video_set_outer      = CRB_Config.videos[-3:]
acf_outer            = []
zero_crossing_outer  = []
settling_time_outer  = []
signal_lengths_outer = []

for video in CRB_Config.videos:
    for part in CRB_Config.video_parts_X[video]:
        # Load data
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        grouped = df.groupby(by='Vehicle_ID')
        df['v_Accel'] = (grouped['v_Vel']
                         .diff(1)
                         .shift(-1)
                         .fillna(0) * CRB_Config.sampling_freq)

        # Remove outliers per cyclist — consistent with Figure 3
        outlier_idx = []
        for bike_id in df['Vehicle_ID'].unique():
            subdf = df[df['Vehicle_ID'] == bike_id].copy()
            outs = grubbs.two_sided_test_outliers(
                subdf['v_Accel'].to_numpy(), alpha=0.05)
            for out in outs:
                outlier_idx.append(
                    subdf[subdf['v_Accel'] == out].index.values[0])
        df_filt = df.drop(index=outlier_idx)
        max_accel = df_filt['v_Accel'].max()
        max_decel = df_filt['v_Accel'].min()
        df_filt = df.copy()
        df_filt['v_Accel'] = df_filt['v_Accel'].clip(lower=max_decel, upper=max_accel)
        
        if video in video_set_inner:
            acf_store = acf_inner
            zc_store  = zero_crossing_inner
            st_store  = settling_time_inner
            sl_store  = signal_lengths_inner
        elif video in video_set_outer:
            acf_store = acf_outer
            zc_store  = zero_crossing_outer
            st_store  = settling_time_outer
            sl_store  = signal_lengths_outer
        else:
            print(f"Warning: part '{part}' does not match lane tags. Skipping.")
            continue

        # Compute ACF per cyclist
        for bike_id in df_filt['Vehicle_ID'].unique():
            subdf = df_filt[df_filt['Vehicle_ID'] == bike_id]
            # Segment into laps
            laps = segment_into_laps(subdf)
            
            for lap_accel in laps:
                if len(lap_accel) < MIN_SIGNAL_LENGTH:
                    continue  # skip very short laps
                
                acf_vals = acf(lap_accel, nlags=max_lags, fft=True)
                acf_store.append(acf_vals)
                sl_store.append(len(lap_accel))
                
                # Zero-crossing
                for lag_idx in range(1, len(acf_vals)):
                    if acf_vals[lag_idx] <= 0:
                        lag_s = (
                            lags_seconds[lag_idx - 1]
                            + (lags_seconds[lag_idx] - lags_seconds[lag_idx - 1])
                            * acf_vals[lag_idx - 1]
                            / (acf_vals[lag_idx - 1] - acf_vals[lag_idx])
                        )
                        zc_store.append(lag_s)
                        break
            
                # Settling time using per-cyclist confidence threshold
                conf_threshold = SETTLE_CONF_LEVEL / np.sqrt(len(lap_accel))
                st = compute_settling_time(
                    acf_vals[1:],          # skip lag-0 (always 1.0)
                    lags_seconds[1:],
                    conf_threshold
                )
                st_store.append(st)
acf_inner = np.array(acf_inner)
acf_outer = np.array(acf_outer)

# Summary statistics
print("=" * 65)
print("ACF Temporal Symmetry Analysis (with lap segmentation) — Summary")
print("=" * 65)

for label, acf_arr, zc_list, st_list, sl_list in [
    ("Inner lane (2.5 m)",  acf_inner, zero_crossing_inner, settling_time_inner, signal_lengths_inner),
    ("Outer lane (3.75 m)", acf_outer, zero_crossing_outer, settling_time_outer, signal_lengths_outer),
]:
    acf_mean   = np.mean(acf_arr, axis=0)
    trough_lag = lags_seconds[np.argmin(acf_mean)]
    trough_val = np.min(acf_mean)
    zc_mean, zc_std = np.mean(zc_list), np.std(zc_list)
    st_mean, st_std = np.mean(st_list), np.std(st_list)   # ── NEW

    # ── Settling time from mean ACF ────────────────────────────────────────
    # Use mean signal length across cyclists for confidence threshold
    mean_n = np.mean(sl_list)
    conf_threshold = SETTLE_CONF_LEVEL / np.sqrt(mean_n)
    st = compute_settling_time_from_mean(acf_mean, lags_seconds, conf_threshold)

    print(f"\n{label}:")
    print(f"  Cyclist trajectories used  : {len(acf_arr)}")
    print(f"  Mean zero-crossing lag     : {zc_mean:.3f} +/- {zc_std:.3f} s")
    print(f"  Mean trough lag            : {trough_lag:.3f} s")
    print(f"  Mean trough ACF value      : {trough_val:.3f}")
    print(f"  Settling time (mean ACF)   : {st:.3f} s")
    print(f"  Settling time (individual) : {st_mean:.3f} +/- {st_std:.3f} s")

print("=" * 65)

# Plotting
fig = plt.figure(figsize=(12, 8))
gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.32)

configs = [
    (acf_inner, "Inner Lane (2.5 m)",  
     zero_crossing_inner, settling_time_inner, signal_lengths_inner, 0),
    (acf_outer, "Outer Lane (3.75 m)", 
     zero_crossing_outer, settling_time_outer, signal_lengths_outer, 1),
]

for acf_arr, lane_label, zc_list, st_list, sl_list, row in configs:

    acf_mean   = np.mean(acf_arr, axis=0)
    acf_std    = np.std(acf_arr,  axis=0)
    trough_lag = lags_seconds[np.argmin(acf_mean)]
    zc_mean    = np.mean(zc_list)
    # Settling time from mean ACF
    mean_n = np.mean(sl_list)
    conf_threshold_plot = SETTLE_CONF_LEVEL / np.sqrt(mean_n)
    st_mean = compute_settling_time_from_mean(
        acf_mean, lags_seconds, conf_threshold_plot)

    # Left: Mean ACF + std band
    ax_l = fig.add_subplot(gs[row, 0])
    ax_l.axhline(0, color='gray', linestyle='--', linewidth=0.8)

    ax_l.fill_between(
        lags_seconds,
        acf_mean - acf_std,
        acf_mean + acf_std,
        alpha=0.3, color='steelblue',
        label='±1 std across cyclists'
    )
    ax_l.plot(lags_seconds, acf_mean,
              color='steelblue', linewidth=2, label='Mean ACF')
    
    # Confidence band shading
    ax_l.axhspan(-conf_threshold_plot, conf_threshold_plot, 
                 alpha=0.2, color='green',
                 label=f'95% white-noise band (±{conf_threshold_plot:.2f})')
    
    ax_l.axvline(zc_mean, color='red', linestyle=':', linewidth=1.2,
                 label=f'Zero-crossing: {zc_mean:.2f} s')
    ax_l.axvline(trough_lag, color='orange', linestyle=':', linewidth=1.2,
                 label=f'Trough: {trough_lag:.2f} s')

    # Settling time annotation
    ax_l.axvline(st_mean, color='green', linestyle=':', linewidth=1.2,
                 label=f'Settling time: {st_mean:.2f} s')

    ax_l.set_xlabel('Lag [s]')
    ax_l.set_ylabel('Autocorrelation')
    ax_l.set_title(f'Mean ACF — {lane_label}', fontweight='bold')
    ax_l.legend(fontsize=7.5)
    ax_l.set_xlim([0, ACF_WINDOW_SECONDS])
    ax_l.set_ylim([-0.55, 1.05])

    # Right: Individual ACF lines + mean
    ax_r = fig.add_subplot(gs[row, 1])
    ax_r.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    for acf_vals in acf_arr:
        ax_r.plot(lags_seconds, acf_vals,
                  color='steelblue', alpha=0.1, linewidth=0.8)
    ax_r.plot(lags_seconds, acf_mean,
              color='steelblue', linewidth=2, label='Mean ACF')
    ax_r.axhspan(-conf_threshold_plot, conf_threshold_plot,
                 alpha=0.2, color='green')
    ax_r.axvline(st_mean, color='green', linestyle=':', linewidth=1.5,
                 label=f'Mean settling: {st_mean:.2f} s')
    ax_r.set_xlabel('Lag [s]')
    ax_r.set_ylabel('Autocorrelation')
    ax_r.set_title(f'ACF per Cyclist — {lane_label}', fontweight='bold')
    ax_r.legend(fontsize=7.5)
    ax_r.set_xlim([0, ACF_WINDOW_SECONDS])
    ax_r.set_ylim([-0.55, 1.05])

fig.suptitle(
    'Temporal Symmetry of Acceleration Signal (with Lap Segmentation)\n'
    'Autocorrelation Function (ACF) — All Videos',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
# fig.savefig('../figures/Accel_ACF_temporal_symmetry_ALLvideos.pdf',
#             dpi=300, bbox_inches='tight')
# fig.savefig('../figures/Accel_ACF_temporal_symmetry_ALLvideos.png',
#             dpi=300, bbox_inches='tight')
# print("\nFigure saved.")
plt.show()

# #############################################################################
# MAIN R1: (ANALYSIS 2) Run-Length Analysis of Acceleration Bouts
#                       ALL VIDEOS
# #############################################################################
# Tolerance for sign identification — frames with |v_Accel| <= tol
# are considered neutral and terminate any active run
TOL = 0.1  # m/s^2

# Compute run lengths per cyclist, per video, separated by lane width
# 2.5 meters lane width
video_set_inner  = CRB_Config.videos[:-3]
accel_runs_inner = []
decel_runs_inner = []

# 3.75 meters lane width
video_set_outer  = CRB_Config.videos[-3:]
accel_runs_outer = []
decel_runs_outer = []

for video in CRB_Config.videos:
    for part in CRB_Config.video_parts_X[video]:

        # Load data
        df = pd.read_csv(CRB_Config.data_root + f"{video}_{part}.txt")
        grouped = df.groupby(by='Vehicle_ID')
        df['v_Accel'] = (grouped['v_Vel']
                         .diff(1)
                         .shift(-1)
                         .fillna(0) * CRB_Config.sampling_freq)

        # Clip to Grubbs-derived bounds per cyclist
        # (preserves temporal continuity, consistent with Analysis 1)
        outlier_idx = []
        for bike_id in df['Vehicle_ID'].unique():
            subdf = df[df['Vehicle_ID'] == bike_id].copy()
            outs = grubbs.two_sided_test_outliers(
                subdf['v_Accel'].to_numpy(), alpha=0.05)
            for out in outs:
                outlier_idx.append(
                    subdf[subdf['v_Accel'] == out].index.values[0])
        df_filtered = df.drop(index=outlier_idx)
        max_accel = df_filtered['v_Accel'].max()
        max_decel = df_filtered['v_Accel'].min()
        df_clipped = df.copy()
        df_clipped['v_Accel'] = df_clipped['v_Accel'].clip(
            lower=max_decel, upper=max_accel)

        # Determine lane width bucket
        if video in video_set_inner:
            ar_store = accel_runs_inner
            dr_store = decel_runs_inner
        elif video in video_set_outer:
            ar_store = accel_runs_outer
            dr_store = decel_runs_outer
        else:
            print(f"Warning: part '{part}' does not match lane tags. Skipping.")
            continue

        # Extract run lengths per cyclist
        for bike_id in df_clipped['Vehicle_ID'].unique():
            subdf = df_clipped[df_clipped['Vehicle_ID'] == bike_id]
            accel_signal = subdf['v_Accel'].to_numpy()

            a_runs, d_runs = extract_run_lengths(accel_signal, TOL)
            ar_store.extend(a_runs)
            dr_store.extend(d_runs)

# Convert to seconds
fs = CRB_Config.sampling_freq
accel_runs_inner_s = np.array(accel_runs_inner) / fs
decel_runs_inner_s = np.array(decel_runs_inner) / fs
accel_runs_outer_s = np.array(accel_runs_outer) / fs
decel_runs_outer_s = np.array(decel_runs_outer) / fs

# Summary statistics
print("=" * 65)
print("Run-Length Analysis Summary")
print(f"Tolerance: tol = {TOL} m/s^2")
print("=" * 65)

for label, ar_s, dr_s in [
    ("Inner lane (2.5 m)",  accel_runs_inner_s, decel_runs_inner_s),
    ("Outer lane (3.75 m)", accel_runs_outer_s, decel_runs_outer_s),
]:
    all_runs_s = np.concatenate([ar_s, dr_s])
    print(f"\n{label}:")
    print(f"  Total acceleration runs : {len(ar_s)}")
    print(f"  Total deceleration runs : {len(dr_s)}")
    print(f"  Accel run mean duration : {np.mean(ar_s):.3f} s  "
          f"| median: {np.median(ar_s):.3f} s  "
          f"| 95th pct: {np.percentile(ar_s, 95):.3f} s")
    print(f"  Decel run mean duration : {np.mean(dr_s):.3f} s  "
          f"| median: {np.median(dr_s):.3f} s  "
          f"| 95th pct: {np.percentile(dr_s, 95):.3f} s")
    print(f"  All runs mean duration  : {np.mean(all_runs_s):.3f} s  "
          f"| median: {np.median(all_runs_s):.3f} s  "
          f"| 95th pct: {np.percentile(all_runs_s, 95):.3f} s")

print("=" * 65)

# PLOTTING
# Determine common bin edges across all runs for comparability
all_runs_s_combined = np.concatenate([
    accel_runs_inner_s, decel_runs_inner_s,
    accel_runs_outer_s, decel_runs_outer_s
])
max_run_plot = np.percentile(all_runs_s_combined, 99)  # clip tail for clarity
bin_edges = np.arange(0, max_run_plot + 1/fs, 1/fs)   # one bin per frame

fig = plt.figure(figsize=(12, 8))
gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.32)

configs = [
    (accel_runs_inner_s, decel_runs_inner_s, "Inner Lane (2.5 m)",  0),
    (accel_runs_outer_s, decel_runs_outer_s, "Outer Lane (3.75 m)", 1),
]

for ar_s, dr_s, lane_label, row in configs:

    all_s = np.concatenate([ar_s, dr_s])
    mean_all   = np.mean(all_s)
    median_all = np.median(all_s)
    pct95_all  = np.percentile(all_s, 95)

    # ── Left: PDF histogram — acceleration vs deceleration ────────────────
    ax_l = fig.add_subplot(gs[row, 0])
    ax_l.hist(ar_s, bins=bin_edges, density=True,
              alpha=0.5, color='steelblue', label='Acceleration runs')
    ax_l.hist(dr_s, bins=bin_edges, density=True,
              alpha=0.5, color='coral',     label='Deceleration runs')
    ax_l.axvline(mean_all,   color='black',  linestyle='--', linewidth=1.2,
                 label=f'Mean: {mean_all:.2f} s')
    ax_l.axvline(median_all, color='gray',   linestyle='--', linewidth=1.2,
                 label=f'Median: {median_all:.2f} s')
    ax_l.axvline(pct95_all,  color='red',    linestyle=':', linewidth=1.2,
                 label=f'95th pct: {pct95_all:.2f} s')
    ax_l.set_xlabel('Run Duration [s]')
    ax_l.set_ylabel('Probability Density')
    ax_l.set_title(f'Run-Length PDF — {lane_label}', fontweight='bold')
    ax_l.legend(fontsize=8)
    ax_l.set_xlim([0, max_run_plot])

    # ── Right: Survival function (1-CDF) — log scale ──────────────────────
    ax_r = fig.add_subplot(gs[row, 1])
    for runs_s, color, label in [
        (ar_s, 'steelblue', 'Acceleration runs'),
        (dr_s, 'coral',     'Deceleration runs'),
        (all_s,'black',     'All runs'),
    ]:
        sorted_runs = np.sort(runs_s)
        survival    = 1 - np.arange(1, len(sorted_runs) + 1) / len(sorted_runs)
        ax_r.plot(sorted_runs, survival, color=color,
                  linewidth=1.5, label=label)
    ax_r.axvline(mean_all,  color='black', linestyle='--', linewidth=1.2,
                 label=f'Mean: {mean_all:.2f} s')
    ax_r.axvline(pct95_all, color='red',   linestyle=':',  linewidth=1.2,
                 label=f'95th pct: {pct95_all:.2f} s')
    ax_r.set_yscale('log')
    ax_r.set_xlabel('Run Duration [s]')
    ax_r.set_ylabel('Survival Function (log scale)')
    ax_r.set_title(f'Run-Length Survival — {lane_label}', fontweight='bold')
    ax_r.legend(fontsize=8)
    ax_r.set_xlim([0, max_run_plot])

fig.suptitle(
    f'Run-Length Analysis of Acceleration/Deceleration Bouts\n'
    f'All Videos | Tolerance: tol = {TOL} m/s²',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
# fig.savefig('../figures/RunLength_analysis_ALLvideos.pdf',
#             dpi=300, bbox_inches='tight')
# fig.savefig('../figures/RunLength_analysis_ALLvideos.png',
#             dpi=300, bbox_inches='tight')
# print("\nFigure saved.")
plt.show()

# #############################################################################
# MAIN R1: (ANALYSIS 3) Pseudo-state distribution by acceleration state
#                       ALL VIDEOS
# #############################################################################
TOL           = 0.01
DELTA         = 1.0   # density bin width, consistent with paper
MIN_OBS_STATE = 50    # per acceleration state per bin
MIN_OBS_AGG   = 100   # for aggregated mean — consistent with paper
# MAX_DENSITY   = 160
MAX_DENSITY   = 400

pfd_df_all_X = pd.read_csv("../data/CRB_PseudoTrafficStates_ALLVideos_V2.txt") 
# ── classify acceleration state ─────────────────────────────
pfd_df_all_X['Accel_State'] = 'neutral'
pfd_df_all_X.loc[pfd_df_all_X['v_Accel'] >  TOL, 'Accel_State'] = 'accel'
pfd_df_all_X.loc[pfd_df_all_X['v_Accel'] < -TOL, 'Accel_State'] = 'decel'
# Exclude outlier flow values
# pfd_df_all_X = pfd_df_all_X[pfd_df_all_X['Flow'] <= 3000]
pfd_df_all_X = pfd_df_all_X[pfd_df_all_X['TTD'] <= 0.001]
# ── END NEW ───────────────────────────────────────────────────────

fig = plt.figure(figsize=(12, 8))
gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.32)

lane_configs = [
    (CRB_Config.videos[:-3],  "Inner Lane (2.5 m)",  0, 2.5),
    (CRB_Config.videos[-3:],  "Outer Lane (3.75 m)", 1, 3.75),
]

for video_set, lane_label, col, lane_width in lane_configs:

    df_lane = pfd_df_all_X[
        pfd_df_all_X['Video'].isin(video_set)].copy()

    # Reclassify with TOL = 0.01
    df_lane['Accel_State'] = 'neutral'
    df_lane.loc[df_lane['v_Accel'] >  TOL, 'Accel_State'] = 'accel'
    df_lane.loc[df_lane['v_Accel'] < -TOL, 'Accel_State'] = 'decel'
    
    # Renormalize pseudo-states
    df_lane['Density'] = df_lane['Density'] * lane_width
    df_lane['Flow'] = df_lane['Flow'] * lane_width
    df_lane['Density'] = df_lane['Density'] / (df_lane['Polar_Y_Dist'] + 0.8)
    df_lane['Flow'] = df_lane['Flow'] / (df_lane['Polar_Y_Dist'] + 0.8)

    # Assign density bins
    bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
    bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
    df_lane['Density_Bin'] = pd.cut(
        df_lane['Density'], bins=bins,
        labels=bin_centers).astype(float)

    # Compute mean flow per bin per state
    dfs = {}
    for state in ['accel', 'decel']:
        grp = (df_lane[df_lane['Accel_State'] == state]
               .groupby('Density_Bin')['Flow']
               .agg(['mean', 'count'])
               .reset_index()
               .rename(columns={'mean':  f'q_{state}',
                                'count': f'n_{state}'}))
        grp = grp[grp[f'n_{state}'] >= MIN_OBS_STATE]
        dfs[state] = grp

    # Aggregated mean — all states, consistent with paper
    agg = (df_lane.groupby('Density_Bin')['Flow']
           .agg(['mean', 'count'])
           .reset_index()
           .rename(columns={'mean': 'q_agg', 'count': 'n_agg'}))
    agg = agg[agg['n_agg'] >= MIN_OBS_AGG]

    # Merge accel and decel for ratio computation
    merged = dfs['accel'].merge(dfs['decel'], on='Density_Bin', how='inner')
    merged['ratio'] = merged['q_accel'] / merged['q_decel']

    # ── Top row: Flow-density scatter ─────────────────────────────────
    ax_top = fig.add_subplot(gs[0, col])

    # Aggregated mean as reference line
    ax_top.scatter(agg['Density_Bin'], agg['q_agg'],
                   color='black', s=10, alpha=0.5,
                   label='Aggregated (true) state', zorder=4)

    # Accel and decel scatter
    ax_top.scatter(dfs['accel']['Density_Bin'], dfs['accel']['q_accel'],
                   color='steelblue', s=20, alpha=0.8,
                   marker='^', label='Accelerating', zorder=2)
    ax_top.scatter(dfs['decel']['Density_Bin'], dfs['decel']['q_decel'],
                   color='coral', s=20, alpha=0.8,
                   marker='v', label='Decelerating', zorder=3)

    ax_top.set_xlabel('Density [bic/km/m]')
    ax_top.set_ylabel('Mean Flow [bic/h/m]')
    ax_top.set_title(f'Mean Flow by Platoon State\n{lane_label}',
                     fontweight='bold')
    ax_top.legend(fontsize=8)
    ax_top.set_xlim([0, MAX_DENSITY])
    ax_top.set_ylim(bottom=0)

    # ── Bottom row: Ratio q_accel / q_decel ───────────────────────────
    ax_bot = fig.add_subplot(gs[1, col])

    # Reference lines
    ax_bot.axhline(1.0, color='black', linestyle='--',
                   linewidth=1.2, label='Perfect symmetry (ratio = 1)',
                   zorder=5)
    ax_bot.axhspan(0.9, 1.1, alpha=0.12, color='green',
                   label='±10% band')

    # Color points by distance from 1.0
    colors = ['steelblue' if r >= 1.0 else 'coral'
              for r in merged['ratio']]
    ax_bot.scatter(merged['Density_Bin'], merged['ratio'],
                   c=colors, s=25, alpha=0.8, zorder=3)

    # Mean ratio annotation
    mean_ratio = merged['ratio'].mean()
    std_ratio  = merged['ratio'].std()
    ax_bot.axhline(mean_ratio, color='darkgreen', linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')

    ax_bot.set_xlabel('Density [bic/km/m]')
    ax_bot.set_ylabel('Ratio  q$_{accel}$ / q$_{decel}$')
    ax_bot.set_title(f'Flow Symmetry Ratio\n{lane_label}',
                     fontweight='bold')
    ax_bot.legend(fontsize=8)
    ax_bot.set_xlim([0, MAX_DENSITY])
    ax_bot.set_ylim([0.5, 1.5])

    # ── Summary ───────────────────────────────────────────────────────
    pct_10 = ((merged['ratio'] > 0.9) & 
              (merged['ratio'] < 1.1)).sum() / len(merged) * 100
    pct_20 = ((merged['ratio'] > 0.8) & 
              (merged['ratio'] < 1.2)).sum() / len(merged) * 100
    print(f"\n{lane_label}:")
    print(f"  Bins with both states     : {len(merged)}")
    print(f"  Mean ratio q_accel/q_decel: {mean_ratio:.3f} +/- {std_ratio:.3f}")
    print(f"  Bins within ±10% of 1.0  : {pct_10:.1f}%")
    print(f"  Bins within ±20% of 1.0  : {pct_20:.1f}%")

fig.suptitle(
    'Validation of Acceleration-Deceleration Symmetry\n'
    'in Pseudo-State Flow Estimates — All Videos',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
# fig.savefig('../figures/Analysis3_FlowRatio_AccelDecel_ALLVideos.pdf',
#             dpi=300, bbox_inches='tight')
# fig.savefig('../figures/Analysis3_FlowRatio_AccelDecel_ALLVideos.png',
#             dpi=300, bbox_inches='tight')
# print("\nFigure saved.")
plt.show()
sys.exit(1)

# from matplotlib.patches import Patch
# fig = plt.figure(figsize=(12, 8))
# gs  = gridspec.GridSpec(2, 1, hspace=0.45)

# N_SKIP         = 20     # wider bins for visualization only
# DELTA_AGG      = 1.0    # aggregation bin width — consistent with paper
# # offset         = DELTA_VIZ * 0.18

# for video_set, lane_label, row, lane_width in lane_configs:

#     df_lane = pfd_df_all_X[
#         pfd_df_all_X['Video'].isin(video_set)].copy()

#     # Reclassify
#     df_lane['Accel_State'] = 'neutral'
#     df_lane.loc[df_lane['v_Accel'] >  TOL, 'Accel_State'] = 'accel'
#     df_lane.loc[df_lane['v_Accel'] < -TOL, 'Accel_State'] = 'decel'
    
#     # Renormalize pseudo-states
#     df_lane['Density'] = df_lane['Density'] * lane_width
#     df_lane['Flow'] = df_lane['Flow'] * lane_width
#     df_lane['Density'] = df_lane['Density'] / (df_lane['Polar_Y_Dist'] + 0.8)
#     df_lane['Flow'] = df_lane['Flow'] / (df_lane['Polar_Y_Dist'] + 0.8)

#     # Single binning grid throughout
#     bins_agg = np.arange(0, MAX_DENSITY + DELTA_AGG, DELTA_AGG)
#     bin_centers_agg = np.arange(0, MAX_DENSITY, DELTA_AGG) + DELTA_AGG / 2
#     df_lane['Density_Bin_Agg'] = pd.cut(
#         df_lane['Density'], bins=bins_agg,
#         labels=bin_centers_agg).astype(float)
    
#     # Aggregated scatter — all bins with MIN_OBS_AGG
#     agg = (df_lane.groupby('Density_Bin_Agg')['Flow']
#            .agg(['mean', 'count'])
#            .reset_index()
#            .rename(columns={'mean': 'q_agg', 'count': 'n_agg'}))
#     agg = agg[agg['n_agg'] >= MIN_OBS_AGG]
    
#     # Valid density range
#     valid_min = agg['Density_Bin_Agg'].min()
#     valid_max = agg['Density_Bin_Agg'].max()
    
#     # All valid bin centers from aggregation grid
#     all_valid_centers = sorted(agg['Density_Bin_Agg'].unique())
    
#     # Subsample every N-th for box display
#     box_bin_centers = all_valid_centers[::N_SKIP]
    
#     offset    = DELTA_AGG * N_SKIP * 0.18
#     box_width = DELTA_AGG * N_SKIP * 0.3
    
#     # Collect box data — one box per selected bin center, no pooling
#     accel_boxes         = []
#     decel_boxes         = []
#     box_positions_accel = []
#     box_positions_decel = []
#     box_centers         = []
    
#     for bc in box_bin_centers:
#         # Exact bin — no pooling
#         df_bin = df_lane[df_lane['Density_Bin_Agg'] == bc]
    
#         accel_vals = df_bin[df_bin['Accel_State'] == 'accel']['Flow'].values
#         decel_vals = df_bin[df_bin['Accel_State'] == 'decel']['Flow'].values
    
#         if len(accel_vals) >= MIN_OBS_STATE and \
#            len(decel_vals) >= MIN_OBS_STATE:
#             accel_boxes.append(accel_vals)
#             decel_boxes.append(decel_vals)
#             box_positions_accel.append(bc - offset)
#             box_positions_decel.append(bc + offset)
#             box_centers.append(bc)
    
#     # Draw boxes and scatter — now perfectly aligned
#     ax = fig.add_subplot(gs[row, 0])
    
#     bp_accel = ax.boxplot(
#         accel_boxes,
#         positions=box_positions_accel,
#         widths=box_width,
#         patch_artist=True,
#         showfliers=False,
#         boxprops=dict(facecolor='steelblue', alpha=0.6, linewidth=0.8),
#         medianprops=dict(color='navy', linewidth=1.5),
#         whiskerprops=dict(color='steelblue', linewidth=0.8),
#         capprops=dict(color='steelblue', linewidth=0.8),
#     )
#     bp_decel = ax.boxplot(
#         decel_boxes,
#         positions=box_positions_decel,
#         widths=box_width,
#         patch_artist=True,
#         showfliers=False,
#         boxprops=dict(facecolor='coral', alpha=0.6, linewidth=0.8),
#         medianprops=dict(color='darkred', linewidth=1.5),
#         whiskerprops=dict(color='coral', linewidth=0.8),
#         capprops=dict(color='coral', linewidth=0.8),
#     )
    
#     # Aggregated scatter — uses same bin centers, perfectly aligned
#     ax.scatter(agg['Density_Bin_Agg'], agg['q_agg'],
#                color='black', s=8, alpha=0.6, zorder=5,
#                label='Aggregated state (δκ=0.3)')
    
#     # X-axis ticks at box centers only
#     ax.set_xticks(box_centers)
#     ax.set_xticklabels(
#         [f'{bc:.1f}' for bc in box_centers],
#         rotation=45, ha='right', fontsize=8
#     )
#     ax.set_xlim([valid_min - DELTA_AGG * N_SKIP,
#                  valid_max + DELTA_AGG * N_SKIP])
    
#     # Legend
#     legend_elements = [
#         Patch(facecolor='steelblue', alpha=0.6, label='Accelerating'),
#         Patch(facecolor='coral',     alpha=0.6, label='Decelerating'),
#         plt.Line2D([0], [0], marker='o', color='w',
#                    markerfacecolor='black', markersize=5,
#                    label='Aggregated state (δκ=0.3)'),
#     ]
#     ax.legend(handles=legend_elements, fontsize=9)

#     ax.set_xlabel('Density [bic/km/m]')
#     ax.set_ylabel('Flow [bic/h/m]')
#     ax.set_title(
#         f'Pseudo-State Flow Distribution by Platoon State\n'
#         f'{lane_label}  '
#         f'(box bins: δκ={N_SKIP*DELTA_AGG}, aggregation: δκ={DELTA_AGG})',
#         fontweight='bold')
#     ax.set_ylim(bottom=0)

#     # Summary
#     median_ratios = []
#     for a_vals, d_vals in zip(accel_boxes, decel_boxes):
#         if np.median(d_vals) > 0:
#             median_ratios.append(np.median(a_vals) / np.median(d_vals))
#     print(f"\n{lane_label}:")
#     print(f"  Bins plotted              : {len(box_centers)}")
#     print(f"  Mean median ratio         : "
#           f"{np.mean(median_ratios):.3f} +/- {np.std(median_ratios):.3f}")
#     print(f"  Within ±10% of 1.0       : "
#           f"{np.mean(np.abs(np.array(median_ratios)-1)<0.1)*100:.1f}%")
#     print(f"  Within ±20% of 1.0       : "
#           f"{np.mean(np.abs(np.array(median_ratios)-1)<0.2)*100:.1f}%")

# fig.suptitle(
#     'Validation of Acceleration-Deceleration Symmetry\n'
#     'Pseudo-State Flow Distribution in Flow-Density Plane — All Videos',
#     fontweight='bold', fontsize=13
# )
# fig.tight_layout()
# # fig.savefig('../figures/Analysis3_BoxPlot_AccelDecel_ALLVideos.pdf',
# #             dpi=300, bbox_inches='tight')
# # fig.savefig('../figures/Analysis3_BoxPlot_AccelDecel_ALLVideos.png',
# #             dpi=300, bbox_inches='tight')
# # print("\nFigure saved.")
# plt.show()