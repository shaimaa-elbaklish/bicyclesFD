"""
Lateral width estimator for 2D bicycle trajectories on a circular track.

Computes wᵢ(t) — the effective lateral width [m] for each bicycle at each
frame — using a boundary-corrected KDE of radial positions within an
asymmetric angular band around the ego bicycle.

    wᵢ(t) = 1 / n̂⊥(yᵢ, t)

where:
    n̂⊥(yᵢ) = (1 / cᵢ) · Σⱼ∈band Kₕ(yᵢ − yⱼ)   [bic/m]
    cᵢ      = Φ((r_out − yᵢ)/h) − Φ((r_in − yᵢ)/h)   (boundary correction)
    Kₕ(u)  = (1/h) · φ(u/h)                            (Gaussian kernel)

Inputs required per row
-----------------------
    Polar_X_Int : cumulative angle [rad], CCW, no wrap-around
    Polar_Y     : radial distance from track center [m]

Parameters
----------
r_in : float
    Inner track radius [m].
r_out : float
    Outer track radius [m].
h : float
    KDE bandwidth [m]. Default 0.8m (= one handlebar width).
    Physically: the lateral distance at which a neighbor contributes
    ~60% as much as one at the same position.
band_ahead_deg : float
    Angular band ahead of ego bicycle [degrees]. Default 10°.
band_behind_deg : float
    Angular band behind ego bicycle [degrees]. Default 5°.

Output
------
Adds two columns to the dataframe:
    w_i    : effective lateral width [m], capped at track width W = r_out - r_in
    N_band : number of bicycles in the angular band (diagnostic)
"""

"""
Longitudinal spacing estimator sᵢ for 2D bicycle trajectories on a
circular track.
 
Estimates sᵢ [m] per bicycle per frame using a half-normal kernel in
the angular (longitudinal) direction, weighted by lateral coincidence.
 
Formula
-------
    n̂∥(xᵢ) = Σⱼ Kₕ∥⁺(uⱼ) · wⱼ          [bic/rad]
 
    Kₕ∥⁺(u) = (2/h∥ᵢ) · φ(u/h∥ᵢ),  u > 0   half-normal, forward only
    wⱼ       = φ(vⱼ/h_c) / φ(0)              lateral coincidence weight ∈ [0,1]
 
    uⱼ   = Polar_X_Int_j − Polar_X_Int_i   [rad]  longitudinal separation
    vⱼ   = Polar_Y_j     − Polar_Y_i       [m]    lateral separation
    h∥ᵢ  = reach_m / (n_sigma × Polar_Y_i) [rad]  radius-adaptive bandwidth
    sᵢ   = Polar_Y_i / n̂∥                  [m]    arc-length conversion
 
Lateral coincidence weight wⱼ:
    vⱼ = 0.0m → wⱼ = 1.000  (same radial position, full contribution)
    vⱼ = 0.4m → wⱼ = 0.607  (half handlebar width)
    vⱼ = 0.8m → wⱼ = 0.135  (one full handlebar width, nearly excluded)
    vⱼ > 1.2m → wⱼ ≈ 0      (different lane, negligible)
 
All forward neighbors on the track contribute, weighted by the half-normal
kernel which decays naturally with angular distance. No hard cutoff is applied —
NaNs only occur if a bicycle has no forward neighbors at all, which is impossible
on a circular track with N ≥ 2 bicycles.
 
Parameters
----------
r_out       : float — outer track radius [m]  (r_in = r_out - track_width)
track_width : float — track width [m]
h_c         : float — lateral coincidence bandwidth [m], default 0.4
reach_m     : float — longitudinal interaction range at n_sigma·σ [m], default 10
n_sigma     : int   — σ multiplier for h∥ᵢ, default 2
 
Required dataframe columns
--------------------------
    Frame_ID     : frame identifier
    Polar_X_Int  : cumulative angle CCW [rad], no wrap-around
    Polar_Y      : radial distance from track center [m]
 
Output
------
Adds two columns to the dataframe:
    s_i    : longitudinal spacing [m]
    N_long : number of forward neighbors (diagnostic)
"""


import numpy as np
import pandas as pd
from scipy.stats import norm


# φ(0) = 1/√(2π), precomputed once
_PHI_0 = norm.pdf(0.0)


# ── Core functions ─────────────────────────────────────────────────────────

def _boundary_correction(y_i: float, r_in: float, r_out: float, h: float) -> float:
    """
    cᵢ = Φ((r_out − yᵢ)/h) − Φ((r_in − yᵢ)/h)

    Fraction of the Gaussian kernel mass that falls within [r_in, r_out].
    Equals ~1.0 at track center, smaller near the walls.
    """
    c = norm.cdf((r_out - y_i) / h) - norm.cdf((r_in - y_i) / h)
    return max(c, 1e-6)   # numerical safety


def _kde_at_y_i(y_i: float, y_band: np.ndarray, h: float, c_i: float) -> float:
    """
    Boundary-corrected KDE evaluated at y_i.

    n̂⊥(yᵢ) = (1/cᵢ) · Σⱼ∈band (1/h) · φ((yᵢ − yⱼ)/h)   [bic/m]
    """
    kernel_vals = norm.pdf((y_i - y_band) / h) / h
    return kernel_vals.sum() / c_i


# ── Per-frame computation ──────────────────────────────────────────────────

def compute_w_i_frame(
    frame_df: pd.DataFrame,
    r_in: float,
    r_out: float,
    h: float = 0.8,
    band_ahead_deg: float = 10.0,
    band_behind_deg: float = 5.0,
) -> pd.DataFrame:
    """
    Compute wᵢ for all bicycles in a single frame.

    Parameters
    ----------
    frame_df : DataFrame for one frame. Required columns:
               Polar_X_Int, Polar_Y
    r_in, r_out : inner/outer track radii [m]
    h           : KDE bandwidth [m]
    band_ahead_deg, band_behind_deg : angular band [degrees]

    Returns
    -------
    frame_df with two new columns: w_i [m], N_band
    """
    band_ahead_rad  = np.deg2rad(band_ahead_deg)
    band_behind_rad = np.deg2rad(band_behind_deg)
    W = r_out - r_in   # track width [m]

    polar_x = frame_df["Polar_X_Int"].values
    polar_y = frame_df["Polar_Y"].values
    n       = len(frame_df)

    w_i_arr    = np.full(n, np.nan)
    n_band_arr = np.zeros(n, dtype=int)

    for idx in range(n):
        x_i = polar_x[idx]
        y_i = polar_y[idx]

        # ── band selection ─────────────────────────────────────────────
        # Polar_X_Int is cumulative → no modular arithmetic needed
        delta_x          = polar_x - x_i
        in_band          = (delta_x >= -band_behind_rad) & (delta_x <= band_ahead_rad)
        n_band_arr[idx]  = in_band.sum()
        y_band           = polar_y[in_band]

        # ── boundary correction ────────────────────────────────────────
        c_i = _boundary_correction(y_i, r_in, r_out, h)

        # ── KDE → lateral density → width ─────────────────────────────
        n_hat       = _kde_at_y_i(y_i, y_band, h, c_i)   # [bic/m]
        w_i         = 1.0 / n_hat                          # [m]
        w_i_arr[idx] = min(w_i, W)                         # cap at track width

    result           = frame_df.copy()
    result["w_i"]    = w_i_arr
    result["N_band"] = n_band_arr
    return result


# ── Full dataframe computation ─────────────────────────────────────────────

def compute_w_i(
    df: pd.DataFrame,
    r_in: float,
    r_out: float,
    h: float = 0.8,
    band_ahead_deg: float = 10.0,
    band_behind_deg: float = 5.0,
) -> pd.DataFrame:
    """
    Compute wᵢ(t) for all bicycles across all frames.

    Parameters
    ----------
    df : full trajectory dataframe. Required columns:
         Frame_ID, Polar_X_Int, Polar_Y
    r_in, r_out : inner/outer track radii [m]
    h           : KDE bandwidth [m], default 0.8
    band_ahead_deg  : angular band ahead [degrees], default 10
    band_behind_deg : angular band behind [degrees], default 5

    Returns
    -------
    Original dataframe with two new columns:
        w_i    : effective lateral width [m]
        N_band : number of bicycles in angular band (diagnostic)
    """
    results = []

    for _, frame_df in df.groupby("Frame_ID", sort=True):
        frame_result = compute_w_i_frame(
            frame_df,
            r_in=r_in,
            r_out=r_out,
            h=h,
            band_ahead_deg=band_ahead_deg,
            band_behind_deg=band_behind_deg,
        )
        results.append(frame_result)

    return pd.concat(results).sort_index()


# ── Kernel helpers ─────────────────────────────────────────────────────────
 
def _half_normal_kernel(u: np.ndarray, h: float) -> np.ndarray:
    """
    Half-normal kernel (forward-only).
    Kₕ⁺(u) = (2/h) · φ(u/h)  for u > 0, else 0.
 
    Parameters
    ----------
    u : angular separations [rad], positive = ahead of ego
    h : bandwidth [rad]
 
    Returns
    -------
    kernel values [bic/rad]
    """
    return np.where(u > 0, 2.0 * norm.pdf(u / h) / h, 0.0)
 
 
def _lateral_coincidence_weight(v: np.ndarray, h_c: float) -> np.ndarray:
    """
    Lateral coincidence weight, dimensionless in [0, 1].
    wⱼ = φ(vⱼ/h_c) / φ(0)
 
    Full weight (1.0) when laterally coincident (v=0).
    Decays to near-zero beyond two handlebar widths (~1.6m).
 
    Parameters
    ----------
    v   : lateral separations [m], signed (Polar_Y_j - Polar_Y_i)
    h_c : coincidence bandwidth [m]
 
    Returns
    -------
    weights in [0, 1], dimensionless
    """
    return norm.pdf(v / h_c) / _PHI_0
 
 
# ── Per-frame computation ──────────────────────────────────────────────────
 
def compute_s_i_frame(
    frame_df: pd.DataFrame,
    r_out: float,
    track_width: float,
    h_c: float = 0.4,
    reach_m: float = 10.0,
    n_sigma: int = 2,
) -> pd.DataFrame:
    """
    Compute sᵢ for all bicycles in a single frame.
 
    Parameters
    ----------
    frame_df    : DataFrame for one frame.
                  Required columns: Polar_X_Int [rad], Polar_Y [m]
    r_out       : outer track radius [m]
    track_width : track width [m]  →  r_in = r_out - track_width
    h_c         : lateral coincidence bandwidth [m], default 0.4
    reach_m     : longitudinal interaction range at n_sigma·σ [m], default 10
    n_sigma     : σ multiplier for h∥ᵢ, default 2
 
    Returns
    -------
    frame_df with two added columns: s_i [m], N_long [int]
    """
    polar_x = frame_df["Polar_X_Int"].values
    polar_y = frame_df["Polar_Y"].values
    n       = len(frame_df)
 
    s_i_arr    = np.full(n, np.nan)
    n_long_arr = np.zeros(n, dtype=int)
 
    for idx in range(n):
        x_i     = polar_x[idx]
        y_i     = polar_y[idx]
        delta_x = polar_x - x_i
 
        # forward neighbors: strictly ahead in Polar_X_Int (positive delta)
        # for the lap leader (largest Polar_X_Int), no forward neighbor exists
        # in the raw cumulative angle — add one lap (2π) to all bicycles
        # with negative delta_x so they wrap around as forward neighbors
        delta_x_wrapped = np.where(delta_x <= 0, delta_x + 2 * np.pi, delta_x)
        delta_x_wrapped[idx] = 0.0          # exclude self
 
        fwd_mask        = delta_x_wrapped > 0
        fwd_mask[idx]   = False
        n_long_arr[idx] = fwd_mask.sum()
 
        if fwd_mask.sum() == 0:
            # only possible if N=1 in the frame
            s_i_arr[idx] = np.nan
            continue
 
        u_j = delta_x_wrapped[fwd_mask]    # angular separations [rad], > 0
        v_j = polar_y[fwd_mask] - y_i     # lateral separations [m], signed
 
        # radius-adaptive longitudinal bandwidth [rad]
        h_long_i = reach_m / (n_sigma * y_i)
 
        # half-normal longitudinal kernel [bic/rad]
        long_k = _half_normal_kernel(u_j, h_long_i)
 
        # lateral coincidence weight [dimensionless, 0–1]
        lat_w = _lateral_coincidence_weight(v_j, h_c)
 
        # n̂∥ = Σⱼ Kₕ∥⁺(uⱼ) · wⱼ  [bic/rad]
        n_hat_long = (long_k * lat_w).sum()
 
        # arc-length conversion: sᵢ [m] = Polar_Y_i [m/rad] / n̂∥ [bic/rad]
        s_i_arr[idx] = y_i / n_hat_long
 
    result           = frame_df.copy()
    result["s_i"]    = s_i_arr
    result["N_long"] = n_long_arr
    return result
 
 
# ── Full dataframe computation ─────────────────────────────────────────────
 
def compute_s_i(
    df: pd.DataFrame,
    r_out: float,
    track_width: float,
    h_c: float = 0.4,
    reach_m: float = 10.0,
    n_sigma: int = 2,
) -> pd.DataFrame:
    """
    Compute sᵢ for all bicycles across all frames.
 
    Parameters
    ----------
    df          : full trajectory dataframe.
                  Required columns: Frame_ID, Polar_X_Int [rad], Polar_Y [m]
    r_out       : outer track radius [m]
    track_width : track width [m]
    h_c         : lateral coincidence bandwidth [m], default 0.4
    reach_m     : longitudinal interaction range at n_sigma·σ [m], default 10
    n_sigma     : σ multiplier, default 2
 
    Returns
    -------
    Original dataframe with two added columns:
        s_i    : longitudinal spacing [m]
        N_long : number of forward neighbors (diagnostic)
    """
    results = []
 
    for _, frame_df in df.groupby("Frame_ID", sort=True):
        results.append(
            compute_s_i_frame(
                frame_df,
                r_out=r_out,
                track_width=track_width,
                h_c=h_c,
                reach_m=reach_m,
                n_sigma=n_sigma,
            )
        )
 
    return pd.concat(results).sort_index()



# # ── Smoke test ─────────────────────────────────────────────────────────────

# if __name__ == "__main__":
#     rng = np.random.default_rng(42)

#     R_IN, R_OUT = 15.0, 17.5   # W = 2.5m
#     N_BIC, N_FRAMES = 40, 3    # 40 bics → ~9° spacing → multiple in band

#     records = []
#     for frame in range(N_FRAMES):
#         for bic in range(N_BIC):
#             records.append({
#                 "Vehicle_ID":  bic,
#                 "Frame_ID":    frame,
#                 "Polar_X_Int": bic * (2 * np.pi / N_BIC) + frame * 0.02,
#                 "Polar_Y":     rng.uniform(R_IN, R_OUT),
#             })

#     df_test = pd.DataFrame(records)
#     df_out  = compute_w_i(df_test, r_in=R_IN, r_out=R_OUT, h=0.8)

#     print(df_out[["Vehicle_ID", "Frame_ID", "Polar_Y",
#                   "N_band", "w_i"]].round(3).head(20).to_string())
#     print(f"\nw_i [m]:  mean={df_out['w_i'].mean():.3f}  "
#           f"min={df_out['w_i'].min():.3f}  max={df_out['w_i'].max():.3f}")
#     print(f"N_band:   min={df_out['N_band'].min()}  max={df_out['N_band'].max()}")
#     print(f"\nTrack width W = {R_OUT - R_IN}m  →  w_i capped at {R_OUT - R_IN}m")
#     print(f"Rows where w_i == W (cap active): {(df_out['w_i'] >= R_OUT - R_IN).sum()}")


# # ── Smoke test ─────────────────────────────────────────────────────────────
 
# if __name__ == "__main__":
#     import numpy as np
 
#     R_OUT       = 15.0
#     TRACK_W     = 2.5
#     R_IN        = R_OUT - TRACK_W    # 12.5m
#     MEAN_R      = (R_OUT + R_IN) / 2 # 13.75m
 
#     print("=" * 60)
#     print("Test 1: all bicycles at same Polar_Y (single-file)")
#     print("  Expected s_i ≈ arc spacing at that radius")
#     print("=" * 60)
 
#     for n_bic in [5, 10, 15, 22]:
#         records = []
#         for bic in range(n_bic):
#             records.append({
#                 "Frame_ID":    0,
#                 "Polar_X_Int": bic * (2 * np.pi / n_bic),
#                 "Polar_Y":     MEAN_R,
#             })
#         df_test   = pd.DataFrame(records)
#         df_out    = compute_s_i(df_test, r_out=R_OUT, track_width=TRACK_W)
#         arc_sp    = (2 * np.pi / n_bic) * MEAN_R
#         valid     = df_out["s_i"].dropna()
#         print(f"  N={n_bic:2d} | arc_spacing={arc_sp:.2f}m | "
#               f"s_i mean={valid.mean():.2f}m | "
#               f"N_long min={df_out['N_long'].min()} max={df_out['N_long'].max()} | "
#               f"NaN={df_out['s_i'].isna().sum()}")
 
#     print()
#     print("=" * 60)
#     print("Test 2: two lateral groups (inner/outer lane)")
#     print("  Bicycles in different lanes should contribute less")
#     print("=" * 60)
 
#     rng = np.random.default_rng(0)
#     N_BIC = 12
#     records = []
#     for bic in range(N_BIC):
#         angle = bic * (2 * np.pi / N_BIC)
#         # alternate inner/outer lane
#         r = R_IN + 0.5 if bic % 2 == 0 else R_OUT - 0.5
#         records.append({
#             "Frame_ID":    0,
#             "Polar_X_Int": angle,
#             "Polar_Y":     r,
#         })
 
#     df_test = pd.DataFrame(records)
#     df_out  = compute_s_i(df_test, r_out=R_OUT, track_width=TRACK_W)
#     print(df_out[["Polar_X_Int", "Polar_Y", "N_long", "s_i"]].round(3).to_string())
#     print(f"\ns_i mean={df_out['s_i'].mean():.3f}m  "
#           f"(arc spacing at mean r = {(2*np.pi/N_BIC)*MEAN_R:.2f}m)")


# #############################################################################
# CONSTANTS + METHODS
# #############################################################################
import gc
import sys
import matplotlib.pyplot as plt
from _constants import CRB_Config
CRB_Config = CRB_Config()

seed_value = 42
np.random.seed(seed_value)

# for voronoi
NUM_SECTORS = 8

# for aggregation
NORM_COL      = "w_i" # "Effective_Width" or "Polar_Y_Dist" or "Lane_Width" or "w_i"
HEADWAY_COL   = "s_i" # "Space_Hdwy" or "s_i"
LEADER1_ONLY  = False
DELTA         = 1.0   # density bin width
MIN_OBS_AGG   = 50    # for aggregated mean
MAX_DENSITY   = 400

# to classify acceleration state
ATOL = 0.1  # m/s^2, consistent with Analysis 2

# lane configurations
LANE_CONFIGS  = {
    'Inner Lane (2.5 m)':  {'videos': CRB_Config.videos[:-3], 'width': 2.5},
    'Outer Lane (3.75 m)': {'videos': CRB_Config.videos[-3:],  'width': 3.75},
}
# Assign lane config label
def assign_lane(row):
    for label, cfg in LANE_CONFIGS.items():
        if row['Video'] in cfg['videos']:
            return label
    return None


def compute_pseudo_states_pfd_N2(df: pd.DataFrame, lane_width: float, 
                                 norm_col:str = "Polar_Y_Dist", 
                                 config = CRB_Config) -> pd.DataFrame:
    subdf = df.copy()
    subdf = subdf.sort_values(by=['Vehicle_ID', 'Frame_ID'], ascending=True)
    subdf = subdf.reset_index().drop(columns='index')
    
    # Round to reduce numerical noise in pseudo-state computation 
    subdf['Polar_X_Int'] = subdf['Polar_X_Int'].round(4)   # radians
    subdf['Polar_Y']     = subdf['Polar_Y'].round(2)       # meters
    subdf['Space_Hdwy']  = pd.to_numeric(subdf['Space_Hdwy'], errors='coerce')
    subdf['Space_Hdwy']  = subdf['Space_Hdwy'].round(2)    # meters

    subdf[['Next_Polar_X_Int', 'Next_Polar_Y', 'Next_Lane_Y']] = subdf.groupby('Vehicle_ID')[['Polar_X_Int', 'Polar_Y', 'Lane_Y']].shift(-1)
    subdf[['Next_Space_Hdwy', 'Next_Cartesian_Space_Hdwy']] = subdf.groupby('Vehicle_ID')[['Space_Hdwy', 'Cartesian_Space_Hdwy']].shift(-1)
    subdf[['Next_Polar_Y_Dist', 'Next_Effective_Width']] = subdf.groupby('Vehicle_ID')[['Polar_Y_Dist', 'Effective_Width']].shift(-1)
    subdf[['next_s_i', 'next_w_i']] = subdf.groupby('Vehicle_ID')[['s_i', 'w_i']].shift(-1)
    subdf['Next_Preceding'] = subdf.groupby('Vehicle_ID')['Preceding'].shift(-1)
    subdf = subdf.drop(subdf[subdf["Frame_ID"]==subdf["Frame_ID"].max()].index)
    subdf = subdf.dropna()
    subdf = subdf[subdf["Lane_X"] >= config.circle_outer_radius - lane_width]
    
    FPS = config.sampling_freq
    num_vehicles = 2
    avg_bike_length = 1.8 # m 
    grouped = subdf[["Global_Time", "Vehicle_ID", "Preceding", "Polar_X", "Time_Hdwy",
                     "Polar_X_Int", "Next_Polar_X_Int", "Polar_Y", "Next_Polar_Y", 
                     "Space_Hdwy", "Next_Space_Hdwy", "Lane_Y", "Next_Lane_Y",
                     "Cartesian_Space_Hdwy", "Next_Cartesian_Space_Hdwy",
                     "Polar_Y_Dist", "Next_Polar_Y_Dist", 
                     "Effective_Width", "Next_Effective_Width", 
                     "w_i", "next_w_i", "s_i", "next_s_i",
                     "Lateral_Inner_ID", "Lateral_Outer_ID", "Delta_Y_Inner", "Delta_Y_Outer",
                     "Next_Preceding", "Leader_Problem", "v_Accel"]].copy()
    
    grouped["TTT"] =  (1/FPS) * (num_vehicles-1) / 3600.0 # hour
    grouped["x0"] = grouped["Polar_X_Int"] * 0.5*(grouped["Polar_Y"] + grouped["Next_Polar_Y"])
    grouped["xt"] = grouped["Next_Polar_X_Int"] * 0.5*(grouped["Polar_Y"] + grouped["Next_Polar_Y"])
    
    if HEADWAY_COL == "Space_Hdwy":
        grouped["xL0"] = grouped["x0"] + grouped["Space_Hdwy"]
        grouped["xLt"] = grouped["xt"] + grouped["Next_Space_Hdwy"]
    elif HEADWAY_COL == "s_i":
        grouped["xL0"] = grouped["x0"] + grouped["s_i"]
        grouped["xLt"] = grouped["xt"] + grouped["next_s_i"]
    
    grouped["TTD"] = abs(grouped["xt"]-grouped["x0"]) / 1000.0 # km
    grouped["Area"] = 0.5*(1/FPS/3600.0)*(grouped["xL0"]-grouped["x0"] + grouped["xLt"]-grouped["xt"] + avg_bike_length)/1000.0 # km.h
    grouped["Area"] = grouped["Area"].astype(np.float64).clip(lower=0)
    grouped = grouped[grouped['Area'] > 0]
    grouped["Density"] = grouped["TTT"] / grouped["Area"]
    grouped["Flow"] = grouped["TTD"] / grouped["Area"]
    grouped["Speed"] = grouped["Flow"] / grouped["Density"]
    grouped["Vehicle_IDs"] = grouped[["Preceding", "Vehicle_ID"]].values.tolist()
    
    # Lateral space normalization
    if norm_col == "Polar_Y_Dist":
        avg_bike_width = 1.15 if lane_width == 2.5 else 1.70
        # norm_width = (avg_bike_width + 0.5*grouped["Polar_Y_Dist"] + 0.5*grouped["Next_Polar_Y_Dist"])
        norm_width = (avg_bike_width + grouped["Polar_Y_Dist"])
    elif norm_col == "Effective_Width":
        # norm_width = (0.5*grouped["Effective_Width"] + 0.5*grouped["Next_Effective_Width"])
        norm_width = grouped["Effective_Width"]
    elif norm_col == 'w_i':
        # norm_width = 0.5*grouped["w_i"] + 0.5*grouped["next_w_i"]
        norm_width = grouped["w_i"]
    else:
        norm_width = lane_width
    grouped["Density"] = grouped["Density"] / norm_width
    grouped["Flow"] = grouped["Flow"] / norm_width
    
    grouped = grouped[["Global_Time", "Vehicle_IDs", "Density", "Flow", "Speed", 
                       "Area", "TTT", "TTD", "Polar_Y", "Polar_X", "Time_Hdwy", 
                       "Space_Hdwy", "Cartesian_Space_Hdwy", 
                       "Polar_Y_Dist", "Effective_Width", "w_i", "s_i",
                       "Lateral_Inner_ID", "Lateral_Outer_ID", "Delta_Y_Inner", "Delta_Y_Outer",
                       "Leader_Problem", "v_Accel"]]
    
    grouped = grouped.dropna()
    return grouped


def aggregate_fd(df, max_density=MAX_DENSITY, delta=DELTA, min_obs=MIN_OBS_AGG):
    bins = np.arange(0, max_density + delta, delta)
    bin_centers = np.arange(0, max_density, delta) + delta / 2
    df = df.copy()
    df['Density_Bin'] = pd.cut(df['Density'], bins=bins, labels=bin_centers).astype(float)
    agg = (df.groupby(['Lane_Config', 'Density_Bin'])[['Flow', 'Speed']]
             .agg(['mean', 'count'])
             .reset_index())
    agg.columns = ['Lane_Config', 'Density_Bin', 
                   'Flow_mean', 'Flow_count', 
                   'Speed_mean', 'Speed_count']
    agg = agg[agg['Flow_count'] >= min_obs]
    return agg

# #############################################################################
# MAIN
# #############################################################################
pfd_df_all_X = None
for video in CRB_Config.videos:
    print(f"... Processing video {video}.")
    counter = 0
    for part in CRB_Config.video_parts_X[video]:
        df = pd.read_csv(f"../data/crb_traj/{video}_{part}_V3.txt")
        df  = compute_s_i(
            df, r_out=CRB_Config.circle_outer_radius + 0.1, 
            track_width=CRB_Config.video_lane_widths[video] + 0.1,
            h_c=0.6, reach_m=20.0
        )
        df = compute_w_i(
            df, 
            r_in=CRB_Config.circle_outer_radius - CRB_Config.video_lane_widths[video], 
            r_out=CRB_Config.circle_outer_radius + 0.1, 
            h=1.0, band_ahead_deg=10, band_behind_deg=5
        )
        
        pfd_df = compute_pseudo_states_pfd_N2(df, CRB_Config.video_lane_widths[video], 
                                              norm_col=NORM_COL, config=CRB_Config)
        pfd_df["Video"] = video
        pfd_df["Video_Part"] = part
        
        pfd_df['Accel_State'] = 'neutral'
        pfd_df.loc[pfd_df['v_Accel'] >  ATOL, 'Accel_State'] = 'accel'
        pfd_df.loc[pfd_df['v_Accel'] < -ATOL, 'Accel_State'] = 'decel'
        
        if pfd_df_all_X is None:
            pfd_df_all_X = pfd_df.copy()
        else:
            pfd_df_all_X = pd.concat((pfd_df_all_X, pfd_df))
        
        del pfd_df
        counter += 1
        print(f"... Processed video part {part}. Finished {counter}/{len(CRB_Config.video_parts_X[video])}.")
gc.collect()    

# #############################################################################
# MAIN: PFD Analysis by Videos with SAME lane width
# #############################################################################
df_voronoi = pd.read_csv(f"../data/CRB_Voronoi_PseudoTrafficStates_ALLVideos_numsectors{NUM_SECTORS}.txt")
df_voronoi['Lane_Config'] = df_voronoi.apply(assign_lane, axis=1)
df_voronoi = df_voronoi[df_voronoi['Lane_Config'].notna()]

df = pfd_df_all_X.copy()
# Exclude outlier flow values by TTD larger than 1 meter per frame (0.04 sec)
df = df[df['TTD'] < 0.001]
df = df[df['s_i'] < 40.0]
if LEADER1_ONLY:
    df = df[df['Leader_Problem'] == 1]

df['Lane_Config'] = df.apply(assign_lane, axis=1)
df = df[df['Lane_Config'].notna()]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg = aggregate_fd(df_lane)
    axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
                   color='black', s=10, alpha=0.5,
                   label='BFD', zorder=4)
    
    df_lane = df_voronoi[df_voronoi['Lane_Config'] == label]
    agg = aggregate_fd(df_lane)
    axes[col].scatter(agg['Density_Bin'], agg['Flow_mean'],
                   color='red', s=10, alpha=0.5,
                   label='Voronoi', zorder=4)

    axes[col].set_xlabel('Density [bic/km/m]')
    axes[col].set_ylabel('Flow [bic/h/m]')
    axes[col].set_title(f'{label}', fontweight='bold')
    axes[col].legend(fontsize=8)
    axes[col].set_xlim([0, MAX_DENSITY])
    axes[col].set_ylim(bottom=0)
    
    col = col + 1

fig.suptitle(
    f'BFD with normalization via {NORM_COL}',
    fontweight='bold', fontsize=13
)
fig.tight_layout()
plt.show()
# sys.exit(1)

if NORM_COL in ["Effective_Width", "Polar_Y_Dist", "w_i"]:
    colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for label, cfg in LANE_CONFIGS.items():
        df_lane = df[df['Lane_Config'] == label]
    
        # Assign density bins
        bins = np.arange(0, MAX_DENSITY + DELTA, DELTA)
        bin_centers = np.arange(0, MAX_DENSITY, DELTA) + DELTA / 2
        df_lane['Density_Bin'] = pd.cut(
            df_lane['Density'], bins=bins,
            labels=bin_centers).astype(float)
    
        counts = df_lane.groupby('Density_Bin')[NORM_COL].count()
        valid = counts[counts >= MIN_OBS_AGG].index
        stats = (df_lane[df_lane['Density_Bin'].isin(valid)]
                 .groupby('Density_Bin')[NORM_COL]
                 .agg(mean='mean', std='std',
                      q25=lambda x: x.quantile(0.25),
                      q75=lambda x: x.quantile(0.75))
                 .reset_index())
        stats['Lane_Config'] = label
        stats['mean'] = pd.to_numeric(stats['mean'], errors='coerce')
        
        c = colors[label]
        axes[0].plot(stats['Density_Bin'], stats['mean'], 'o-', 
                     markersize=4, color=c, label=label)
        axes[0].fill_between(stats['Density_Bin'], stats['mean'] - stats['std'],
                             stats['mean'] + stats['std'], alpha=0.2, color=c)
        # axes[0].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Centerline')
        # axes[0].axhline(0.0, color='gray', linestyle=':', linewidth=0.5)
        # axes[0].axhline(1.0, color='gray', linestyle=':', linewidth=0.5)
        
        axes[1].plot(stats['Density_Bin'], stats['q75'] - stats['q25'],
                     'o-', markersize=4, color=c, label=label)
    
    axes[0].set_xlabel('Density (bic/km/m)')
    axes[0].set_ylabel(f'{NORM_COL} (m)')
    axes[0].set_title('Mean ± std')
    axes[0].legend(fontsize=9)
    
    axes[1].axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Uniform IQR ref.')
    axes[1].set_xlabel('Density (bic/km/m)')
    axes[1].set_ylabel(f'IQR of {NORM_COL} (m)')
    axes[1].set_title('Lateral spread (IQR) vs density')
    axes[1].legend(fontsize=9)
    
    fig.suptitle(
        f'{NORM_COL} distribution per Density Bin',
        fontweight='bold', fontsize=13
    )
    fig.tight_layout()


# Plot accel/Decel symmetry per density bin
colors = {'Inner Lane (2.5 m)': '#1f77b4', 'Outer Lane (3.75 m)': '#d62728'}
fig, axes = plt.subplots(2, 2, figsize=(16, 5))
col = 0
for label, cfg in LANE_CONFIGS.items():
    df_lane = df[df['Lane_Config'] == label]
    agg_all = aggregate_fd(df_lane)
    
    # Compute mean flow per bin per state
    dfs = {}
    for state in ['accel', 'decel']:
        grp = df_lane[df_lane['Accel_State'] == state].copy()
        agg = aggregate_fd(grp) #, min_obs=max(int(0.5*MIN_OBS_AGG), 15))
        agg = (agg.drop(columns=['Speed_count'])
               .rename(
                   columns={'Flow_mean': f'q_{state}', 'Speed_mean': f'v_{state}', 'Flow_count': f'N_{state}'}
                ))
        dfs[state] = agg
    # Merge accel and decel for ratio computation
    merged = agg_all.merge(dfs['accel'], on=['Density_Bin', 'Lane_Config'], how='inner')
    merged = merged.merge(dfs['decel'], on=['Density_Bin', 'Lane_Config'], how='inner')
    
    # merged['q_accel'] = merged['q_accel'] * (2*merged['N_accel']/merged['Flow_count'])
    # merged['q_decel'] = merged['q_decel'] * (2*merged['N_decel']/merged['Flow_count'])
    # merged['q_mean'] = 0.5 * (merged['q_accel'] + merged['q_decel'])
    
    merged['ratio'] = merged['q_accel'] / merged['q_decel']
    merged['q_diff_accel'] = merged['q_accel'] - merged['Flow_mean']
    merged['q_diff_decel'] = merged['q_decel'] - merged['Flow_mean']
    
    axes[0, col].scatter(merged['Density_Bin'], merged['Flow_mean'],
                   color='black', s=10, alpha=0.5,
                   label='Aggregated', zorder=4)
    
    # axes[0, col].scatter(merged['Density_Bin'], merged['q_mean'],
    #                color='red', s=10, alpha=0.5,
    #                label='Mean', zorder=4)
    
    axes[0, col].scatter(merged['Density_Bin'], merged['q_accel'],
                   color='steelblue', marker='^', s=10, alpha=0.5,
                   label='Accelerating', zorder=2)
    axes[0, col].scatter(merged['Density_Bin'], merged['q_decel'],
                   color='coral', marker='v', s=10, alpha=0.5,
                   label='Decelerating', zorder=2)
    col = col + 1
    
    c = colors[label]
    axes[1, 0].axhline(1.0, color='black', linestyle='--',
                   linewidth=1.2, label='Perfect symmetry (ratio = 1)',
                   zorder=5)
    axes[1, 0].axhspan(0.9, 1.1, alpha=0.12, color='green',
                   label='±10% band')

    # Color points by distance from 1.0
    axes[1, 0].scatter(merged['Density_Bin'], merged['ratio'],
                   color=c, s=25, alpha=0.8, zorder=3)

    # Mean ratio annotation
    mean_ratio = merged['ratio'].mean()
    std_ratio  = merged['ratio'].std()
    axes[1, 0].axhline(mean_ratio, color=c, linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')
    
    
    axes[1, 1].axhline(0.0, color='black', linestyle='--',
                   linewidth=1.2, label='Perfect symmetry (Difference = 0)',
                   zorder=5)
    axes[1, 1].scatter(merged['Density_Bin'], merged['q_diff_accel'],
                   color=c, marker='^', s=25, alpha=0.8, zorder=3)
    axes[1, 1].scatter(merged['Density_Bin'], merged['q_diff_decel'],
                   color=c, marker='v', s=25, alpha=0.8, zorder=3)

    # Mean ratio annotation
    mean_diff = merged['q_diff_accel'].mean()
    std_diff  = merged['q_diff_accel'].std()
    axes[1, 1].axhline(mean_diff, color=c, linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')
    mean_diff = merged['q_diff_decel'].mean()
    std_diff  = merged['q_diff_decel'].std()
    axes[1, 1].axhline(mean_diff, color=c, linestyle=':',
                   linewidth=1.5,
                   label=f'Mean: {mean_ratio:.3f} ± {std_ratio:.3f}')

plt.show()



