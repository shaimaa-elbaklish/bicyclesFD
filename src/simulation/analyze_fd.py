# -*- coding: utf-8 -*-
"""
Created on Wed May 13 16:32:21 2026

@author: Shaimaa ElBaklish
"""

import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_csv(path: str) -> pd.DataFrame:
    """Load and validate the trajectories CSV."""
    df = pd.read_csv(path)
    required = {"bike_id", "t", "x", "y", "v"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"CSV is missing required columns: {missing}")
    df["bike_id"] = df["bike_id"].astype(int)
    df = df.sort_values(["bike_id", "t"]).reset_index(drop=True)
    return df


def filter_time(df: pd.DataFrame, t_min: float, t_max: float) -> pd.DataFrame:
    """Keep only rows within the requested time window."""
    mask = (df["t"] >= t_min) & (df["t"] <= t_max)
    out = df.loc[mask].copy()
    if out.empty:
        sys.exit(f"No data in time range [{t_min}, {t_max}] s. "
                 f"Available range: [{df.t.min():.1f}, {df.t.max():.1f}] s.")
    return out


def filter_longitudinal(df: pd.DataFrame, x_min: float, x_max: float) -> pd.DataFrame:
    """Keep only rows within the requested time window."""
    mask = (df["x"] >= x_min) & (df["x"] <= x_max)
    out = df.loc[mask].copy()
    if out.empty:
        sys.exit(f"No data in time range [{x_min}, {x_max}] s. "
                 f"Available range: [{df.x.min():.1f}, {df.x.max():.1f}] s.")
    return out


def determine_leader(
    df: pd.DataFrame,
    b_cor: float,
    w_bik: float,
    min_x_ahead: float = 0.1,
    max_x_ahead: float = 10.0,
    lateral_tol: float = 0.1,
) -> pd.DataFrame:
    df[['prec_id', 'prec_x', 'prec_y', 'prec_v', 'leader_problem']] = pd.NA
    grouped = df.groupby('t')
    for t, group_df in grouped:
        if len(group_df) <= 1:
            continue
        group_df = group_df.sort_values(by='x', ascending=True).reset_index()
        for idx, row in group_df.iterrows():
            leader_candidates = group_df[group_df['bike_id'] != row['bike_id']].copy()
            leader_candidates = leader_candidates[leader_candidates['x'] >= row['x']]
            if leader_candidates.empty:
                continue
            leader_candidates['x_dist'] = leader_candidates['x'] - row['x']
            leader_candidates['y_dist'] = (leader_candidates['y'] - row['y']).abs()
            # Problem (1)
            leader_candidates['cond_p1'] = (
                (leader_candidates['x_dist'] >= min_x_ahead) & \
                (leader_candidates['y_dist'] <= 0.5*(w_bik + lateral_tol))
            )
            prec_idx = leader_candidates['cond_p1'].idxmax()
            prob_num = 1
            if leader_candidates.loc[prec_idx, 'x_dist'] > max_x_ahead:
                # Go to Problem (2)
                leader_candidates['combined_dist'] = np.sqrt(leader_candidates['x_dist']**2 + leader_candidates['y_dist']**2)
                leader_candidates['combined_dist'] = leader_candidates['combined_dist'] + 100*(leader_candidates['x_dist'] <= min_x_ahead)
                prec_idx = leader_candidates['combined_dist'].idxmin()
                prob_num = 2
            df.loc[row['index'], 'prec_id'] = group_df.loc[prec_idx, 'bike_id']
            df.loc[row['index'], 'prec_x'] = group_df.loc[prec_idx, 'x']
            df.loc[row['index'], 'prec_y'] = group_df.loc[prec_idx, 'y']
            df.loc[row['index'], 'prec_v'] = group_df.loc[prec_idx, 'v']
            df.loc[row['index'], 'leader_problem'] = prob_num
    
    df[['space_hdwy', 'lateral_hdwy']] = pd.NA
    mask = ~(df['prec_id'].isna())
    df.loc[mask, 'space_hdwy'] = df.loc[mask, 'prec_x'] - df.loc[mask, 'x']
    df.loc[mask, 'lateral_hdwy'] = (df.loc[mask, 'prec_y'] - df.loc[mask, 'y']).abs()
    return df


def compute_pseudo_states(
    df: pd.DataFrame, 
    b_cor: float,
    l_bik: float,
    w_bik: float,
    lateral_tol: float = 0.1,
    dt: float = 0.05,
) -> pd.DataFrame:
    subdf = df.copy()
    subdf = subdf.sort_values(by=['bike_id', 't'], ascending=True)
    subdf = subdf.reset_index().drop(columns='index')
    
    # Round to reduce numerical noise in pseudo-state computation 
    subdf['x']           = subdf['x'].round(3)                 # radians
    subdf['y']           = subdf['y'].round(3)                 # meters
    subdf['space_hdwy']  = pd.to_numeric(subdf['space_hdwy'], errors='coerce')
    subdf['space_hdwy']  = subdf['space_hdwy'].round(3)        # meters
    subdf['lateral_hdwy']  = pd.to_numeric(subdf['lateral_hdwy'], errors='coerce')
    subdf['lateral_hdwy']  = subdf['lateral_hdwy'].round(3)    # meters

    cols_shift = ['x', 'y', 'space_hdwy', 'lateral_hdwy', 'prec_id']
    shifted = subdf.groupby('bike_id')[cols_shift].shift(-1)
    subdf[[f'next_{c}' for c in cols_shift]] = shifted
    subdf.loc[subdf.groupby('bike_id').tail(1).index,
              [f'next_{c}' for c in cols_shift]] = np.nan
    # subdf = subdf.dropna(subset=['next_x', 'next_y'])
    subdf = subdf.dropna()
    
    num_vehicles = 2
    grouped = subdf.copy()
    
    grouped["TTT"] =  dt * (num_vehicles-1) / 3600.0 # hour   
    grouped["TTD"] = np.sqrt((grouped["next_x"]-grouped["x"])**2 + (grouped["next_y"]-grouped["y"])**2) / 1000.0 # km
    
    grouped["space_hdwy"] = grouped["space_hdwy"] + l_bik
    grouped["next_space_hdwy"] = grouped["next_space_hdwy"] + l_bik
    grouped["lateral_hdwy"] = grouped["lateral_hdwy"] + w_bik + lateral_tol
    grouped["next_lateral_hdwy"] = grouped["next_lateral_hdwy"] + w_bik + lateral_tol
    grouped["mid_space_hdwy"] = (grouped["space_hdwy"] + grouped["next_space_hdwy"]) / 2.0
    grouped["mid_lateral_hdwy"] = (grouped["lateral_hdwy"] + grouped["next_lateral_hdwy"]) / 2.0
    grouped["volume"] = (dt/3600.0) * (
        2 * (grouped["space_hdwy"]/1000.0) * grouped["lateral_hdwy"] + 
        2 * (grouped["next_space_hdwy"]/1000.0) * grouped["next_lateral_hdwy"] +
        (grouped["mid_space_hdwy"]/1000.0) * grouped["mid_lateral_hdwy"]
    ) / 6.0
    grouped["volume"] = grouped["volume"].astype(np.float64).clip(lower=0)
    grouped = grouped[grouped['volume'] > 0]
    
    grouped["density"] = grouped["TTT"] / grouped["volume"]
    grouped["flow"] = grouped["TTD"] / grouped["volume"]
    grouped["speed"] = grouped["flow"] / grouped["density"]
    grouped["bike_ids"] = grouped[["prec_id", "bike_id"]].values.tolist()
    
    grouped = grouped.dropna()
    return grouped


def aggregate_fd(df, max_density, delta, min_obs):
    bins = np.arange(0, max_density + delta, delta)
    bin_centers = np.arange(0, max_density, delta) + delta / 2
    df = df.copy()
    df['density_bin'] = pd.cut(df['density'], bins=bins, labels=bin_centers).astype(float)
    agg = (df.groupby('density_bin')[['flow', 'speed']]
             .agg(['mean', 'count'])
             .reset_index())
    agg.columns = ['density_bin', 
                   'flow_mean', 'flow_count', 
                   'speed_mean', 'speed_count']
    agg = agg[agg['flow_count'] >= min_obs]
    return agg


def main():
    parser = argparse.ArgumentParser(
        description="BFD bicycle trajectory analyzer"
    )
    parser.add_argument("--csv",    type=str,   required=True,
                        help="Path to trajectories CSV")
    parser.add_argument("--b",      type=float, default=4.0,   
                        help="Corridor width (m)")
    parser.add_argument("--min-x-ahead",  type=float, default=0.1,   
                        help="Minimum threshold of lookahead (m)")
    parser.add_argument("--max-x-ahead",  type=float, default=10.0,   
                        help="Maximum threshold of lookahead (m)")
    parser.add_argument("--delta-density",  type=float, default=1.0,   
                        help="Density Aggregation Bin Width (bic/km/m)")
    parser.add_argument("--max-density",  type=float, default=400.0,   
                        help="Maixmum Density (bic/km/m)")
    parser.add_argument("--min-observations",  type=int, default=25,   
                        help="Minimum number of observations per aggregation bin (-)")
    parser.add_argument("--t_min",  type=float, default=None,
                        help="Start of time window (s). Default: dataset minimum.")
    parser.add_argument("--t_max",  type=float, default=None,
                        help="End of time window (s). Default: dataset maximum.")
    parser.add_argument("--x_min",  type=float, default=None,
                        help="Start of longitudinal window (m). Default: dataset minimum.")
    parser.add_argument("--x_max",  type=float, default=None,
                        help="End of longitudinal window (m). Default: dataset maximum.")
    args = parser.parse_args()
    
    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"Loading {args.csv} …")
    df = load_csv(args.csv)
    print(f"  {len(df)} rows · {df.bike_id.nunique()} bikes · "
          f"t ∈ [{df.t.min():.1f}, {df.t.max():.1f}] s")
    
    # ── Time filter ───────────────────────────────────────────────────────────
    t_min = args.t_min if args.t_min is not None else df["t"].min()
    t_max = args.t_max if args.t_max is not None else df["t"].max()
    print(f"  Filtering to t ∈ [{t_min:.1f}, {t_max:.1f}] s …")
    df_f = filter_time(df, t_min, t_max)
    n_bikes = df_f["bike_id"].nunique()
    print(f"  {len(df_f)} rows · {n_bikes} active bikes in window")
    
    # ── Longitudinal filter ───────────────────────────────────────────────────
    x_min = args.x_min if args.x_min is not None else df["x"].min()
    x_max = args.x_max if args.x_max is not None else df["x"].max()
    print(f"  Filtering to x ∈ [{x_min:.1f}, {x_max:.1f}] m …")
    df_f = filter_longitudinal(df_f, x_min, x_max)
    n_bikes = df_f["bike_id"].nunique()
    print(f"  {len(df_f)} rows · {n_bikes} active bikes in window")
    
    # ── Leader-Follower Pair ID  ──────────────────────────────────────────────
    df_f = determine_leader(
        df_f, b_cor=args.b, w_bik=0.8, lateral_tol=0.2,
        min_x_ahead = 0.1, max_x_ahead = 10.0,
    )
    
    # ── Traffic Pseudo-States  ────────────────────────────────────────────────
    pts_df = compute_pseudo_states(
        df_f, b_cor=args.b, l_bik=1.8, w_bik=0.8, lateral_tol=0.2, dt=0.05,
    )
    
    # ── FD Aggregation  ───────────────────────────────────────────────────────
    agg_df = aggregate_fd(pts_df, args.max_density, args.delta_density, args.min_observations)
    print(agg_df.head(5))
    
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].scatter(agg_df['density_bin'], agg_df['flow_mean'])
    axs[0].set(xlabel='Density [bic/km/m]', ylabel='Flow [bic/h/m]')
    axs[1].scatter(agg_df['density_bin'], agg_df['speed_mean'])
    axs[1].set(xlabel='Density [bic/km/m]', ylabel='Speed [km/h]')
    fig.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    main()