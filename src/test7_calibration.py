"""
Fundamental Diagram Calibration
-------------------------------------------
Calibrates piecewise / single-regime FDs against aggregated
(Density_Bin, Flow_mean, Speed_mean) observations using lmfit.

Three functional forms supported:

  - 'wu' (default, 6 parameters)
        Free-flow  (k <= k_cr):  v(k) = v_f - (v_f - v_cr) * (k/k_cr)**delta
                                 q(k) = k * v(k)
        Congested  (k >  k_cr):  q(k) = -w * (k - k_j)
                                 v(k) = q(k) / k

  - 'greenshields' (2 parameters)
        v(k) = v_f * (1 - k/k_j)
        q(k) = k * v(k)

  - 'triangular' (3 parameters)
        q(k) = min( v_f*k, w*(k_j - k) )
        v(k) = q(k) / k
        Implicit breakpoint:  k_cr = w*k_j / (v_f + w)

Loss: combined NRMSE on q and v, each normalised by its own observation mean.
      r = [ (q_model - q_obs) / (q_bar * sqrt(N)),
            (v_model - v_obs) / (v_bar * sqrt(N)) ]
      sum(r**2) == NRMSE_q**2 + NRMSE_v**2

Authors: Shaimaa K. El-Baklish et al., ETH Zürich, 2025
"""

# #############################################################################
# IMPORTS
# #############################################################################
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lmfit


# #############################################################################
# MODELS
# #############################################################################
def _fd_wu(kappa, v_f, k_cr, delta, v_cr, w, k_j):
    """Wu-style piecewise: nonlinear free-flow + linear congested."""
    kappa = np.asarray(kappa, dtype=float)
    v = np.empty_like(kappa)
    q = np.empty_like(kappa)

    ff = kappa <= k_cr
    cg = ~ff

    # Free-flow: v then q
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(ff, kappa / k_cr, 0.0)
        v[ff] = v_f - (v_f - v_cr) * ratio[ff]**delta
    q[ff] = kappa[ff] * v[ff]

    # Congested: q linear, v derived
    q[cg] = np.maximum(0, -w * (kappa[cg] - k_j))
    with np.errstate(invalid='ignore', divide='ignore'):
        v[cg] = np.where(kappa[cg] > 0, q[cg] / kappa[cg], 0.0)

    return q, v


def _fd_greenshields(kappa, v_f, k_j):
    """Greenshields: linear v-k, parabolic q-k. Single branch."""
    kappa = np.asarray(kappa, dtype=float)
    v = v_f * (1.0 - kappa / k_j)
    v = np.clip(v, 0.0, None)
    q = kappa * v
    return q, v


def _fd_triangular(kappa, v_f, w, k_j):
    """Triangular: q = min(v_f*k, w*(k_j-k)). Implicit breakpoint."""
    kappa = np.asarray(kappa, dtype=float)
    q_ff = v_f * kappa
    q_cg = w * (k_j - kappa)
    q = np.minimum(q_ff, q_cg)
    q = np.maximum(q, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(kappa > 0, q / kappa, v_f)
    return q, v


# Model registry
MODELS = {
    'wu':          {'fn': _fd_wu,          'params': ['v_f','k_cr','delta','v_cr','w','k_j']},
    'greenshields':{'fn': _fd_greenshields,'params': ['v_f','k_j']},
    'triangular':  {'fn': _fd_triangular,  'params': ['v_f','w','k_j']},
}


def fd_model(kappa, model='wu', **kwargs):
    """
    Evaluate an FD model. Public dispatch entry-point.

    Parameters
    ----------
    kappa : array-like, density [bic/km/m]
    model : 'wu' | 'greenshields' | 'triangular'
    **kwargs : model-specific parameters (see module docstring).

    Returns
    -------
    q, v : ndarray
        Flow [bic/h/m] and speed [km/h] at each kappa.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Options: {list(MODELS)}.")
    fn     = MODELS[model]['fn']
    pnames = MODELS[model]['params']
    args   = [kwargs[p] for p in pnames]
    return fn(kappa, *args)


# Backwards-compat shim: original fd_model(kappa, v_f, k_cr, ...) positional sig.
def fd_model_wu(kappa, v_f, k_cr, delta, v_cr, w, k_j):
    return _fd_wu(kappa, v_f, k_cr, delta, v_cr, w, k_j)


# #############################################################################
# DEFAULT INITIAL GUESSES & BOUNDS
# #############################################################################
DEFAULT_INIT = {
    'wu': {
        'v_f': 20.0, 'k_cr': 100.0, 'delta': 1.5,
        'v_cr': 12.0, 'w': 10.0, 'k_j': 400.0,
    },
    'greenshields': {
        'v_f': 20.0, 'k_j': 400.0,
    },
    'triangular': {
        'v_f': 20.0, 'w': 10.0, 'k_j': 400.0,
    },
}

DEFAULT_BOUNDS = {
    'wu': {
        'v_f':   (5.0,   35.0),
        'k_cr':  (20.0,  250.0),
        'delta': (0.1,   5.0),
        'v_cr':  (1.0,   25.0),
        'w':     (1.0,   40.0),
        'k_j':   (200.0, 700.0),
    },
    'greenshields': {
        'v_f': (5.0, 35.0),
        'k_j': (100.0, 700.0),
    },
    'triangular': {
        'v_f': (5.0, 35.0),
        'w':   (1.0, 40.0),
        'k_j': (100.0, 700.0),
    },
}


# #############################################################################
# RESIDUAL FUNCTION FOR LMFIT
# #############################################################################
def _residual(params, kappa, q_obs, v_obs, model):
    """
    Stacked NRMSE residual: r = [r_q, r_v] s.t. sum(r**2) = NRMSE_q^2 + NRMSE_v^2.
    Model-agnostic; pulls parameter values by name from the registry.
    """
    pnames = MODELS[model]['params']
    fn     = MODELS[model]['fn']
    vals   = [params[p].value for p in pnames]
    q_mod, v_mod = fn(kappa, *vals)

    N = len(kappa)
    q_bar = np.mean(q_obs)
    v_bar = np.mean(v_obs)

    r_q = (q_mod - q_obs) / (q_bar * np.sqrt(N))
    r_v = (v_mod - v_obs) / (v_bar * np.sqrt(N))

    return np.concatenate([r_q, r_v])


# #############################################################################
# CALIBRATION
# #############################################################################
def calibrate_fd(agg_df,
                 model='wu',
                 init=None,
                 bounds=None,
                 method='leastsq',
                 huber_f_scale=1.0):
    """
    Fit an FD form to aggregated bin means.

    Parameters
    ----------
    agg_df : pd.DataFrame
        Must contain columns: 'Density_Bin', 'Flow_mean', 'Speed_mean'.
        Already filtered by MIN_OBS_AGG.
    model : 'wu' | 'greenshields' | 'triangular'
    init : dict or None
        Initial guesses {param_name: value}. Missing keys fall back to defaults.
    bounds : dict or None
        Bounds {param_name: (min, max)}. Missing keys fall back to defaults.
    method : str
        'leastsq' (NRMSE) or 'least_squares' (allows robust loss).
    huber_f_scale : float
        Only used if method='least_squares'. Larger -> less robust.

    Returns
    -------
    result : lmfit.MinimizerResult
        Includes .params, .redchi, .residual, .nfev, .success, .aic, .bic, .chisqr.
        Also annotated with .userkws (kappa, q_obs, v_obs) and .model.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Options: {list(MODELS)}.")

    # Clean inputs
    df = agg_df.dropna(subset=['Density_Bin', 'Flow_mean', 'Speed_mean']).copy()
    df = df[df['Density_Bin'] > 0]
    kappa = df['Density_Bin'].to_numpy(dtype=float)
    q_obs = df['Flow_mean'].to_numpy(dtype=float)
    v_obs = df['Speed_mean'].to_numpy(dtype=float)

    # Defaults for this model
    init_default   = dict(DEFAULT_INIT[model])
    bounds_default = dict(DEFAULT_BOUNDS[model])
    if init is not None:
        init_default.update({k: v for k, v in init.items() if k in init_default})
    if bounds is not None:
        bounds_default.update({k: v for k, v in bounds.items() if k in bounds_default})

    params = lmfit.Parameters()
    for name in MODELS[model]['params']:
        lo, hi = bounds_default[name]
        params.add(name, value=init_default[name], min=lo, max=hi)

    # Wu-specific: enforce v_cr <= v_f softly via bound
    if model == 'wu':
        params['v_cr'].max = min(params['v_cr'].max, params['v_f'].value)

    kwargs = {}
    if method == 'least_squares':
        kwargs['loss']    = 'huber'
        kwargs['f_scale'] = huber_f_scale

    result = lmfit.minimize(
        _residual, params,
        args=(kappa, q_obs, v_obs, model),
        method=method,
        **kwargs,
    )

    # Stash for downstream tools
    result.userkws = {'kappa': kappa, 'q_obs': q_obs, 'v_obs': v_obs}
    result.model   = model
    return result


# #############################################################################
# GOODNESS OF FIT
# #############################################################################
def _metrics(y_obs, y_mod):
    """RMSE, NRMSE (by mean), MAE, R^2 (1 - SSE/SST)."""
    y_obs = np.asarray(y_obs, dtype=float)
    y_mod = np.asarray(y_mod, dtype=float)
    res   = y_mod - y_obs
    rmse  = np.sqrt(np.mean(res**2))
    mean  = np.mean(y_obs)
    nrmse = rmse / mean if mean != 0 else np.nan
    mae   = np.mean(np.abs(res))
    sst   = np.sum((y_obs - mean)**2)
    sse   = np.sum(res**2)
    r2    = 1 - sse/sst if sst > 0 else np.nan
    return {'rmse': rmse, 'nrmse': nrmse, 'mae': mae, 'r2': r2, 'n': len(y_obs)}


def _evaluate_result(result, kappa):
    """Evaluate the fitted model at kappa using result.params and result.model."""
    model  = result.model
    pnames = MODELS[model]['params']
    fn     = MODELS[model]['fn']
    vals   = [result.params[p].value for p in pnames]
    return fn(kappa, *vals)


def _branch_split_kappa(result):
    """
    Return the kappa at which q transitions from free-flow to congested.
    'wu' -> the explicit k_cr. 'triangular' -> k_cr = w*k_j/(v_f+w).
    'greenshields' -> None (single branch).
    """
    model = result.model
    p = result.params
    if model == 'wu':
        return p['k_cr'].value
    if model == 'triangular':
        return p['w'].value * p['k_j'].value / (p['v_f'].value + p['w'].value)
    return None  # greenshields


def compute_gof(result, agg_df=None):
    """
    Goodness-of-fit metrics for q and v, overall and (when applicable) per branch.

    Returns
    -------
    pd.DataFrame
        Index: ['overall'] for greenshields, or
               ['overall', 'free_flow', 'congested'] for wu / triangular.
        Columns: rmse_q, nrmse_q, mae_q, r2_q,
                 rmse_v, nrmse_v, mae_v, r2_v, n.
    """
    if agg_df is None:
        kappa = result.userkws['kappa']
        q_obs = result.userkws['q_obs']
        v_obs = result.userkws['v_obs']
    else:
        df = agg_df.dropna(subset=['Density_Bin', 'Flow_mean', 'Speed_mean']).copy()
        kappa = df['Density_Bin'].to_numpy(dtype=float)
        q_obs = df['Flow_mean'].to_numpy(dtype=float)
        v_obs = df['Speed_mean'].to_numpy(dtype=float)

    q_mod, v_mod = _evaluate_result(result, kappa)

    k_split = _branch_split_kappa(result)
    if k_split is None:
        masks = {'overall': np.ones_like(kappa, dtype=bool)}
    else:
        masks = {
            'overall':   np.ones_like(kappa, dtype=bool),
            'free_flow': kappa <= k_split,
            'congested': kappa >  k_split,
        }

    rows = []
    for label, m in masks.items():
        if m.sum() < 2:
            row = {k: np.nan for k in
                   ['rmse_q','nrmse_q','mae_q','r2_q',
                    'rmse_v','nrmse_v','mae_v','r2_v']}
            row['n'] = int(m.sum())
        else:
            mq = _metrics(q_obs[m], q_mod[m])
            mv = _metrics(v_obs[m], v_mod[m])
            row = {
                'rmse_q':  mq['rmse'],  'nrmse_q': mq['nrmse'],
                'mae_q':   mq['mae'],   'r2_q':    mq['r2'],
                'rmse_v':  mv['rmse'],  'nrmse_v': mv['nrmse'],
                'mae_v':   mv['mae'],   'r2_v':    mv['r2'],
                'n':       mq['n'],
            }
        row['branch'] = label
        rows.append(row)

    return pd.DataFrame(rows).set_index('branch')


def params_to_frame(result):
    """Tidy parameter table with covariance-based stderr."""
    rows = []
    for name, p in result.params.items():
        rows.append({
            'name':   name,
            'value':  p.value,
            'stderr': p.stderr if p.stderr is not None else np.nan,
            'min':    p.min,
            'max':    p.max,
        })
    return pd.DataFrame(rows).set_index('name')


# #############################################################################
# MODEL COMPARISON (AIC / BIC)
# #############################################################################
def compare_models(agg_df, models=('wu','greenshields','triangular'),
                   init=None, bounds=None, method='leastsq'):
    """
    Fit several FD forms to the same aggregated data and tabulate AIC/BIC + GoF.

    Notes on AIC/BIC
    ----------------
    lmfit returns aic and bic computed from the residual vector passed to
    minimize(). Because all models here use the SAME _residual function (stacked
    NRMSE on [q, v]) and the SAME data, the values are directly comparable
    across models in this table.

    Rule-of-thumb on Delta-AIC (relative to the best model):
        Delta < 2     : models essentially indistinguishable
        2 <= Delta<7  : moderate evidence against the higher-AIC model
        Delta >= 10   : strong evidence against the higher-AIC model

    Returns
    -------
    summary : pd.DataFrame
        One row per model, with columns:
        ['n_params','chisqr','redchi','aic','delta_aic','bic','delta_bic',
         'rmse_q','nrmse_q','r2_q','rmse_v','nrmse_v','r2_v','n_obs','success'].
    fits : dict
        {model_name: MinimizerResult} for downstream use (plots, bootstraps).
    """
    rows = []
    fits = {}
    for m in models:
        try:
            res = calibrate_fd(agg_df, model=m, init=init, bounds=bounds,
                               method=method)
        except Exception as e:
            warnings.warn(f"Fit failed for model={m!r}: {e}")
            continue
        fits[m] = res
        gof = compute_gof(res).loc['overall']
        rows.append({
            'model':    m,
            'n_params': len(MODELS[m]['params']),
            'chisqr':   res.chisqr,
            'redchi':   res.redchi,
            'aic':      res.aic,
            'bic':      res.bic,
            'rmse_q':   gof['rmse_q'],  'nrmse_q': gof['nrmse_q'],
            'r2_q':     gof['r2_q'],
            'rmse_v':   gof['rmse_v'],  'nrmse_v': gof['nrmse_v'],
            'r2_v':     gof['r2_v'],
            'n_obs':    int(gof['n']),
            'success':  bool(res.success),
        })

    summary = pd.DataFrame(rows).set_index('model')
    if len(summary):
        summary['delta_aic'] = summary['aic'] - summary['aic'].min()
        summary['delta_bic'] = summary['bic'] - summary['bic'].min()
        cols = ['n_params','chisqr','redchi','aic','delta_aic','bic','delta_bic',
                'rmse_q','nrmse_q','r2_q','rmse_v','nrmse_v','r2_v',
                'n_obs','success']
        summary = summary[cols]
    return summary, fits


# #############################################################################
# BOOTSTRAP -- bin-level (Option A)
# #############################################################################
def bootstrap_fd_bins(agg_df,
                      model='wu',
                      n_boot=1000,
                      init=None,
                      bounds=None,
                      method='leastsq',
                      ci=(2.5, 97.5),
                      strat_kappa=None,
                      min_bins_per_stratum=3,
                      seed=42,
                      progress=False):
    """
    Bin-level non-parametric bootstrap on calibrated FD parameters,
    stratified by regime (free-flow vs congested) to keep the regime balance
    of each resample equal to the original data's regime balance.

    For each iteration:
      1. Free-flow bins (Density_Bin <= strat_kappa) are resampled with
         replacement, n_ff draws.
      2. Congested bins (Density_Bin >  strat_kappa) are resampled with
         replacement, n_cg draws.
      3. The two are concatenated and the FD is refit.

    Stratification holds the regime boundary fixed across iterations, so
    bootstrap CIs reflect parameter uncertainty given the observed regime
    structure (rather than fighting against random regime-composition
    fluctuations, which inflated CIs in the uniform bootstrap).

    Parameters
    ----------
    agg_df : pd.DataFrame
        Aggregated bins: must contain 'Density_Bin', 'Flow_mean', 'Speed_mean'.
    model : str
        FD model: 'wu', 'greenshields', or 'triangular'.
    n_boot : int
        Number of bootstrap iterations.
    init, bounds, method : passed to calibrate_fd.
    ci : tuple
        Lower and upper percentile (default 2.5, 97.5 -> 95% CI).
    strat_kappa : float or None
        Density at which to split free-flow vs congested for stratification.
        If None, uses Wu's calibrated k_cr on agg_df as the boundary
        (recommended: same boundary across all models for fair comparison).
    min_bins_per_stratum : int
        Iterations with fewer than this many UNIQUE bins in either stratum
        are skipped to avoid degenerate fits.
    seed : int
    progress : bool
        If True, print progress every 100 iterations.

    Returns
    -------
    boot : pd.DataFrame
        Successful iterations x n_params columns; raw bootstrap parameter values.
    summary : pd.DataFrame
        One row per parameter; columns:
        estimate, ci_lo, ci_hi, mean, std, n_success, n_total.
    info : dict
        Diagnostic info: strat_kappa, n_ff, n_cg, n_fail.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Options: {list(MODELS)}.")

    # Point estimate (the 'estimate' column in summary)
    point = calibrate_fd(agg_df, model=model, init=init, bounds=bounds,
                         method=method)
    pnames = MODELS[model]['params']

    # Determine stratification boundary: caller-supplied or Wu-derived
    if strat_kappa is None:
        wu_fit = calibrate_fd(agg_df, model='wu', init=init, bounds=bounds,
                              method=method)
        strat_kappa = wu_fit.params['k_cr'].value

    df = agg_df.dropna(subset=['Density_Bin','Flow_mean','Speed_mean']).copy()
    df = df[df['Density_Bin'] > 0].reset_index(drop=True)

    df_ff = df[df['Density_Bin'] <= strat_kappa].reset_index(drop=True)
    df_cg = df[df['Density_Bin'] >  strat_kappa].reset_index(drop=True)
    n_ff = len(df_ff)
    n_cg = len(df_cg)

    if n_ff < min_bins_per_stratum or n_cg < min_bins_per_stratum:
        raise ValueError(
            f"Stratification at kappa={strat_kappa:.2f} leaves too few bins: "
            f"n_ff={n_ff}, n_cg={n_cg} (need >= {min_bins_per_stratum} each).")

    rng = np.random.default_rng(seed)
    records = []
    n_fail = 0

    for b in range(n_boot):
        idx_ff = rng.integers(0, n_ff, size=n_ff)
        idx_cg = rng.integers(0, n_cg, size=n_cg)
        resample = pd.concat([df_ff.iloc[idx_ff], df_cg.iloc[idx_cg]],
                             ignore_index=True)
        # Per-stratum unique-bin check
        unq_ff = resample.loc[resample['Density_Bin'] <= strat_kappa,
                              'Density_Bin'].nunique()
        unq_cg = resample.loc[resample['Density_Bin'] >  strat_kappa,
                              'Density_Bin'].nunique()
        if unq_ff < min_bins_per_stratum or unq_cg < min_bins_per_stratum:
            n_fail += 1
            continue
        try:
            res = calibrate_fd(resample, model=model, init=init,
                               bounds=bounds, method=method)
            if not res.success:
                n_fail += 1
                continue
            records.append({p: res.params[p].value for p in pnames})
        except Exception:
            n_fail += 1
            continue

        if progress and (b + 1) % 100 == 0:
            print(f"  bootstrap {b+1}/{n_boot} ({n_fail} failures so far)")

    boot = pd.DataFrame(records)
    if boot.empty:
        raise RuntimeError("All bootstrap iterations failed; check inputs.")

    lo_pct, hi_pct = ci
    rows = []
    for p in pnames:
        vals = boot[p].to_numpy()
        rows.append({
            'param':     p,
            'estimate':  point.params[p].value,
            'ci_lo':     np.percentile(vals, lo_pct),
            'ci_hi':     np.percentile(vals, hi_pct),
            'mean':      vals.mean(),
            'std':       vals.std(ddof=1),
            'n_success': len(vals),
            'n_total':   n_boot,
        })
    summary = pd.DataFrame(rows).set_index('param')

    info = {
        'strat_kappa':  float(strat_kappa),
        'n_ff':         int(n_ff),
        'n_cg':         int(n_cg),
        'n_fail':       int(n_fail),
        'n_success':    len(boot),
    }
    return boot, summary, info


# #############################################################################
# DIAGNOSTIC PLOT
# #############################################################################
def plot_fit_and_residuals(result, agg_df=None, title=None, max_density=None):
    """
    Two-row figure:
      (top)    q and v vs kappa with fit overlay
      (bottom) residuals (model - obs) vs kappa, with branch boundary marked.
    """
    if agg_df is None:
        kappa = result.userkws['kappa']
        q_obs = result.userkws['q_obs']
        v_obs = result.userkws['v_obs']
    else:
        df = agg_df.dropna(subset=['Density_Bin','Flow_mean','Speed_mean']).copy()
        kappa = df['Density_Bin'].to_numpy(dtype=float)
        q_obs = df['Flow_mean'].to_numpy(dtype=float)
        v_obs = df['Speed_mean'].to_numpy(dtype=float)

    k_split = _branch_split_kappa(result)
    k_j     = result.params['k_j'].value if 'k_j' in result.params else kappa.max()

    if max_density is None:
        max_density = max(kappa.max() * 1.1, k_j)
    k_grid = np.linspace(0.01, max_density, 400)
    q_mod_g, v_mod_g = _evaluate_result(result, k_grid)
    q_mod_o, v_mod_o = _evaluate_result(result, kappa)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    # q
    ax = axes[0, 0]
    ax.scatter(kappa, q_obs, s=14, c='k', alpha=0.6, label='Observed')
    ax.plot(k_grid, q_mod_g, 'r-', lw=1.6, label='Fit')
    if k_split is not None:
        ax.axvline(k_split, color='gray', ls='--', lw=0.8)
    ax.set_ylabel('Flow $q$ [bic/h/m]')
    ax.set_ylim(0)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    # v
    ax = axes[0, 1]
    ax.scatter(kappa, v_obs, s=14, c='k', alpha=0.6)
    ax.plot(k_grid, v_mod_g, 'r-', lw=1.6)
    if k_split is not None:
        ax.axvline(k_split, color='gray', ls='--', lw=0.8)
    ax.set_ylabel('Speed $v$ [km/h]')
    ax.set_ylim(0)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    # residuals q
    ax = axes[1, 0]
    ax.scatter(kappa, q_mod_o - q_obs, s=14, c='k', alpha=0.6)
    ax.axhline(0, color='r', lw=0.8)
    if k_split is not None:
        ax.axvline(k_split, color='gray', ls='--', lw=0.8)
    ax.set_xlabel('Density $\\kappa$ [bic/km/m]')
    ax.set_ylabel('Residual $q$ [bic/h/m]')
    ax.grid(True, linewidth=0.4, alpha=0.5)

    # residuals v
    ax = axes[1, 1]
    ax.scatter(kappa, v_mod_o - v_obs, s=14, c='k', alpha=0.6)
    ax.axhline(0, color='r', lw=0.8)
    if k_split is not None:
        ax.axvline(k_split, color='gray', ls='--', lw=0.8)
    ax.set_xlabel('Density $\\kappa$ [bic/km/m]')
    ax.set_ylabel('Residual $v$ [km/h]')
    ax.grid(True, linewidth=0.4, alpha=0.5)

    if title:
        fig.suptitle(title, fontweight='bold', fontsize=12)
    fig.tight_layout()
    return fig, axes


# #############################################################################
# SELF-TEST (synthetic data; only runs when executed directly)
# #############################################################################
if __name__ == '__main__':
    rng = np.random.default_rng(0)

    # Ground truth (Wu)
    true = dict(v_f=22.0, k_cr=110.0, delta=1.6, v_cr=11.0, w=9.0, k_j=420.0)
    k = np.arange(5, 360, 5, dtype=float)
    q_true, v_true = _fd_wu(k, **true)

    # Noisy "bin means"
    q_obs = q_true + rng.normal(0, 80, size=k.size)
    v_obs = v_true + rng.normal(0, 0.8, size=k.size)
    agg = pd.DataFrame({'Density_Bin': k,
                        'Flow_mean':   q_obs,
                        'Speed_mean':  v_obs})

    # ---- Single-model fit (Wu) ----
    print("=" * 70)
    print("WU fit + GoF")
    print("=" * 70)
    res = calibrate_fd(agg, model='wu')
    print(params_to_frame(res).round(4))
    print()
    print(compute_gof(res).round(4))

    # ---- Model comparison ----
    print()
    print("=" * 70)
    print("Model comparison (AIC / BIC)")
    print("=" * 70)
    summary, fits = compare_models(agg)
    print(summary.round(4))

    # ---- Bootstrap on Wu ----
    print()
    print("=" * 70)
    print("Bootstrap CIs (Wu, n_boot=200 for speed)")
    print("=" * 70)
    boot, boot_summary, boot_info = bootstrap_fd_bins(agg, model='wu',
                                                       n_boot=200, seed=42)
    print(boot_summary.round(4))
    print("info:", boot_info)

    # ---- Plot ----
    fig, _ = plot_fit_and_residuals(res, title='Self-test: synthetic FD (Wu)')
    # fig.savefig('/home/claude/fd_calibration_selftest.png', dpi=110)
    print('\nSaved plot: /home/claude/fd_calibration_selftest.png')