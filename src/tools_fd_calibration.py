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


def _wu_cont_split(v_f, k_cr, delta, v_cr, w, k_j, n_grid=2001,
                   consistency_window=5):
    """
    Locate the regime boundary k_star for wu_cont:
      1. Find kappa_peak analytically (where dq_ff/dk = 0).
      2. Starting from kappa_peak, find the first kappa where q_cg < q_ff AND
         remains so for the next `consistency_window` grid points (no immediate
         re-crossing). This is the regime hand-off point.
      If no consistent crossover exists, fall back to kappa_peak.

    Returns
    -------
    k_star : float
    """
    # Analytic peak of the free-flow Wu curve
    if (v_f - v_cr) < 1e-3:
        kappa_peak = float(k_cr)
    else:
        kappa_peak = float(k_cr * (v_f / ((v_f - v_cr) * (1 + delta))) ** (1.0 / delta))
    kappa_peak = max(min(kappa_peak, k_j * 0.99), 1e-6)

    # Search grid from kappa_peak to k_j
    k_grid = np.linspace(kappa_peak, k_j, n_grid)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.clip(k_grid / k_cr, 0.0, None)
        q_ff_g = k_grid * (v_f - (v_f - v_cr) * ratio**delta)
    q_cg_g = -w * (k_grid - k_j)

    # Where q_cg < q_ff (congested below free-flow)
    below = q_cg_g < q_ff_g

    # First index where 'below' is True AND stays True for the next window
    win = max(1, int(consistency_window))
    for i in range(len(k_grid) - win):
        if below[i] and below[i:i + win].all():
            return float(k_grid[i])

    # No consistent crossover found -> fall back to peak
    return float(kappa_peak)


def _fd_wu_cont(kappa, v_f, k_cr, delta, v_cr, w, k_j):
    """
    Wu-continuous: same functional forms as Wu, but joined at their EMPIRICAL
    intersection rather than at the supplied k_cr. The breakpoint k_star is
    computed by finding the leftmost crossing of q_ff and q_cg on (0, k_j].
    k_cr reverts to being purely a shape parameter of the free-flow curve.

    Free-flow  (k <= k_star):  v(k) = v_f - (v_f - v_cr)*(k/k_cr)**delta
                               q(k) = k * v(k)
    Congested  (k >  k_star):  q(k) = -w*(k - k_j)
                               v(k) = q(k)/k

    The construction makes the FD continuous at k_star and removes the
    "discontinuous-jump" degree of freedom that destabilises plain Wu fits.
    Same parameter set (6) as Wu, so AIC/BIC are directly comparable.
    """
    kappa = np.asarray(kappa, dtype=float)
    k_star = _wu_cont_split(v_f, k_cr, delta, v_cr, w, k_j)

    v = np.empty_like(kappa)
    q = np.empty_like(kappa)

    ff = kappa <= k_star
    cg = ~ff

    # Free-flow Wu form (anchored at k_cr)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(ff, kappa / k_cr, 0.0)
        v[ff] = v_f - (v_f - v_cr) * ratio[ff]**delta
    q[ff] = kappa[ff] * v[ff]

    # Linear congested
    q[cg] = np.maximum(0.0, -w * (kappa[cg] - k_j))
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
    'wu_cont':     {'fn': _fd_wu_cont,     'params': ['v_f','k_cr','delta','v_cr','w','k_j']},
    'wu_2pass':    {'fn': _fd_wu,          'params': ['v_f','k_cr','delta','v_cr','w','k_j']},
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
    'wu_cont': {
        'v_f': 20.0, 'k_cr': 100.0, 'delta': 1.5,
        'v_cr': 12.0, 'w': 10.0, 'k_j': 400.0,
    },
    'wu_2pass': {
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
        'k_cr':  (20.0,  300.0),
        'delta': (0.1,   5.0),
        'v_cr':  (1.0,   25.0),
        'w':     (1.0,   40.0),
        'k_j':   (200.0, 700.0),
    },
    'wu_cont': {
        'v_f':   (5.0,   35.0),
        'k_cr':  (20.0,  300.0),
        'delta': (0.1,   5.0),
        'v_cr':  (1.0,   25.0),
        'w':     (1.0,   40.0),
        'k_j':   (200.0, 500.0),
    },
    'wu_2pass': {
        'v_f':   (5.0,   35.0),
        'k_cr':  (20.0,  300.0),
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
def _residual(params, kappa, q_obs, v_obs, model, penalty_weight=50):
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
    
    if model == 'wu' or model == 'wu_cont':
        v_f   = params['v_f'].value
        delta = params['delta'].value
        k_cr  = params['k_cr'].value
        v_cr  = params['v_cr'].value
        w_    = params['w'].value
        k_j   = params['k_j'].value
        
        q_cr_ff   = k_cr * v_cr
        q_cr_cong = w_ * (k_j - k_cr)
        violation = max(0.0, q_cr_cong - q_cr_ff)
        # Scale so it lives in the same units as the normalised residual
        penalty = penalty_weight * violation / (q_bar * np.sqrt(N))
        
        # Analytic peak of the free-flow Wu curve
        if (v_f - v_cr) < 1e-3:
            kappa_peak = float(k_cr)
            q_peak     = float(k_cr * v_cr)
        else:
            kappa_peak = float(k_cr * (v_f / ((v_f - v_cr) * (1 + delta))) ** (1.0 / delta))
            q_peak     = float(kappa_peak * (v_f - (v_f - v_cr) * (kappa_peak / k_cr) ** delta))
        if k_cr < kappa_peak:
            kappa_peak = float(k_cr)
            q_peak     = float(k_cr * v_cr)
        dq = (np.amax(q_obs) - q_peak) / 3.0
        cg_mask = (kappa >= kappa_peak - 10) & (q_obs <= q_peak + dq)
        # Add more importance to residuals in congested regime
        r_q[cg_mask] = 2*r_q[cg_mask]
        r_v[cg_mask] = 2*r_v[cg_mask]
        
        # if model == 'wu_cont':
        #     k_split = _wu_cont_split(v_f, k_cr, delta, v_cr, w_, k_j)
        #     q_cr_ff = float(k_split * (v_f - (v_f - v_cr) * (k_split / k_cr) ** delta))
        # else:
        #     k_split = k_cr
        #     q_cr_ff = k_cr * v_cr
        
        # q_cr_cong = w_ * (k_j - k_split)
        # violation = max(0.0, q_cr_cong - q_cr_ff)
        # # Scale so it lives in the same units as the normalised residual
        # penalty = penalty_weight * violation / (q_bar * np.sqrt(N))
        
        # # Add more importance to residuals in congested regime
        # cg_mask = (kappa >= k_split)
        # r_q[cg_mask] = 2*r_q[cg_mask]
        # r_v[cg_mask] = 2*r_v[cg_mask]
        
        return np.concatenate([r_q, r_v, [penalty]])

    return np.concatenate([r_q, r_v])


# #############################################################################
# CALIBRATION
# #############################################################################
def calibrate_fd(agg_df,
                 model='wu',
                 init=None,
                 bounds=None,
                 fixed=None,
                 method='leastsq',
                 polish=False,
                 huber_f_scale=1.0,
                 wu_form='wu_cont'):
    """
    Fit an FD form to aggregated bin means.

    Parameters
    ----------
    agg_df : pd.DataFrame
        Must contain columns: 'Density_Bin', 'Flow_mean', 'Speed_mean'.
        Already filtered by MIN_OBS_AGG.
    model : 'wu' | 'wu_cont' | 'wu_2pass' | 'greenshields' | 'triangular'
    init : dict or None
        Initial guesses {param_name: value}. Missing keys fall back to defaults.
    bounds : dict or None
        Bounds {param_name: (min, max)}. Missing keys fall back to defaults.
    fixed : dict or None
        Parameters to hold fixed at user-supplied values, e.g. {'k_j': 350.0}.
        Each key must be a valid parameter for `model`; the value replaces the
        initial guess AND is excluded from the fit (lmfit `vary=False`). AIC
        and BIC automatically reflect the reduced free-parameter count, so
        fits with different `fixed` sets remain information-criterion
        comparable. For 'wu_2pass', `fixed` is applied to BOTH passes (with
        each pass receiving the subset of keys it recognises); `k_cr` may
        NOT be fixed for 'wu_2pass' since it is estimated by pass 1.
    method : str
        'leastsq' (NRMSE) or 'least_squares' (allows robust loss) or 
        'differential_evolution' (global minimization).
    polish: bool
        If True and method='differential_evolution', it runs 'leastsq' after the
        global minimization to polish results and obtain Jacobian with stderr.
    huber_f_scale : float
        Only used if method='least_squares'. Larger -> less robust.
    wu_form : 'wu_cont' (default) or 'wu'
        Only used if model='wu_2pass'. Selects the functional form used in
        pass 2 of the two-pass procedure.

    Returns
    -------
    result : lmfit.MinimizerResult
        Includes .params, .redchi, .residual, .nfev, .success, .aic, .bic, .chisqr.
        Also annotated with .userkws (kappa, q_obs, v_obs), .model, and .fixed.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Options: {list(MODELS)}.")

    # wu_2pass uses a special two-stage procedure; dispatch to its helper.
    # `fixed` is now supported (applied to both passes); `k_cr` rejection
    # and per-pass filtering live inside _calibrate_wu_2pass.
    if model == 'wu_2pass':
        return _calibrate_wu_2pass(agg_df, init=init, bounds=bounds,
                                   fixed=fixed, wu_form=wu_form,
                                   method=method, huber_f_scale=huber_f_scale)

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

    # Validate `fixed` against the model's parameter list.
    pnames = MODELS[model]['params']
    fixed_clean = {}
    if fixed:
        bad = [k for k in fixed if k not in pnames]
        if bad:
            raise ValueError(
                f"`fixed` contains parameter(s) {bad} not in model {model!r} "
                f"(valid: {pnames}).")
        if len(fixed) >= len(pnames):
            raise ValueError(
                f"`fixed` would freeze every parameter of {model!r}; "
                "nothing to calibrate.")
        for k, v in fixed.items():
            v = float(v)
            lo, hi = bounds_default[k]
            if not (lo <= v <= hi):
                # Relax bounds to accommodate the user-supplied fixed value.
                bounds_default[k] = (min(lo, v), max(hi, v))
            fixed_clean[k] = v

    params = lmfit.Parameters()
    for name in pnames:
        lo, hi = bounds_default[name]
        if name in fixed_clean:
            params.add(name, value=fixed_clean[name],
                       min=lo, max=hi, vary=False)
        else:
            params.add(name, value=init_default[name], min=lo, max=hi)

    # Wu / Wu-continuous: enforce v_cr <= v_f softly via bound (skip if v_cr fixed)
    if model in ('wu', 'wu_cont') and 'v_cr' not in fixed_clean:
        params['v_cr'].max = min(params['v_cr'].max, params['v_f'].value)

    kwargs = {}
    if method == 'least_squares':
        kwargs['loss']    = 'huber'
        kwargs['f_scale'] = huber_f_scale

    # result = lmfit.minimize(
    #     _residual, params,
    #     args=(kappa, q_obs, v_obs, model),
    #     method=method,
    #     **kwargs,
    # )
    
    if method == 'differential_evolution' and polish:
        # Stage 1: DE
        de_result = result = lmfit.minimize(
            _residual, params,
            args=(kappa, q_obs, v_obs, model),
            method='differential_evolution',
            **kwargs,
        )
        # Stage 2: leastsq from DE's optimum
        result = lmfit.minimize(_residual, de_result.params, 
                                args=(kappa, q_obs, v_obs, model), 
                                method='leastsq')
        result.de_result = de_result  # keep DE result for reference
    else:
        result = lmfit.minimize(
            _residual, params,
            args=(kappa, q_obs, v_obs, model),
            method=method,
            **kwargs,
        )

    # Stash for downstream tools
    result.userkws = {'kappa': kappa, 'q_obs': q_obs, 'v_obs': v_obs}
    result.model   = model
    result.fixed   = dict(fixed_clean)
    return result


# #############################################################################
# WU TWO-PASS CALIBRATION
# #############################################################################
def _residual_wu_ff_only(params, kappa, q_obs, v_obs):
    """
    Pass-1 residual for wu_2pass: Wu free-flow form evaluated on ALL bins.
    Free parameters: v_f, k_cr, delta, v_cr. No piecewise switch, no penalty.
    Stacked NRMSE on q and v, same scaling as the joint fit.
    """
    v_f   = params['v_f'].value
    k_cr  = params['k_cr'].value
    delta = params['delta'].value
    v_cr  = params['v_cr'].value

    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.clip(kappa / k_cr, 0.0, None)
        v_mod = v_f - (v_f - v_cr) * ratio**delta
    q_mod = kappa * v_mod

    N = len(kappa)
    q_bar = np.mean(q_obs)
    v_bar = np.mean(v_obs)
    r_q = (q_mod - q_obs) / (q_bar * np.sqrt(N))
    r_v = (v_mod - v_obs) / (v_bar * np.sqrt(N))
    return np.concatenate([r_q, r_v])


def _residual_wu_cg_only(params, kappa, q_obs, v_obs):
    """
    Pass-2 residual for wu_2pass: linear congested form q = -w*(k - k_j),
    v = q / k. Evaluated on congested-side bins only.
    Free parameters: w, k_j.
    Stacked NRMSE on q and v, identical scaling to pass-1 and to the joint fit.
    """
    w_ = params['w'].value
    k_j = params['k_j'].value

    q_mod = -w_ * (kappa - k_j)
    q_mod = np.maximum(q_mod, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        v_mod = np.where(kappa > 0, q_mod / kappa, 0.0)

    N = len(kappa)
    q_bar = np.mean(q_obs)
    v_bar = np.mean(v_obs)
    r_q = (q_mod - q_obs) / (q_bar * np.sqrt(N))
    r_v = (v_mod - v_obs) / (v_bar * np.sqrt(N))
    return np.concatenate([r_q, r_v])


def _fit_congested_linear(kappa_cg, q_cg):
    """
    Closed-form linear regression of q on kappa for the congested branch:
        q = (w * k_j) - w * kappa  ==>  slope = -w, intercept = w * k_j
    Returns (w_fit, k_j_fit). If the slope is non-negative (degenerate), both
    are returned as NaN so the caller can fall back.
    """
    kappa_cg = np.asarray(kappa_cg, dtype=float)
    q_cg     = np.asarray(q_cg,     dtype=float)
    if len(kappa_cg) < 2:
        return float('nan'), float('nan')
    slope, intercept = np.polyfit(kappa_cg, q_cg, deg=1)
    w_fit = -slope
    if w_fit <= 0 or not np.isfinite(intercept):
        return float('nan'), float('nan')
    return float(w_fit), float(intercept / w_fit)


def _fit_congested_nrmse(kappa_cg, q_cg, v_cg, bounds, method='leastsq',
                         huber_f_scale=1.0, init=None):
    """
    Pass-2 fit for wu_2pass: linear congested branch (w, k_j) via lmfit,
    minimising stacked-NRMSE on q and v. Returns (w_fit, k_j_fit, lmfit_result).
    If the fit fails or w <= 0, returns (nan, nan, lmfit_result_or_None).
    """
    if len(kappa_cg) < 3:
        return float('nan'), float('nan'), None

    # Reasonable initial guesses: w from a quick polyfit slope, k_j from intercept.
    if init is None:
        try:
            slope, intercept = np.polyfit(kappa_cg, q_cg, deg=1)
            w0   = max(1.0, min(40.0, -slope))
            k_j0 = max(200.0, min(700.0, intercept / w0)) if w0 > 0 else 400.0
        except Exception:
            w0, k_j0 = 10.0, 400.0
    else:
        w0   = init.get('w',   10.0)
        k_j0 = init.get('k_j', 400.0)

    params = lmfit.Parameters()
    params.add('w',   value=w0,   min=bounds['w'][0],   max=bounds['w'][1])
    params.add('k_j', value=k_j0, min=bounds['k_j'][0], max=bounds['k_j'][1])

    kw = {}
    if method == 'least_squares':
        kw['loss']    = 'huber'
        kw['f_scale'] = huber_f_scale

    res = lmfit.minimize(_residual_wu_cg_only, params,
                         args=(kappa_cg, q_cg, v_cg), method=method, **kw)

    w_fit   = res.params['w'].value
    k_j_fit = res.params['k_j'].value
    if w_fit <= 0 or not np.isfinite(k_j_fit):
        return float('nan'), float('nan'), res
    return float(w_fit), float(k_j_fit), res


def _recompute_merged_stats(result, kappa_all, q_all, v_all,
                            wu_form='wu_cont', n_free_params=5):
    """
    Overwrite chisqr / redchi / aic / bic on a MinimizerResult so they reflect
    the FULL merged Wu fit (free-flow + congested) on ALL bins, using the
    same stacked-NRMSE residual construction as the joint fit.

    `wu_form` selects which functional form is used to evaluate the merged
    prediction: 'wu_cont' uses the continuous form (smooth join at the
    empirical intersection); 'wu' uses the piecewise form (anchored at k_cr).
    Both produce comparable AIC/BIC since they use the same residual scaling.

    n_free_params is the count of *varying* parameters (after subtracting
    user-fixed params); k_cr is always frozen so it never contributes here.
    """
    p = result.params
    fn = _fd_wu_cont if wu_form == 'wu_cont' else _fd_wu
    q_mod, v_mod = fn(kappa_all,
                      p['v_f'].value, p['k_cr'].value, p['delta'].value,
                      p['v_cr'].value, p['w'].value, p['k_j'].value)

    N = len(kappa_all)
    q_bar = np.mean(q_all)
    v_bar = np.mean(v_all)
    r_q = (q_mod - q_all) / (q_bar * np.sqrt(N))
    r_v = (v_mod - v_all) / (v_bar * np.sqrt(N))
    r_all = np.concatenate([r_q, r_v])

    chisqr   = float(np.sum(r_all**2))
    ndata    = 2 * N
    nfree    = int(n_free_params)
    redchi_d = max(ndata - nfree, 1)
    redchi   = chisqr / redchi_d
    log_term = ndata * np.log(chisqr / ndata) if chisqr > 0 else -np.inf
    aic      = log_term + 2.0 * nfree
    bic      = log_term + np.log(ndata) * nfree

    result.chisqr   = chisqr
    result.redchi   = redchi
    result.aic      = aic
    result.bic      = bic
    result.ndata    = ndata
    result.nvarys   = nfree
    result.residual = r_all
    return result


def _recompute_wu_fit_stats(result, kappa_all, q_all, v_all, n_free_params=5):
    """
    Overwrite chisqr / redchi / aic / bic on a MinimizerResult so they reflect
    the FULL piecewise wu fit on ALL bins (free-flow + congested) using the
    same stacked-NRMSE residual construction as the joint fit. This makes the
    result directly comparable in compare_models alongside 'wu', 'wu_cont', etc.

    n_free_params defaults to 5: pass 1 fit (v_f, k_cr, delta, v_cr) = 4, and
    pass 2 fit (w, k_j) = 2, but k_cr is shared between the two stages
    (set by pass 1, frozen for pass 2), so effective DOFs = 4 + 2 - 1 = 5.
    """
    p = result.params
    q_mod, v_mod = _fd_wu(kappa_all,
                          p['v_f'].value, p['k_cr'].value, p['delta'].value,
                          p['v_cr'].value, p['w'].value, p['k_j'].value)

    N = len(kappa_all)
    q_bar = np.mean(q_all)
    v_bar = np.mean(v_all)
    r_q = (q_mod - q_all) / (q_bar * np.sqrt(N))
    r_v = (v_mod - v_all) / (v_bar * np.sqrt(N))
    r_all = np.concatenate([r_q, r_v])

    chisqr   = float(np.sum(r_all**2))
    ndata    = 2 * N
    nfree    = int(n_free_params)
    redchi_d = max(ndata - nfree, 1)
    redchi   = chisqr / redchi_d
    log_term = ndata * np.log(chisqr / ndata) if chisqr > 0 else -np.inf
    aic      = log_term + 2.0 * nfree
    bic      = log_term + np.log(ndata) * nfree

    result.chisqr = chisqr
    result.redchi = redchi
    result.aic    = aic
    result.bic    = bic
    result.ndata  = ndata
    result.nvarys = nfree
    return result


def _calibrate_wu_2pass(agg_df, init=None, bounds=None, fixed=None,
                        wu_form='wu_cont', method='leastsq', huber_f_scale=1.0):
    """
    Two-pass calibration: triangular --> Wu.

      Pass 1 -- Fit the triangular FD to ALL bins to obtain `k_cr` (the
                explicit kink of the triangular form). This uses all data,
                including the congested branch, so `k_cr` is well-grounded.
      Pass 2 -- Fit Wu's FD (continuous or piecewise, per `wu_form`) with
                `k_cr` held fixed at the pass-1 value. Any user-supplied
                fixed parameters are also propagated to pass 2.

    User-supplied `fixed` parameters are applied to BOTH passes (filtered to
    each model's parameter list). For example, `fixed={'k_j': 313.7}` will
    constrain triangular in pass 1 AND Wu in pass 2, ensuring `k_cr` from
    pass 1 is determined under the same physical assumption used in pass 2.

    Fixing `k_cr` via `fixed` is rejected: the whole point of pass 1 is to
    estimate `k_cr` from the data. Use `wu_form` plain Wu or wu_cont with
    `fixed={'k_cr': value}` directly if you want a user-supplied `k_cr`.

    Parameters
    ----------
    agg_df : pd.DataFrame
    init, bounds : dict or None
        Forwarded to both passes (filtered per model).
    fixed : dict or None
        Parameters to hold fixed in BOTH passes, e.g. {'k_j': 313.7}.
        `k_cr` may NOT be fixed here -- it is determined by pass 1.
    wu_form : 'wu_cont' (default) or 'wu'
        Which Wu functional form to use in pass 2.
    method : 'leastsq' | 'least_squares'
    huber_f_scale : float

    Returns
    -------
    result : lmfit.MinimizerResult
        .params holds all 6 Wu parameters with `k_cr` (and any user-fixed
        params) marked vary=False. .chisqr / .aic / .bic are inherited from
        the pass-2 fit on the Wu form, so they are directly comparable to
        plain 'wu_cont' / 'wu' fits in compare_models. The effective free-
        parameter count is correctly reflected by lmfit's nvarys.
        Additional attributes:
            .pass1, .pass2 : the underlying MinimizerResult objects
            .pass2_info    : {'k_cr', 'wu_form', 'n_obs'} for diagnostics.
    """
    if wu_form not in ('wu_cont', 'wu'):
        raise ValueError(
            f"wu_form must be 'wu_cont' or 'wu', got {wu_form!r}.")

    # ---- Validate user `fixed` --------------------------------------------
    fixed = dict(fixed) if fixed else {}
    if 'k_cr' in fixed:
        raise ValueError(
            "`fixed` cannot contain 'k_cr' for model='wu_2pass'; pass 1 "
            "estimates k_cr from the triangular fit. To fix k_cr to a "
            f"specific value, use model={wu_form!r} with "
            "fixed={'k_cr': <value>, ...}.")

    # ---- Pass 1: triangular on ALL bins -----------------------------------
    tri_params = MODELS['triangular']['params']      # ['v_f', 'w', 'k_j']
    fixed_pass1 = {k: v for k, v in fixed.items() if k in tri_params}
    pass1 = calibrate_fd(
        agg_df, model='triangular',
        init=init, bounds=bounds, fixed=fixed_pass1,
        method='differential_evolution'
        # method=method, huber_f_scale=huber_f_scale,
    )
    if not pass1.success:
        raise RuntimeError(
            f"wu_2pass: pass-1 triangular fit failed (success={pass1.success}).")

    # k_cr emerges from triangular's two-line intersection:
    #   v_f * k_cr = w * (k_j - k_cr)  =>  k_cr = w * k_j / (v_f + w)
    v_f_tri = pass1.params['v_f'].value
    w_tri   = pass1.params['w'].value
    k_j_tri = pass1.params['k_j'].value
    k_cr_star = w_tri * k_j_tri / (v_f_tri + w_tri)

    # ---- Pass 2: split into FF-only and CG-only sub-passes ----------------
    # Pass 2a fits the free-flow shape parameters (v_f, delta, v_cr) on bins
    # with kappa <= k_cr_star using the Wu free-flow form only.
    # Pass 2b fits the congested parameters (w, k_j) on bins with
    # kappa >= k_cr_star using the linear congested form only.
    # Bins exactly at k_cr_star are included in BOTH sub-passes.
    df = agg_df.dropna(subset=['Density_Bin','Flow_mean','Speed_mean']).copy()
    df = df[df['Density_Bin'] > 0]
    kappa_all = df['Density_Bin'].to_numpy(dtype=float)
    q_all     = df['Flow_mean'].to_numpy(dtype=float)
    v_all     = df['Speed_mean'].to_numpy(dtype=float)

    ff_mask = kappa_all <= k_cr_star
    cg_mask = kappa_all >= k_cr_star

    n_ff = int(ff_mask.sum())
    n_cg = int(cg_mask.sum())
    if n_ff < 4:
        raise ValueError(
            f"wu_2pass: only {n_ff} bins with kappa <= k_cr*={k_cr_star:.2f}; "
            f"need >= 4 for the free-flow sub-pass (3 params + 1).")
    if n_cg < 3:
        raise ValueError(
            f"wu_2pass: only {n_cg} bins with kappa >= k_cr*={k_cr_star:.2f}; "
            f"need >= 3 for the congested sub-pass (2 params + 1).")

    # Resolve user `fixed` per sub-pass.
    # FF-only sub-pass owns: v_f, delta, v_cr (k_cr is locked at k_cr_star).
    # CG-only sub-pass owns: w, k_j.
    ff_owned = {'v_f', 'delta', 'v_cr'}
    cg_owned = {'w', 'k_j'}
    fixed_2a = {k: v for k, v in fixed.items() if k in ff_owned}
    fixed_2b = {k: v for k, v in fixed.items() if k in cg_owned}

    # Default init / bounds for any parameter not provided by the user.
    # Use the wu_form's defaults (same parameter list and bounds in either form).
    init_default   = dict(DEFAULT_INIT[wu_form])
    bounds_default = dict(DEFAULT_BOUNDS[wu_form])
    if init is not None:
        init_default.update({k: v for k, v in init.items() if k in init_default})
    if bounds is not None:
        bounds_default.update({k: v for k, v in bounds.items() if k in bounds_default})

    # ----- Pass 2a: free-flow shape parameters on FF bins -----------------
    params_2a = lmfit.Parameters()
    for name in ('v_f', 'k_cr', 'delta', 'v_cr'):
        lo, hi = bounds_default[name]
        if name == 'k_cr':
            # k_cr is locked at the pass-1 value; not estimated here.
            v = float(k_cr_star)
            lo, hi = min(lo, v), max(hi, v)
            params_2a.add(name, value=v, min=lo, max=hi, vary=False)
        elif name in fixed_2a:
            v = float(fixed_2a[name])
            lo, hi = min(lo, v), max(hi, v)
            params_2a.add(name, value=v, min=lo, max=hi, vary=False)
        else:
            params_2a.add(name, value=init_default[name], min=lo, max=hi)

    kw = {}
    if method == 'least_squares':
        kw['loss']    = 'huber'
        kw['f_scale'] = huber_f_scale

    pass2a = lmfit.minimize(
        _residual_wu_ff_only, params_2a,
        args=(kappa_all[ff_mask], q_all[ff_mask], v_all[ff_mask]),
        method=method, **kw,
    )
    if not pass2a.success:
        raise RuntimeError(
            f"wu_2pass: pass-2a (free-flow) fit failed.")

    # ----- Pass 2b: congested parameters on CG bins -----------------------
    params_2b = lmfit.Parameters()
    for name in ('w', 'k_j'):
        lo, hi = bounds_default[name]
        if name in fixed_2b:
            v = float(fixed_2b[name])
            lo, hi = min(lo, v), max(hi, v)
            params_2b.add(name, value=v, min=lo, max=hi, vary=False)
        else:
            params_2b.add(name, value=init_default[name], min=lo, max=hi)

    pass2b = lmfit.minimize(
        _residual_wu_cg_only, params_2b,
        args=(kappa_all[cg_mask], q_all[cg_mask], v_all[cg_mask]),
        method=method, **kw,
    )
    if not pass2b.success:
        raise RuntimeError(
            f"wu_2pass: pass-2b (congested) fit failed.")

    # ----- Merge into a single 6-parameter Parameters object --------------
    merged = lmfit.Parameters()
    for name in ('v_f', 'k_cr', 'delta', 'v_cr', 'w', 'k_j'):
        lo, hi = bounds_default[name]
        if name == 'k_cr':
            v, vary = float(k_cr_star), False
        elif name in fixed_2a or name in fixed_2b:
            v, vary = float(fixed.get(name)), False
        elif name in ('v_f', 'delta', 'v_cr'):
            v, vary = pass2a.params[name].value, True
        else:  # 'w', 'k_j'
            v, vary = pass2b.params[name].value, True
        lo, hi = min(lo, v), max(hi, v)
        merged.add(name, value=v, min=lo, max=hi, vary=vary)

    # Carry standard errors from the sub-pass fits.
    for name in ('v_f', 'delta', 'v_cr'):
        if merged[name].vary:
            merged[name].stderr = pass2a.params[name].stderr
    for name in ('w', 'k_j'):
        if merged[name].vary:
            merged[name].stderr = pass2b.params[name].stderr

    # ----- Build the merged result and recompute joint stats --------------
    # We start from pass2b as a shell (any MinimizerResult works) and overwrite
    # the params, userkws, and stats so that AIC/BIC reflect the FULL model on
    # ALL bins, comparable to plain 'wu' / 'wu_cont' fits in compare_models.
    # Snapshot sub-pass diagnostics BEFORE the recompute mutates pass2b (since
    # `result is pass2b` after the assignment below).
    pass2a_nvarys = pass2a.nvarys
    pass2b_nvarys = pass2b.nvarys

    result = pass2b
    result.params  = merged
    result.model   = 'wu_2pass'
    result.wu_form = wu_form
    result.fixed   = dict(fixed)
    result.userkws = {'kappa': kappa_all, 'q_obs': q_all, 'v_obs': v_all}

    # Effective free-parameter count for the full model:
    # 3 free-flow (pass 2a) + 2 congested (pass 2b) = 5, minus any user-fixed.
    n_free = 5 - len([k for k in fixed if k in (ff_owned | cg_owned)])
    _recompute_merged_stats(result, kappa_all, q_all, v_all,
                            wu_form=wu_form, n_free_params=n_free)

    result.pass1      = pass1
    result.pass2a     = pass2a
    result.pass2b     = pass2b
    # Also keep result.pass2 for backwards compatibility with downstream code
    # that previously read .pass2 (it now points at the congested sub-pass).
    result.pass2      = pass2b
    result.pass2_info = {
        'k_cr':         float(k_cr_star),
        'wu_form':      wu_form,
        'n_ff':         n_ff,
        'n_cg':         n_cg,
        'n_obs':        len(kappa_all),
        'pass2a_nvarys': pass2a_nvarys,
        'pass2b_nvarys': pass2b_nvarys,
    }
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
    """Evaluate the fitted model at kappa using result.params and result.model.
    For wu_2pass, the actual functional form is `result.wu_form` (set at
    calibration time)."""
    model = result.model
    if model == 'wu_2pass':
        # Dispatch to the underlying Wu form used in pass 2.
        model = getattr(result, 'wu_form', 'wu_cont')
    pnames = MODELS[model]['params']
    fn     = MODELS[model]['fn']
    vals   = [result.params[p].value for p in pnames]
    return fn(kappa, *vals)


def _branch_split_kappa(result):
    """
    Return the kappa at which q transitions from free-flow to congested.
    'wu'         -> the explicit k_cr.
    'wu_cont'    -> the empirical intersection of q_ff and q_cg (continuous FD).
    'wu_2pass'   -> dispatches to the underlying `wu_form` used in pass 2:
                    'wu_cont' -> empirical intersection;
                    'wu'      -> explicit k_cr.
    'triangular' -> derived k_cr = w*k_j/(v_f+w).
    'greenshields' -> None (single branch).
    """
    model = result.model
    if model == 'wu_2pass':
        model = getattr(result, 'wu_form', 'wu_cont')
    p = result.params
    if model == 'wu':
        return p['k_cr'].value
    if model == 'wu_cont':
        return _wu_cont_split(p['v_f'].value, p['k_cr'].value, p['delta'].value,
                              p['v_cr'].value, p['w'].value, p['k_j'].value)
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
def compare_models(agg_df, models=('wu','wu_cont','wu_2pass','greenshields','triangular'),
                   init=None, bounds=None, fixed=None, method='leastsq'):
    """
    Fit several FD forms to the same aggregated data and tabulate AIC/BIC + GoF.

    Notes on AIC/BIC
    ----------------
    lmfit returns aic and bic computed from the residual vector passed to
    minimize(). Because all models here use the SAME _residual function (stacked
    NRMSE on [q, v]) and the SAME data, the values are directly comparable
    across models in this table. When `fixed` is used, lmfit's `nvarys`
    automatically reflects the reduced free-parameter count per model, so the
    information criteria remain fair across constrained and unconstrained fits.

    Rule-of-thumb on Delta-AIC (relative to the best model):
        Delta < 2     : models essentially indistinguishable
        2 <= Delta<7  : moderate evidence against the higher-AIC model
        Delta >= 10   : strong evidence against the higher-AIC model

    Parameters
    ----------
    fixed : dict or None
        Parameters to hold fixed during calibration. Two accepted forms,
        auto-detected:
        * Flat dict, e.g. {'k_j': 350.0}. Applied to every model in `models`,
          silently filtered to each model's parameter list (so a key the
          model does not use is dropped without warning).
        * Nested dict keyed by model name, e.g.
          {'wu_cont': {'k_j': 350.0}, 'wu': {'k_j': 350.0}}. Each model uses
          its own entry; models absent from the dict get no fixed parameters.
        Note: 'wu_2pass' supports `fixed` (applied to both passes), but does
        NOT permit fixing 'k_cr' (k_cr is determined by pass 1); a flat-form
        fixed dict containing 'k_cr' will silently drop it for 'wu_2pass'.

    Returns
    -------
    summary : pd.DataFrame
        One row per model, with columns:
        ['n_params','n_fixed','chisqr','redchi','aic','delta_aic','bic',
         'delta_bic','rmse_q','nrmse_q','r2_q','rmse_v','nrmse_v','r2_v',
         'n_obs','success']. `n_fixed` is the number of parameters held
        fixed for that model.
    fits : dict
        {model_name: MinimizerResult} for downstream use (plots, bootstraps).
    """
    # Auto-detect flat vs nested `fixed`. A nested dict has dict values.
    nested = bool(fixed) and any(isinstance(v, dict) for v in fixed.values())
    if nested:
        # Reject mixed dicts (some values dicts, others not) -- ambiguous.
        if not all(isinstance(v, dict) for v in fixed.values()):
            raise ValueError(
                "`fixed` looks like a mixed flat/nested dict. Use either "
                "{param: value, ...} (applies to all models) OR "
                "{model: {param: value, ...}, ...} (per-model), not both.")

    rows = []
    fits = {}
    for m in models:
        # Resolve per-model `fixed` payload.
        if fixed is None:
            m_fixed = None
        elif nested:
            m_fixed = fixed.get(m)  # None if this model has no entry
            # In nested form, the user is explicit per model; we don't silently
            # drop k_cr for wu_2pass here -- _calibrate_wu_2pass will raise,
            # which is the right behavior (user explicitly asked for it).
        else:
            # Flat: filter to keys this model actually has.
            allowed = set(MODELS[m]['params'])
            # wu_2pass forbids fixing k_cr (estimated by pass 1); silently
            # drop it in flat mode so a "fix k_j everywhere" call still works.
            if m == 'wu_2pass':
                allowed.discard('k_cr')
            m_fixed = {k: v for k, v in fixed.items() if k in allowed}
            if not m_fixed:
                m_fixed = None

        try:
            res = calibrate_fd(agg_df, model=m, init=init, bounds=bounds,
                               fixed=m_fixed, method=method)
        except Exception as e:
            warnings.warn(f"Fit failed for model={m!r}: {e}")
            continue
        fits[m] = res
        gof = compute_gof(res).loc['overall']
        rows.append({
            'model':    m,
            'n_params': len(MODELS[m]['params']),
            'n_fixed':  len(getattr(res, 'fixed', {}) or {}),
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
        cols = ['n_params','n_fixed','chisqr','redchi','aic','delta_aic',
                'bic','delta_bic','rmse_q','nrmse_q','r2_q','rmse_v','nrmse_v',
                'r2_v','n_obs','success']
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
                      fixed=None,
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
        FD model: 'wu', 'wu_cont', 'greenshields', or 'triangular'.
    n_boot : int
        Number of bootstrap iterations.
    init, bounds, fixed, method : passed to calibrate_fd. `fixed` is also
        used for the auxiliary Wu fit that determines strat_kappa (if not
        supplied), but only the entries that name parameters of plain 'wu'
        are forwarded there.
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
        Columns for fixed parameters will be constant across rows by construction.
    summary : pd.DataFrame
        One row per parameter; columns:
        estimate, ci_lo, ci_hi, mean, std, n_success, n_total.
        Fixed parameters get ci_lo = ci_hi = estimate and std = 0.
    info : dict
        Diagnostic info: strat_kappa, n_ff, n_cg, n_fail, fixed.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Options: {list(MODELS)}.")

    # Point estimate (the 'estimate' column in summary)
    point = calibrate_fd(agg_df, model=model, init=init, bounds=bounds,
                         fixed=fixed, method=method)
    pnames = MODELS[model]['params']

    # Determine stratification boundary: caller-supplied or Wu-derived.
    # Forward only fixed entries that name plain-Wu parameters (which is the
    # same set as wu_cont's; this is defensive in case `model` is something
    # else with a different parameter list, e.g. greenshields/triangular).
    if strat_kappa is None:
        wu_pnames = MODELS['wu']['params']
        wu_fixed = ({k: v for k, v in fixed.items() if k in wu_pnames}
                    if fixed else None)
        wu_fit = calibrate_fd(agg_df, model='wu', init=init, bounds=bounds,
                              fixed=wu_fixed, method=method)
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
                               bounds=bounds, fixed=fixed, method=method)
            if not res.success:
                n_fail += 1
                continue
            # records.append({p: res.params[p].value for p in pnames})
            rec = {p: res.params[p].value for p in pnames}
            # Also record the empirical free-flow/congested split kappa
            # (k_cr for one-regime forms; the wu_cont intersection for wu_cont).
            rec['k_split'] = _branch_split_kappa(res)
            records.append(rec)
        except Exception:
            n_fail += 1
            continue

        if progress and (b + 1) % 100 == 0:
            print(f"  bootstrap {b+1}/{n_boot} ({n_fail} failures so far)")

    boot = pd.DataFrame(records)
    if boot.empty:
        raise RuntimeError("All bootstrap iterations failed; check inputs.")

    lo_pct, hi_pct = ci
    # Include the empirical split kappa in the per-parameter summary.
    # Its point estimate comes from the original fit on the full data.
    point_split = _branch_split_kappa(point)
    summary_params = list(pnames) + ['k_split']
    point_values = {p: point.params[p].value for p in pnames}
    point_values['k_split'] = point_split
    
    rows = []
    for p in summary_params:
        if p not in boot.columns:
            continue
        vals = boot[p].dropna().to_numpy()
        if len(vals) == 0:
            continue
        rows.append({
            'param':     p,
            'estimate':  point_values[p],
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
        'fixed':        dict(fixed) if fixed else {},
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