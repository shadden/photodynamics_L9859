#!/usr/bin/env python3
"""Fit L 98-59 transit photometry and export joint timing/TDV constraints.

Input: detrended sector_*.npz files (time in BTJD, flux, flux_err, clean, sector).
The model follows fit_transits(1).ipynb: circular BATMAN shapes, quadratic
limb darkening, a Gaussian prior on ln(rho_star [kg/m^3]), per-transit linear
baselines, numerical marginalization over individual transit times, and a
linear impact-parameter trend for d. No GP covariance is included here.

Example (from any directory, if the script is in the project's 00_code):
    python fit_transits.py
    python fit_transits.py --validate-numerics
    python fit_transits.py --disjoint-windows --outdir ../03_data/transit_fits_disjoint

Dependencies: numpy, scipy, batman-package. matplotlib is needed for --plots.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.constants import G
from scipy.optimize import least_squares, minimize, minimize_scalar
from scipy.special import logsumexp

PLANETS = ("b", "c", "d")
TIMING_PLANETS = ("c", "d")
EPHEMERIDES = {
    "b": dict(P=2.2531140, t0=1366.1706, duration=1.01 / 24),
    "c": dict(P=3.6906764, t0=1367.2730, duration=1.28 / 24),
    "d": dict(P=7.4507290, t0=1362.7400, duration=0.84 / 24),
}
EXPTIME = 120 / 86400
SUPERSAMPLE = 7
WINDOW = 3 / 24
MIN_COVERAGE = 0.7
BASELINE_WINDOW = 1.5 / 24
MIN_BASELINE = 10
RHO_PRIOR, RHO_PRIOR_SIGMA = 9.5, 0.09
FIXED_LD = (0.78, 0.08)
MAX_OFFSET_MIN = 30.
OFFSET_STEP_MIN = 0.25
TEMPLATE_STEP_SEC = 6.
TEMPLATE_HALF_WIDTH_MIN = {"b": 60., "c": 60., "d": 45.}
EDGE_THRESHOLD = 1e-3
MANUAL_EXCLUSIONS = {("c", 453)}
NAMES = np.array(["lnrho", "q1", "q2", "rp_b", "b_b", "rp_c",
                  "b_c", "rp_d", "b_d", "bdot_d"])
SHAPE_INDICES = np.array([4, 6, 8, 9])
SCALE = np.array([0.09, 0.1, 0.1, 0.001, 0.05, 0.001, 0.05,
                  0.001, 0.005, 0.001])
BOUNDS = np.array([[8.00001, 10.99999], [0., 1.], [0., 1.],
                   [0.005, 0.1], [0., 1.], [0.005, 0.1], [0., 1.],
                   [0.005, 0.1], [0., 1.], [-0.03, 0.03]])
H_STEP = 0.02
PROJECT_DIR = Path(__file__).resolve().parent.parent


def log(message):
    print(message, flush=True)


def save_npz(path, **arrays):
    """Atomic checkpoint/output write; no pickled objects."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def get_cache(path, key, force):
    if not force and path.exists():
        data = load_npz(path)
        if str(data.get("key", "")) == key:
            log(f"Loading {path.name}")
            return data
        log(f"Cache mismatch: recomputing {path.name}")
    return None


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_photometry(datadir):
    paths = sorted(datadir.glob("sector_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No sector_*.npz files in {datadir.resolve()}")
    arrays, seen = [], set()
    for path in paths:
        data = load_npz(path)
        sector = int(data["sector"])
        if sector in seen:
            raise ValueError(f"Duplicate sector {sector}")
        seen.add(sector)
        clean = data["clean"].astype(bool)
        t, f, err = (data[k][clean].astype(float) for k in ("time", "flux", "flux_err"))
        arrays.append((t, f, err, np.full(t.size, sector, dtype=int)))
    t, f, err, sectors = map(np.concatenate, zip(*arrays))
    valid = np.isfinite(t) & np.isfinite(f) & np.isfinite(err) & (err > 0)
    if not np.all(valid):
        log(f"Dropping {np.count_nonzero(~valid)} invalid clean cadences")
    order = np.argsort(t[valid])
    t, f, err, sectors = [a[valid][order] for a in (t, f, err, sectors)]
    if not t.size or np.any(np.diff(t) <= 0):
        raise ValueError("Clean photometry must have unique, strictly increasing times")
    folded = {p: (t - e["t0"] + e["P"]/2) % e["P"] - e["P"]/2
              for p, e in EPHEMERIDES.items()}
    masks = {p: np.abs(folded[p]) < e["duration"] for p, e in EPHEMERIDES.items()}
    log(f"Loaded {len(paths)} sectors and {t.size} clean cadences")
    return dict(t=t, f=f, err=err, sector=sectors, folded=folded, masks=masks), paths


def scaled_semimajor_axis(P, rho):
    return (G * rho * (P * 86400)**2 / (3*np.pi))**(1/3)


def limb_darkening(q1, q2):
    return [2*np.sqrt(q1)*q2, np.sqrt(q1)*(1-2*q2)]


def transit_params(P, rp, b, rho, q1, q2, t0=0.):
    import batman
    pars = batman.TransitParams()
    pars.t0, pars.per, pars.rp = t0, P, rp
    pars.a = scaled_semimajor_axis(P, rho)
    pars.inc = np.degrees(np.arccos(b/pars.a))
    pars.ecc, pars.w = 0., 90.
    pars.u = limb_darkening(q1, q2)
    pars.limb_dark = "quadratic"
    return pars


def batman_model(params, t):
    import batman
    return batman.TransitModel(params, np.ascontiguousarray(t),
                               supersample_factor=SUPERSAMPLE, exp_time=EXPTIME)


def unpack_initial(x):
    shapes = {p: dict(rp=rp, b=b, t0=dt/1440)
              for p, (rp, b, dt) in zip(PLANETS, x[3:].reshape(3, 3))}
    return np.exp(x[0]), x[1], x[2], shapes


def other_mask(photo, planet):
    return np.logical_or.reduce([photo["masks"][p] for p in PLANETS if p != planet])


def folded_initial_fit(photo):
    """Notebook's free-LD folded fit, then fixed-LD initialization."""
    datasets = {}
    for p in PLANETS:
        dt = photo["folded"][p]
        mask = (np.abs(dt) < WINDOW) & ~other_mask(photo, p)
        order = np.argsort(dt[mask])
        datasets[p] = [a[mask][order] for a in (dt, photo["f"], photo["err"])]

    def residuals(x):
        rho, q1, q2, shapes = unpack_initial(x)
        out = []
        for p, (dt, f, err) in datasets.items():
            pars = transit_params(EPHEMERIDES[p]["P"], shapes[p]["rp"],
                                  shapes[p]["b"], rho, q1, q2, shapes[p]["t0"])
            model = batman_model(pars, dt).light_curve(pars)
            w = 1 / err**2
            baseline = np.sum(w * (f - model)) / w.sum()
            out.append((f - model - baseline) / err)
        out.append(np.array([(x[0] - RHO_PRIOR) / RHO_PRIOR_SIGMA]))
        return np.concatenate(out)

    x0 = np.array([9.5, 0.78, 0.08, 0.0243, 0.51, 0.,
                   0.0385, 0.41, 0., 0.0472, 0.92, 0.])
    lower = np.array([8., 0., 0.] + [0.005, 0., -30.]*3)
    upper = np.array([11., 1., 1.] + [0.10, 1., 30.]*3)
    free_fit = least_squares(residuals, x0, bounds=(lower, upper), x_scale="jac")
    if not free_fit.success:
        raise RuntimeError(free_fit.message)
    x_fixed = free_fit.x.copy()
    x_fixed[1:3] = FIXED_LD
    free = np.ones(12, dtype=bool)
    free[1:3] = False

    def fixed_residuals(x):
        trial = x_fixed.copy()
        trial[free] = x
        return residuals(trial)

    result = least_squares(fixed_residuals, x_fixed[free],
                           bounds=(lower[free], upper[free]), x_scale="jac")
    if not result.success:
        raise RuntimeError(result.message)
    x_fixed[free] = result.x
    log(f"Folded initialization: free/fixed LD chi2 = "
        f"{2*free_fit.cost:.3f} / {2*result.cost:.3f}")
    return x_fixed


def sufficient_coverage(dt):
    return (dt.size >= MIN_COVERAGE * 2*WINDOW/EXPTIME
            and np.sum(dt < -BASELINE_WINDOW) >= MIN_BASELINE
            and np.sum(dt > BASELINE_WINDOW) >= MIN_BASELINE)


def extract_transits(photo, x_fixed, disjoint=False):
    """Keep original cadence indices so cross-planet window overlap is auditable."""
    _, _, _, shapes = unpack_initial(x_fixed)
    t = photo["t"]
    result = {p: [] for p in PLANETS}
    for p, e in EPHEMERIDES.items():
        P, t0 = e["P"], e["t0"] + shapes[p]["t0"]
        nearest = np.rint((t - t0)/P).astype(int)
        other = other_mask(photo, p)
        # Search only cadences near each predicted transit, not the entire array.
        for epoch in np.unique(nearest):
            tc = t0 + epoch*P
            i, j = np.searchsorted(t, [tc-WINDOW, tc+WINDOW])
            idx = np.arange(i, j)
            dt = t[idx] - tc
            idx = idx[(np.abs(dt) < WINDOW) & ~other[idx]]
            if sufficient_coverage(t[idx] - tc):
                result[p].append(dict(epoch=int(epoch), t_pred=tc, idx=idx))
    all_windows = [tr for p in PLANETS for tr in result[p]]
    count = np.zeros(t.size, dtype=int)
    for tr in all_windows:
        count[tr["idx"]] += 1
    used = np.count_nonzero(count)
    reused = np.count_nonzero(count > 1)
    overlap = dict(unique_cadences=int(used), reused_cadences=int(reused),
                   total_uses=int(count.sum()),
                   extra_uses=int(count.sum()-used))
    log(f"Window overlap: {reused} / {used} unique cadences reused "
        f"({overlap['extra_uses']} extra uses)")
    if disjoint:
        # Assign each shared cadence to the closest *accepted* predicted transit.
        owner = np.full(t.size, -1, dtype=int)
        distance = np.full(t.size, np.inf)
        for n, tr in enumerate(all_windows):
            idx = tr["idx"]
            d = np.abs(t[idx] - tr["t_pred"])
            better = d < distance[idx]
            owner[idx[better]] = n
            distance[idx[better]] = d[better]
        for n, tr in enumerate(all_windows):
            idx = tr["idx"]
            tr["idx"] = idx[owner[idx] == n]
        for p in PLANETS:
            result[p] = [tr for tr in result[p]
                         if sufficient_coverage(t[tr["idx"]] - tr["t_pred"])]
        log("Disjoint windows selected; coverage criterion reapplied.")
    elif reused:
        warnings.warn("Notebook-compatible windows reuse cadences. "
                      "Run --disjoint-windows in a separate output directory "
                      "to test sensitivity; conditional independence is approximate.")
    for p, trs in result.items():
        if not trs:
            raise ValueError(f"No accepted transits for planet {p}")
        for tr in trs:
            idx = tr["idx"]
            tr["t"] = t[idx] - tr["t_pred"]
            tr["f"] = photo["f"][idx]
            tr["err"] = photo["err"][idx]
            sector_ids, counts = np.unique(photo["sector"][idx], return_counts=True)
            tr["sector"] = int(sector_ids[counts.argmax()])
            tr["Q"] = np.linalg.qr(np.column_stack([np.ones(idx.size),
                        tr["t"]*24])/tr["err"][:, None], mode="reduced")[0]
        log(f"Planet {p}: {len(trs)} transits")
    return result, overlap


def projected_chi2(tr, model_flux):
    r = (tr["f"] - model_flux) / tr["err"]
    r -= (r @ tr["Q"]) @ tr["Q"].T
    return np.sum(r**2, axis=-1)


def preliminary_d_times(transits, x_fixed):
    """Find empirical d midtimes for the notebook's reference epoch."""
    rho, q1, q2, shapes = unpack_initial(x_fixed)
    out = []
    offsets = np.linspace(-30., 30., 601)
    for tr in transits["d"]:
        s = shapes["d"]
        pars = transit_params(EPHEMERIDES["d"]["P"], s["rp"], s["b"], rho, q1, q2)
        model = batman_model(pars, tr["t"])

        def chi2(offset_min):
            pars.t0 = offset_min/1440
            return projected_chi2(tr, model.light_curve(pars))

        grid = np.array([chi2(dt) for dt in offsets])
        i = grid.argmin()
        if 0 < i < len(offsets)-1:
            fit = minimize_scalar(chi2, bounds=(offsets[i-1], offsets[i+1]),
                                  method="bounded")
            if not fit.success:
                raise RuntimeError(f"Initial timing fit failed for d/{tr['epoch']}")
            out.append((tr["epoch"], tr["t_pred"] + fit.x/1440))
    if not out:
        raise RuntimeError("No non-boundary preliminary timings for d")
    return np.array(out)


def quadrature(step_min=OFFSET_STEP_MIN):
    offsets = np.linspace(-MAX_OFFSET_MIN, MAX_OFFSET_MIN,
                          round(2*MAX_OFFSET_MIN/step_min)+1)/1440
    w = np.ones(offsets.size)
    w[[0, -1]] = 0.5
    w /= w.sum()
    return offsets, np.log(w)


def prepare_grids(transits, t_ref, step_min=OFFSET_STEP_MIN):
    offsets, log_weights = quadrature(step_min)
    for trs in transits.values():
        for tr in trs:
            tr["dt_year"] = (tr["t_pred"] - t_ref)/365.25
            tr["offsets"], tr["log_weights"] = offsets, log_weights
            grid = tr["t"][None, :] - offsets[:, None]
            tr["interp_times"] = grid.ravel()
            tr["grid_shape"] = grid.shape


class TransitLikelihood:
    def __init__(self, transits, x_fixed, step_sec=TEMPLATE_STEP_SEC):
        self.transits = transits
        rho, q1, q2, shapes = unpack_initial(x_fixed)
        self.templates = {}
        for p, half in TEMPLATE_HALF_WIDTH_MIN.items():
            tt = np.linspace(-half/1440, half/1440, round(2*half*60/step_sec)+1)
            pars = transit_params(EPHEMERIDES[p]["P"], shapes[p]["rp"],
                                  shapes[p]["b"], rho, q1, q2)
            self.templates[p] = (tt, pars, batman_model(pars, tt))

    def template(self, p, rp, b, rho, q1, q2):
        tt, pars, model = self.templates[p]
        pars.a = scaled_semimajor_axis(pars.per, rho)
        if not (rp > 0 and 0 <= b < min(1+rp, pars.a)):
            return None
        pars.rp, pars.inc = rp, np.degrees(np.arccos(b/pars.a))
        pars.u = limb_darkening(q1, q2)
        f = model.light_curve(pars)
        if not np.all(np.isfinite(f)) or not np.allclose(f[[0, -1]], 1., atol=1e-10, rtol=0):
            return None
        return tt, f

    @staticmethod
    def chi2(tr, template):
        tt, ft = template
        f = np.interp(tr["interp_times"], tt, ft, left=1., right=1.)
        return projected_chi2(tr, f.reshape(tr["grid_shape"]))

    def grids(self, theta, planets=PLANETS, exact=False):
        """Yield (planet, transit, chi2_grid, b); raise on invalid geometry."""
        rho, q1, q2 = np.exp(theta[0]), theta[1], theta[2]
        for p in planets:
            i = PLANETS.index(p)
            rp, b_ref = theta[3+2*i:5+2*i]
            bdot = theta[-1] if p == "d" else 0.
            shared = None
            for tr in self.transits[p]:
                b = b_ref + bdot * tr["dt_year"]
                if shared is None or bdot != 0:
                    template = self.template(p, rp, b, rho, q1, q2)
                    if template is None:
                        raise ValueError(f"Invalid or truncated template: {p}/{tr['epoch']}")
                    if bdot == 0:
                        shared = template
                else:
                    template = shared
                if exact:
                    pars = transit_params(EPHEMERIDES[p]["P"], rp, b, rho, q1, q2)
                    f = batman_model(pars, tr["interp_times"]).light_curve(pars)
                    chi2 = projected_chi2(tr, f.reshape(tr["grid_shape"]))
                else:
                    chi2 = self.chi2(tr, template)
                yield p, tr, chi2, b

    def valid_shape(self, theta):
        if not (np.all(np.isfinite(theta)) and
                np.all(theta >= BOUNDS[:, 0]) and np.all(theta <= BOUNDS[:, 1])):
            return False
        # b's geometry also matters even though its timings are not exported.
        rho, q1, q2 = np.exp(theta[0]), theta[1], theta[2]
        return self.template("b", theta[3], theta[4], rho, q1, q2) is not None

    def objective(self, theta, exact=False):
        if not self.valid_shape(theta):
            return np.inf
        val = ((theta[0] - RHO_PRIOR)/RHO_PRIOR_SIGMA)**2
        try:
            for _, tr, chi2, _ in self.grids(theta, exact=exact):
                val -= 2 * logsumexp(-0.5*chi2 + tr["log_weights"])
        except ValueError:
            return np.inf
        return val if np.isfinite(val) else np.inf


def preliminary_d_shape(likelihood, x_fixed, empirical, t_ref):
    """Fast version of the notebook's d-only marginal fit, for initialization."""
    rho, q1, q2, shapes = unpack_initial(x_fixed)
    by_epoch = {int(e): tc for e, tc in empirical}
    trs = [tr for tr in likelihood.transits["d"] if tr["epoch"] in by_epoch]
    base = np.array([shapes["d"]["rp"], shapes["d"]["b"], 0.])

    def objective(x, marginal=True):
        rp, b_ref, bdot = x
        val = 0.
        for tr in trs:
            tc = by_epoch[tr["epoch"]]
            b = b_ref + bdot * (tc-t_ref)/365.25
            template = likelihood.template("d", rp, b, rho, q1, q2)
            if template is None:
                return np.inf
            if marginal:
                chi2 = likelihood.chi2(tr, template)
                val -= 2*logsumexp(-.5*chi2 + tr["log_weights"])
            else:
                model = np.interp(tr["t"] - (tc-tr["t_pred"]), *template,
                                  left=1., right=1.)
                val += projected_chi2(tr, model)
        return val

    options = dict(xatol=1e-8, fatol=1e-6)
    const = minimize(lambda x: objective([*x, 0.], False), base[:2],
                     method="Nelder-Mead", options=options)
    linear = minimize(lambda x: objective(x, False), [*const.x, 0.],
                      method="Nelder-Mead", options=options)
    fit = minimize(objective, linear.x, method="Nelder-Mead", options=options)
    if not (const.success and linear.success and fit.success):
        raise RuntimeError("Preliminary d-shape fit failed")
    log(f"Initial d-only timing-marginalized fit: {fit.x}")
    return fit.x


def fit_joint(likelihood, theta0):
    start, history = time.perf_counter(), []

    def fun(x):
        return likelihood.objective(theta0 + SCALE*x)

    def callback(x):
        theta = theta0 + SCALE*x
        history.append(theta.copy())
        if len(history) % 5 == 0:
            log(f"Iteration {len(history):4d} | {time.perf_counter()-start:7.1f}s "
                f"| lnrho={theta[0]:.5f} | q1={theta[1]:.4f} "
                f"| q2={theta[2]:.4f} | bdot={theta[-1]:.6f}")

    fit = minimize(fun, np.zeros(10), method="L-BFGS-B",
                   bounds=(BOUNDS-theta0[:, None])/SCALE[:, None],
                   options=dict(ftol=1e-12, gtol=1e-5, eps=1e-4, maxiter=1000),
                   callback=callback)
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Joint optimization failed: {fit.message}")
    theta = theta0 + SCALE*fit.x
    log(str(fit.message))
    return theta, np.asarray(history), float(fit.fun)


def finite_difference_hessian(fun, x, h):
    x = np.asarray(x, float)
    h = np.broadcast_to(h, x.shape)
    H = np.zeros((x.size, x.size))
    dx = np.diag(h)
    f0 = fun(x)
    for i in range(x.size):
        H[i,i] = (fun(x+dx[i])-2*f0+fun(x-dx[i]))/h[i]**2
        for j in range(i):
            H[i,j] = H[j,i] = (
                fun(x+dx[i]+dx[j])-fun(x+dx[i]-dx[j])
                -fun(x-dx[i]+dx[j])+fun(x-dx[i]-dx[j]))/(4*h[i]*h[j])
    return H


def checked_covariance(C, name):
    """Check positive definiteness in correlation units (mixed parameter units)."""
    if not np.all(np.isfinite(C)) or not np.allclose(C, C.T, rtol=1e-10, atol=1e-15):
        raise ValueError(f"{name} is not finite and symmetric")
    if np.any(np.diag(C) <= 0):
        raise ValueError(f"{name} has nonpositive variances")
    np.linalg.cholesky(correlation(C))
    return C


def correlation(C):
    s = np.sqrt(np.diag(C))
    return C/np.outer(s, s)


def shape_covariance(likelihood, theta, h=H_STEP):
    log(f"Computing joint Hessian (scaled step {h:g})...")
    H = finite_difference_hessian(lambda x: likelihood.objective(theta + SCALE*x),
                                  np.zeros(10), h)
    if not np.all(np.isfinite(H)):
        raise RuntimeError("Nonfinite Hessian; check proximity to parameter boundaries")
    eigen = np.linalg.eigvalsh(H)
    log(f"Hessian eigenvalues: {eigen}")
    if eigen.min() <= 0:
        raise RuntimeError("Hessian is not positive definite")
    cov = 2*np.linalg.inv(H)*np.outer(SCALE, SCALE)
    return H, checked_covariance(cov, "Hessian covariance")


def summary_moments(tr, chi2):
    offsets = tr["offsets"]
    logp = -.5*chi2 + tr["log_weights"]
    p = np.exp(logp-logsumexp(logp))
    mean = p @ offsets
    var = p @ (offsets-mean)**2
    edge = p[:5].sum()+p[-5:].sum()
    return mean, var, edge, p


def timing_summary(likelihood, theta):
    rows, dchi2 = [], []
    for planet, tr, chi2, b in likelihood.grids(theta, TIMING_PLANETS):
        mean, var, edge, p = summary_moments(tr, chi2)
        offsets = tr["offsets"]
        i = chi2.argmin()
        lo, med, hi = np.interp([.158655, .5, .841345], np.cumsum(p)-.5*p, offsets)
        tc = tr["t_pred"]
        boundary = i in (0, len(p)-1)
        manual = (planet, tr["epoch"]) in MANUAL_EXCLUSIONS
        flagged = manual or boundary or edge > EDGE_THRESHOLD
        # This is a coverage diagnostic, not an additional hard cut. A transit
        # can pass the full-window criterion while missing ingress or egress.
        nominal_duration = EPHEMERIDES[planet]["duration"]
        rel = tr["t"] - offsets[i]
        core = np.abs(rel) < nominal_duration/2
        core_coverage = np.count_nonzero(core) / (nominal_duration/EXPTIME)
        rows.append(dict(planet=planet, epoch=tr["epoch"], sector=tr["sector"],
                         ndata=tr["t"].size, nominal_core_coverage=core_coverage,
                         t_pred=tc, tc_ml=tc+offsets[i],
                         tc_conditional_mean=tc+mean, tc_conditional_err=np.sqrt(var),
                         tc_conditional_median=tc+med, tc_conditional_lo=tc+lo,
                         tc_conditional_hi=tc+hi, b_at_map=b, edge_prob=edge,
                         at_boundary=boundary, manually_excluded=manual, flagged=flagged))
        dchi2.append(chi2-chi2.min())
    return rows, np.array(dchi2)


def mc_propagation(likelihood, theta, cov, nsamples, seed):
    rng = np.random.default_rng(seed)
    means, variances, edges, accepted = [], [], [], []
    for i, draw in enumerate(rng.multivariate_normal(theta, cov, size=nsamples)):
        if likelihood.valid_shape(draw):
            try:
                samples = [summary_moments(tr, chi2)[:3]
                           for _, tr, chi2, _ in likelihood.grids(draw, TIMING_PLANETS)]
            except ValueError:
                pass
            else:
                m, v, e = np.asarray(samples).T
                if np.all(np.isfinite([m, v, e])):
                    means.append(m)
                    variances.append(v)
                    edges.append(e)
                    accepted.append(draw)
        if (i+1) % 100 == 0 or i+1 == nsamples:
            log(f"MC {i+1}/{nsamples}; accepted {len(accepted)}")
    if len(accepted) < 20:
        raise RuntimeError("Too few valid Gaussian shape draws for covariance")
    if len(accepted) < .8*nsamples:
        warnings.warn("Low shape-draw acceptance; Gaussian approximation may be poor")
    return dict(timing_means=np.array(means), timing_variances=np.array(variances),
                timing_edge_probs=np.array(edges), accepted_theta=np.array(accepted))


def joint_cov(means, variances, theta):
    C = np.cov(np.column_stack([means, theta]), rowvar=False)
    nt = means.shape[1]
    C[:nt, :nt] += np.diag(variances.mean(axis=0))
    return C


def export_products(outdir, likelihood, theta, cov, H, t_ref, mc, manifest,
                    fit_history, objective, nsamples, seed):
    rows, dchi2 = timing_summary(likelihood, theta)
    planets = np.array([r["planet"] for r in rows])
    epochs = np.array([r["epoch"] for r in rows])
    t_pred = np.array([r["t_pred"] for r in rows])
    good = ~np.array([r["flagged"] for r in rows], bool)
    means, variances = mc["timing_means"], mc["timing_variances"]
    draws = mc["accepted_theta"]
    nt = len(rows)
    if means.shape != variances.shape or means.shape[1] != nt:
        raise ValueError("Monte Carlo timing order/shape mismatch")
    if np.any(variances < 0):
        raise ValueError("Negative conditional timing variance")
    C = checked_covariance(joint_cov(means, variances, draws), "Full covariance")
    mean_tc = t_pred + means.mean(axis=0)
    z = np.r_[mean_tc, draws.mean(axis=0)]
    sigma_total = np.sqrt(np.diag(C)[:nt])
    sig_cond = np.sqrt(variances.mean(axis=0))
    sig_shape = means.std(axis=0, ddof=1)
    assert np.allclose(sigma_total**2, sig_cond**2 + sig_shape**2)
    inds = np.r_[np.flatnonzero(good), nt+SHAPE_INDICES]
    cov_dyn = checked_covariance(C[np.ix_(inds, inds)], "Dynamical covariance")
    for i, row in enumerate(rows):
        row.update(tc_mean=mean_tc[i], tc_err=sigma_total[i],
                   oc_min=(mean_tc[i]-t_pred[i])*1440,
                   oc_err_min=sigma_total[i]*1440,
                   mean_edge_prob_mc=mc["timing_edge_probs"][:, i].mean())
        if row["flagged"]:
            log(f"Flagged {row['planet']}/{row['epoch']}: edge={row['edge_prob']:.4g}, "
                f"manual={row['manually_excluded']}")
    with (outdir/"transit_times.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Portable likelihood grids at best-fitting shape, including flagged epochs.
    offsets, lw = quadrature()
    save_npz(outdir/"transit_timing_likelihoods.npz", planets=planets, epochs=epochs,
             t_pred=t_pred, offsets=offsets, log_weights=lw, delta_chi2=dchi2,
             flagged=~good, theta=theta, names=NAMES, t_ref=t_ref,
             timing_unit="day", time_system="BTJD")
    save_npz(outdir/"transit_shape_constraints.npz", names=NAMES, theta=theta,
             cov=cov, t_ref=t_ref, theta_mean_mc=draws.mean(axis=0),
             cov_mc=C[nt:, nt:], hessian_scaled=H, scale=SCALE,
             objective=objective, history=fit_history,
             bdot_unit="yr^-1", time_system="BTJD")
    save_npz(outdir/"photometric_dynamical_constraints.npz",
             z=z[inds], cov=cov_dyn, planets=planets[good], epochs=epochs[good],
             t_pred=t_pred[good], ntransits=good.sum(), shape_names=NAMES[SHAPE_INDICES],
             t_ref=t_ref, theta_joint=theta, cov_joint=cov, names_joint=NAMES,
             nsamples=len(draws), requested_nsamples=nsamples, seed=seed,
             timing_unit="day", time_system="BTJD", bdot_unit="yr^-1")
    save_npz(outdir/"full_joint_constraints.npz", z=z, cov=C, planets=planets,
             epochs=epochs, t_pred=t_pred, ntransits=nt, shape_names=NAMES,
             good=good, t_ref=t_ref, timing_unit="day", time_system="BTJD",
             bdot_unit="yr^-1")
    n = len(draws)//2
    C1 = joint_cov(means[:n], variances[:n], draws[:n])
    C2 = joint_cov(means[n:], variances[n:], draws[n:])
    diff = correlation(C1)[:nt, nt:] - correlation(C2)[:nt, nt:]
    report = dict(manifest=manifest, objective=float(objective), t_ref=float(t_ref),
                  ntransits=int(nt), ntransits_exported=int(good.sum()),
                  requested_samples=nsamples, accepted_samples=len(draws), seed=seed,
                  shape_names=NAMES.tolist(), theta=theta.tolist(),
                  hessian_sigma=np.sqrt(np.diag(cov)).tolist(),
                  mc_mean=draws.mean(axis=0).tolist(),
                  mc_sigma=np.sqrt(np.diag(C)[nt:]).tolist(),
                  split_cross_corr_rms=float(np.sqrt(np.mean(diff**2))),
                  split_cross_corr_max=float(np.max(np.abs(diff))),
                  flags=[dict(planet=r["planet"], epoch=r["epoch"])
                         for r in rows if r["flagged"]])
    log(f"Split-MC cross-correlation RMS/max: {report['split_cross_corr_rms']:.5g} / "
        f"{report['split_cross_corr_max']:.5g}")
    for p in TIMING_PLANETS:
        mask = planets == p
        log(f"{p}: median conditional/shape timing sigma [min] = "
            f"{np.median(sig_cond[mask])*1440:.4f} / {np.median(sig_shape[mask])*1440:.4f}")
    log(f"Exported {good.sum()} timings and 4 impact-parameter constraints")
    return rows, C, report


def numerical_checks(likelihood, transits, x_fixed, theta, cov, t_ref, outdir):
    """Compare exact BATMAN and refined grids, and repeat the joint Hessian."""
    base = likelihood.objective(theta)
    exact = likelihood.objective(theta, exact=True)
    H_half, cov_half = shape_covariance(likelihood, theta, H_STEP/2)
    fine_template = TransitLikelihood(transits, x_fixed, TEMPLATE_STEP_SEC/2)
    fine = fine_template.objective(theta)
    # Repeat timing quadrature independently of the template spacing.
    prepare_grids(transits, t_ref, OFFSET_STEP_MIN/2)
    try:
        fine_time = likelihood.objective(theta)
    finally:
        prepare_grids(transits, t_ref)
    sigma_ratio = np.sqrt(np.diag(cov_half)/np.diag(cov))
    result = dict(base=float(base), exact_minus_base=float(exact-base),
                  finer_template_minus_base=float(fine-base),
                  finer_timing_grid_minus_base=float(fine_time-base),
                  half_step_sigma_ratio=sigma_ratio.tolist(),
                  max_half_step_correlation_difference=float(np.max(
                      np.abs(correlation(cov_half)-correlation(cov)))))
    save_npz(outdir/"numerical_checks.npz", H_half=H_half, cov_half=cov_half,
             names=NAMES, **result)
    log(f"Numerical checks: {result}")
    if (max(abs(exact-base), abs(fine-base), abs(fine_time-base)) > 0.1
            or np.max(np.abs(sigma_ratio-1)) > .05):
        warnings.warn("Numerical validation differences warrant inspection")
    return result


def make_plots(outdir, rows, C, theta, cov, t_ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
    for a, p in zip(ax, TIMING_PLANETS):
        for flag, marker, color in [(False, ".", "k"), (True, "x", "tab:red")]:
            r = [r for r in rows if r["planet"] == p and r["flagged"] == flag]
            if r:
                a.errorbar([v["t_pred"] for v in r], [v["oc_min"] for v in r],
                           yerr=[v["oc_err_min"] for v in r], fmt=marker, color=color,
                           ms=4, lw=.8)
        a.axhline(0, color=".5", lw=.8)
        a.set_ylabel(f"{p}: O-C [min]")
    ax[-1].set_xlabel("BTJD")
    fig.savefig(outdir/"transit_times.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    im = ax.imshow(correlation(cov), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.savefig(outdir/"shape_correlations.pdf")
    plt.close(fig)
    nt = len(rows)
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    im = ax.imshow(correlation(C)[:nt, nt+SHAPE_INDICES].T, cmap="RdBu_r",
                   aspect="auto", vmin=-.2, vmax=.2)
    ax.set_yticks(range(4), NAMES[SHAPE_INDICES])
    ax.set_xlabel("Transit index (c, then d)")
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.savefig(outdir/"timing_impact_parameter_correlations.pdf")
    plt.close(fig)
    t = np.array([r["t_pred"] for r in rows if r["planet"] == "d"])
    grid = np.linspace(t.min(), t.max(), 500)
    X = np.column_stack([np.ones(grid.size), (grid-t_ref)/365.25])
    b = X@theta[[8,9]]
    err = np.sqrt(np.einsum("ij,jk,ik->i", X, cov[np.ix_([8,9],[8,9])], X))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(grid, b, color="k")
    ax.fill_between(grid, b-err, b+err, alpha=.3)
    ax.set(xlabel="BTJD", ylabel="Planet d impact parameter")
    fig.savefig(outdir/"impact_parameter_trend.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datadir", type=Path,
                        default=PROJECT_DIR/"03_data/lightcurves/detrended")
    parser.add_argument("--outdir", type=Path,
                        help="Default: PROJECT/03_data/transit_fits (or transit_fits_disjoint)")
    parser.add_argument("--nsamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--disjoint-windows", action="store_true",
                        help="Assign shared photometric points to only the closest accepted transit")
    parser.add_argument("--validate-numerics", action="store_true",
                        help="Repeat Hessian at half step and compare exact/finer-grid objective")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.nsamples < 20:
        parser.error("--nsamples must be at least 20")
    import batman
    import scipy
    out = args.outdir or PROJECT_DIR/"03_data"/(
        "transit_fits_disjoint" if args.disjoint_windows else "transit_fits")
    out.mkdir(parents=True, exist_ok=True)
    photo, paths = load_photometry(args.datadir)
    manifest = dict(input_files=[dict(name=p.name, sha256=sha256(p)) for p in paths],
                    script_sha256=sha256(__file__), numpy=np.__version__,
                    scipy=scipy.__version__, batman=getattr(batman, "__version__", "unknown"),
                    ephemerides=EPHEMERIDES, disjoint_windows=args.disjoint_windows,
                    exptime_days=EXPTIME, window_days=WINDOW,
                    min_coverage=MIN_COVERAGE, baseline_window_days=BASELINE_WINDOW,
                    min_baseline=MIN_BASELINE, supersample=SUPERSAMPLE,
                    timing_halfwidth_min=MAX_OFFSET_MIN, timing_step_min=OFFSET_STEP_MIN,
                    template_step_sec=TEMPLATE_STEP_SEC,
                    template_halfwidth_min=TEMPLATE_HALF_WIDTH_MIN,
                    lnrho_prior=[RHO_PRIOR, RHO_PRIOR_SIGMA], fixed_ld=FIXED_LD,
                    bounds=BOUNDS.tolist(), scale=SCALE.tolist(), hessian_step=H_STEP,
                    edge_threshold=EDGE_THRESHOLD, manual_exclusions=sorted(MANUAL_EXCLUSIONS))
    key = signature(manifest)
    fit_path = out/"fit_checkpoint.npz"
    hess_path = out/"hessian_checkpoint.npz"
    mc_path = out/"monte_carlo_checkpoint.npz"
    fit = get_cache(fit_path, key, args.force_recompute)
    if fit is None:
        x_fixed = folded_initial_fit(photo)
    else:
        x_fixed = fit["x_fixed"]
    transits, overlap = extract_transits(photo, x_fixed, args.disjoint_windows)
    if fit is None:
        empirical = preliminary_d_times(transits, x_fixed)
        t_ref = float(empirical[:, 1].mean())
    else:
        t_ref = float(fit["t_ref"])
    log(f"Impact-parameter reference epoch: {t_ref:.7f} BTJD")
    prepare_grids(transits, t_ref)
    likelihood = TransitLikelihood(transits, x_fixed)
    if fit is None:
        d_init = preliminary_d_shape(likelihood, x_fixed, empirical, t_ref)
        rho, q1, q2, s = unpack_initial(x_fixed)
        theta0 = np.array([np.log(rho), q1, q2, s["b"]["rp"], s["b"]["b"],
                           s["c"]["rp"], s["c"]["b"], *d_init])
        theta, history, objective = fit_joint(likelihood, theta0)
        fit = dict(key=key, x_fixed=x_fixed, empirical_d_times=empirical,
                   t_ref=t_ref, theta=theta, history=history, objective=objective,
                   theta0=theta0)
        save_npz(fit_path, **fit)
    theta, history, objective = fit["theta"], fit["history"], float(fit["objective"])
    actual = likelihood.objective(theta)
    if not np.isclose(actual, objective, rtol=0, atol=1e-5):
        raise RuntimeError("Cached fit does not reproduce its objective")
    hess = get_cache(hess_path, key, args.force_recompute)
    if hess is None:
        H, cov = shape_covariance(likelihood, theta)
        hess = dict(key=key, H=H, cov=cov)
        save_npz(hess_path, **hess)
    H, cov = hess["H"], checked_covariance(hess["cov"], "Cached shape covariance")
    for name, value, err in zip(NAMES, theta, np.sqrt(np.diag(cov))):
        log(f"{name:8s} = {value:.7f} +/- {err:.7f}")
    log(f"Nominal TDV significance: {theta[-1]/np.sqrt(cov[-1,-1]):.3f}")
    if args.validate_numerics:
        numeric = numerical_checks(likelihood, transits, x_fixed, theta, cov, t_ref, out)
    else:
        numeric = None
    mc_key = signature(dict(fit_key=key, nsamples=args.nsamples, seed=args.seed))
    mc = get_cache(mc_path, mc_key, args.force_recompute)
    if mc is None:
        mc = mc_propagation(likelihood, theta, cov, args.nsamples, args.seed)
        save_npz(mc_path, key=mc_key, **mc)
    manifest["window_overlap"] = overlap
    rows, C, report = export_products(out, likelihood, theta, cov, H, t_ref, mc,
                                      manifest, history, objective, args.nsamples, args.seed)
    report["numerical_checks"] = numeric
    (out/"fit_diagnostics.json").write_text(json.dumps(report, indent=2)+"\n")
    if args.plots:
        make_plots(out, rows, C, theta, cov, t_ref)
    log(f"Finished: {out.resolve()}")


if __name__ == "__main__":
    main()
