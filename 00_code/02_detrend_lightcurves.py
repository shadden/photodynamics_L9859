#!/usr/bin/env python3
"""Detrend L 98-59 TESS photometry and correct eclipsing-binary contamination.
Run with --help for options. Times are BTJD (days), fluxes are normalized.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.ndimage import uniform_filter1d
from scipy.stats import median_abs_deviation
from celerite2 import GaussianProcess, terms
from astropy.timeseries import BoxLeastSquares

# Taken from Cadieux+2025
ephemerides = {
    "b": dict(P=2.2531140, t0=1366.1706, duration=1.01 / 24),
    "c": dict(P=3.6906764, t0=1367.2730, duration=1.28 / 24),
    "d": dict(P=7.4507290, t0=1362.7400, duration=0.84 / 24),
}


def fold_time(t, P, t0):
    return (t - t0 + P/2) % P - P/2


def get_transit_masks(t,padding = 1.0):
    return {
        planet: np.abs(fold_time(t, pars["P"], pars["t0"]))
                < (1 + padding) * pars["duration"] / 2
        for planet, pars in ephemerides.items()
    }



def rolling_mean(t, flux, mask, window=11, gap_factor=20):

    dt = np.median(np.diff(t))

    # Identify gaps in the time series
    breaks = np.where(np.diff(t) > gap_factor * dt)[0] + 1
    segments = np.split(np.arange(t.size), breaks)

    smooth = np.full(t.size, np.nan)

    for idx in segments:
        f = flux[idx]
        m = mask[idx]

        numerator = uniform_filter1d(
            np.where(m, f, 0.0),
            size=window,
            mode="constant"
        )

        denominator = uniform_filter1d(
            m.astype(float),
            size=window,
            mode="constant"
        )

        smooth[idx] = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 0
        )

    return smooth
    
def identify_bad_fluxes(
    t, flux, out_of_transit,
    window=11,
    gap_factor = 20,
    outlier_threshold=3.5,
    flare_threshold=5.0
):
    valid = np.isfinite(flux)
    mask = out_of_transit & valid

    smooth = rolling_mean(t,flux, mask, window=window, gap_factor=gap_factor)

    residual = flux - smooth

    # Outlier rejection
    residual_mad = median_abs_deviation(
        residual[mask],
        nan_policy="omit"
    )

    outliers = mask & ( np.abs(residual) > outlier_threshold * residual_mad)

    # Recompute smooth curve after removing outliers
    mask = mask & ~outliers
    smooth = rolling_mean(t, flux, mask, window=window, gap_factor=gap_factor)

    # Flare rejection
    median_flux = np.median(flux[mask])

    smooth_mad = median_abs_deviation(
        smooth[mask],
        nan_policy="omit"
    )

    flares = (smooth - median_flux > flare_threshold * smooth_mad)

    return outliers, flares, smooth


def build_gp(log_params, t, flux_err):
    f0, sigma, rho, jitter = np.exp(log_params)
    Q = 1/np.sqrt(2)
    kernel = terms.SHOTerm(
        sigma=sigma,
        rho = rho,
        Q=Q
    )

    gp = GaussianProcess(kernel, mean=f0)

    gp.compute(
        t,
        diag=flux_err**2 + jitter**2
    )

    return gp
bounds = np.log([
    [0.5, 1.5],     # Mean flux
    [1e-6, 1.0],    # GP amplitude
    [0.2, 20.0],    # Timescale (days)
    [1e-6, 1.0],    # Jitter
])


def neg_loglike(log_params, t, flux, flux_err):
    #try:
    gp = build_gp(log_params, t, flux_err)
    ll = gp.log_likelihood(flux)

    return -ll if np.isfinite(ll) else np.inf

    # except (ValueError, np.linalg.LinAlgError):
    #     return np.inf



def predict_gp(gp, f_train, t, batch_size=256):
    mean = np.empty(t.size)
    var = np.empty(t.size)
    for start in range(0, t.size, batch_size):
        sl = slice(start, start + batch_size)
        mean[sl], var[sl] = gp.predict(f_train, t=t[sl], return_var=True)
    return mean, var

def detrend_sector(
    t, flux, flux_err, out_of_transit,
    eb_model=None,
    in_eclipse=None,
    compute_variance=False
):    
    t = np.asarray(t)
    flux = np.asarray(flux).copy()
    flux_err = np.asarray(flux_err).copy()

    if eb_model is None:
        eb_model = np.zeros_like(flux)

    if in_eclipse is None:
        in_eclipse = np.zeros(t.size, dtype=bool)

    # Correct additive EB contamination
    flux = flux - eb_model

    valid = (
        np.isfinite(t)
        & np.isfinite(flux)
        & np.isfinite(flux_err)
        & (flux_err > 0)
    )

    baseline_mask = valid & out_of_transit & ~in_eclipse

    # Outlier and flare rejection
    outliers, flares, smooth = identify_bad_fluxes(
        t, flux, baseline_mask
    )

    clean = valid & ~(outliers | flares)
    mask = clean & baseline_mask

    # Normalize after clipping
    norm = np.median(flux[mask])
    flux /= norm
    flux_err /= norm

    t_train = t[mask]
    f_train = flux[mask]
    err_train = flux_err[mask]

    # Optimize GP hyperparameters
    x0 = np.log([
        np.median(f_train),
        1e-3,
        0.6,
        1e-4
    ])

    result = minimize(
        neg_loglike,
        x0,
        args=(t_train, f_train, err_train),
        method="L-BFGS-B",
        bounds=bounds
    )

    if not result.success:
        raise RuntimeError(result.message)

    gp = build_gp(result.x, t_train, err_train)

    f0, sigma, rho, jitter = np.exp(result.x)
    if compute_variance:
        trend, trend_var = predict_gp(
            gp, f_train, t, batch_size=256
        )
    else:
        trend = gp.predict(f_train, t=t)
        trend_var = np.full_like(trend, np.nan)

    r = f_train - f0
    chi2 = r @ gp.apply_inverse(r)

    return dict(
        time=t,
        flux=flux / trend,
        flux_err=flux_err / trend,
        flux_err_with_jitter=np.hypot(
            flux_err, jitter
        ) / trend,
        gp_mean=trend,
        gp_var=trend_var,
        gp_params=np.exp(result.x),
        reduced_chi2=chi2 / (t_train.size - 4),
        normalization=norm,
        outliers=outliers,
        flares=flares,
        clean=clean,
        gp_training_mask=mask,
        out_of_transit=out_of_transit,
        in_eclipse=in_eclipse,
        eb_model=eb_model
    )

def trapezoid(dt, duration, ingress):
    """
    Unit-depth eclipse profile.

    duration : total first-to-fourth contact duration
    ingress  : first-to-second contact duration
    """
    return np.clip(
        (duration / 2 - np.abs(dt)) / ingress,
        0, 1
    )

def eb_profile(t, P, t0, dur1, frac1, dur2, frac2, ratio):

    dt1 = fold_time(t, P, t0)
    dt2 = fold_time(t, P, t0 + P/2)

    ingress1 = frac1 * dur1
    ingress2 = frac2 * dur2

    primary = trapezoid(dt1, dur1, ingress1)
    secondary = trapezoid(dt2, dur2, ingress2)

    return primary + ratio * secondary
    
def fit_eb_amplitude(profile, flux, flux_err):

    X = np.column_stack([
        np.ones(profile.size),
        -profile
    ])

    coeffs = np.linalg.lstsq(
        X / flux_err[:, None],
        flux / flux_err,
        rcond=None
    )[0]

    baseline, amplitude = coeffs

    model = baseline - amplitude * profile

    return baseline, amplitude, model

def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def save_npz(path, **data):
    # Atomic replacement prevents interrupted writes from corrupting a cache.
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def process_sectors(photometry, directory, force=False, params=None,
                    amplitudes=None, compute_variance=False):
    directory.mkdir(parents=True, exist_ok=True)
    results = {}
    for sector, data in sorted(photometry.items()):
        path = directory / f"sector_{sector:03d}.npz"
        t, flux, err = (data[k] for k in ("time", "flux", "flux_err"))
        model = None if params is None else -amplitudes[sector] * eb_profile(t, *params)
        res = None
        if path.exists() and not force:
            cached = load_npz(path)
            if (np.array_equal(cached["time"], t)
                and (model is None or np.array_equal(cached.get("eb_model"), model))
                and (not compute_variance or np.all(np.isfinite(cached["gp_var"])))):
                res = cached
        status = "loaded"
        if res is None:
            print(f"Processing sector {sector:03d} in {directory.name}", flush=True)
            masks = get_transit_masks(t)
            oot = ~np.logical_or.reduce(list(masks.values()))
            res = detrend_sector(t, flux, err, oot, eb_model=model,
                                 compute_variance=compute_variance)
            res.update(sector=sector, exptime=data["exptime"],
                       flux_raw=flux, flux_err_raw=err)
            if params is not None:
                res.update(eb_params=np.asarray(params), eb_amplitude=amplitudes[sector])
            save_npz(path, **res)
            status = "computed"
        results[sector] = res
        f0, sigma, rho, jitter = res["gp_params"]
        print(f"Sector {sector:03d}: sigma={sigma*1e6:.1f} ppm, "
              f"rho={rho:.3f} d, jitter={jitter*1e6:.1f} ppm, "
              f"chi2={res['reduced_chi2']:.3f}, "
              f"rejected={(~res['clean']).mean()*100:.2f}% [{status}]", flush=True)
    return results


def combine(results):
    arrays = []
    for sector, data in sorted(results.items()):
        mask = data["clean"] & data["out_of_transit"]
        arrays.append((data["time"][mask], data["flux"][mask],
                       data["flux_err"][mask], np.full(mask.sum(), sector)))
    t, f, err, sectors = map(np.concatenate, zip(*arrays))
    idx = np.argsort(t)
    return t[idx], f[idx], err[idx], sectors[idx]


def save_plot(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_folded(results, params, path):
    t, f, err, _ = combine(results)
    P, t0 = params[:2]
    dt = fold_time(t, P, t0)
    edges = np.linspace(-P/2, P/2, 301)
    centers = (edges[1:] + edges[:-1])/2
    w = 1/err**2
    W = np.histogram(dt, bins=edges, weights=w)[0]
    F = np.histogram(dt, bins=edges, weights=w*f)[0]
    good = W > 0
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    for ax in axes:
        ax.errorbar(centers[good]*24, (F[good]/W[good]-1)*1e6,
                    yerr=1e6/np.sqrt(W[good]), fmt=".", color="k", lw=.8)
        ax.axhline(0, color=".5", ls="--")
        ax.set(xlabel="Time from eclipse [hours]", ylabel="Relative flux [ppm]")
    axes[0].set_xlim(-P*12, P*12)
    axes[1].set_xlim(-3, 3)
    save_plot(fig, path)


def fit_amplitudes(results, params):
    amplitudes = {}
    for sector, data in sorted(results.items()):
        mask = data["clean"] & data["out_of_transit"]
        profile = eb_profile(data["time"][mask], *params)
        _, amplitude, _ = fit_eb_amplitude(profile, data["flux"][mask], data["flux_err"][mask])
        amplitudes[sector] = amplitude
    return amplitudes


def fit_eb(results, diagnostics):
    t_all, f_all, err_all, sector_all = combine(results)
    P_eb_approx = 1.0492
    duration_eb_approx = 1.6 / 24

    bls = BoxLeastSquares(t_all, f_all, dy=err_all)

    trial_periods = np.linspace(
        P_eb_approx - 0.001,
        P_eb_approx + 0.001,
        2001
    )

    bls_result = bls.power(
        trial_periods,
        duration_eb_approx
    )

    i_best = np.argmax(bls_result.power)

    P_eb = bls_result.period[i_best]
    t0_eb = bls_result.transit_time[i_best]

    print(f"EB period: {P_eb:.8f} days")
    print(f"EB epoch: {t0_eb:.6f} BTJD")
    print(f"EB depth: {bls_result.depth[i_best]*1e6:.1f} ppm")

    fig, ax = plt.subplots(figsize=(9, 3))

    ax.plot(bls_result.period, bls_result.power)
    ax.axvline(P_eb, color="tab:red", ls="--")

    ax.set_xlabel("Period [days]")
    ax.set_ylabel("BLS power")
    fig.tight_layout()
    save_plot(fig, diagnostics / "eb_bls.png")
    eb_data = {}

    for sector in np.unique(sector_all):

        mask = sector_all == sector

        eb_data[sector] = (
            t_all[mask],
            f_all[mask],
            err_all[mask]
        )
    def eb_chi2(params):

        chi2 = 0.

        for t, flux, err in eb_data.values():

            profile = eb_profile(t, *params)

            baseline, amplitude, model = fit_eb_amplitude(
                profile, flux, err
            )

            chi2 += np.sum(((flux - model) / err)**2)

        return chi2
    def unpack_eb_params(x):

        dP, dt0, dur1, frac1, dur2, frac2, ratio = x

        return (
            P_eb + dP / 86400,
            t0_eb + dt0 / 86400,
            dur1 / 24,
            frac1,
            dur2 / 24,
            frac2,
            ratio
        )


    def objective(x):
        return eb_chi2(unpack_eb_params(x))
    
    x0 = [
        0.,      # Period offset (seconds)
        0.,      # Epoch offset (seconds)
        2.0,     # Primary duration (hours)
        0.30,    # Primary ingress fraction
        1.6,     # Secondary duration (hours)
        0.30,    # Secondary ingress fraction
        0.35     # Secondary / primary depth
    ]

    eb_bounds = [
        (-2, 2),
        (-1800, 1800),
        (1.0, 3.0),
        (0.02, 0.5),
        (0.5, 3.0),
        (0.02, 0.5),
        (0., 1.)
    ]

    eb_result = minimize(
        objective,
        x0,
        bounds=eb_bounds,
        method="L-BFGS-B"
    )

    eb_params = unpack_eb_params(eb_result.x)

    print(eb_result.message)
    print("Period:", eb_params[0])
    print("Epoch:", eb_params[1])
    print("Primary duration (hours):", eb_params[2]*24)
    print("Secondary duration (hours):", eb_params[4]*24)
    print("Depth ratio:", eb_params[6])
    if not eb_result.success:
        raise RuntimeError(f"EB fit failed: {eb_result.message}")
    return np.asarray(eb_params), fit_amplitudes(results, eb_params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path,
                        default=Path(__file__).resolve().parent / "../03_data/lightcurves/processed",
                        help="Directory containing processed sector_*.npz files")
    parser.add_argument("--force-recompute", action="store_true",
                        help="Ignore all cached results and refit from scratch")
    parser.add_argument("--compute-variance", action="store_true",
                        help="Compute final GP predictive variances in batches (slow)")
    args = parser.parse_args()
    datadir = args.datadir.resolve()
    root = datadir.parent
    diagnostics = root / "detrending_diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)

    photometry = {}
    for path in sorted(datadir.glob("sector_*.npz")):
        data = load_npz(path)
        photometry[int(data["sector"])] = data
    if not photometry:
        parser.error(f"No sector files found in {datadir}")
        
    preliminary = process_sectors(photometry, root / "detrended_preliminary", args.force_recompute)
    # Refit the shared EB model from the preliminary data on each invocation.
    params, amplitudes = fit_eb(preliminary, diagnostics)
    plot_folded(preliminary, params, diagnostics / "eb_preliminary.png")
    first = process_sectors(photometry, root / "detrended_eb_first_pass",
                            args.force_recompute, params, amplitudes)
    plot_folded(first, params, diagnostics / "eb_first_pass.png")
    residuals = fit_amplitudes(first, params)
    sectors = sorted(amplitudes)
    A = np.array([amplitudes[s] for s in sectors])
    dA = np.array([residuals[s] for s in sectors])
    alpha = np.dot(A, dA)/np.dot(A, A)
    if not np.isfinite(alpha):
        raise RuntimeError("Nonfinite EB amplitude correction")
    print(f"Fractional amplitude correction: {alpha:.6f}", flush=True)
    updated = {s: (1+alpha)*amplitudes[s] for s in sectors}
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(A*1e6, dA*1e6, "ko")
    xx = np.linspace(0, 1.1*A.max(), 100)
    ax.plot(xx*1e6, alpha*xx*1e6, color="tab:red", label=f"alpha={alpha:.3f}")
    ax.set(xlabel="Original amplitude [ppm]", ylabel="Residual amplitude [ppm]")
    ax.legend(frameon=False)
    save_plot(fig, diagnostics / "eb_amplitude_correction.png")
    final = process_sectors(photometry, root / "detrended", args.force_recompute,
                            params, updated, args.compute_variance)
    plot_folded(final, params, diagnostics / "eb_final.png")
    save_npz(diagnostics / "eb_fit.npz", sectors=np.array(sectors), eb_params=params,
             amplitudes=A, residual_amplitudes=dA, alpha=alpha,
             updated_amplitudes=np.array([updated[s] for s in sectors]))
    print(f"Final photometry: {root / 'detrended'}")


if __name__ == "__main__":
    main()
