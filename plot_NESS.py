"""Plot stationary F, inverse-mobility, or inverse-temperature trajectories.

Examples
--------
python plot_NESS.py --channel inv_mu --widths 0.05 0.5 1.0
python plot_NESS.py --channels F inv_mu inv_T --allow-missing
python plot_NESS.py --channel inv_mu --fit-all
python plot_NESS.py --channel inv_T --fixed-entropy

The original panel sizes, fonts, colors, markers, and PDF/SVG outputs are
retained. For h=1 the original connected-point style is retained; --fit-all
also draws the affine guide and its annotation at that width. All valid
scan points are used, including the old F, h=1, lambda=-150 point.

The displayed R^2 is 1-SSE/SST for the line actually drawn. The Deming fit
is a descriptive guide using the mean error-variance ratio; it is not a
statistical hypothesis test and does not model correlations of paired
observables. With inverse-temperature perturbations, sigma_B uses the
actual T_lambda. Its current weight changes with lambda. The optional
sigma_B_fixed panel uses the fixed reference weight F_0/T_0 instead.
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np


SINGLE_COLUMN_WIDTH_IN = 1.95
FIG_HEIGHT_IN = 1.55
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
FIGURES_DIR = os.path.join(SCRIPT_DIR, "figures")
CHANNELS = ("F", "inv_mu", "inv_T")
OBS_KEYS = (
    "occ_A", "occ_B", "occ_C", "rho_A", "rho_B", "power_B",
    "omega", "total_power", "sigma_B",
)
DEFAULT_OBS_INDEX = {key: i for i, key in enumerate(OBS_KEYS)}
LAMBDA_LABELS = {
    "F": r"torque strength $\lambda$",
    "inv_mu": r"$\lambda_{\mu^{-1}}$",
    "inv_T": r"$\lambda_{T^{-1}}$",
}
OBSERVABLE_STYLES = (
    ("occ_A", r"$\tau_{A,\rm ss}$", "o", "-", "blue"),
    ("occ_B", r"$\tau_{B,\rm ss}$", "s", "--", "orange"),
    ("occ_C", r"$\tau_{C,\rm ss}$", "^", ":", "#B2182B"),
)


def width_to_prefix(width):
    return f"{float(width)}_"


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.size": 9.0, "axes.labelsize": 9.0, "axes.titlesize": 9.0,
        "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    })


def load_results_npz(filename, expected_ndim=2):
    """Read numeric/Unicode NPZ data and reject invalid or incomplete arrays."""
    with np.load(filename, allow_pickle=False) as data:
        keys = [str(k) for k in data["obs_keys"]]
        result = {
            "lambdas": np.asarray(data["lambdas"], dtype=float),
            "values": np.asarray(data["values"], dtype=float),
            "errors": np.asarray(data["errors"], dtype=float),
            "obs_keys": np.asarray(keys),
            "obs_index": {key: i for i, key in enumerate(keys)},
        }
        if "channel" in data:
            result["channel"] = str(data["channel"].item())
        if "laplace_s" in data or "omegas" in data:
            field = "laplace_s" if "laplace_s" in data else "omegas"
            result["omegas"] = np.asarray(data[field], dtype=float)
    values, errors, lambdas = result["values"], result["errors"], result["lambdas"]
    if values.ndim != expected_ndim or errors.shape != values.shape:
        raise ValueError(f"Unexpected values/errors shapes in {filename}.")
    if lambdas.ndim != 1 or values.shape[0] != lambdas.size:
        raise ValueError(f"Inconsistent lambda dimension in {filename}.")
    if values.shape[-1] != len(keys) or len(set(keys)) != len(keys):
        raise ValueError(f"Inconsistent or duplicate observable keys in {filename}.")
    missing = set(OBS_KEYS) - set(keys)
    if missing:
        raise ValueError(f"Missing observables in {filename}: {sorted(missing)}")
    if not all(np.all(np.isfinite(a)) for a in (values, errors, lambdas)):
        raise ValueError(f"Nonfinite data in {filename}; inspect the simulation before plotting.")
    if np.any(errors < 0):
        raise ValueError(f"Negative standard errors in {filename}.")
    return result


def get_obs(results, key):
    i = results.get("obs_index", DEFAULT_OBS_INDEX)[key]
    return results["values"][:, i], results["errors"][:, i]


def fit_line(x, y, xerr=None, yerr=None):
    """Descriptive Deming fit and residual-based R^2, with degenerate guards.

    Return (slope, intercept, unavailable_covariance, R_squared). Error-free x
    uses ordinary least squares. Constant y has a horizontal guide and an
    undefined R^2; constant x has no finite-slope guide. No points are removed.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    covariance = np.full((2, 2), np.nan)
    if x.size < 2 or x.shape != y.shape:
        return np.nan, np.nan, covariance, np.nan
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Cannot fit nonfinite data.")
    xbar, ybar = float(x.mean()), float(y.mean())
    dx, dy = x - xbar, y - ybar
    sxx, syy, sxy = float(np.mean(dx * dx)), float(np.mean(dy * dy)), float(np.mean(dx * dy))
    if sxx == 0:
        return np.nan, np.nan, covariance, np.nan
    if syy == 0:
        return 0.0, ybar, covariance, np.nan
    if xerr is None or yerr is None:
        ratio = 1.0
    else:
        sx2 = float(np.mean(np.asarray(xerr, float) ** 2))
        sy2 = float(np.mean(np.asarray(yerr, float) ** 2))
        if sx2 == 0 and sy2 > 0:
            slope = sxy / sxx
            intercept = ybar - slope * xbar
            r2 = 1.0 - float(np.sum((y - (slope * x + intercept)) ** 2)) / float(np.sum(dy ** 2))
            return slope, intercept, covariance, r2
        ratio = sy2 / sx2 if sx2 > 0 else 1.0
    a = syy - ratio * sxx
    if sxy == 0:
        if a <= 0:
            slope = 0.0
        else:
            return np.nan, np.nan, covariance, np.nan  # Vertical TLS guide.
    elif ratio == 0:
        slope = syy / sxy
    else:
        root = math.hypot(a, 2.0 * math.sqrt(ratio) * sxy)
        # The second branch avoids catastrophic subtraction for negative a.
        slope = (a + root) / (2.0 * sxy) if a >= 0 else (2.0 * ratio * sxy) / (root - a)
    intercept = ybar - slope * xbar
    r2 = 1.0 - float(np.sum((y - (slope * x + intercept)) ** 2)) / float(np.sum(dy ** 2))
    return slope, intercept, covariance, r2


def save_figure_both(fig, filebase):
    fig.savefig(filebase + ".pdf")
    fig.savefig(filebase + ".svg")


def plot_mutual_linearity(results, xkey, ykey, xlabel, ylabel, filebase,
                         panel_label=None, annotate=True, fit=True,
                         connect_points=False):
    set_style()
    x, xerr = get_obs(results, xkey)
    y, yerr = get_obs(results, ykey)
    if x.size == 0:
        raise ValueError("The scan contains no points.")
    slope, intercept, _, r2 = fit_line(x, y, xerr, yerr) if fit else (np.nan, np.nan, None, np.nan)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COLUMN_WIDTH_IN, FIG_HEIGHT_IN),
                           constrained_layout=True)
    if connect_points:
        order = np.argsort(results["lambdas"])
        ax.plot(x[order], y[order], ls="--", lw=1.0, color="0.35", zorder=1)
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", color="black",
                ecolor="0.55", elinewidth=0.75, capsize=2.0, markersize=3,
                markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=0.85, zorder=3)
    if fit and np.isfinite(slope) and np.isfinite(intercept):
        xs = np.linspace(np.min(x), np.max(x), 200)
        ax.plot(xs, slope * xs + intercept, color="#B2182B", lw=1.25, zorder=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", top=True, right=True)
    if panel_label is not None:
        ax.text(0.03, 0.96, panel_label, transform=ax.transAxes, va="top", ha="left")
    if annotate and fit and np.isfinite(r2) and np.isfinite(slope):
        label = rf"$R^2={r2:.4f}$" + "\n" + rf"$\chi={slope:.4g}$"
        ax.text(0.97, 0.06, label, transform=ax.transAxes, va="bottom", ha="right")
    save_figure_both(fig, filebase)
    plt.close(fig)
    return slope, intercept, r2


def plot_observables_vs_lambda(results, filebase, channel="F"):
    set_style()
    order = np.argsort(results["lambdas"])
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COLUMN_WIDTH_IN, FIG_HEIGHT_IN),
                           constrained_layout=True)
    for key, label, marker, linestyle, color in OBSERVABLE_STYLES:
        y, yerr = get_obs(results, key)
        ax.errorbar(results["lambdas"][order], y[order], yerr=yerr[order],
                    fmt=marker, linestyle=linestyle, color=color, label=label,
                    lw=1.05, ecolor=color, elinewidth=0.65, capsize=2.0,
                    markersize=3.1, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=0.85, zorder=3)
    ax.set_xlabel(LAMBDA_LABELS[channel])
    ax.set_ylabel("fraction")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, handlelength=1.5)
    save_figure_both(fig, filebase)
    plt.close(fig)


def make_all_figures(results, width, outdir="figures", channel="F",
                     fit_all=False, fixed_entropy=False):
    os.makedirs(outdir, exist_ok=True)
    prefix = width_to_prefix(width)
    connected = math.isclose(float(width), 1.0, rel_tol=0.0, abs_tol=1e-12)
    fit = fit_all or not connected
    panels = [
        ("occA_occB", "occ_B", "occ_A", r"$\tau_{B,\rm ss}$", r"$\tau_{A,\rm ss}$", "occA_vs_occB"),
        ("rhoA_rhoB", "rho_B", "rho_A", r"$\pi(\theta_B)$", r"$\pi(\theta_A)$", "rhoA_vs_rhoB"),
        ("powerB_occC", "occ_C", "power_B", r"$\tau_{C,\rm ss}$", r"$P^{\rm in}_B$", "powerB_vs_occC"),
        ("sigmaB_occC", "occ_C", "sigma_B", r"$\tau_{C,\rm ss}$", r"$\sigma_B$", "sigmaB_vs_occC"),
    ]
    if fixed_entropy:
        if "sigma_B_fixed" not in results["obs_index"]:
            raise ValueError("--fixed-entropy requires sigma_B_fixed in the data.")
        panels.append(("sigmaBfixed_occC", "occ_C", "sigma_B_fixed", r"$\tau_{C,\rm ss}$",
                       r"$\sigma_B^{(0)}$", "sigmaB_fixed_vs_occC"))
    stats = {}
    for key, x, y, xlabel, ylabel, suffix in panels:
        stats[key] = plot_mutual_linearity(results, x, y, xlabel, ylabel,
            os.path.join(outdir, prefix + suffix), annotate=fit, fit=fit,
            connect_points=connected)
    plot_observables_vs_lambda(results, os.path.join(outdir, prefix + "observables_vs_lambda"), channel)
    return stats


def input_filename(data_dir, channel, basename):
    """Use isolated channel folders, with read-only fallback for old F data."""
    filename = os.path.join(data_dir, channel, basename)
    legacy = os.path.join(data_dir, basename)
    if channel == "F" and not os.path.isfile(filename) and os.path.isfile(legacy):
        return legacy
    return filename


def add_common_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--channel", choices=CHANNELS, default="F")
    group.add_argument("--channels", nargs="+", choices=CHANNELS)
    parser.add_argument("--data-dir", "--data_dir", default=DATA_DIR)
    parser.add_argument("--figures-dir", "--figures_dir", default=FIGURES_DIR)
    parser.add_argument("--allow-missing", "--allow_missing", action="store_true")
    parser.add_argument("--fixed-entropy", action="store_true",
                        help="Also plot the fixed-reference-weight current sigma_B_fixed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--widths", type=float, nargs="+", default=[0.05, 0.5, 1.0])
    parser.add_argument("--fit-all", action="store_true", help="Fit and annotate h=1 panels too.")
    args = parser.parse_args()
    stats = {}
    for channel in args.channels or [args.channel]:
        for width in args.widths:
            filename = input_filename(args.data_dir, channel, width_to_prefix(width) + "mutual_linearity.npz")
            if not os.path.isfile(filename):
                if args.allow_missing:
                    print(f"Missing data file: {filename}. Skip.")
                    continue
                raise FileNotFoundError(filename)
            result = load_results_npz(filename)
            if result.get("channel", channel) != channel:
                raise ValueError(f"Channel metadata does not match {channel}: {filename}")
            print(f"Load data from: {filename}")
            stats[(channel, width)] = make_all_figures(result, width,
                os.path.join(args.figures_dir, channel), channel, args.fit_all, args.fixed_entropy)
    print(stats)


if __name__ == "__main__":
    main()
