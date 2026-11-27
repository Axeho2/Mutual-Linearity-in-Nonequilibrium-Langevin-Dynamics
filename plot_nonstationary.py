"""Plot nonstationary Laplace data for F, 1/mu, and 1/T perturbations.

Examples
--------
python plot_nonstationary.py --channel inv_mu --band_width 0.1
python plot_nonstationary.py --channels F inv_mu inv_T --widths 0.05 0.5 1.0
python plot_nonstationary.py --channel inv_T --fixed-entropy

Panel content, sizes, serif/CM fonts, colors, and hollow markers follow the
uploaded plotting script. s denotes the positive real Laplace parameter;
the NPZ field 'omegas' is accepted for compatibility with previous runs.
All data points are kept. The affine line is a descriptive Deming guide,
with R^2 computed from its actual residuals. See plot_NESS.py for details.

Finite-time transforms are plotted as stored, without a stationary-tail
correction. Finite-width stationary inverse-mobility mutual linearity does
not imply exact finite-width nonstationary mutual linearity. For inv_T,
sigma_B uses T_lambda, whereas --fixed-entropy adds the fixed-weight
reference-current diagnostic sigma_B_fixed.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_NESS import (
    FIG_HEIGHT_IN, SINGLE_COLUMN_WIDTH_IN, LAMBDA_LABELS,
    add_common_arguments, fit_line, input_filename,
    load_results_npz as load_numeric_results, save_figure_both,
    set_style as set_stationary_style,
)


COLORS = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A"]
MARKERS = ["o", "s", "^"]


def output_prefix(local_width):
    return f"nonstationary_{float(local_width)}_"


def load_results_npz(filename):
    result = load_numeric_results(filename, expected_ndim=3)
    if "omegas" not in result:
        raise ValueError(f"Missing Laplace parameters in {filename}.")
    s = result["omegas"]
    if s.ndim != 1 or s.size != result["values"].shape[1]:
        raise ValueError(f"Inconsistent Laplace dimension in {filename}.")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("Laplace parameters must be finite and positive.")
    return result


def set_style():
    set_stationary_style()
    plt.rcParams["legend.fontsize"] = 7.0


def get_obs(results, key, omega_index):
    i = results["obs_index"][key]
    return results["values"][:, omega_index, i], results["errors"][:, omega_index, i]


def plot_laplace_mutual_linearity(results, xkey, ykey, xlabel, ylabel,
                                  filebase, panel_label=None, annotate=True,
                                  fit=True, connect_points=False):
    set_style()
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COLUMN_WIDTH_IN, FIG_HEIGHT_IN),
                           constrained_layout=True)
    stats = {}
    for io, s in enumerate(results["omegas"]):
        x, xerr = get_obs(results, xkey, io)
        y, yerr = get_obs(results, ykey, io)
        if x.size == 0:
            raise ValueError("The scan contains no points.")
        slope, intercept, _, r2 = fit_line(x, y, xerr, yerr) if fit else (np.nan, np.nan, None, np.nan)
        stats[f"s_{s:.3g}"] = (slope, intercept, r2)
        color, marker = COLORS[io % len(COLORS)], MARKERS[io % len(MARKERS)]
        if connect_points:
            order = np.argsort(results["lambdas"])
            ax.plot(x[order], y[order], ls="--", lw=1.0, color=color, zorder=1)
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, color=color,
                    ecolor="0.55", elinewidth=0.70, capsize=1.8,
                    markersize=3, markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=0.85, label=rf"$s={s:.1f}$", zorder=3)
        if fit and np.isfinite(slope) and np.isfinite(intercept):
            xs = np.linspace(np.min(x), np.max(x), 200)
            ax.plot(xs, slope * xs + intercept, color=color, lw=1.15, zorder=2)
        if annotate and fit and np.isfinite(r2):
            ax.text(0.97, 0.06 + 0.13 * io, rf"$R^2_{{{s:.1f}}}={r2:.4f}$",
                    transform=ax.transAxes, va="bottom", ha="right", color=color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", top=True, right=True)
    if panel_label is not None:
        ax.text(0.03, 0.96, panel_label, transform=ax.transAxes, va="top", ha="left")
    ax.legend(frameon=False, handlelength=1.3, loc="best")
    save_figure_both(fig, filebase)
    plt.close(fig)
    return stats


def plot_laplace_observables_vs_lambda(results, filebase, channel="F"):
    set_style()
    order = np.argsort(results["lambdas"])
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COLUMN_WIDTH_IN, FIG_HEIGHT_IN),
                           constrained_layout=True)
    for io, s in enumerate(results["omegas"]):
        y, yerr = get_obs(results, "occ_A", io)
        ax.errorbar(results["lambdas"][order], y[order], yerr=yerr[order],
                    fmt="o-", color=COLORS[io % len(COLORS)], ecolor="0.55",
                    elinewidth=0.70, capsize=1.8, markersize=3,
                    markerfacecolor="white", markeredgewidth=0.85,
                    label=rf"$s={s:.1f}$")
    ax.set_xlabel(LAMBDA_LABELS[channel])
    ax.set_ylabel(r"$\widehat{\tau}_A(s)$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(frameon=False, handlelength=1.5)
    save_figure_both(fig, filebase)
    plt.close(fig)


def make_all_figures(results, outdir="figures", prefix="nonstationary_0.1_",
                     channel="F", fixed_entropy=False, fit=True,
                     connect_points=False):
    os.makedirs(outdir, exist_ok=True)
    panels = [
        ("occA_occB", "occ_B", "occ_A", r"$\widehat{\tau}_B(s)$",
         r"$\widehat{\tau}_A(s)$", "hat_occA_vs_hat_occB"),
        ("rhoA_rhoB", "rho_B", "rho_A", r"$\widehat{\pi}_\rho(\theta_B,s)$",
         r"$\widehat{\pi}_\rho(\theta_A,s)$", "hat_rhoA_vs_hat_rhoB"),
        ("powerB_occC", "occ_C", "power_B", r"$\widehat{\tau}_C(s)$",
         r"$\widehat{P}^{\rm in}_B(s)$", "hat_powerB_vs_hat_occC"),
        ("sigmaB_occC", "occ_C", "sigma_B", r"$\widehat{\tau}_C(s)$",
         r"$\widehat{\sigma}_B(s)$", "hat_sigmaB_vs_hat_occC"),
    ]
    if fixed_entropy:
        if "sigma_B_fixed" not in results["obs_index"]:
            raise ValueError("--fixed-entropy requires sigma_B_fixed in the data.")
        panels.append(("sigmaBfixed_occC", "occ_C", "sigma_B_fixed", r"$\widehat{\tau}_C(s)$",
                       r"$\widehat{\sigma}_B^{(0)}(s)$", "hat_sigmaB_fixed_vs_hat_occC"))
    stats = {}
    for key, x, y, xlabel, ylabel, suffix in panels:
        stats[key] = plot_laplace_mutual_linearity(results, x, y, xlabel, ylabel,
            os.path.join(outdir, prefix + suffix), annotate=fit, fit=fit,
            connect_points=connect_points)
    plot_laplace_observables_vs_lambda(results, os.path.join(outdir, prefix + "hat_occA_vs_lambda"), channel)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--band-width", "--band_width", type=float, default=0.1)
    group.add_argument("--widths", type=float, nargs="+")
    parser.add_argument("--no-fit", action="store_true", help="Plot data without affine guides or annotations.")
    parser.add_argument("--connect-points", action="store_true", help="Connect points in lambda order.")
    args = parser.parse_args()
    stats = {}
    for channel in args.channels or [args.channel]:
        for width in args.widths or [args.band_width]:
            prefix = output_prefix(width)
            filename = input_filename(args.data_dir, channel, prefix + "laplace_mutual_linearity.npz")
            if not os.path.isfile(filename):
                if args.allow_missing:
                    print(f"Missing data file: {filename}. Skip.")
                    continue
                raise FileNotFoundError(filename)
            result = load_results_npz(filename)
            if result.get("channel", channel) != channel:
                raise ValueError(f"Channel metadata does not match {channel}: {filename}")
            print(f"Load data from: {filename}")
            stats[(channel, width)] = make_all_figures(result,
                os.path.join(args.figures_dir, channel), prefix, channel,
                args.fixed_entropy, not args.no_fit, args.connect_points)
    print(stats)


if __name__ == "__main__":
    main()
