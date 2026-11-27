"""Nonstationary trajectories and directly truncated Laplace transforms.

Examples:
    python simulation_nonstationary.py --channel F --band_width 0.1
    python simulation_nonstationary.py --channels inv_mu inv_T --band_width 0.1
    python plot_nonstationary.py --channels F inv_mu inv_T --band_width 0.1

Each lambda starts from the same Gaussian probability law, centered at pi/3
with width 0.08 rad. Independent samples/noise are used at distinct lambdas.
Default real Laplace parameters s are 2, 5, 10 per second; T_cut=5 seconds.
Use --laplace-s and --t-cut to change them. No stationary tail is added.
The finite-width inverse-mobility stationary theorem is not assumed here.
Model/trajectory options are shared with simulation_NESS.py; see --help.
"""

from langevin_common import cli_main


if __name__ == "__main__":
    cli_main(stationary=False)

