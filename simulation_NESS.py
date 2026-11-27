"""Steady-state simulations; the physical model and observables match the uploaded code.

Examples (run from the directory containing all supplied Python files):
    python simulation_NESS.py --channel F --widths 0.05 0.5 1.0
    python simulation_NESS.py --channel inv_mu --widths 0.05 0.5 1.0
    python simulation_NESS.py --channel inv_T --widths 0.05 0.5 1.0
    python plot_NESS.py --channels F inv_mu inv_T --widths 0.05 0.5 1.0

The default force ranges and packet center z0=0 are unchanged.
The inverse-mobility default scan spans 0 to 32; inverse temperature 0 to 15.
Use --lambdas for explicit strengths, or --lambda_min/--lambda_max/--n_lambdas.
At z0=0 a very narrow inverse-temperature packet has a weak physical response.
To study a stronger response at the slow part of the orbit, specify
--z0 1.5707963267948966 and a separate --data-dir (or --force).

Defaults: 50000 trajectories, dt=1e-5 s, burn 5 s, sample 5 s.
These are configurable with --n_traj, --dt, --burn-time, --sample-time.
Numba compilation is cached; --workers and --batch-size control CPU work.
No quick/debug mode or automatic sample deletion is used.
"""

from langevin_common import cli_main


if __name__ == "__main__":
    cli_main(stationary=True)

