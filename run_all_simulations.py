"""Run simulations and make the original panel sets for the selected channels.

Install once:
    python -m pip install numpy numba matplotlib

Examples:
    python run_all_simulations.py
    python run_all_simulations.py --channels inv_mu inv_T
    python run_all_simulations.py --channels inv_mu --steady-only --fit-all
    python run_all_simulations.py --channels inv_T --fixed-entropy
    python run_all_simulations.py --channels inv_T --n_traj 2000 --workers 4

No synthetic or deterministic data are substituted for trajectory results.
Default NESS widths: 0.05, 0.5, 1.0 rad; nonstationary width: 0.1 rad.
Set --nonstationary-widths 0.05 0.5 1.0 to use the same three widths there.
The default production settings preserve 50000 trajectories and dt=1e-5 s.
All six Python files should remain together in one directory.
"""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channels", nargs="+", choices=("F", "inv_mu", "inv_T"),
                        default=["F", "inv_mu", "inv_T"])
    parser.add_argument("--widths", nargs="+", type=float, default=[0.05, 0.5, 1.0])
    parser.add_argument("--nonstationary-widths", nargs="+", type=float, default=[0.1])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steady-only", action="store_true")
    group.add_argument("--nonstationary-only", action="store_true")
    parser.add_argument("--n_traj", "--n-traj", type=int, default=50000)
    parser.add_argument("--dt", type=float, default=1e-5)
    parser.add_argument("--z0", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--scheme", choices=("em", "milstein"), default="milstein")
    parser.add_argument("--burn-time", type=float, default=5.0)
    parser.add_argument("--sample-time", type=float, default=5.0)
    parser.add_argument("--t-cut", type=float, default=5.0)
    parser.add_argument("--laplace-s", nargs="+", type=float, default=[2.0, 5.0, 10.0])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fit-all", action="store_true")
    parser.add_argument("--fixed-entropy", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent

    def run(script, arguments):
        command = [sys.executable, str(folder / script), *map(str, arguments)]
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, check=True)

    channels = ["--channels", *args.channels]
    simulation = [*channels, "--n_traj", args.n_traj, "--dt", args.dt,
                  "--z0", args.z0, "--workers", args.workers,
                  "--batch-size", args.batch_size, "--scheme", args.scheme]
    plotting = list(channels)
    if args.force:
        simulation.append("--force")
    if args.fixed_entropy:
        plotting.append("--fixed-entropy")
    if args.data_dir is not None:
        simulation += ["--data-dir", args.data_dir]
        plotting += ["--data-dir", args.data_dir]
    if args.figures_dir is not None:
        plotting += ["--figures-dir", args.figures_dir]
    if not args.nonstationary_only:
        run("simulation_NESS.py", [*simulation, "--widths", *args.widths,
                                  "--burn-time", args.burn_time, "--sample-time", args.sample_time])
        run("plot_NESS.py", [*plotting, "--widths", *args.widths,
                             *(["--fit-all"] if args.fit_all else [])])
    if not args.steady_only:
        run("simulation_nonstationary.py", [*simulation, "--widths", *args.nonstationary_widths,
                                           "--t-cut", args.t_cut, "--laplace-s", *args.laplace_s])
        run("plot_nonstationary.py", [*plotting, "--widths", *args.nonstationary_widths])


if __name__ == "__main__":
    main()

