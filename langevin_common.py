"""Shared trajectory engine for force, inverse-mobility and inverse-temperature scans.

Dependencies: numpy, numba; plotting also needs matplotlib.

The current convention is J p = mu * (F p - T * partial_theta p).
Its Ito drift is mu*F + D', with D=mu*T. The Milstein update is

    dx = (mu*F + D')*dt + sqrt(2*D*dt)*xi
         + 0.5*D'*dt*(xi**2 - 1).

For F perturbations D'=0, so this is the original Euler--Maruyama step.
The background potential U0*cos(3*theta) is fixed in all three channels.
Matrices have shape (number of lambda values, trajectories in a batch).
Numba compiles the time/ensemble loops and releases the GIL; independent
batches can run on several CPU threads without storing full trajectories.

sigma_B is the original current functional with weight W_B*F_lambda/T_lambda.
sigma_B_fixed is an additional diagnostic with fixed weight W_B*F0/T0.
Finite-width inverse-mobility exact mutual linearity is a stationary result;
no exact finite-width claim is imposed on the simulated Laplace transforms.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import warnings

import numpy as np
from numba import njit


TWOPI = 2.0 * np.pi
SQRT_2PI = math.sqrt(2.0 * math.pi)
KB_PN_NM_PER_K = 1.380649e-2
CHANNELS = {"F": 0, "inv_mu": 1, "inv_T": 2}
OBS_KEYS = (
    "occ_A", "occ_B", "occ_C", "rho_A", "rho_B", "power_B",
    "omega", "total_power", "sigma_B", "sigma_B_fixed",
)
OBS_INDEX = {key: i for i, key in enumerate(OBS_KEYS)}
N_OBS = len(OBS_KEYS)
SCRIPT_DIR = Path(__file__).resolve().parent


@njit(cache=True, inline="always")
def periodic_diff(x, center, period):
    d = x - center
    return d - period * math.floor(d / period + 0.5)


@njit(cache=True, inline="always")
def gaussian_and_derivative(x, center, width, period, n_images):
    """Normalized wrapped Gaussian and its spatial derivative (image sum)."""
    d0 = periodic_diff(x, center, period)
    value = 0.0
    deriv = 0.0
    for image in range(-n_images, n_images + 1):
        d = d0 + image * period
        term = math.exp(-0.5 * (d / width)**2) / (SQRT_2PI * width)
        value += term
        deriv -= d * term / width**2
    return value, deriv


def image_count(width, period=TWOPI):
    # The nearest omitted image is at least eight Gaussian widths away.
    return max(1, int(math.ceil(8.0 * width / period - 0.5)))


@njit(cache=True, inline="always")
def coefficients(x, lam, channel, mu0, t0, u0, drive,
                 center, width, period, n_images):
    """Return F, mu, T, D, D' at one position. channel is 0, 1 or 2."""
    force = 3.0 * u0 * math.sin(3.0 * x) + drive
    mu, temperature = mu0, t0
    diffusion_prime = 0.0
    if lam != 0.0:
        packet, packet_prime = gaussian_and_derivative(
            x, center, width, period, n_images)
        if channel == 0:
            force += lam * packet
        elif channel == 1:
            mu = mu0 / (1.0 + mu0 * lam * packet)
            diffusion_prime = -t0 * mu * mu * lam * packet_prime
        else:
            temperature = t0 / (1.0 + t0 * lam * packet)
            diffusion_prime = -mu0 * temperature * temperature * lam * packet_prime
    return force, mu, temperature, mu * temperature, diffusion_prime


@njit(cache=True, nogil=True)
def simulate_batch(theta, lambdas, channel, physical, dt,
                   burn_steps, sample_steps, laplace_s, stationary,
                   seed, milstein):
    """Return per-trajectory estimates and paired NESS half-window differences.

    Seed once per independent batch, never at successive time blocks.
    NumPy's Numba RNG is thread local. Each lambda has independent noise;
    every lambda samples the same prescribed initial probability law.
    """
    np.random.seed(seed)
    mu0, t0, u0, drive, center, width, period = physical[:7]
    probe_width, power_center, power_half_width, power_edge = physical[7:]
    n_images = max(1, int(math.ceil(8.0 * width / period - 0.5)))
    probe_images = max(1, int(math.ceil(8.0 * probe_width / period - 0.5)))
    n_lambda, n_traj = theta.shape
    n_s = laplace_s.size
    sums = np.zeros((n_lambda, n_s, N_OBS, n_traj), dtype=np.float64)
    first_half = np.zeros((n_lambda, N_OBS, n_traj), dtype=np.float64)
    increments = np.empty(N_OBS, dtype=np.float64)
    weights = np.exp(-0.5 * dt * laplace_s)
    decay = np.exp(-dt * laplace_s)
    split = sample_steps // 2

    for step in range(burn_steps + sample_steps):
        sampling = step >= burn_steps
        for il in range(n_lambda):
            lam = lambdas[il]
            for it in range(n_traj):
                old = theta[il, it]
                force, mu, temperature, diffusion, dp = coefficients(
                    old, lam, channel, mu0, t0, u0, drive,
                    center, width, period, n_images)
                xi = np.random.standard_normal()
                dx = (mu * force + dp) * dt + math.sqrt(2.0 * diffusion * dt) * xi
                if milstein:
                    dx += 0.5 * dp * dt * (xi * xi - 1.0)
                theta[il, it] = (old + dx) % period
                if not sampling:
                    continue

                # dx remains unwrapped; all spatial weights are periodic.
                mid = old + 0.5 * dx
                sector = int(3.0 * (mid % period) / period)
                increments[0] = dt if sector == 0 else 0.0
                increments[1] = dt if sector == 1 else 0.0
                increments[2] = dt if sector == 2 else 0.0
                increments[3] = dt * gaussian_and_derivative(
                    mid, period / 6.0, probe_width, period, probe_images)[0]
                increments[4] = dt * gaussian_and_derivative(
                    mid, period / 2.0, probe_width, period, probe_images)[0]
                distance = abs(periodic_diff(mid, power_center, period))
                window = 0.5 * (1.0 + math.tanh((power_half_width - distance) / power_edge))
                force0_mid = 3.0 * u0 * math.sin(3.0 * mid) + drive
                force_mid, inverse_t_mid = force0_mid, 1.0 / t0
                if lam != 0.0 and channel != 1:
                    packet_mid = gaussian_and_derivative(
                        mid, center, width, period, n_images)[0]
                    if channel == 0:
                        force_mid += lam * packet_mid
                    else:
                        inverse_t_mid += lam * packet_mid
                increments[5] = drive * window * dx
                increments[6] = dx
                increments[7] = drive * dx
                increments[8] = window * force_mid * inverse_t_mid * dx
                increments[9] = window * force0_mid / t0 * dx
                for io in range(N_OBS):
                    q = increments[io]
                    for is_ in range(n_s):
                        sums[il, is_, io, it] += weights[is_] * q
                    if stationary and step - burn_steps < split:
                        first_half[il, io, it] += q
        if sampling:
            weights *= decay

    if stationary:
        for il in range(n_lambda):
            for io in range(N_OBS):
                for it in range(n_traj):
                    first_half[il, io, it] = (
                        (sums[il, 0, io, it] - first_half[il, io, it])
                        / ((sample_steps - split) * dt)
                        - first_half[il, io, it] / (split * dt))
        sums /= sample_steps * dt
    return sums, first_half


def default_parameters(width, stationary=True):
    """Keep the uploaded physical parameters and the original perturbation center."""
    t0 = KB_PN_NM_PER_K * 298.0
    return dict(
        period=TWOPI, mu=0.91, T_energy=t0, U0=10.0 * t0,
        F_drive=120.0, z0=0.0, local_width=float(width), dt=1.0e-5,
        n_traj=50000, burn_steps=500000 if stationary else 0,
        sample_steps=500000, initial_center=np.pi / 3.0,
        initial_width=0.08, density_width=0.06,
        power_center=np.pi, power_half_width=0.65, power_edge=0.06,
    )


def physical_array(params):
    return np.array([params[key] for key in (
        "mu", "T_energy", "U0", "F_drive", "z0", "local_width", "period",
        "density_width", "power_center", "power_half_width", "power_edge",
    )], dtype=np.float64)


def default_lambdas(channel, width, stationary=True):
    if channel == "F":
        if not stationary:
            return np.linspace(-120.0, 30.0, 10)
        lo, hi = (-50.0, 0.0) if math.isclose(width, 0.05, abs_tol=1e-12) else (-150.0, 150.0)
        return np.linspace(lo, hi, 10)
    if channel == "inv_mu":
        return np.array([0, 0.5, 1, 2, 4, 6, 8, 12, 20, 32], dtype=float)
    return np.array([0, 0.05, 0.1, 0.2, 0.4, 0.6, 1, 1.5, 2, 3,
                     4, 6, 7, 8, 9, 10, 12, 15], dtype=float)


def validate_inputs(lambdas, params, channel, laplace_s, batch_size, workers, scheme):
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel {channel!r}; choose {tuple(CHANNELS)}.")
    if scheme not in ("em", "milstein"):
        raise ValueError("scheme must be 'em' or 'milstein'.")
    if lambdas.ndim != 1 or lambdas.size == 0 or not np.all(np.isfinite(lambdas)):
        raise ValueError("lambdas must be a nonempty finite one-dimensional array.")
    if np.unique(lambdas).size != lambdas.size:
        raise ValueError("Repeated lambda values are not needed in one scan.")
    if not all(np.isfinite(v) for v in params.values()):
        raise ValueError("All simulation parameters must be finite.")
    for key in ("mu", "T_energy", "dt", "local_width", "density_width", "power_edge"):
        if params[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if not math.isclose(params["period"], TWOPI, rel_tol=0, abs_tol=1e-12):
        raise ValueError("This threefold motor uses period=2*pi.")
    for name, value, minimum in (
        ("n_traj", params["n_traj"], 2), ("burn_steps", params["burn_steps"], 0),
        ("sample_steps", params["sample_steps"], 2),
        ("batch_size", batch_size, 1), ("workers", workers, 1),
    ):
        if int(value) != value or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if params["initial_width"] < 0:
        raise ValueError("initial_width must be nonnegative.")
    if laplace_s is not None:
        if laplace_s.ndim != 1 or laplace_s.size == 0 or not np.all(np.isfinite(laplace_s)) or np.any(laplace_s <= 0):
            raise ValueError("Laplace parameters must be finite, positive and one-dimensional.")
    if channel != "F":
        # A wrapped Gaussian reaches its global maximum at its center.
        peak = gaussian_and_derivative(0.0, 0.0, params["local_width"],
                                       params["period"], image_count(params["local_width"]))[0]
        base = params["mu"] if channel == "inv_mu" else params["T_energy"]
        denominators = 1.0 + base * lambdas * peak
        bad = (lambdas < 0) & (denominators <= 0)
        if np.any(bad):
            raise ValueError(f"{channel}: nonpositive reciprocal field for lambda={lambdas[bad]}; "
                             f"require lambda > {-1.0/(base*peak):.12g}.")


def _combine_moments(count, mean, scatter, samples):
    """Merge trajectory batches; scatter is a centered covariance numerator."""
    number = samples.shape[-1]
    batch_mean = samples.mean(axis=-1)
    centered = samples - batch_mean[..., None]
    batch_scatter = np.einsum("...ik,...jk->...ij", centered, centered)
    if count == 0:
        return number, batch_mean, batch_scatter
    delta = batch_mean - mean
    total = count + number
    scatter += batch_scatter + np.einsum("...i,...j->...ij", delta, delta) * count * number / total
    return total, mean + delta * number / total, scatter


def run_simulation(lambdas, params, channel="F", laplace_s=None,
                   seed=20260421, batch_size=256, workers=4,
                   scheme="milstein", progress=True):
    """Run trajectory ensembles; return old NPZ fields plus diagnostics.

    laplace_s=None means NESS. Otherwise the same initial Gaussian law is
    used at every lambda and the transform is truncated at sample_steps*dt.
    SEMs and covariances are computed across independent whole trajectories.
    The half-window difference is a paired stationarity diagnostic, not a
    proof that rare events or equilibration have been fully resolved.
    """
    lambdas = np.asarray(lambdas, dtype=np.float64)
    s = None if laplace_s is None else np.asarray(laplace_s, dtype=np.float64)
    validate_inputs(lambdas, params, channel, s, batch_size, workers, scheme)
    if int(seed) != seed or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    stationary = s is None
    s = np.array([0.0]) if stationary else s
    physical = physical_array(params)
    n_total = int(params["n_traj"])
    sizes = [min(batch_size, n_total - start) for start in range(0, n_total, batch_size)]
    seeds = np.random.SeedSequence(int(seed)).spawn(len(sizes))

    # Compile in the main thread before releasing simultaneous batches.
    simulate_batch(np.zeros((1, 1)), np.array([0.0]), CHANNELS[channel], physical,
                   params["dt"], 0, 2, s, stationary, 0, scheme == "milstein")

    def one_batch(item):
        number, seed_sequence = item
        initial_seed, noise_seed = seed_sequence.spawn(2)
        rng = np.random.default_rng(initial_seed)
        shape = (lambdas.size, number)
        if stationary:
            theta = rng.uniform(0.0, params["period"], size=shape)
        else:
            theta = (params["initial_center"] + params["initial_width"]
                     * rng.standard_normal(shape)) % params["period"]
        return simulate_batch(
            np.ascontiguousarray(theta), lambdas, CHANNELS[channel], physical,
            params["dt"], int(params["burn_steps"]) if stationary else 0,
            int(params["sample_steps"]), s, stationary,
            int(noise_seed.generate_state(1, dtype=np.uint32)[0]), scheme == "milstein")

    def consume(iterator):
        count, mean, scatter = 0, None, None
        half_count, half_mean, half_scatter = 0, None, None
        for i, (samples, half_difference) in enumerate(iterator):
            if not np.all(np.isfinite(samples)):
                raise FloatingPointError("Nonfinite trajectory statistic; reduce dt or check parameters.")
            count, mean, scatter = _combine_moments(count, mean, scatter, samples)
            if stationary:
                half_count, half_mean, half_scatter = _combine_moments(
                    half_count, half_mean, half_scatter, half_difference)
            if progress:
                print(f"[{channel}] batch {i+1}/{len(sizes)}: {count}/{n_total} trajectories per lambda", flush=True)
        return count, mean, scatter, half_mean, half_scatter

    jobs = list(zip(sizes, seeds))
    if workers == 1:
        statistics = consume(map(one_batch, jobs))
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            # map yields batches in deterministic order, independent of scheduling.
            statistics = consume(executor.map(one_batch, jobs))
    count, mean, scatter, half_mean, half_scatter = statistics
    covariance = scatter / (count * (count - 1))
    sem = np.sqrt(np.maximum(np.diagonal(covariance, axis1=-2, axis2=-1), 0.0))
    result = dict(lambdas=lambdas, values=mean, errors=sem,
                  covariances=covariance, obs_keys=np.array(OBS_KEYS))
    if stationary:
        result["values"], result["errors"] = mean[:, 0], sem[:, 0]
        result["covariances"] = covariance[:, 0]
        half_cov = half_scatter / (count * (count - 1))
        half_sem = np.sqrt(np.maximum(np.diagonal(half_cov, axis1=-2, axis2=-1), 0.0))
        result.update(half_difference=half_mean, half_difference_errors=half_sem)
        # Three occupations and omega are enough to flag major transient drift.
        check = [0, 1, 2, 6]
        significant = np.abs(half_mean[:, check]) > 5.0 * half_sem[:, check] + 1.0e-10
        if np.any(significant):
            warnings.warn("Some NESS half-window differences exceed 5 SEM; increase burn/sample time "
                          "and check convergence before interpreting those points.", RuntimeWarning)
    else:
        duration = params["sample_steps"] * params["dt"]
        mass = (params["dt"] * np.exp(-s * params["dt"] / 2)
                * (-np.expm1(-s * duration)) / (-np.expm1(-s * params["dt"])))
        result.update(omegas=s, laplace_s=s, laplace_weight_mass=mass,
                      truncation_tail_factor=np.exp(-s * duration))
    return result


def run_configuration(lambdas, params, channel, laplace_s, seed, batch_size, workers, scheme):
    configuration = dict(
        format_version=2, model="F1_tilted_cos3", channel=channel,
        parameters=params, lambdas=np.asarray(lambdas).tolist(),
        laplace_s=None if laplace_s is None else np.asarray(laplace_s).tolist(),
        seed=int(seed), batch_size=int(batch_size), workers=int(workers), integrator=scheme,
    )
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    return encoded, hashlib.sha256(encoded.encode()).hexdigest()


def save_results(filename, result, params, configuration_json, configuration_sha256,
                 channel, seed, batch_size, workers, scheme, stationary):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(result)
    payload.update(params)
    payload.update(
        channel=channel, root_seed=int(seed), integrator=scheme, batch_size=batch_size,
        workers=workers, config_json=configuration_json, config_sha256=configuration_sha256,
        state_centers=np.array([np.pi/3, np.pi, 5*np.pi/3]),
        density_points=np.array([np.pi/3, np.pi]),
        sample_time=params["sample_steps"]*params["dt"],
        burn_time=params["burn_steps"]*params["dt"] if stationary else 0.0,
        T_cut=params["sample_steps"]*params["dt"],
        total_steps=params["sample_steps"], tail_average_steps=0,
    )
    temporary = filename.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(filename)


def _positive_steps(duration, dt, name):
    ratio = duration / dt
    steps = int(round(ratio))
    if duration < 0 or not math.isclose(ratio, steps, rel_tol=1e-10, abs_tol=1e-7):
        raise ValueError(f"{name} must be nonnegative and an integer multiple of dt.")
    return steps


def cli_main(stationary=True):
    parser = argparse.ArgumentParser(description=(
        "Simulate NESS state-current observables." if stationary
        else "Simulate truncated Laplace-domain state-current observables."))
    parser.add_argument("--channel", choices=tuple(CHANNELS), default="F")
    parser.add_argument("--channels", nargs="+", choices=tuple(CHANNELS))
    parser.add_argument("--width", "--broad_band", "--band_width", dest="width", type=float,
                        default=0.05 if stationary else 0.1)
    parser.add_argument("--widths", nargs="+", type=float)
    parser.add_argument("--lambdas", nargs="+", type=float,
                        help="Explicit strengths; inverse-channel lambda has its own physical units.")
    parser.add_argument("--lambda_min", "--lambda-min", type=float)
    parser.add_argument("--lambda_max", "--lambda-max", type=float)
    parser.add_argument("--n_lambdas", "--n-lambdas", type=int)
    parser.add_argument("--n_traj", "--n-traj", type=int, default=50000)
    parser.add_argument("--dt", type=float, default=1e-5)
    parser.add_argument("--z0", type=float, default=0.0,
                        help="Packet center in radians; default preserves the uploaded model.")
    parser.add_argument("--scheme", choices=("em", "milstein"), default="milstein")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=20260421 if stationary else 20260429)
    parser.add_argument("--data-dir", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--force", action="store_true", help="Replace an existing result file.")
    if stationary:
        parser.add_argument("--burn-time", type=float, default=5.0)
        parser.add_argument("--sample-time", type=float, default=5.0)
    else:
        parser.add_argument("--t-cut", type=float, default=5.0)
        parser.add_argument("--laplace-s", "--omegas", nargs="+", type=float, default=[2.0, 5.0, 10.0])
        parser.add_argument("--initial-center", type=float, default=np.pi / 3)
        parser.add_argument("--initial-width", type=float, default=0.08)
    args = parser.parse_args()
    if args.lambdas is not None and any(v is not None for v in (args.lambda_min, args.lambda_max, args.n_lambdas)):
        parser.error("Use --lambdas or the min/max/count options, not both.")
    if not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("dt must be finite and positive.")
    channels = args.channels or [args.channel]
    widths = args.widths or [args.width]
    for channel in channels:
        for width in widths:
            params = default_parameters(width, stationary)
            params.update(dt=args.dt, n_traj=args.n_traj, z0=args.z0)
            params["burn_steps"] = _positive_steps(args.burn_time, args.dt, "burn-time") if stationary else 0
            duration = args.sample_time if stationary else args.t_cut
            params["sample_steps"] = _positive_steps(duration, args.dt, "sample-time / t-cut")
            s = None if stationary else np.array(args.laplace_s, dtype=float)
            if not stationary:
                params.update(initial_center=args.initial_center, initial_width=args.initial_width)
            lambdas = default_lambdas(channel, width, stationary)
            if args.lambdas is not None:
                lambdas = np.array(args.lambdas, dtype=float)
            elif any(v is not None for v in (args.lambda_min, args.lambda_max, args.n_lambdas)):
                lo = lambdas[0] if args.lambda_min is None else args.lambda_min
                hi = lambdas[-1] if args.lambda_max is None else args.lambda_max
                number = lambdas.size if args.n_lambdas is None else args.n_lambdas
                if number < 1:
                    parser.error("n_lambdas must be positive.")
                lambdas = np.linspace(lo, hi, number)
            validate_inputs(lambdas, params, channel, s, args.batch_size, args.workers, args.scheme)
            # Independent streams for channels and widths, reproducible across invocation order.
            width_bits = np.float64(width).view(np.uint64).item()
            child = np.random.SeedSequence([args.seed, CHANNELS[channel], int(stationary),
                                            width_bits & 0xffffffff, width_bits >> 32])
            run_seed = int(child.generate_state(1, dtype=np.uint64)[0])
            config_json, config_hash = run_configuration(
                lambdas, params, channel, s, run_seed, args.batch_size, args.workers, args.scheme)
            name = (f"{float(width)}_mutual_linearity.npz" if stationary else
                    f"nonstationary_{float(width)}_laplace_mutual_linearity.npz")
            filename = args.data_dir / channel / name
            if filename.exists() and not args.force:
                with np.load(filename, allow_pickle=False) as old:
                    matches = "config_sha256" in old and str(old["config_sha256"].item()) == config_hash
                if not matches:
                    raise FileExistsError(f"{filename} has different/unknown settings. Choose another --data-dir "
                                          "or use --force to replace it.")
                print(f"Using matching saved result: {filename}", flush=True)
                continue
            print(f"{channel}: width={width}, center={args.z0}, lambda={lambdas}", flush=True)
            result = run_simulation(lambdas, params, channel, s, run_seed,
                                    args.batch_size, args.workers, args.scheme)
            # Original root seed and derived run seed are both retained.
            result["cli_root_seed"] = args.seed
            save_results(filename, result, params, config_json, config_hash, channel,
                         run_seed, args.batch_size, args.workers, args.scheme, stationary)
            print(f"Saved {filename}", flush=True)

