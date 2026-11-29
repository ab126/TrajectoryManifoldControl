"""Preflight, manifest, run/resume, status, ETA and analysis for Part II MPC."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time
import zipfile

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import scipy
import torch

from src.intrinsic_pendulum_analysis import DIFFICULTIES, analyze_study
from src.intrinsic_pendulum_mpc import (
    Budget, CART_LIMITS, CART_SEARCH_PENALTY, COLLECTION_BOX, DT, FEASIBILITY_TOL, FORCE_LIMIT,
    FORCE_SCALE, GRAVITY, LENGTH, MASS_RATIO, MAX_LINE_SEARCH, POLE_MASS, P, PhysicalTransition, Planner, Q, R, REFERENCE, STATE_SCALE, TIME_SCALE,
    TOLERANCES, fallback_gain, plant_step, validate_known,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "saves/validation/models/reconstructed-seed0/transition.pt"
PREPARE = ("python scripts/validation_benchmark.py --train --seed 0 --device cpu "
           "--model-dir saves/validation/models/reconstructed-seed0 "
           "--output saves/validation/reconstruction-seed0 --arms L --set A --limit 1 --seconds .04")
PROFILES = ("smoke", "pilot", "primary", "small", "sensitivity")
DESIGN_SOURCES = ("src/intrinsic_pendulum_mpc.py", "src/inverted_pendulum.py",
                  "src/manifold_control.py", "scripts/run_inverted_pendulum_mc.py",
                  "scripts/intrinsic_pendulum_study.py", "src/intrinsic_pendulum_analysis.py")
SCHEMA = 1
EVAL_SEED = 20261129


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock(path, *, wait=False):
    """Persistent lock inode, automatically released on crash or interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source_identity():
    return {file: digest(ROOT / file) for file in DESIGN_SOURCES}


def environment(device):
    cpu_model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), platform.processor())
    return dict(cpu_model=cpu_model,revision=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                source_hashes=source_identity(), host=socket.gethostname(), platform=platform.platform(),
                python=sys.version, executable=sys.executable, processors=os.cpu_count(),
                numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
                torch_threads=torch.get_num_threads(), cuda_build=torch.version.cuda,
                visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), device=str(device),
                cuda_arches=torch.cuda.get_arch_list(),
                device_name=(torch.cuda.get_device_name(device) if device.type == "cuda"
                             else cpu_model or platform.machine()),
                capability=(torch.cuda.get_device_capability(device) if device.type == "cuda" else None))


def probe_device(device):
    x = torch.tensor([.12, -.05, .3, .4], dtype=torch.float64, device=device, requires_grad=True)
    force = x[:1] * 5.
    transition = PhysicalTransition(device)
    # Cover operations used by both planners, including double-precision GEMM.
    matrix = torch.eye(4, dtype=x.dtype, device=device)
    y = (transition(x, force) @ matrix).sin().square().sum()
    y.backward()
    if x.grad is None or not torch.isfinite(x.grad).all().item():
        raise RuntimeError("Nonfinite forward/backward probe")


def choose_device(request):
    if request != "auto":
        device = torch.device(request)
        if device.type not in ("cpu", "cuda") or (device.type == "cuda" and device.index is None):
            raise ValueError("Use cpu, auto, or an explicit cuda:N device")
        probe_device(device)
        return device
    for index in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{index}")
        try:
            probe_device(device)
            return device
        except (RuntimeError, AssertionError) as error:
            print(f"{device} unavailable: {error}", file=sys.stderr)
    probe_device(torch.device("cpu"))
    return torch.device("cpu")


def checkpoint_identity(path):
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Missing frozen checkpoint {path}\nRepository preparation command:\n{PREPARE}"
                         f"\nDefault checkpoint produced: {CHECKPOINT}")
    return {"path": str(path), "sha256": digest(path)}


def check_model(device, identity, *, expected=None):
    if identity and checkpoint_identity(Path(identity["path"])) != identity:
        raise ValueError("Checkpoint SHA-256 changed")
    model = PhysicalTransition(device, Path(identity["path"]) if identity else None)
    if identity and digest(identity["path"]) != identity["sha256"]:
        raise ValueError("Checkpoint changed during loading")
    x = model.scale.new_tensor([.1, -.2, .3, .4]).requires_grad_()
    u = model.scale.new_tensor([3.]).requires_grad_()
    dx = model(x, u)
    gradients = torch.autograd.grad(dx.square().sum(), (x, u))
    if not all(torch.isfinite(t).all().item() for t in (dx, *gradients)):
        raise ValueError("Prediction model forward/backward preflight failed")
    zero = torch.zeros_like(x)
    if not torch.equal(model(zero, zero[:1]), zero):
        raise ValueError("Prediction model does not preserve equilibrium")
    residual = model.residual.tolist()
    if expected is not None:
        np.testing.assert_allclose(residual, expected, rtol=0, atol=1e-12)
    return model, residual


def initial_cases(profile):
    count = {"smoke": 4, "pilot": 4, "primary": 30, "small": 8, "sensitivity": 4}[profile]
    role = profile if profile in ("smoke", "pilot") else "evaluation"
    role_index = {"evaluation": 0, "pilot": 1, "smoke": 2}[role]
    cases = []
    strata = [(2., 9., .03, .30), (20., 65., .15, 1.5), (105., 170., .3, 2.5)]
    for stratum, (difficulty, (lo, hi, wl, wh)) in enumerate(zip(DIFFICULTIES, strata)):
        rng = np.random.default_rng(np.random.SeedSequence([EVAL_SEED, role_index, stratum]))
        for index in range(count):
            sign_a = 1 if index % 4 < 2 else -1
            sign_w = 1 if index % 2 == 0 else -1
            state = [rng.uniform(-.20, .20), rng.uniform(-.25, .25),
                     sign_a * np.deg2rad(rng.uniform(lo, hi)), sign_w * rng.uniform(wl, wh)]
            cases.append(dict(id=f"{role}-{difficulty}-{index:02d}", difficulty=difficulty,
                              initial=list(map(float, state)), seed=int(rng.integers(2**32)),
                              disturbance="nominal_zero"))
    if profile == "sensitivity":
        return [case for case in cases if case["id"].endswith(("-00", "-03"))]
    return cases


def variants(profile, seconds):
    main = Budget()
    if profile == "smoke":
        smoke = Budget(starts=4, iterations=2)
        return [("main", 4, 3, smoke, smoke)]
    records = [("main", 30, 8, main, main)]
    if profile == "sensitivity":
        records.extend((f"mesh{m}", 30, m, main, main) for m in (1, 4, 16))
        records.extend((f"horizon{n}", n, 8, main, main) for n in (25, 35))
        quadratic_tight = Budget(starts=8, iterations=60, ftol=1e-12, gtol=1e-7)
        intrinsic_tight = Budget(starts=6, iterations=40, ftol=1e-12, gtol=1e-7)
        timed = Budget(starts=4, iterations=1000, seconds=seconds)
        records.extend((("tight", 30, 8, quadratic_tight, intrinsic_tight), ("matched_time", 30, 8, timed, timed)))
    return records


def create_manifest(profile, model_kind, checkpoint, time_budget, device):
    identity = checkpoint_identity(checkpoint) if model_kind == "learned" else None
    _, residual = check_model(device, identity)
    cases = initial_cases(profile)
    jobs = {}
    comparisons = []
    for name, horizon, mesh, qb, ib in variants(profile, time_budget):
        for case in cases:
            paired = {}
            arms = (("quadratic", 1, qb), ("intrinsic", mesh, ib))
            if case["seed"] % 2:
                arms = arms[::-1]
            for arm, intervals, budget in arms:
                parameters = dict(case_id=case["id"], arm=arm, horizon=horizon, mesh=intervals,
                                  budget=asdict(budget))
                job_id = f"{case['id']}-{arm}-{hash_object(parameters)[:16]}"
                jobs[job_id] = dict(id=job_id, **parameters)
                paired[arm] = job_id
            comparisons.append(dict(variant=name, case_id=case["id"], **paired))
    cutoff = {"smoke": .08, "pilot": 2.}.get(profile, 14.)
    design = dict(schema=SCHEMA, profile=profile, model=model_kind, checkpoint=identity,
                  source_hashes=source_identity(), dt=DT, units=["m", "m/s", "rad", "rad/s", "N", "s"],
                  state_order=["cart_position", "cart_velocity", "upright_angle", "angular_velocity"],
                  reference_state=REFERENCE, reference_force=0., weights=dict(Q=Q, R=R, P=P),
                  mass_ratio=MASS_RATIO, cart_mass_kg=MASS_RATIO*POLE_MASS,
                  pole_mass_kg=POLE_MASS, gravity_m_s2=GRAVITY, length_m=LENGTH,
                  state_scale=STATE_SCALE.tolist(), time_scale=TIME_SCALE,
                  collection_initial_box=COLLECTION_BOX,
                  solver=dict(method="L-BFGS-B", dtype="float64",
                              max_line_search=MAX_LINE_SEARCH, cart_search_penalty=CART_SEARCH_PENALTY),
                  force_scale=FORCE_SCALE, force_limit=FORCE_LIMIT, cart_limits=CART_LIMITS,
                  feasible_tolerance=FEASIBILITY_TOL, tolerances=TOLERANCES,
                  cutoff_steps=round(cutoff / DT), dwell_steps=round((.04 if profile == "smoke" else 1.) / DT),
                  angle="raw unwrapped dynamics; sin/cos tracking; principal-angle settling",
                  decay=dict(window_seconds=2., envelope_tol_multiple=4., noise_floor=.05,
                             min_points=20),
                  treatment="nominal", seed=EVAL_SEED,
                  cases=cases, jobs=list(jobs.values()), comparisons=comparisons)
    # Hardware-specific equilibrium evaluation is recorded but excluded from the config hash.
    return dict(design=design, config_hash=hash_object(design), raw_equilibrium_residual=residual,
                prepared_by=environment(device))


def load_manifest(output, *, check_sources=False):
    manifest = read(output / "manifest.json")
    design = manifest["design"]
    if design["schema"] != SCHEMA or hash_object(design) != manifest["config_hash"]:
        raise ValueError("Invalid manifest schema or configuration hash")
    if check_sources and design["source_hashes"] != source_identity():
        raise ValueError("Study sources have changed since the manifest was frozen")
    return manifest


def save_manifest(output, manifest):
    with lock(output / "locks" / "manifest.lock") as acquired:
        if not acquired:
            raise ValueError("Manifest preparation is already running")
        path = output / "manifest.json"
        if path.exists():
            if load_manifest(output)["config_hash"] != manifest["config_hash"]:
                raise ValueError("Output already contains a different configuration")
        else:
            if any((output / "cases").glob("*.json")):
                raise ValueError("Output contains results without a manifest")
            atomic_write(path, manifest)


def result_path(output, job):
    return output / "cases" / f"{job['id']}.json"


def load_result(output, job, config_hash, cutoff=None):
    path = result_path(output, job)
    if not path.exists():
        return None
    result = read(path)
    if (result.get("config_hash") != config_hash or result.get("job") != job or
            len(result.get("states", [])) != len(result.get("forces", [])) + 1 or
            len(result.get("steps", [])) != len(result.get("forces", [])) or
            (cutoff is not None and len(result.get("forces", [])) != cutoff)):
        raise ValueError(f"Invalid or incompatible result: {path}")
    return result


def run_episode(job, case, transition, design, gain):
    clock = time.perf_counter()
    planner = Planner(transition, job["horizon"], job["mesh"], Budget(**job["budget"]), gain)
    state = np.array(case["initial"])
    states, forces, diagnostics = [state.tolist()], [], []
    for k in range(design["cutoff_steps"]):
        if not np.isfinite(state).all():
            forces.append(None)
            states.append([None] * 4)
            diagnostics.append(dict(reason="plant_nonfinite", fallback=False, timeout=False,
                                    nonfinite_trials=0, solve_seconds=None, saturation=False,
                                    actuator_violation=False, cart_violation=False))
            continue
        rng = np.random.default_rng(np.random.SeedSequence([case["seed"], k]))
        proposed, step = planner.solve(state, rng)
        applied = float(np.clip(proposed, -FORCE_LIMIT, FORCE_LIMIT))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            state = plant_step(state, applied)
        forces.append(applied)
        finite = np.isfinite(state).all()
        states.append(state.tolist() if finite else [None] * 4)
        step.update(actuator_violation=bool(abs(proposed) > FORCE_LIMIT + FEASIBILITY_TOL),
                    saturation=bool(abs(applied) >= FORCE_LIMIT - 1e-6),
                    cart_violation=bool(finite and np.any(
                        np.abs(state[:2]) > np.array(CART_LIMITS) + FEASIBILITY_TOL)),
                    plant_nonfinite=not finite,
                    plant_outside_collection_box=bool(finite and np.any(np.abs(state) > COLLECTION_BOX)))
        diagnostics.append(step)
    return dict(job=job, states=states, forces=forces, steps=diagnostics,
                wall_seconds=time.perf_counter() - clock)


def work_queue(output, manifest, run_one):
    config_hash = manifest["config_hash"]
    cutoff = manifest["design"].get("cutoff_steps")
    groups = {}
    for job in manifest["design"]["jobs"]:
        groups.setdefault(job["case_id"], []).append(job)
    for case_id, jobs in groups.items():
        with lock(output / "locks" / f"group-{case_id}.lock") as owner:
            if not owner:
                continue
            for job in jobs:
                if load_result(output, job, config_hash, cutoff) is not None:
                    continue
                with lock(output / "locks" / f"{job['id']}.lock") as acquired:
                    if not acquired:
                        continue
                    result = run_one(job)
                    result["config_hash"] = config_hash
                    atomic_write(result_path(output, job), result)
                    yield job["id"]


def freeze_runtime(output, metadata):
    """Keep paired numerical/compute conditions consistent across restarts."""
    keys = ("python", "numpy", "scipy", "torch", "torch_threads", "cuda_build", "device_name", "capability")
    fingerprint = {k: metadata[k] for k in keys}
    # Normalize tuples to the JSON representation used by the persisted record.
    fingerprint = json.loads(json.dumps(fingerprint))
    path = output / "runtime.json"
    with lock(output / "locks" / "runtime.lock", wait=True):
        if path.exists():
            if read(path) != fingerprint:
                raise ValueError("Worker software or device class differs from the run's runtime.json")
        else:
            atomic_write(path, fingerprint)


def run(output, request):
    manifest = load_manifest(output, check_sources=True)
    design = manifest["design"]
    device = choose_device(request)
    transition, residual = check_model(device, design["checkpoint"], expected=manifest["raw_equilibrium_residual"])
    prediction_error = validate_known(device)
    metadata = environment(device)
    freeze_runtime(output, metadata)
    gain = fallback_gain()
    by_id = {case["id"]: case for case in design["cases"]}

    def run_one(job):
        episode = run_episode(job, by_id[job["case_id"]], transition, design, gain)
        return dict(**episode, environment=metadata, raw_equilibrium_residual=residual,
                    known_simulator_max_error=prediction_error)

    label = "smoke test" if design["profile"] == "smoke" else design["profile"]
    print(f"{label}: {device}, {len(design['jobs'])} planned episodes", flush=True)
    for job_id in work_queue(output, manifest, run_one):
        print(f"Completed {job_id}", flush=True)
    status(output)


def status(output):
    manifest = load_manifest(output)
    jobs = manifest["design"]["jobs"]
    pending, claimed = [], []
    for job in jobs:
        if load_result(output, job, manifest["config_hash"], manifest["design"]["cutoff_steps"]) is not None:
            continue
        claim = output / "locks" / f"{job['id']}.lock"
        if claim.exists():
            with lock(claim) as available:
                if not available:
                    claimed.append(job["id"])
                    continue
        pending.append(job["id"])
    print(json.dumps(dict(config_hash=manifest["config_hash"], planned=len(jobs),
                          completed=len(jobs)-len(pending)-len(claimed),
                          running=len(claimed), pending=len(pending)), indent=2))


def analyze(output, report):
    manifest = load_manifest(output)
    design = manifest["design"]
    return analyze_study(manifest, (load_result(output, job, manifest["config_hash"], design["cutoff_steps"])
                                    for job in design["jobs"]), report)


def eta(pilot, targets, workers, hours):
    manifest = load_manifest(pilot)
    design = manifest["design"]
    if design["profile"] != "pilot":
        raise ValueError("ETA requires a timing pilot manifest")
    cases = {case["id"]: case for case in design["cases"]}
    samples = {}
    devices = set()
    for job in design["jobs"]:
        result = load_result(pilot, job, manifest["config_hash"], design["cutoff_steps"])
        if result is None:
            raise ValueError("Complete all paired pilot cases before estimating ETA")
        key = (cases[job["case_id"]]["difficulty"], job["arm"])
        samples.setdefault(key, []).append(result["wall_seconds"] / design["cutoff_steps"])
        devices.add(result["environment"]["device_name"])
    if len(devices) != 1:
        raise ValueError("Use a homogeneous-device pilot for extrapolation")
    print(f"Pilot hardware: {next(iter(devices))}. Estimate assumes {workers} equivalent workers.")
    print("Pilot wall seconds per step by stratum and planner (median / p95):")
    for key, observed in samples.items():
        print(f"  {' / '.join(key)}: {np.median(observed):.4f} / {np.percentile(observed, 95):.4f}")
    total_high = 0.
    for target in targets:
        proposed = load_manifest(target)["design"]
        same_model = (proposed["model"], proposed["checkpoint"]) == (design["model"], design["checkpoint"])
        if not same_model or proposed["source_hashes"] != design["source_hashes"]:
            raise ValueError("Run a pilot for the matching code and prediction model")
        strata = {case["id"]: case["difficulty"] for case in proposed["cases"]}
        estimate = np.zeros(2)
        for job in proposed["jobs"]:
            observed = samples[strata[job["case_id"]], job["arm"]]
            horizon_factor = job["horizon"] / 30
            mesh_factor = max(1., job["mesh"] / (1 if job["arm"] == "quadratic" else 8))
            budget = job["budget"]
            work_factor = budget["starts"] * budget["iterations"] / (4 * 16)
            per_step = np.percentile(observed, (50, 95)) * horizon_factor * mesh_factor * work_factor
            if budget["seconds"] is not None:
                per_step = np.repeat(budget["seconds"] + max(observed) / 4, 2)
            estimate += per_step
        estimate *= proposed["cutoff_steps"] / (3600 * workers)
        total_high += estimate[1]
        print(f"{target}: {len(proposed['jobs'])} episodes, ETA {estimate[0]:.2f}–{estimate[1]:.2f} h")
        if estimate[1] > hours and proposed["profile"] == "primary":
            print("The small profile retains all strata with eight paired IDs per stratum.")
    print(f"Combined high estimate: {total_high:.2f} h for a {hours:g} h budget.")
    print("Extrapolation uses early-episode pilot timing and approximate sensitivity scaling.")


def preflight(args):
    devices = ([torch.device("cpu")] + [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
               if args.device == "auto" else [torch.device(args.device)])
    identity = checkpoint_identity(args.checkpoint) if args.model == "learned" else None
    checks = []
    for device in devices:
        try:
            probe_device(device)
            _, residual = check_model(device, identity)
            checks.append(dict(**environment(device), known_simulator_max_error=validate_known(device),
                               raw_equilibrium_residual=residual, usable=True))
        except (RuntimeError, AssertionError) as error:
            checks.append(dict(device=str(device), usable=False, error=str(error)))
    print(json.dumps(dict(test="CLI preflight", checkpoint=identity, checks=checks, dt=DT,
                          force_limit=FORCE_LIMIT, tolerances=TOLERANCES, cart_limits=CART_LIMITS,
                          dwell_seconds=1., cutoff_seconds=14.), indent=2))
    if not any(record["usable"] for record in checks):
        raise ValueError("No usable device")


def positive_float(value):
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite value")
    return parsed


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "manifest", "dry-run"):
        command = commands.add_parser(name)
        command.add_argument("--model", choices=("known", "learned"), default="known")
        command.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
        command.add_argument("--device", default="cpu")
        if name != "preflight":
            command.add_argument("--profile", choices=PROFILES, required=True)
            command.add_argument("--match-seconds", type=positive_float, default=.25)
            if name == "manifest":
                command.add_argument("--output", type=Path, required=True)
    for name in ("execute", "resume", "status", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name in ("execute", "resume"):
            command.add_argument("--device", default="auto")
        if name == "analyze":
            command.add_argument("--report", type=Path)
    command = commands.add_parser("eta")
    command.add_argument("--pilot", type=Path, required=True)
    command.add_argument("--target", type=Path, required=True, nargs="+")
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--hours", type=positive_float, default=48.)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    try:
        if args.command == "preflight":
            preflight(args)
        elif args.command in ("manifest", "dry-run"):
            device = choose_device(args.device)
            validate_known(device)
            manifest = create_manifest(args.profile, args.model, args.checkpoint, args.match_seconds, device)
            if args.command == "manifest":
                save_manifest(args.output, manifest)
            printable = dict(manifest, test="CLI dry-run") if args.command == "dry-run" else manifest
            print(json.dumps(printable, indent=2, allow_nan=False))
            design = manifest["design"]
            print(f"{len(design['cases'])} paired IDs, {len(design['jobs'])} planned episodes.", file=sys.stderr)
            print(f"dt={DT} s, dwell={design['dwell_steps'] * DT:g} s, "
                  f"cutoff={design['cutoff_steps'] * DT:g} s, tolerances={TOLERANCES} (m, m/s, rad, rad/s).",
                  file=sys.stderr)
        elif args.command in ("execute", "resume"):
            run(args.output, args.device)
        elif args.command == "status":
            status(args.output)
        elif args.command == "eta":
            if args.workers < 1:
                raise ValueError("Workers must be positive")
            eta(args.pilot, args.target, args.workers, args.hours)
        else:
            analyze(args.output, args.report or args.output / "report")
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
