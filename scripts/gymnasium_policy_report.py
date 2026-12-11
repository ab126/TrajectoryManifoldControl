"""Rebuild the paired policy-search report from locked selections and saved episodes."""

from itertools import combinations

import numpy as np

from scripts.gymnasium_policy_search import episode_file, fingerprint, read_row
from scripts.gymnasium_study import read_json

METRICS = (
    ("success", "Success"),
    ("time_steps", "Time (steps)"),
    ("normalized_time", "Time / limit"),
    ("normalized_tracking", "Tracking error"),
    ("input_effort", "Input effort"),
    ("violations", "Violations"),
    ("fallback_fraction", "Fallback"),
    ("p95_solve_ms", "Episode p95 solve (ms)"),
)
ROLES = ("default", "global", "individual")


def atomic_csv(path, rows):
    from scripts.gymnasium_report import write_csv

    temp = path.with_suffix(".tmp")
    write_csv(temp, rows)
    temp.replace(path)


def report(path):
    manifest = read_json(path / "manifest.json")
    design = manifest["design"]
    selection = read_json(path / "selected.json")
    if manifest["run_id"] != fingerprint(design) or selection["run_id"] != manifest["run_id"]:
        raise ValueError("Manifest or locked selection identity mismatch")
    all_rows, pairs, summary = [], [], []
    cache = {}
    for method, picked in selection["objectives"].items():
        for name, roles in picked["roles"].items():
            prefix = dict(objective=method, system=name)
            grouped = {role: [] for role in ROLES}
            for seed in design["seeds"]["test"]:
                paired = {}
                for role in ROLES:
                    choice = roles[role]
                    config_id = choice["config_id"]
                    system = design["systems"][name]
                    if (system["aliases"][method][choice["candidate"]] != config_id
                            or system["configs"][method][config_id]["checkpoint"] != choice["checkpoint"]
                            or system["configs"][method][config_id]["settings"] != choice["settings"]):
                        raise ValueError(f"Invalid locked selection for {method} {name} {role}")
                    key = (method, name, config_id, "test", seed)
                    if key not in cache:
                        cache[key] = read_row(path, key, manifest)
                        del cache[key]["trajectory"]
                    paired[role] = cache[key]
                    grouped[role].append(cache[key])
                if len({row["reset_id"] for row in paired.values()}) != 1:
                    raise ValueError(f"Unpaired test reset: {name}, seed {seed}")
                for baseline, comparison in combinations(ROLES, 2):
                    left, right = paired[baseline]["metrics"], paired[comparison]["metrics"]
                    pairs.append(dict(**prefix, seed=seed, baseline=baseline, comparison=comparison,
                                      **{key: right[key] - left[key]
                                         if left[key] is not None and right[key] is not None else None
                                         for key, _ in METRICS}))
            for role, rows in grouped.items():
                means = {}
                for key, _ in METRICS:
                    values = [row["metrics"][key] for row in rows if row["metrics"][key] is not None]
                    means[key] = float(np.mean(values)) if values else None
                times = [solve["search_seconds"] for row in rows for solve in row["solves"]]
                summary.append(dict(**prefix, role=role, episodes=len(rows), **means,
                                    pooled_p95_solve_ms=float(np.percentile(times, 95) * 1000) if times else None))
    for file in sorted((path / "episodes").glob("*/*/*/*/*.json")):
        method, system, config_id, split, seed = file.relative_to(path / "episodes").parts
        key = (method, system, config_id, split, int(seed.removesuffix(".json")))
        if key[4] not in design["seeds"][split] or (split == "test" and key not in cache):
            raise ValueError(f"Unexpected episode in policy search: {file}")
        row = cache.get(key) or read_row(path, key, manifest)
        all_rows.append({**{field: value for field, value in row.items()
                            if field not in {"trajectory", "solves", "metrics"}}, **row["metrics"],
                         "trajectory_file": str(episode_file(path, *key).relative_to(path))})
    delta_summary = []
    for item in summary:
        for baseline in ROLES[:ROLES.index(item["role"])]:
            matched = [row for row in pairs if row["objective"] == item["objective"]
                       and row["system"] == item["system"] and row["comparison"] == item["role"]
                       and row["baseline"] == baseline]
            means = {}
            for key, _ in METRICS:
                values = [row[key] for row in matched if row[key] is not None]
                means[key] = float(np.mean(values)) if values else None
            delta_summary.append(dict(objective=item["objective"], system=item["system"], baseline=baseline,
                                      comparison=item["role"], pairs=len(matched), **means))
    atomic_csv(path / "episodes.csv", all_rows)
    atomic_csv(path / "test-summary.csv", summary)
    atomic_csv(path / "test-pairs.csv", pairs)
    atomic_csv(path / "test-deltas.csv", delta_summary)
    labels = [label for _, label in METRICS]

    def display(value):
        return "—" if value is None else f"{value:.4g}"

    def table(headers, rows):
        return ["| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
                *("| " + " | ".join(map(str, row)) + " |" for row in rows)]

    lines = ["# Gymnasium TMC policy search", "",
             f"Profile **{design['profile']}** with {len(design['seeds']['test'])} paired test seeds per system.", "",
             "[Locked selections and effective configs](selected.json) · [Episode rows](episodes.csv) · "
             "[Test summary](test-summary.csv) · [Paired rows](test-pairs.csv) · [Mean paired deltas](test-deltas.csv)", "",
             "Rates are fractions. Failed episodes contribute the full time limit. Solve timing uses search attempts. "
             "Episode p95 is averaged across episodes with attempts, and pooled p95 uses all attempts in the arm.", "",
             "## Test means", ""]
    lines += table(["Objective", "System", "Arm", *labels, "Pooled p95 solve (ms)"],
                   [(row["objective"], row["system"], row["role"], *(display(row[key]) for key, _ in METRICS),
                     display(row["pooled_p95_solve_ms"])) for row in summary])
    lines += ["", "## Mean paired test differences", "",
              "Each difference is the comparison value minus the baseline value on the same seed. "
              "Timing differences use seeds with solve attempts in both arms.", ""]
    lines += table(["Objective", "System", "Comparison − baseline", "Pairs", *labels],
                   [(row["objective"], row["system"], f"{row['comparison']} − {row['baseline']}", row["pairs"],
                     *(display(row[key]) for key, _ in METRICS)) for row in delta_summary])
    target = path / "REPORT.md"
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(target)
    print(f"Report written to {target} ({len(all_rows)} unique episodes, {len(pairs)} paired differences)", flush=True)
