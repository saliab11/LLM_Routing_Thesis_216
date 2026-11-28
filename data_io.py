"""Load and validate the frozen experiment inputs without network access."""

import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DISTRIBUTED = {
    "strong_wind_exposure", "dense_fog_traffic", "snow_ice_accumulation", "heatwave_sun_exposure",
    "heavy_rain_surface_runoff", "autumn_leaf_accumulation", "visiting_hours_parking_exodus",
}
BASELINE = dict(run_id=0, model="No-change baseline", shots=0, selection="constant_1", random_seed=None)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_score(value):
    if value == "":
        return None
    score = int(value)
    require(1 <= score <= 10, f"Score outside 1–10: {value}")
    return score


def reference_sets():
    payload = json.loads((DATA / "ground_truth_216.json").read_text(encoding="utf-8"))
    entries = payload["benchmarks"]
    cases = {entry["id"]: entry["category"] for entry in entries}
    with ZipFile(DATA / "generation_artifacts.zip") as archive:
        features = json.loads(archive.read("inputs/routing_graph.json"))["features"]
    edges = {str(f["id"]): f["properties"]["name"] for f in features if f["geometry"]["type"] == "LineString"}
    require(len(entries) == len(cases) == 39 and len(edges) == 52 and DISTRIBUTED <= cases.keys(),
            "Unexpected scenario or graph coverage")
    explicit = {}
    for entry in entries:
        for edge, label in entry["ground_truth"].items():
            score = label["score"]
            require(label["edge_name"] == edges[edge] and type(score) is int and 1 <= score <= 10,
                    f"Invalid label for {entry['id']} / {edge}")
            explicit[entry["id"], edge] = score
    require(len(explicit) == 216 and sum(s >= 2 for s in explicit.values()) == 170,
            "Expected 216 reviewed labels, 170 affected")
    complete = {(sid, edge): explicit.get((sid, edge), 1) for sid in cases for edge in edges}
    return cases, {"primary_explicit_216": explicit, "full_network_2028": complete}


def main_inputs():
    cases, scopes = reference_sets()
    configs = {0: BASELINE}
    for row in read_rows(DATA / "runs.csv"):
        run = int(row["run_id"])
        require(run not in configs, f"Duplicate run {run}")
        configs[run] = dict(run_id=run, model=row["model"], shots=int(row["shots"]),
                            selection=row["selection"], random_seed=int(row["random_seed"]) if row["random_seed"] else None)
    require(configs.keys() == set(range(18)), "Expected all 17 main configurations")
    by_run = {run: {} for run in configs if run}
    full = scopes["full_network_2028"]
    for row in read_rows(DATA / "main_predictions.csv.gz"):
        run = int(row["run_id"])
        key = row["scenario_id"], row["edge_id"]
        require(key in full and key not in by_run[run], f"Unexpected or duplicate prediction: {run}/{key}")
        by_run[run][key] = read_score(row["predicted_score"])
    require(all(scores.keys() == full.keys() for scores in by_run.values()), "Incomplete full-network predictions")
    by_run[0] = dict.fromkeys(full, 1)
    return cases, scopes, configs, by_run
