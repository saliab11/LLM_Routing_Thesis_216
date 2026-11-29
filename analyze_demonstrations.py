"""Summarize scoring-rule patterns and retrieval ranks from the published archive."""

import ast
from collections import Counter
import csv
from io import StringIO
import json
from statistics import mean
from zipfile import ZipFile

from data_io import DATA, read_rows, require


MODEL = "qwen3.5-397b-a17b"
GRAPH_NAMES = {
    "StraßenDistanz", "NodeDistanz", "Pfad", "__STREET_DISTANCES__", "__ACTIVE_ROUTE_STREETS__",
    "__ROUTING_GRAPH__", "__STREET_NODES__", "__NODE_COORDS__",
}
FUNCTION_TYPES = ("name-based", "uses route attributes", "uses graph helpers only or with name", "other")


def fixed_strings(node):
    """Recognize a literal string or collection of strings or dictionary keys."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, (ast.List, ast.Set, ast.Tuple, ast.Dict)):
        elements = node.keys if isinstance(node, ast.Dict) else node.elts
        return bool(elements) and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in elements)
    return False


def classify(source):
    """Inspect body references only. The archived model code is never executed."""
    function, = (node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "event_impact")
    nodes = [node for statement in function.body for node in ast.walk(statement)]
    args = function.args
    parameters = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if arg}
    reads = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    if reads & (parameters - {"name"}):
        return "uses route attributes"
    if reads & GRAPH_NAMES:
        return "uses graph helpers only or with name"

    constants = {target.id for node in nodes if isinstance(node, ast.Assign) and fixed_strings(node.value)
                 for target in node.targets if isinstance(target, ast.Name)}

    def name_matches(a, b):
        return (isinstance(a, ast.Name) and a.id == "name"
                and (fixed_strings(b) or (isinstance(b, ast.Name) and b.id in constants)))

    for comparison in (node for node in nodes if isinstance(node, ast.Compare)):
        pairs = zip([comparison.left, *comparison.comparators], comparison.ops, comparison.comparators)
        for left, op, right in pairs:
            if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) and (name_matches(left, right) or name_matches(right, left)):
                return "name-based"
    return "other"


def print_counts(group, functions):
    counts = Counter(classify(code) for code in functions)
    total = counts.total()
    print(f"{group} ({total} functions)")
    for kind in FUNCTION_TYPES:
        print(f"  {kind}: {counts[kind]}/{total} ({counts[kind] / total:.1%})")


def main():
    configs = sorted((row for row in read_rows(DATA / "runs.csv") if row["model"] == MODEL), key=lambda row: int(row["shots"]))
    require([int(row["shots"]) for row in configs] == [0, 1, 2, 3], "Expected zero- to three-shot larger-model runs")
    print("Name-based functions match route names against fixed strings and use neither other route attributes nor graph helpers.")
    with ZipFile(DATA / "generation_artifacts.zip") as archive:
        scenarios = json.loads(archive.read("inputs/ground_truth.json"))["benchmarks"]
        categories = {scene["id"]: scene["category"] for scene in scenarios}
        bank = json.loads(archive.read("inputs/one_shot_demos.json")) | json.loads(archive.read("inputs/few_shot_extra_demos.json"))
        require(len(categories) == len(scenarios) == 39 and bank.keys() == categories.keys(), "Unexpected scenario or bank coverage")
        print_counts("Reference bank", [entry["reference_function"] for entry in bank.values()])
        ranking = csv.DictReader(StringIO(archive.read("inputs/semantic_retrieval_ranking.csv").decode("utf-8-sig")))
        retrieval = {(row["test_scenario"], int(row["rank"])): row for row in ranking if int(row["rank"]) <= 3}
        require(retrieval.keys() == {(sid, rank) for sid in categories for rank in (1, 2, 3)}, "Incomplete top-three ranking")

        for config in configs:
            run, shots = int(config["run_id"]), int(config["shots"])
            functions = json.loads(archive.read(f"functions/main/run_{run:02d}.json"))
            require(len(functions) == 39 and {record["scenario"] for record in functions} == categories.keys(),
                    f"Unexpected function coverage for run {run}")
            for record in functions:
                sid = record["scenario"]
                selected = [retrieval[sid, rank]["retrieved_demo"] for rank in range(1, shots + 1)]
                require(record.get("selected_demo_ids", []) == selected and sid not in selected,
                        f"Saved demonstration order differs for run {run}/{sid}")
            print_counts(f"Qwen3.5 397B {shots}-shot", [record["generated_function"] for record in functions])

        for rank in (1, 2, 3):
            rows = [retrieval[sid, rank] for sid in categories]
            similarity = mean(float(row["cosine_similarity"]) for row in rows)
            different = sum(categories[row["test_scenario"]] != categories[row["retrieved_demo"]] for row in rows)
            print(f"MiniLM rank {rank}: mean cosine {similarity:.4f}, different category {different}/{len(rows)} ({different / len(rows):.1%})")


if __name__ == "__main__":
    main()
