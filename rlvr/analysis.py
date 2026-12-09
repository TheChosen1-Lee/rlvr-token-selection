import random
import statistics
from pathlib import Path

from .io import read_json, read_jsonl


def paired_bootstrap(left, right, seed, level=0.95, iterations=2000):
    if len(left) != len(right) or not left:
        raise ValueError("Provide the same number of paired treatment and control evaluations")
    seed_effects = []
    question_effects = []
    expected = None
    paired_seeds = set()
    for treatment, control in zip(left, right):
        a = read_json(treatment.with_suffix(".json"))
        b = read_json(control.with_suffix(".json"))
        if a["comparison"] != b["comparison"] or a["seed"] != b["seed"]:
            raise ValueError("The evaluation inputs, decoding settings, or training seeds differ")
        identity = (a["comparison"], a["arm"], b["arm"])
        if expected is None:
            expected = identity
        if identity != expected or a["seed"] in paired_seeds:
            raise ValueError("All pairs must use the same comparison and distinct training seeds")
        paired_seeds.add(a["seed"])
        treatment_rows = read_jsonl(treatment)
        control_rows = read_jsonl(control)
        ids = [row["id"] for row in treatment_rows]
        if not ids or ids != [row["id"] for row in control_rows]:
            raise ValueError("Question IDs differ between paired files")
        if question_effects and ids != question_effects[0][0]:
            raise ValueError("Question IDs differ between training seeds")
        differences = [
            statistics.mean(a["rewards"]) - statistics.mean(b["rewards"])
            for a, b in zip(treatment_rows, control_rows)
        ]
        seed_effects.append({"seed": a["seed"], "difference": statistics.mean(differences)})
        question_effects.append((ids, differences))
    effects = list(map(statistics.mean, zip(*(row[1] for row in question_effects))))
    rng = random.Random(seed)
    count = len(effects)
    means = sorted(sum(rng.choices(effects, k=count)) / count for _ in range(iterations))
    tail = (1 - level) / 2
    return {
        "mean_difference": statistics.mean(effects),
        "per_seed": seed_effects,
        "interval": [means[int(tail * iterations)], means[min(iterations - 1, int((1 - tail) * iterations))]],
        "level": level,
        "bootstrap_replicates": iterations,
        "question_count": count,
    }


def budget_estimate(warmup_seconds, arm_seconds, *, warmup=24):
    return [
        {
            "total_updates": updates,
            "gpu_hours": 1.2 * (2 * warmup * warmup_seconds
                                 + 2 * (updates - warmup) * sum(arm_seconds)) / 3600,
        }
        for updates in (128, 96, 64)
    ]


def match_time(runs, until, *, every_update=False):
    selections = []
    config_identity = None
    for root in map(Path, runs):
        metadata = read_json(root / "run.json")
        start = metadata["start_update"]
        identity = metadata["identity"]
        stride = identity["config"]["experiment"]["checkpoint_every"]
        if config_identity is None:
            config_identity = identity
        if start <= 0 or until <= start or identity != config_identity:
            raise ValueError("Expected forked runs from one experiment and a shared target update")
        elapsed = 0.0
        candidates = [(start, elapsed)]
        for update in range(start + 1, until + 1):
            name = f"P_{update:04d}"
            elapsed += read_json(root / "metrics" / f"{name}.json")["wall_seconds"]
            if every_update:
                ready = (root / "history" / f"{name}.pt").is_file()
            else:
                ready = update % stride == 0 and (root / "checkpoints" / f"{name}.pt").is_file()
            if ready:
                candidates.append((update, elapsed))
        selections.append((root, metadata, elapsed, candidates))
    cohorts = {(meta["seed"], meta["arm"]) for _, meta, _, _ in selections}
    if len(cohorts) != len(selections):
        raise ValueError("Each seed/arm combination must occur once")
    budget = min(row[2] for row in selections)
    result = []
    for root, metadata, _, candidates in selections:
        update, used = max(pair for pair in candidates if pair[1] <= budget)
        result.append({
            "run": str(root), "seed": metadata["seed"], "arm": metadata["arm"], "update": update,
            "branch_budget_seconds": budget, "branch_seconds": used,
            "unused_seconds": budget - used,
            "with_warmup_seconds": used + metadata["warmup_seconds"],
        })
    return result
