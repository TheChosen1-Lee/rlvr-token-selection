from pathlib import Path
from statistics import mean
from time import perf_counter

from .io import read_json, stable_seed, write_json, write_jsonl
from .policy import Policy
from .training import adapter_path, experiment_identity, initialize, load_tensor_file, metric_path
from tqdm import tqdm


def load_run_policy(config, prompt, manifest, root):
    metadata = read_json(Path(root) / "run.json")
    tiny = metadata["identity"]["tiny"]
    if metadata["identity"] != experiment_identity(config, prompt, manifest, tiny):
        raise ValueError("Run and evaluation/diagnostic experiment identities differ")
    initialize(metadata["seed"])
    return Policy.from_config(config, prompt, tiny=tiny), metadata


def evaluate(config, prompt, manifest, args):
    output = Path(args.out)
    if output.suffix != ".jsonl":
        raise ValueError("Evaluation --out must end in .jsonl")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    questions = manifest["splits"][args.split]
    if args.limit is not None:
        if args.limit > len(questions):
            raise ValueError("Evaluation limit exceeds the frozen split")
        questions = questions[:args.limit]
    policy, metadata = load_run_policy(config, prompt, manifest, args.run)
    start = metadata["start_update"]
    if args.update < start or (args.update != start and not metric_path(args.run, args.update).exists()):
        raise ValueError("Evaluate a committed checkpoint from this run")
    policy.load_adapter(load_tensor_file(adapter_path(args.run, args.update)))
    seed = config["evaluation"]["seed"]
    policy.synchronize()
    begin = perf_counter()
    rows = []
    questions_per_batch = max(1, policy.generation_batch // args.samples)
    with tqdm(total=len(questions), desc=f"Eval P{args.update}", unit="q", dynamic_ncols=True) as bar:
        for batch_index, offset in enumerate(range(0, len(questions), questions_per_batch)):
            batch_questions = questions[offset:offset + questions_per_batch]
            batch_root_seed = stable_seed(seed, "eval-batch", batch_index)
            responses = list(policy.rollout(batch_questions, args.samples, batch_root_seed))
            expected = len(batch_questions) * args.samples
            if len(responses) != expected:
                raise RuntimeError(f"Expected {expected} evaluation responses, received {len(responses)}")

            for question_index, question in enumerate(batch_questions):
                request_start = question_index * args.samples
                group = responses[request_start:request_start + args.samples]
                batch_rng_seeds = [
                    stable_seed(
                        batch_root_seed,
                        ((request_start + sample_index) // policy.generation_batch)
                        * policy.generation_batch,
                    )
                    for sample_index in range(args.samples)
                ]
                rows.append({
                    "id": question["id"],
                    "generation_batch_seeds": batch_rng_seeds,
                    "rewards": [row.reward for row in group],
                    "parsed": [row.parsed for row in group],
                    "eos": [row.eos for row in group],
                    "at_limit": [row.at_limit for row in group],
                    "truncated": [row.at_limit and not row.eos for row in group],
                    "tokens": [len(row.tokens) for row in group],
                })
            bar.update(len(batch_questions))
    policy.synchronize()
    summary = {
        "seed": metadata["seed"],
        "arm": metadata["arm"],
        "update": args.update,
        "comparison": {
            "identity": metadata["identity"], "split": args.split,
            "count": len(questions), "samples": args.samples, "decoding_seed": seed,
            "generation_batch": policy.generation_batch,
            "sampling_scheme": "paired_batched_v1",
        },
        f"avg@{args.samples}": mean(mean(row["rewards"]) for row in rows),
        f"pass@{args.samples}": mean(any(row["rewards"]) for row in rows),
        "parse_rate": mean(mean(row["parsed"]) for row in rows),
        "eos_rate": mean(mean(row["eos"]) for row in rows),
        "limit_rate": mean(mean(row["at_limit"]) for row in rows),
        "truncation_rate": mean(mean(row["truncated"]) for row in rows),
        "elapsed_seconds": perf_counter() - begin,
    }
    write_jsonl(output, rows)
    write_json(output.with_suffix(".json"), summary)
    return {key: value for key, value in summary.items() if key != "comparison"}
