from itertools import combinations
from math import ceil, floor
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from .data import training_order
from .evaluation import load_run_policy
from .io import read_json, stable_seed, write_json
from .objective import group_advantages, select_direction, select_mask
from .policy import Response
from .training import adapter_path, load_tensor_file, metric_path, numbered_path


def q95(values):
    return float(torch.quantile(values, 0.95))


def coverage(mask, responses, advantages, limit):
    lengths = [len(row.tokens) for row in responses]
    expanded = torch.repeat_interleave(advantages, torch.tensor(lengths))
    short = torch.tensor([n <= limit / 2 for n in lengths for _ in range(n)])
    position = torch.tensor([4 * i // n for n in lengths for i in range(n)])
    groups = {
        "positive": expanded > 0, "zero": expanded == 0, "negative": expanded < 0,
        "short": short, "long": ~short,
        **{f"position_q{i + 1}": position == i for i in range(4)},
    }
    return {
        name: {"eligible": int(group.sum()), "selected": int((mask & group).sum())}
        for name, group in groups.items()
    }


def covered_fraction(covered, total):
    return covered / total if total else None


def summarize_retention(prefixes, calibration_batches):
    def fixed_count(prefix):
        return max(1, floor(0.20 * (prefix.numel() - 1)))

    def adaptive_count(prefix, target):
        size = prefix.numel() - 1
        if not prefix[-1]:
            return fixed_count(prefix)
        count = int(torch.searchsorted(prefix, prefix[-1] * target))
        return min(max(count, ceil(0.10 * size)), max(1, floor(0.40 * size)))

    calibration = prefixes[:calibration_batches]
    held_out = prefixes[calibration_batches:]
    fixed = sum(fixed_count(prefix) for prefix in calibration)
    target = min(
        (n / 20 for n in range(1, 21)),
        key=lambda q: abs(sum(adaptive_count(prefix, q) for prefix in calibration) - fixed),
    )

    def summarize(batch_prefixes):
        rows = []
        for prefix in batch_prefixes:
            count_fixed = fixed_count(prefix)
            count_adaptive = adaptive_count(prefix, target)
            rows.append({
                "valid": prefix.numel() - 1,
                "fixed": count_fixed,
                "adaptive": count_adaptive,
                "gradient_total": float(prefix[-1]),
                "fixed_gradient": float(prefix[count_fixed]),
                "adaptive_gradient": float(prefix[count_adaptive]),
            })
        total = sum(row["gradient_total"] for row in rows)
        valid = sum(row["valid"] for row in rows)
        return {
            "rows": rows,
            "fixed_retention": sum(row["fixed"] for row in rows) / valid,
            "adaptive_retention": sum(row["adaptive"] for row in rows) / valid,
            "fixed_gradient_coverage": covered_fraction(sum(row["fixed_gradient"] for row in rows), total),
            "adaptive_gradient_coverage": covered_fraction(sum(row["adaptive_gradient"] for row in rows), total),
        }

    return {
        "target_gradient_coverage": target,
        "calibration": summarize(calibration),
        "held_out": summarize(held_out),
    }


def probe_batch(policy, config, root, update, responses, seed, group_size):
    microbatch = config["optim"]["microbatch"]
    fraction = config["experiment"]["keep_fraction"]
    old, entropy = policy.score(responses, microbatch, entropy=True)
    anchors = {}
    timings = {}
    histories = {"self": update}
    histories.update({f"K{lag}": update - lag for lag in (8, 16, 24) if update >= lag})
    for label, step in [("BASE", None), *histories.items()]:
        policy.synchronize()
        policy.reset_memory_stats()
        begin = perf_counter()
        state = load_tensor_file(adapter_path(root, step)) if step is not None else None
        anchors[label], _ = policy.score(responses, microbatch, anchor=state, base=step is None)
        policy.synchronize()
        timings[label] = {"seconds": perf_counter() - begin, "peak_allocated_gib": policy.peak_gib()}

    def pick(arm, anchor=None, keep=fraction):
        stream = "rand-mask" if arm == "RAND" else "mask-ties"
        rng = torch.Generator().manual_seed(stable_seed(seed, stream))
        return select_mask(arm, old, keep, rng, entropy=entropy, anchor=anchor)

    masks = {arm: pick(arm) for arm in ("RAND", "ENT", "LOWP")}
    masks["BASE"] = pick("BASE", anchors["BASE"])
    for label in histories:
        if label != "self":
            for mode in ("LAG", "POS", "NEG"):
                masks[f"{label}_{mode}"] = pick(mode, anchors[label])
    advantages = group_advantages(
        torch.tensor([row.reward for row in responses]), group_size,
        config["optim"]["advantage_epsilon"],
    )
    per_token = torch.repeat_interleave(advantages, torch.tensor([len(row.tokens) for row in responses]))
    gradient = per_token.double().abs() * -torch.expm1(old.double())
    gradient_total = float(gradient.sum())
    prefix = None
    direction = {}
    sweep = {}
    if "K16" in anchors:
        anchor = anchors["K16"]
        difference = old - anchor
        absolute = masks["K16_LAG"]
        for label, align in (("ALIGN", True), ("OPPOSE", False)):
            rng = torch.Generator().manual_seed(stable_seed(seed, "direction-ties"))
            masks[label] = select_direction(absolute, difference, per_token, rng, align=align)
        strata = {
            "adv_pos_d_pos": (per_token > 0) & (difference > 0),
            "adv_pos_d_neg": (per_token > 0) & (difference < 0),
            "adv_neg_d_pos": (per_token < 0) & (difference > 0),
            "adv_neg_d_neg": (per_token < 0) & (difference < 0),
            "zero_adv": per_token == 0,
            "zero_difference_nonzero_adv": (per_token != 0) & (difference == 0),
        }
        for label, stratum in strata.items():
            direction[label] = {
                "eligible": int(stratum.sum()),
                **{name: int((masks[name] & stratum).sum()) for name in ("K16_LAG", "ALIGN", "OPPOSE")},
            }
        for keep in (0.10, 0.20, 0.40):
            selected = pick("LAG", anchor, keep=keep)
            sweep[str(keep)] = {
                "selected": int(selected.sum()),
                "adv_positive": int((selected & (per_token > 0)).sum()),
                "adv_negative": int((selected & (per_token < 0)).sum()),
                "adv_zero": int((selected & (per_token == 0)).sum()),
                "gradient_coverage": covered_fraction(float(gradient[selected].sum()), gradient_total),
            }
        rng = torch.Generator().manual_seed(stable_seed(seed, "mask-ties"))
        permutation = torch.randperm(old.numel(), generator=rng)
        positions = permutation[torch.argsort(difference[permutation].abs(), descending=True, stable=True)]
        prefix = torch.cat([gradient.new_zeros(1), gradient[positions].cumsum(0)])

    result = {
        "valid_tokens": old.numel(),
        "retained_tokens": int(masks["RAND"].sum()),
        "abs_change_p95": {name: q95((old - anchor).abs()) for name, anchor in anchors.items()},
        "overlap": {
            f"{label_a}/{label_b}": float((mask_a & mask_b).sum() / mask_a.sum())
            for (label_a, mask_a), (label_b, mask_b) in combinations(masks.items(), 2)
        },
        "coverage": {
            name: coverage(mask, responses, advantages, config["rollout"]["max_new_tokens"])
            for name, mask in masks.items()
        },
        "gradient_proxy_total": gradient_total,
        "gradient_coverage": {
            name: covered_fraction(float(gradient[mask].sum()), gradient_total)
            for name, mask in masks.items()
        },
        "direction_strata": direction,
        "retention_sweep": sweep,
        "anchor_cost": timings,
    }
    return result, prefix


def run_probes(config, prompt, manifest, args):
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    calibration = getattr(args, "calibration_batches", None)
    if calibration and (
        not args.replay or not 0 < calibration < len(args.updates)
        or min(args.updates) < 16 or len(set(args.updates)) != len(args.updates)
        or config["experiment"]["keep_fraction"] != 0.20
    ):
        raise ValueError("Offline retention needs distinct K=16 replay batches, a split, and 20% LAG")
    policy, metadata = load_run_policy(config, prompt, manifest, args.run)
    if metadata["arm"] != "ALL" or metadata["start_update"] != 0:
        raise ValueError("Use one common ALL trajectory starting from P_0")
    batch_size = config["rollout"]["prompts_per_round"]
    group_size = config["rollout"]["samples_per_prompt"]
    seed = metadata["seed"]
    order = training_order(manifest, stable_seed(seed, "probe-questions"))
    if not args.replay and args.batches * batch_size > len(order):
        raise ValueError("Probe request exceeds the frozen training pool")
    results = []
    prefixes = []
    for update in args.updates:
        if update and not metric_path(args.run, update).is_file():
            raise ValueError(f"P_{update} is not committed")
        policy.load_adapter(load_tensor_file(adapter_path(args.run, update)))
        if args.replay:
            if not metric_path(args.run, update + 1).is_file():
                raise ValueError(f"No committed round generated by P_{update}")
            trace = read_json(numbered_path(args.run, "rollouts", update, "json"))
            batches = [[Response(**row) for row in trace["responses"]]]
        else:
            batches = [
                list(policy.rollout(
                    order[i * batch_size:(i + 1) * batch_size],
                    group_size, stable_seed(seed, "probe-rollout", i),
                ))
                for i in range(args.batches)
            ]
        for i, responses in enumerate(batches):
            result, prefix = probe_batch(
                policy, config, args.run, update, responses, stable_seed(seed, "probe-mask", i),
                group_size,
            )
            result.update({
                "update": update, "batch": i,
                "question_ids": list(dict.fromkeys(row.question_id for row in responses)),
            })
            results.append(result)
            if calibration:
                prefixes.append(prefix)
    payload = {"seed": seed, "replay": args.replay, "batches": results}
    if calibration:
        payload["adaptive_retention"] = summarize_retention(prefixes, calibration)
        informative = [
            row for row in results if row["gradient_proxy_total"] > 0
            and all(row["coverage"]["K16_LAG"][sign]["selected"] > 0 for sign in ("positive", "negative"))
        ]
        overlaps = [row["overlap"]["K16_LAG/ALIGN"] for row in informative]
        payload["direction_check"] = {
            "informative_batches": len(overlaps),
            "mean_lag_align_overlap": mean(overlaps) if overlaps else None,
        }
    write_json(args.out, payload)
    return {"probe_batches": len(results)}
