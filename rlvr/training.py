import random
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import torch

from .data import training_order
from .io import atomic_write, fingerprint, read_json, stable_seed, write_json
from .objective import grpo_loss, group_advantages, select_direction, select_mask
from .policy import Policy


def numbered_path(root, kind, update, suffix):
    return Path(root) / kind / f"P_{update:04d}.{suffix}"


def adapter_path(root, update):
    return numbered_path(root, "history", update, "pt")


def checkpoint_path(root, update):
    return numbered_path(root, "checkpoints", update, "pt")


def metric_path(root, update):
    return numbered_path(root, "metrics", update, "json")


def save_tensor_file(path, value):
    atomic_write(path, lambda pending: torch.save(value, pending))


def load_tensor_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def latest_checkpoint(root, start):
    for path in sorted((Path(root) / "checkpoints").glob("P_*.pt"), reverse=True):
        update = int(path.stem.removeprefix("P_"))
        if update == start or metric_path(root, update).exists():
            return update
    raise FileNotFoundError(f"No committed checkpoint in {root}")


def experiment_identity(config, prompt, manifest, tiny):
    return {"config": config, "prompt": prompt, "data_sha256": manifest["sha256"], "tiny": tiny}


def initialize(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def restore(policy, optimizer, root, update):
    checkpoint = load_tensor_file(checkpoint_path(root, update))
    if checkpoint["update"] != update:
        raise ValueError("Checkpoint filename and metadata disagree")
    policy.load_adapter(load_tensor_file(adapter_path(root, update)))
    optimizer.load_state_dict(checkpoint["optimizer"])
    random.setstate(checkpoint["python_rng"])
    torch.random.set_rng_state(checkpoint["torch_rng"])
    if policy.device.type == "cuda":
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], policy.device)
    return checkpoint["cursor"]


def save_checkpoint(policy, optimizer, root, update, cursor):
    save_tensor_file(checkpoint_path(root, update), {
        "update": update,
        "cursor": cursor,
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(policy.device) if policy.device.type == "cuda" else None,
    })


def check_history(root, update, depth):
    for step in range(max(0, update - depth), update + 1):
        if not adapter_path(root, step).is_file():
            raise FileNotFoundError(adapter_path(root, step))


def selected_stats(mask, advantages):
    picked = advantages[mask]
    return {
        "positive": float((picked > 0).float().mean()),
        "negative": float((picked < 0).float().mean()),
        "zero": float((picked == 0).float().mean()),
    }


def train_round(policy, optimizer, config, questions, *, seed, update, arm, root):
    group_size = config["rollout"]["samples_per_prompt"]
    settings = config["optim"]
    microbatch = settings["microbatch"]
    policy.synchronize()
    policy.reset_memory_stats()
    begin = perf_counter()
    responses = list(policy.rollout(questions, group_size, stable_seed(seed, update, "rollout")))
    rewards = torch.tensor([row.reward for row in responses])
    advantages = group_advantages(rewards, group_size, settings["advantage_epsilon"])
    lengths = torch.tensor([len(row.tokens) for row in responses])
    per_token = torch.repeat_interleave(advantages, lengths)
    policy.synchronize()
    after_rollout = perf_counter()

    old, entropy = policy.score(responses, microbatch, entropy=arm == "ENT")
    if not torch.isfinite(old).all():
        raise RuntimeError("Rollout log-probs contain non-finite values")
    policy.synchronize()
    after_old = perf_counter()

    anchor = None
    if arm == "BASE":
        anchor, _ = policy.score(responses, microbatch, base=True)
    elif arm in ("LAG", "ALIGN"):
        lag = config["experiment"]["lag"]
        historical = load_tensor_file(adapter_path(root, update - lag))
        anchor, _ = policy.score(responses, microbatch, anchor=historical)
    policy.synchronize()
    after_anchor = perf_counter()
    mask_stream = "rand-mask" if arm == "RAND" else "mask-ties"
    generator = torch.Generator().manual_seed(stable_seed(seed, update, mask_stream))
    scoring_arm = "LAG" if arm == "ALIGN" else arm
    mask = select_mask(
        scoring_arm, old, config["experiment"]["keep_fraction"], generator,
        entropy=entropy, anchor=anchor,
    )
    if arm == "ALIGN":
        direction_rng = torch.Generator().manual_seed(stable_seed(seed, update, "direction-ties"))
        mask = select_direction(mask, old - anchor, per_token, direction_rng)
    after_mask = perf_counter()

    optimizer.zero_grad(set_to_none=True)
    policy.model.train()
    offset = 0
    actor_values = []
    losses = []
    for start in range(0, len(responses), microbatch):
        actor, _ = policy.logprobs(responses[start:start + microbatch])
        end = offset + actor.numel()
        loss = grpo_loss(
            actor, old[offset:end].to(policy.device), per_token[offset:end].to(policy.device),
            mask[offset:end].to(policy.device), old.numel(), settings["clip_epsilon"],
        )
        loss.backward()
        actor_values.append(actor.detach().cpu())
        losses.append(loss.detach().cpu())
        offset = end
    if offset != old.numel() or not any(p.grad is not None for p in policy.actor_parameters):
        raise RuntimeError("Actor token alignment or gradient check failed")
    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.actor_parameters, settings["max_grad_norm"], error_if_nonfinite=True
    )
    before_update_delta = torch.cat(actor_values) - old
    loss_value = float(torch.stack(losses).sum())
    if not torch.isfinite(before_update_delta).all() or not torch.isfinite(torch.tensor(loss_value)):
        raise RuntimeError("Non-finite actor log-prob or loss")
    optimizer.step()
    policy.model.eval()
    policy.synchronize()
    after_update = perf_counter()

    ratio = before_update_delta.exp()
    reward_groups = rewards.reshape(-1, group_size)
    count = len(responses)
    metric = {
        "question_ids": [question["id"] for question in questions],
        "valid_tokens": old.numel(),
        "selected_tokens": int(mask.sum()),
        "selected_advantage_fraction": selected_stats(mask, per_token),
        "mean_reward": float(rewards.float().mean()),
        "mixed_group_fraction": float(
            (reward_groups.min(1).values != reward_groups.max(1).values).float().mean()
        ),
        "parse_rate": sum(row.parsed for row in responses) / count,
        "eos_rate": sum(row.eos for row in responses) / count,
        "limit_rate": sum(row.at_limit for row in responses) / count,
        "truncation_rate": sum(row.at_limit and not row.eos for row in responses) / count,
        "loss": loss_value,
        "grad_norm": float(grad_norm),
        "max_abs_actor_minus_rollout_logp": float(before_update_delta.abs().max()),
        "ratio_outside_clip_fraction": float(
            ((ratio - 1).abs() > settings["clip_epsilon"]).float().mean()
        ),
        "peak_allocated_gib": policy.peak_gib(),
        "seconds": {
            "rollout_and_reward": after_rollout - begin,
            "rollout_scoring": after_old - after_rollout,
            "anchor_scoring": after_anchor - after_old,
            "mask": after_mask - after_anchor,
            "actor_update": after_update - after_mask,
        },
    }
    return metric, responses, old, mask


def train(config, prompt, manifest, args):
    from filelock import FileLock

    root = Path(args.out)
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root.with_name(root.name + ".lock")), timeout=0):
        _train_locked(config, prompt, manifest, args)


def _train_locked(config, prompt, manifest, args):
    root = Path(args.out)
    settings = config["experiment"]
    depth = max(24, settings["lag"])
    identity = experiment_identity(config, prompt, manifest, args.tiny)
    metadata = {"identity": identity, "seed": args.seed, "arm": args.arm}
    if args.resume or args.fork:
        parent = root if args.resume else Path(args.fork)
        previous = read_json(parent / "run.json")
        if previous["identity"] != identity or previous["seed"] != args.seed:
            raise ValueError("Checkpoint experiment identity or seed differs")
        if args.resume:
            if previous["arm"] != args.arm:
                raise ValueError("Resume requires the original arm")
            start = previous["start_update"]
            update = latest_checkpoint(root, start)
        else:
            if previous["arm"] != "ALL" or previous["start_update"] != 0:
                raise ValueError("Fork requires a common ALL trajectory starting from P_0")
            start = update = settings["warmup"]
            if not metric_path(parent, update).is_file():
                raise ValueError(f"Fork requires the committed warm-up checkpoint P_{update}")
        check_history(parent, update, depth)
    else:
        if args.arm != "ALL":
            raise ValueError("Start an ALL warm-up first, then use --fork for selective arms")
        start = update = 0

    if args.until <= update:
        raise ValueError(f"--until must exceed current completed update P_{update}")
    if args.arm in ("LAG", "ALIGN") and update < settings["lag"]:
        raise ValueError("The starting checkpoint must have enough history for the configured lag")
    if root.exists() and not args.resume:
        raise FileExistsError(root)
    order = training_order(manifest, args.seed)
    batch_size = config["rollout"]["prompts_per_round"]
    if args.until * batch_size > len(order):
        raise ValueError("Training request exceeds the no-replacement question pool")
    initialize(args.seed)
    policy = Policy.from_config(config, prompt, tiny=args.tiny)
    optimizer = torch.optim.AdamW(
        policy.actor_parameters, lr=config["optim"]["learning_rate"], weight_decay=0.0
    )
    cursor = restore(policy, optimizer, parent, update) if args.resume or args.fork else 0
    if cursor != update * batch_size:
        raise ValueError("Checkpoint question cursor differs from the expected position")
    if not args.resume:
        metadata["start_update"] = start
        if args.fork:
            metadata["warmup_seconds"] = sum(
                read_json(metric_path(parent, i))["wall_seconds"] for i in range(1, start + 1)
            )
        root.mkdir(parents=True)
        if args.fork:
            for i in range(max(0, update - depth), update + 1):
                source = adapter_path(parent, i)
                atomic_write(adapter_path(root, i), lambda tmp: copyfile(source, tmp))
        else:
            save_tensor_file(adapter_path(root, 0), policy.adapter_state())
        save_checkpoint(policy, optimizer, root, update, cursor)
        write_json(root / "run.json", metadata)

    launch = perf_counter()
    for completed in range(update + 1, args.until + 1):
        begin = perf_counter()
        questions = order[cursor:cursor + batch_size]
        metric, responses, old, mask = train_round(
            policy, optimizer, config, questions, seed=args.seed, update=completed - 1,
            arm=args.arm, root=root,
        )
        cursor += batch_size
        saving = perf_counter()
        save_tensor_file(adapter_path(root, completed), policy.adapter_state())
        if args.trace:
            write_json(numbered_path(root, "rollouts", completed - 1, "json"), {
                "policy_update": completed - 1,
                "responses": [asdict(row) for row in responses],
                "logp_roll": old.tolist(),
                "mask": mask.tolist(),
            })
        hit_limit = args.max_hours is not None and perf_counter() - launch >= args.max_hours * 3600
        if completed % settings["checkpoint_every"] == 0 or completed == args.until or hit_limit:
            save_checkpoint(policy, optimizer, root, completed, cursor)
        policy.synchronize()
        end = perf_counter()
        metric["seconds"]["save"] = end - saving
        metric.update({
            "update": completed, "policy_update": completed - 1, "wall_seconds": end - begin,
            "seed": args.seed, "arm": args.arm, "model": config["model"],
            "identity_sha256": fingerprint(identity),
        })
        write_json(metric_path(root, completed), metric)
        print(f"P_{completed}: {metric['valid_tokens']} tokens, reward={metric['mean_reward']:.3f}, "
              f"loss={metric['loss']:.5f}, {metric['wall_seconds']:.2f}s", flush=True)
        if hit_limit:
            print(f"Run reached the time limit at P_{completed}.", flush=True)
            break
