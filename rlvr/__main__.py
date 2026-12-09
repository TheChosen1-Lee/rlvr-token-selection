import argparse
import json
import math
from pathlib import Path

from .io import read_json, write_json


ARMS = ("ALL", "RAND", "ENT", "LOWP", "BASE", "LAG", "ALIGN")


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return number


def positive(value):
    number = nonnegative(value)
    if not number:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number")
    return number


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m rlvr")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--prompt", type=Path, default=Path("configs/prompt.txt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    commands = parser.add_subparsers(dest="command", required=True)

    env = commands.add_parser("env", help="Inspect Python, dependencies, and CUDA precision support")
    env.add_argument("--out", type=Path)
    commands.add_parser("prepare", help="Freeze pinned datasets and validate questions")

    train = commands.add_parser("train", help="Train, fork a warm-up, or resume")
    train.add_argument("--arm", choices=ARMS, default="ALL")
    train.add_argument("--seed", type=nonnegative, default=17)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--until", type=positive, required=True, help="Absolute target update")
    train.add_argument("--trace", action="store_true", help="Store token-level rollouts")
    train.add_argument("--max-hours", type=seconds, help="Stop at the first round boundary after this limit")
    origin = train.add_mutually_exclusive_group()
    origin.add_argument("--resume", action="store_true")
    origin.add_argument("--fork", type=Path)
    train.set_defaults(tiny=False)

    evaluate = commands.add_parser("eval", help="Evaluate a committed adapter on a fixed split")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--update", type=nonnegative, required=True)
    evaluate.add_argument("--split", choices=("dev", "test", "p1"), required=True)
    evaluate.add_argument("--limit", type=positive)
    evaluate.add_argument("--samples", type=int, choices=(2, 4), default=2)
    evaluate.add_argument("--out", type=Path, required=True)

    probe = commands.add_parser("probe", help="Compare masks on shared fresh or recorded rollouts")
    probe.add_argument("--run", type=Path, required=True)
    probe.add_argument("--updates", type=nonnegative, nargs="+", required=True)
    probe.add_argument("--batches", type=positive, default=4)
    probe.add_argument("--replay", action="store_true", help="Reuse a committed rollout per update")
    probe.add_argument("--calibration-batches", type=positive,
                       help="Fit the offline retention target on this many leading replay batches")
    probe.add_argument("--out", type=Path, required=True)

    bootstrap = commands.add_parser("compare", help="Compute question-paired bootstrap intervals")
    bootstrap.add_argument("--left", type=Path, nargs="+", required=True)
    bootstrap.add_argument("--right", type=Path, nargs="+", required=True)
    bootstrap.add_argument("--level", type=float, choices=(0.8, 0.95), default=0.95)

    budget = commands.add_parser("budget", help="Estimate training GPU-hours for 128, 96, and 64 updates")
    budget.add_argument("--all-seconds", type=seconds, required=True)
    budget.add_argument("--arm-seconds", type=seconds, nargs=6, required=True, metavar="SECONDS",
                        help="Mean seconds per round in ALL RAND ENT LOWP BASE LAG order")
    match = commands.add_parser("match-time", help="Select checkpoints under a common branch time")
    match.add_argument("--runs", type=Path, nargs="+", required=True)
    match.add_argument("--until", type=positive, required=True)
    match.add_argument("--every-update", action="store_true",
                       help="Allow any committed history adapter instead of checkpoint_every multiples")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "env":
        from .environment import inspect_environment
        result = inspect_environment()
        if args.out:
            write_json(args.out, result)
    elif args.command == "match-time":
        from .analysis import match_time
        result = match_time(args.runs, args.until, every_update=args.every_update)
    else:
        config = read_json(args.config)
        if args.command == "budget":
            from .analysis import budget_estimate
            result = budget_estimate(
                args.all_seconds, args.arm_seconds, warmup=config["experiment"]["warmup"]
            )
        elif args.command == "compare":
            from .analysis import paired_bootstrap
            result = paired_bootstrap(
                args.left, args.right, config["evaluation"]["bootstrap_seed"], args.level
            )
        elif args.command == "prepare":
            from .data import prepare
            result = prepare(config, args.manifest)
        else:
            from .data import read_manifest
            prompt = args.prompt.read_text(encoding="utf-8").rstrip("\n")
            if prompt.count("{question}") != 1:
                raise ValueError("The prompt needs exactly one {question} field")
            manifest = read_manifest(args.manifest, config)
            if args.command == "train":
                from .training import train
                train(config, prompt, manifest, args)
                return
            if args.command == "eval":
                from .evaluation import evaluate
                result = evaluate(config, prompt, manifest, args)
            else:
                from .probes import run_probes
                result = run_probes(config, prompt, manifest, args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
