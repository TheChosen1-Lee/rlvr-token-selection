import hashlib
import random
import unicodedata
from itertools import combinations
from pathlib import Path

from .io import fingerprint, read_json, stable_seed, write_json
from .reward import reference_answer


def normalized_question(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def ranked_ids(split, count):
    return sorted(range(count), key=lambda index: hashlib.sha256(
        f"token-grpo-v1|{split}|{index}".encode()
    ).hexdigest())


def freeze_splits(train, test, symbolic, revisions, *, dev_size=512, test_size=384):
    test_by_text = {}
    for index, row in enumerate(test):
        test_by_text.setdefault(normalized_question(row["question"]), []).append(index)

    p1 = {}
    source_ids = set()
    for row in symbolic:
        if row["instance"] != 0:
            continue
        template = row["id"]
        source = test_by_text.get(normalized_question(row["original_question"]), [])
        if len(source) != 1 or source[0] != row["original_id"]:
            raise ValueError(f"P1 template {template} has an inconsistent GSM8K source: {source}")
        if template in p1 or source[0] in source_ids:
            raise ValueError(f"Duplicate P1 template or GSM8K source: {template}")
        source_ids.add(source[0])
        p1[template] = {
            "id": f"p1:{template}:0",
            "question": row["question"],
            "answer": reference_answer(row["answer"]),
            "source_id": f"test:{source[0]}",
        }

    def gsm_rows(dataset, split, indices):
        return [
            {
                "id": f"{split}:{index}",
                "question": dataset[index]["question"],
                "answer": reference_answer(dataset[index]["answer"]),
            }
            for index in indices
        ]

    train_order = ranked_ids("train", len(train))
    test_order = [index for index in ranked_ids("test", len(test)) if index not in source_ids]
    if len(train_order) <= dev_size or len(test_order) < test_size:
        raise ValueError("Dataset too small for the requested frozen split sizes")
    splits = {
        "train": gsm_rows(train, "train", train_order[dev_size:]),
        "dev": gsm_rows(train, "train", train_order[:dev_size]),
        "test": gsm_rows(test, "test", test_order[:test_size]),
        "p1": [p1[index] for index in sorted(p1)],
    }
    for (left, rows_a), (right, rows_b) in combinations(splits.items(), 2):
        common = (
            {normalized_question(row["question"]) for row in rows_a}
            & {normalized_question(row["question"]) for row in rows_b}
        )
        if common:
            raise ValueError(f"{left}/{right} contain {len(common)} overlapping questions")
    blocked = {normalized_question(test[index]["question"]) for index in source_ids}
    for split in ("train", "dev", "test"):
        if blocked & {normalized_question(row["question"]) for row in splits[split]}:
            raise ValueError(f"{split} overlaps GSM-Symbolic source questions")

    payload = {"schema": 1, "revisions": revisions, "splits": splits}
    return {**payload, "sha256": fingerprint(payload)}


def prepare(config, output):
    from datasets import load_dataset

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Manifest already exists: {output}")
    revisions = config["data"]
    gsm = load_dataset("openai/gsm8k", "main", revision=revisions["gsm8k_revision"])
    p1 = load_dataset(
        "apple/GSM-Symbolic", "p1", split="test", revision=revisions["symbolic_revision"]
    )
    if (len(gsm["train"]), len(gsm["test"])) != (7473, 1319):
        raise ValueError("Unexpected GSM8K dataset sizes")
    manifest = freeze_splits(gsm["train"], gsm["test"], p1, revisions)
    if len(manifest["splits"]["p1"]) != 100:
        raise ValueError("Expected exactly 100 P1 templates")
    write_json(output, manifest)
    return {name: len(rows) for name, rows in manifest["splits"].items()}


def read_manifest(path, config):
    manifest = read_json(path)
    digest = manifest.pop("sha256")
    if manifest["schema"] != 1 or fingerprint(manifest) != digest:
        raise ValueError("Dataset manifest hash or schema mismatch")
    if manifest["revisions"] != config["data"]:
        raise ValueError("Dataset revisions differ from the configuration")
    return {**manifest, "sha256": digest}


def training_order(manifest, seed):
    ordered = list(manifest["splits"]["train"])
    random.Random(stable_seed(seed, "question-order")).shuffle(ordered)
    return ordered
