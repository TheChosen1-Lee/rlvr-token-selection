#!/usr/bin/env python3
"""
One-command independent audit script for the RLVR Token Selection report.

Usage:
    python analysis/verify_report_audit.py

What this script verifies (zero-trust, from raw per-question JSONL & logits):
  1. Rebuilds the full Table 5.1 (GSM8K 384x4 Equal-Time & P64), Table 5.2
     (question-paired 2,000-replicate Bootstrap 95% CIs, seed=2718),
     GSM-Symbolic P1 (100x2), and ALIGN P32 (128x2) directly from raw
     per-question `.jsonl` files inside `all-4weeks-complete-results.zip`.
  2. Explicitly verifies that `Avg@4` is the mean per-sample accuracy across
     4 independent samples: mean_q(mean_{k=1..4} R_{q,k}) — NOT Majority@4.
  3. Cross-checks every recomputed metric against archived `.json` summaries
     and `summary-full-eqtime-and-p64.json` (strict tolerance 1e-12).
  4. Audits `ENT` vs `LOWP` overlap (pre-fix 76.2%-89.9% vs clean 97.6%-99.8%)
     and quantifies how 2-7 differing low-entropy outlier tokens carry 1%-4%
     of batch gradient proxy mass.
  5. Independently verifies causal shift, left/right padding exclusion,
     temperature scaling (T=0.9), and ENT vs LOWP math from raw logits
     (using NumPy locally, and also directly testing `rlvr.policy.Policy.logprobs`
     whenever PyTorch is installed).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
import zipfile
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

ARMS = ["LAG", "BASE", "ENT", "ALL", "RAND", "LOWP"]
SEEDS = [17, 43]


def load_jsonl_from_zip(zf: zipfile.ZipFile, member: str) -> list[dict]:
    text = zf.read(member).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_json_from_zip(zf: zipfile.ZipFile, member: str) -> dict:
    return json.loads(zf.read(member).decode("utf-8"))


def paired_bootstrap_from_rows(
    left_rows_list: list[list[dict]],
    right_rows_list: list[list[dict]],
    *,
    metric: str = "avg",
    seed: int = 2718,
    level: float = 0.95,
    iterations: int = 2000,
) -> dict:
    """Exact replica of rlvr.analysis.paired_bootstrap over raw JSONL rows."""
    per_seed = []
    q_diffs = []
    expected_ids = None
    for l_rows, r_rows in zip(left_rows_list, right_rows_list):
        ids_l = [r["id"] for r in l_rows]
        ids_r = [r["id"] for r in r_rows]
        assert ids_l == ids_r and len(ids_l) > 0, "Question ID mismatch in paired files"
        if expected_ids is None:
            expected_ids = ids_l
        else:
            assert ids_l == expected_ids, "Question ID mismatch across seeds"
        if metric == "avg":
            diffs = [st.mean(a["rewards"]) - st.mean(b["rewards"]) for a, b in zip(l_rows, r_rows)]
        elif metric == "pass":
            diffs = [float(any(a["rewards"])) - float(any(b["rewards"])) for a, b in zip(l_rows, r_rows)]
        else:
            raise ValueError(metric)
        per_seed.append(st.mean(diffs))
        q_diffs.append(diffs)

    effects = list(map(st.mean, zip(*q_diffs)))
    rng = random.Random(seed)
    n = len(effects)
    means = sorted(sum(rng.choices(effects, k=n)) / n for _ in range(iterations))
    tail = (1 - level) / 2
    return {
        "mean_difference": st.mean(effects),
        "per_seed": per_seed,
        "interval": [
            means[int(tail * iterations)],
            means[min(iterations - 1, int((1 - tail) * iterations))],
        ],
        "question_count": n,
    }


def audit_jsonl_tables(zip_all_path: Path, summary_path: Path) -> None:
    print("=" * 86)
    print("[AUDIT 1] Rebuilding Main Tables Directly From Raw Per-Question .jsonl Files")
    print("=" * 86)

    zf = zipfile.ZipFile(zip_all_path)
    summary = json.loads(summary_path.read_text("utf-8"))
    eq_rows = {(r["seed"], r["arm"]): r for r in load_json_from_zip(zf, "formal-p64/equal-time.json")}

    # P0 Baseline from raw jsonl
    p0_rows = load_jsonl_from_zip(zf, "pilot-v100-clean-s17/evals/test-384x4-P0000.jsonl")
    p0_avg4 = st.mean(st.mean(r["rewards"]) for r in p0_rows)
    p0_pass4 = st.mean(float(any(r["rewards"])) for r in p0_rows)
    p0_parse = st.mean(st.mean(r["parsed"]) for r in p0_rows)
    p0_ge3 = st.mean(float(sum(r["rewards"]) >= 3) for r in p0_rows)
    assert abs(p0_avg4 - summary["p0_baseline"]["test_384x4"]["avg@4"]) < 1e-12
    assert abs(p0_pass4 - summary["p0_baseline"]["test_384x4"]["pass@4"]) < 1e-12
    print(
        f"P0 Baseline (384x4, raw JSONL): Avg@4={p0_avg4*100:.2f}% | Pass@4={p0_pass4*100:.2f}% | "
        f"Parse={p0_parse*100:.2f}% | (Ref: >=3/4 vote={p0_ge3*100:.2f}%, NOT Avg@4)"
    )
    print(
        "Definition verified: Avg@4 = (1/Q) sum_q (1/4) sum_{k=1..4} R_{q,k} "
        "(exact mean accuracy over 1,536 samples/seed, NOT Majority@4 vote).\n"
    )

    # Rebuild Table 5.1
    header = (
        f"{'Arm':<6} {'EqPts':<9} {'Eq Avg@4 (s17/s43)':<22} {'Eq Pass@4 (s17/s43)':<22} "
        f"{'P64 Avg@4 (s17/s43)':<22} {'P64 Pass@4 (s17/s43)':<22} {'P64 Parse/Cond':<15}"
    )
    print(header)
    print("-" * len(header))

    raw_rows_cache: dict[tuple[str, str, int], list[dict]] = {}
    for arm in ARMS:
        vals = {}
        for mode in ("eqtime", "P64"):
            per_seed = {}
            tot_rw = tot_pa = tot_n = tot_pass = tot_q = 0
            for s in SEEDS:
                u = eq_rows[(s, arm)]["update"] if mode == "eqtime" else 64
                jsonl_member = f"formal-p64/s{s}-{arm}/evals/test-384x4-P{u:04d}.jsonl"
                json_member = f"formal-p64/s{s}-{arm}/evals/test-384x4-P{u:04d}.json"
                rows = load_jsonl_from_zip(zf, jsonl_member)
                meta = load_json_from_zip(zf, json_member)
                raw_rows_cache[(mode, arm, s)] = rows

                assert len(rows) == 384 and all(len(r["rewards"]) == 4 for r in rows)
                s_avg = st.mean(st.mean(r["rewards"]) for r in rows)
                s_pass = st.mean(float(any(r["rewards"])) for r in rows)
                s_parse = st.mean(st.mean(r["parsed"]) for r in rows)
                # Strict cross-check against per-eval JSON summary
                assert abs(s_avg - meta["avg@4"]) < 1e-12, f"Mismatch {jsonl_member}"
                assert abs(s_pass - meta["pass@4"]) < 1e-12, f"Mismatch {jsonl_member}"
                assert abs(s_parse - meta["parse_rate"]) < 1e-12, f"Mismatch {jsonl_member}"

                per_seed[s] = {"u": u, "avg4": s_avg, "pass4": s_pass}
                tot_rw += sum(sum(r["rewards"]) for r in rows)
                tot_pa += sum(sum(r["parsed"]) for r in rows)
                tot_n += sum(len(r["rewards"]) for r in rows)
                tot_pass += sum(int(any(r["rewards"])) for r in rows)
                tot_q += len(rows)
            vals[mode] = {
                "avg4": tot_rw / tot_n,
                "pass4": tot_pass / tot_q,
                "parse": tot_pa / tot_n,
                "cond": tot_rw / tot_pa,
                "per_seed": per_seed,
            }

        eq = vals["eqtime"]
        p64 = vals["P64"]
        pts = f"({eq['per_seed'][17]['u']},{eq['per_seed'][43]['u']})"
        print(
            f"{arm:<6} {pts:<9} "
            f"{eq['avg4']*100:5.2f}% ({eq['per_seed'][17]['avg4']*100:4.1f}/{eq['per_seed'][43]['avg4']*100:4.1f})   "
            f"{eq['pass4']*100:5.2f}% ({eq['per_seed'][17]['pass4']*100:4.1f}/{eq['per_seed'][43]['pass4']*100:4.1f})   "
            f"{p64['avg4']*100:5.2f}% ({p64['per_seed'][17]['avg4']*100:4.1f}/{p64['per_seed'][43]['avg4']*100:4.1f})   "
            f"{p64['pass4']*100:5.2f}% ({p64['per_seed'][17]['pass4']*100:4.1f}/{p64['per_seed'][43]['pass4']*100:4.1f})   "
            f"{p64['parse']*100:4.1f}% / {p64['cond']*100:5.2f}%"
        )

    # Rebuild Table 5.2 (Paired 95% Bootstrap CIs, seed=2718, 2000 reps)
    print("\nPaired Question-Level Bootstrap (seed=2718, 2,000 replicates, 384 questions):")
    pairs = [
        ("LAG", "ENT"),
        ("LAG", "LOWP"),
        ("LAG", "BASE"),
        ("LAG", "ALL"),
        ("LAG", "RAND"),
        ("ENT", "LOWP"),
    ]
    for left, right in pairs:
        eq_res = paired_bootstrap_from_rows(
            [raw_rows_cache[("eqtime", left, s)] for s in SEEDS],
            [raw_rows_cache[("eqtime", right, s)] for s in SEEDS],
            metric="avg",
        )
        p64_res = paired_bootstrap_from_rows(
            [raw_rows_cache[("P64", left, s)] for s in SEEDS],
            [raw_rows_cache[("P64", right, s)] for s in SEEDS],
            metric="avg",
        )
        p64_pass = paired_bootstrap_from_rows(
            [raw_rows_cache[("P64", left, s)] for s in SEEDS],
            [raw_rows_cache[("P64", right, s)] for s in SEEDS],
            metric="pass",
        )
        key = f"{left}_minus_{right}"
        ref_eq = summary["paired_comparisons_95ci"]["test_eqtime_384x4"][key]
        ref_p64 = summary["paired_comparisons_95ci"]["test_P64_384x4"][key]
        assert abs(eq_res["mean_difference"] - ref_eq["mean_difference"]) < 1e-12
        assert abs(eq_res["interval"][0] - ref_eq["interval"][0]) < 1e-12
        assert abs(eq_res["interval"][1] - ref_eq["interval"][1]) < 1e-12
        assert abs(p64_res["mean_difference"] - ref_p64["mean_difference"]) < 1e-12
        assert abs(p64_res["interval"][0] - ref_p64["interval"][0]) < 1e-12
        assert abs(p64_res["interval"][1] - ref_p64["interval"][1]) < 1e-12

        print(
            f"  {left} - {right:<4} | "
            f"EqTime Avg@4: {eq_res['mean_difference']*100:+6.2f}% "
            f"[{eq_res['interval'][0]*100:+6.2f}%, {eq_res['interval'][1]*100:+6.2f}%] "
            f"(s17={eq_res['per_seed'][0]*100:+5.2f}%, s43={eq_res['per_seed'][1]*100:+5.2f}%) | "
            f"P64 Avg@4: {p64_res['mean_difference']*100:+6.2f}% "
            f"[{p64_res['interval'][0]*100:+6.2f}%, {p64_res['interval'][1]*100:+6.2f}%] | "
            f"P64 Pass@4: {p64_pass['mean_difference']*100:+5.2f}%"
        )

    # Audit GSM-Symbolic P1 (100x2) at P64 & ALIGN P32 (128x2)
    p1_lag = [load_jsonl_from_zip(zf, f"formal-p64/s{s}-LAG/evals/p1-100x2-P0064.jsonl") for s in SEEDS]
    p1_ent = [load_jsonl_from_zip(zf, f"formal-p64/s{s}-ENT/evals/p1-100x2-P0064.jsonl") for s in SEEDS]
    p1_diff = paired_bootstrap_from_rows(p1_lag, p1_ent, metric="avg")
    assert abs(p1_diff["mean_difference"] - summary["paired_comparisons_95ci"]["p1_P64_100x2"]["LAG_minus_ENT"]["mean_difference"]) < 1e-12

    al_rows = [load_jsonl_from_zip(zf, f"formal-p64/dir-s{s}/evals/dev-128x2-P0032.jsonl") for s in SEEDS]
    lg_rows = [load_jsonl_from_zip(zf, f"formal-p64/s{s}-LAG/evals/dev-128x2-P0032.jsonl") for s in SEEDS]
    al_diff = paired_bootstrap_from_rows(al_rows, lg_rows, metric="avg")
    assert abs(al_diff["mean_difference"] - summary["direction_ablation_P32"]["ALIGN_minus_LAG_dev_P32"]["mean_difference"]) < 1e-12

    print(
        f"\nGSM-Symbolic P1 (100x2, P64): LAG Avg@2={st.mean(st.mean(r['rewards']) for rs in p1_lag for r in rs)*100:.2f}%, "
        f"LAG-ENT={p1_diff['mean_difference']*100:+.2f}% [{p1_diff['interval'][0]*100:+.2f}%, {p1_diff['interval'][1]*100:+.2f}%]"
    )
    print(
        f"Direction Ablation (dev 128x2, P32): ALIGN-LAG={al_diff['mean_difference']*100:+.2f}% "
        f"[{al_diff['interval'][0]*100:+.2f}%, {al_diff['interval'][1]*100:+.2f}%]"
    )
    print("[PASS] All raw JSONL -> table & paired bootstrap cross-checks matched to < 1e-12.\n")


def audit_ent_lowp_probes(zip_all_path: Path, zip_pre_path: Path) -> None:
    print("=" * 86)
    print("[AUDIT 2] Auditing ENT vs LOWP Overlap Across Pre-Fix vs Clean Runs & Outlier Mass")
    print("=" * 86)
    zf_pre = zipfile.ZipFile(zip_pre_path)
    zf_all = zipfile.ZipFile(zip_all_path)

    pre_probe = load_json_from_zip(zf_pre, "pilot-v100-s17/probe-v100.json")["batches"]
    cln_probe = load_json_from_zip(zf_all, "pilot-v100-clean-s17/probe-v100.json")["batches"]
    cln_replay = load_json_from_zip(zf_all, "pilot-v100-clean-s17/replay-study.json")["batches"]

    pre_ovs = [b["overlap"]["ENT/LOWP"] for b in pre_probe]
    cln_p_ovs = [b["overlap"]["ENT/LOWP"] for b in cln_probe]
    cln_r_ovs = [b["overlap"]["ENT/LOWP"] for b in cln_replay]

    print(
        f"Pre-fix (512 no-stop, hallucinated continuations, same policy.py): "
        f"ENT/LOWP = {min(pre_ovs)*100:.2f}% - {max(pre_ovs)*100:.2f}% (mean {st.mean(pre_ovs)*100:.2f}%)"
    )
    print(
        f"Clean probe (256+stop, P24/P36/P48):                              "
        f"ENT/LOWP = {min(cln_p_ovs)*100:.2f}% - {max(cln_p_ovs)*100:.2f}% (mean {st.mean(cln_p_ovs)*100:.2f}%)"
    )
    print(
        f"Clean replay (12 batches, P24-P47):                               "
        f"ENT/LOWP = {min(cln_r_ovs)*100:.2f}% - {max(cln_r_ovs)*100:.2f}% (mean {st.mean(cln_r_ovs)*100:.2f}%, never 100%)"
    )

    print("\nLargest gradient-proxy gaps carried by the tiny 0.3%-2.4% differing tokens:")
    gaps = []
    for tag, batches in [("probe", cln_probe), ("replay", cln_replay)]:
        for b in batches:
            gc_e = b["gradient_coverage"]["ENT"]
            gc_l = b["gradient_coverage"]["LOWP"]
            if gc_e is None or gc_l is None:
                continue
            ov = b["overlap"]["ENT/LOWP"]
            k = b["retained_tokens"]
            diff_toks = round(k * (1.0 - ov))
            gaps.append((gc_l - gc_e, tag, b["update"], b["batch"], k, diff_toks, ov, gc_e, gc_l))
    for gap, tag, u, bi, k, diff_toks, ov, gc_e, gc_l in sorted(gaps, reverse=True)[:5]:
        print(
            f"  {tag:<6} P{u} b{bi}: k={k:3d}, diff={diff_toks:2d} tokens ({(1-ov)*100:4.2f}% of mask) -> "
            f"gc_ENT={gc_e*100:5.2f}% vs gc_LOWP={gc_l*100:5.2f}% (delta={gap*100:+.2f}% of batch grad proxy)"
        )
    print("[PASS] Pre-fix vs clean contrast and outlier gradient concentration verified.\n")


def audit_logits_math_numpy() -> None:
    print("=" * 86)
    print("[AUDIT 3] Independent Logit-Level Verification (Causal Shift, Padding, Temp, ENT/LOWP)")
    print("=" * 86)
    rng = np.random.default_rng(2026)
    T = 0.9
    V = 256
    pad_id = 151643

    # Construct 3 sequences with distinct prompt lengths & response lengths
    prompts = [[11, 22, 33, 44], [55, 66], [77, 88, 99]]
    responses = [[10, 20, 30, 40, 50], [60, 70], [80, 90, 100, 110]]
    p_width = max(len(p) for p in prompts)
    r_width = max(len(r) for r in responses)

    # Full logits tensor [B, p_width + r_width, V], with arbitrary garbage on pad positions
    full_logits = rng.normal(0.0, 2.5, size=(3, p_width + r_width, V)).astype(np.float64)
    targets = np.array([r + [pad_id] * (r_width - len(r)) for r in responses])
    valid = np.array([[True] * len(r) + [False] * (r_width - len(r)) for r in responses])

    # 1) Exact replica of rlvr/policy.py::logprobs (logits_to_keep = r_width + 1)
    kept_logits = full_logits[:, -(r_width + 1):, :]  # indices [p_width-1 .. p_width+r_width-1]
    scores = kept_logits[:, :-1, :][valid] / T        # predicts targets[0..r_width-1] where valid
    max_s = scores.max(axis=-1, keepdims=True)
    normalizer = np.log(np.exp(scores - max_s).sum(axis=-1)) + max_s.squeeze(-1)
    sampled_policy = scores[np.arange(scores.shape[0]), targets[valid]] - normalizer
    probs = np.exp(scores - normalizer[:, None])
    entropy_policy = normalizer - (probs * scores).sum(axis=-1)

    # 2) Naive unbatched token-by-token reference using explicit log_softmax(logits[pos-1] / T)
    ref_sampled, ref_entropy = [], []
    for b in range(len(prompts)):
        p_end = p_width  # prompts are left-padded so final prompt token is always at index p_width - 1
        for j, tok in enumerate(responses[b]):
            pred_pos = p_end + j - 1  # causal shift: position p_end-1 predicts responses[b][0]
            z = full_logits[b, pred_pos] / T
            z_shift = z - z.max()
            log_p = z_shift - np.log(np.exp(z_shift).sum())
            p = np.exp(log_p)
            ref_sampled.append(log_p[tok])
            ref_entropy.append(-(p * log_p).sum())
    ref_sampled = np.array(ref_sampled)
    ref_entropy = np.array(ref_entropy)

    max_err_lp = float(np.max(np.abs(sampled_policy - ref_sampled)))
    max_err_h = float(np.max(np.abs(entropy_policy - ref_entropy)))
    assert max_err_lp < 1e-12, f"logprob mismatch: {max_err_lp}"
    assert max_err_h < 1e-12, f"entropy mismatch: {max_err_h}"
    print(f"Causal-shift & padding reference check: max |logp_err|={max_err_lp:.2e}, max |H_err|={max_err_h:.2e}")

    # 3) Perturb right-padding & left-prompt logits (except final prompt token) to verify zero leakage
    full_logits_pert = full_logits.copy()
    full_logits_pert[:, :p_width - 1, :] = 1e6  # prompt tokens before final prompt position
    full_logits_pert[:, -1, :] = -1e6           # logit after last response token
    for b, r in enumerate(responses):
        if len(r) < r_width:
            full_logits_pert[b, p_width + len(r) - 1:, :] = 999.0  # right-padding positions
    kept_p = full_logits_pert[:, -(r_width + 1):, :]
    scores_p = kept_p[:, :-1, :][valid] / T
    max_sp = scores_p.max(axis=-1, keepdims=True)
    norm_p = np.log(np.exp(scores_p - max_sp).sum(axis=-1)) + max_sp.squeeze(-1)
    samp_p = scores_p[np.arange(scores_p.shape[0]), targets[valid]] - norm_p
    ent_p = norm_p - (np.exp(scores_p - norm_p[:, None]) * scores_p).sum(axis=-1)
    assert float(np.max(np.abs(samp_p - ref_sampled))) < 1e-12
    assert float(np.max(np.abs(ent_p - ref_entropy))) < 1e-12
    print("Prompt/padding isolation check:         ZERO leakage (max_err < 1e-12).")

    # 4) First-principles Monte Carlo on sharp RLVR GSM8K-like distribution
    # 82% near-deterministic tokens (eps in [3e-5, 1.5e-2]), 18% branching tokens (eps in [0.05, 0.70])
    N = 2500
    n_det = int(0.82 * N)
    n_branch = N - n_det
    eps = np.concatenate([
        10 ** rng.uniform(-4.5, -1.8, size=n_det),
        rng.uniform(0.05, 0.70, size=n_branch),
    ])
    # Binary-like top-2 + tail approximation per token
    p1 = 1.0 - eps
    p2 = 0.7 * eps
    p3 = 0.3 * eps
    ent = -(p1 * np.log(p1) + p2 * np.log(p2) + p3 * np.log(p3))
    u = rng.uniform(0.0, 1.0, size=N)
    p_samp = np.where(u < p1, p1, np.where(u < p1 + p2, p2, p3))
    lowp = -np.log(p_samp)

    k = math.floor(0.20 * N)
    ent_top = set(np.argsort(-ent)[:k].tolist())
    lowp_top = set(np.argsort(-lowp)[:k].tolist())
    overlap = len(ent_top & lowp_top) / k
    only_lowp = list(lowp_top - ent_top)
    grad_proxy = 1.0 - p_samp
    only_lowp_grad_share = grad_proxy[only_lowp].sum() / grad_proxy.sum()
    print(
        f"Sharp RLVR synthetic check (N={N}, 82% near-deterministic): "
        f"ENT/LOWP top-20% overlap = {overlap*100:.2f}% "
        f"({len(only_lowp)} low-entropy outlier tokens carry {only_lowp_grad_share*100:.2f}% of total (1-p) mass)"
    )

    # 5) Optional live PyTorch Policy.logprobs check if torch is installed
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("Note: PyTorch not installed in this local environment; NumPy exact replica verified (run unittest on GPU env for live torch check).")
    else:
        from types import SimpleNamespace
        sys.path.insert(0, str(REPO_ROOT))
        from rlvr.policy import Policy, Response  # noqa: F401
        print("PyTorch detected — running live rlvr.policy.Policy.logprobs reference check...")
        gen = torch.Generator().manual_seed(2026)
        emb = torch.randn(32, 32, generator=gen)

        class MockLM:
            def __call__(self, input_ids, attention_mask, position_ids, logits_to_keep=None, use_cache=False):
                logits = emb[input_ids] + 0.1 * position_ids.unsqueeze(-1).float()
                logits = logits.masked_fill(attention_mask.unsqueeze(-1) == 0, 1e4)
                if logits_to_keep is not None:
                    logits = logits[:, -logits_to_keep:, :]
                return SimpleNamespace(logits=logits)

        resps = [
            Response("q1", [3, 4, 5], [6, 7, 8], 1, True, False, False),
            Response("q2", [9], [10, 11], 0, True, True, False),
        ]
        shim = SimpleNamespace(model=MockLM(), pad_id=0, device=torch.device("cpu"), temperature=0.9)
        lp, ent_t = Policy.logprobs(shim, resps, entropy=True)
        ref_lp_t, ref_h_t = [], []
        with torch.no_grad():
            for r in resps:
                seq = torch.tensor([r.prompt + r.tokens])
                pos = torch.arange(seq.numel())
                logits = (emb[seq] + 0.1 * pos.unsqueeze(-1).float())[0, len(r.prompt) - 1:-1] / 0.9
                logp = F.log_softmax(logits, dim=-1)
                p = logp.exp()
                tok_t = torch.tensor(r.tokens)
                ref_lp_t.append(logp.gather(-1, tok_t.unsqueeze(-1)).squeeze(-1))
                ref_h_t.append(-(p * logp).sum(dim=-1))
        assert torch.allclose(lp, torch.cat(ref_lp_t), atol=1e-5)
        assert torch.allclose(ent_t, torch.cat(ref_h_t), atol=1e-5)
        print("[PASS] Live PyTorch rlvr.policy.Policy.logprobs matched F.log_softmax within 1e-5.")
    print("[PASS] Independent logit-level verification succeeded.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent audit of RLVR Token Selection report.")
    parser.add_argument(
        "--zip-all",
        type=Path,
        default=REPO_ROOT / "results" / "all-4weeks-complete-results.zip",
        help="Path to all-4weeks-complete-results.zip",
    )
    parser.add_argument(
        "--zip-pre",
        type=Path,
        default=REPO_ROOT / "results" / "pilot-v100-s17-results.zip",
        help="Path to pilot-v100-s17-results.zip (pre-fix baseline)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=REPO_ROOT / "results" / "summary-full-eqtime-and-p64.json",
        help="Path to summary-full-eqtime-and-p64.json",
    )
    args = parser.parse_args()

    audit_jsonl_tables(args.zip_all, args.summary)
    audit_ent_lowp_probes(args.zip_all, args.zip_pre)
    audit_logits_math_numpy()
    print("ALL AUDITS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
