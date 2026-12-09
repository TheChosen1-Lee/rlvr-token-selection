import json
import random
import statistics as st
import zipfile
from collections import Counter
from pathlib import Path


def paired_pass_bootstrap(left_rows_list, right_rows_list, seed=2718, level=0.95, iterations=2000):
    per_seed = []
    q_diffs = []
    for l_rows, r_rows in zip(left_rows_list, right_rows_list):
        diffs = [float(any(a["rewards"])) - float(any(b["rewards"])) for a, b in zip(l_rows, r_rows)]
        per_seed.append(st.mean(diffs))
        q_diffs.append(diffs)
    effects = [st.mean(vals) for vals in zip(*q_diffs)]
    rng = random.Random(seed)
    n = len(effects)
    means = sorted(sum(rng.choices(effects, k=n)) / n for _ in range(iterations))
    tail = (1 - level) / 2
    return {
        "mean_difference": st.mean(effects),
        "per_seed": per_seed,
        "interval": [means[int(tail * iterations)], means[min(iterations - 1, int((1 - tail) * iterations))]],
    }


def main():
    repo_root = Path(__file__).resolve().parents[1]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((results_dir / "summary-full-eqtime-and-p64.json").read_text("utf-8"))
    zf_all = zipfile.ZipFile(results_dir / "all-4weeks-complete-results.zip")
    zf_pre = zipfile.ZipFile(results_dir / "pilot-v100-s17-results.zip")

    J_all = lambda name: json.loads(zf_all.read(name).decode("utf-8"))
    L_all = lambda name: [json.loads(line) for line in zf_all.read(name).decode("utf-8").splitlines() if line.strip()]
    J_pre = lambda name: json.loads(zf_pre.read(name).decode("utf-8"))

    arms = ["ALL", "RAND", "ENT", "LOWP", "BASE", "LAG"]
    seeds = [17, 43]

    # 1. Week 1 comparison: 3090 pilot, V100 pre-fix, V100 clean
    hy_pilot = repo_root.parent / "hy-tmp" / "rlvr-token-selection" / "runs" / "pilot-s17" / "metrics"
    existing_bundle = (
        json.loads((results_dir / "report_data.json").read_text("utf-8"))
        if (results_dir / "report_data.json").exists()
        else None
    )
    m3090 = (
        [json.loads((hy_pilot / f"P_{u:04d}.json").read_text("utf-8")) for u in range(1, 49)]
        if hy_pilot.exists()
        else None
    )
    m_pre = [J_pre(f"pilot-v100-s17/metrics/P_{u:04d}.json") for u in range(1, 49)]
    m_cln = [J_all(f"pilot-v100-clean-s17/metrics/P_{u:04d}.json") for u in range(1, 49)]

    def pilot_stats(ms):
        l32 = ms[16:48]
        return {
            "total_train_hours": sum(m["wall_seconds"] for m in ms) / 3600,
            "last32_wall_s": st.mean(m["wall_seconds"] for m in l32),
            "last32_reward": st.mean(m["mean_reward"] for m in l32),
            "last32_mixed": st.mean(m["mixed_group_fraction"] for m in l32),
            "last32_parse": st.mean(m["parse_rate"] for m in l32),
            "last32_trunc": st.mean(m["truncation_rate"] for m in l32),
            "last32_tok_per_resp": st.mean(m["valid_tokens"] / 32 for m in l32),
            "peak_gib": max(m["peak_allocated_gib"] for m in ms),
        }

    # P0 -> P48 transitions on clean dev 256x2
    dev0_rows = L_all("pilot-v100-clean-s17/dev-P0-v100.jsonl")
    dev48_rows = L_all("pilot-v100-clean-s17/dev-P48-v100.jsonl")
    a_map = {r["id"]: sum(r["rewards"]) for r in dev0_rows}
    b_map = {r["id"]: sum(r["rewards"]) for r in dev48_rows}
    trans = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for qid in a_map:
        trans[a_map[qid]][b_map[qid]] += 1

    # 2. Clean probe & replay data
    probe_batches = J_all("pilot-v100-clean-s17/probe-v100.json")["batches"]
    replay = J_all("pilot-v100-clean-s17/replay-study.json")
    probe_by_u = {}
    for u in (24, 36, 48):
        rows = [b for b in probe_batches if b["update"] == u]
        ov_keys = list(rows[0]["overlap"].keys())
        ov_mean = {k: st.mean(r["overlap"][k] for r in rows) for k in ov_keys}
        gc_mean = {
            k: st.mean(r["gradient_coverage"][k] for r in rows if r["gradient_coverage"].get(k) is not None)
            for k in rows[0]["gradient_coverage"]
        }
        p95_mean = {k: st.mean(r["abs_change_p95"][k] for r in rows) for k in rows[0]["abs_change_p95"]}
        anc_mean = {k: st.mean(r["anchor_cost"][k]["seconds"] for r in rows) for k in rows[0]["anchor_cost"]}
        # Position quartiles q1..q4 for key masks
        pos_dist = {}
        for mask_name in ("RAND", "ENT", "LOWP", "BASE", "K16_LAG", "K16_POS", "K16_NEG"):
            if mask_name in rows[0]["coverage"]:
                sel_tot = sum(
                    rows[i]["coverage"][mask_name][s]["selected"]
                    for i in range(len(rows))
                    for s in ("positive", "zero", "negative")
                )
                pos_dist[mask_name] = [
                    sum(r["coverage"][mask_name][f"position_q{q}"]["selected"] for r in rows) / sel_tot
                    for q in range(1, 5)
                ]
        probe_by_u[str(u)] = {
            "valid_tokens_mean": st.mean(r["valid_tokens"] for r in rows),
            "abs_change_p95": p95_mean,
            "overlap": ov_mean,
            "gradient_coverage": gc_mean,
            "anchor_seconds": anc_mean,
            "position_quartiles": pos_dist,
        }

    # Replay direction strata & retention sweep
    dir_strata = {}
    for b in replay["batches"]:
        for k, v in b["direction_strata"].items():
            d = dir_strata.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv

    ret_sweep = {}
    for keep in ("0.1", "0.2", "0.4"):
        srows = [b["retention_sweep"][keep] for b in replay["batches"] if b["retention_sweep"]]
        gcs = [r["gradient_coverage"] for r in srows if r["gradient_coverage"] is not None]
        tot_sel = sum(r["selected"] for r in srows)
        ret_sweep[keep] = {
            "grad_coverage_mean": st.mean(gcs),
            "adv_pos_share": sum(r["adv_positive"] for r in srows) / tot_sel,
            "adv_neg_share": sum(r["adv_negative"] for r in srows) / tot_sel,
            "adv_zero_share": sum(r["adv_zero"] for r in srows) / tot_sel,
        }

    replay_per_batch = []
    for b in replay["batches"]:
        ov = b["overlap"]
        get_ov = lambda x, y: ov.get(f"{x}/{y}", ov.get(f"{y}/{x}"))
        replay_per_batch.append({
            "update": b["update"],
            "valid_tokens": b["valid_tokens"],
            "ENT_LOWP": get_ov("ENT", "LOWP"),
            "BASE_LAG": get_ov("BASE", "K16_LAG"),
            "LOWP_LAG": get_ov("LOWP", "K16_LAG"),
            "ENT_LAG": get_ov("ENT", "K16_LAG"),
            "K8_K16": get_ov("K8_LAG", "K16_LAG"),
            "K16_K24": get_ov("K16_LAG", "K24_LAG"),
            "LAG_ALIGN": get_ov("K16_LAG", "ALIGN"),
            "LAG_OPPOSE": get_ov("K16_LAG", "OPPOSE"),
            "grad_cov": b["gradient_coverage"],
        })

    # 3. Week 3 full 40-round training curves & timing breakdowns
    train_curves = {}
    timing_breakdown = {}
    for arm in arms:
        per_seed_series = {}
        sec_parts = {k: [] for k in ("rollout_and_reward", "rollout_scoring", "anchor_scoring", "mask", "actor_update", "save")}
        all_wall, all_gn, all_len, all_trunc, all_zero, all_parse = [], [], [], [], [], []
        clips = 0
        for s in seeds:
            ms = [J_all(f"formal-p64/s{s}-{arm}/metrics/P_{u:04d}.json") for u in range(25, 65)]
            per_seed_series[f"s{s}"] = {
                "updates": list(range(25, 65)),
                "mean_reward": [m["mean_reward"] for m in ms],
                "grad_norm": [m["grad_norm"] for m in ms],
                "valid_tokens": [m["valid_tokens"] for m in ms],
                "wall_seconds": [m["wall_seconds"] for m in ms],
                "zero_adv_selected": [m["selected_advantage_fraction"]["zero"] for m in ms],
            }
            for m in ms:
                all_wall.append(m["wall_seconds"])
                all_gn.append(m["grad_norm"])
                all_len.append(m["valid_tokens"] / 32)
                all_trunc.append(m["truncation_rate"])
                all_zero.append(m["selected_advantage_fraction"]["zero"])
                all_parse.append(m["parse_rate"])
                if m["grad_norm"] >= 1.0:
                    clips += 1
                for k in sec_parts:
                    sec_parts[k].append(m["seconds"][k])
        train_curves[arm] = {
            **per_seed_series,
            "mean_reward_2seed": [
                (per_seed_series["s17"]["mean_reward"][i] + per_seed_series["s43"]["mean_reward"][i]) / 2
                for i in range(40)
            ],
            "grad_norm_2seed": [
                (per_seed_series["s17"]["grad_norm"][i] + per_seed_series["s43"]["grad_norm"][i]) / 2
                for i in range(40)
            ],
            "summary": {
                "mean_reward_all40": st.mean((per_seed_series["s17"]["mean_reward"][i] + per_seed_series["s43"]["mean_reward"][i]) / 2 for i in range(40)),
                "mean_reward_P25_44": st.mean((per_seed_series["s17"]["mean_reward"][i] + per_seed_series["s43"]["mean_reward"][i]) / 2 for i in range(20)),
                "mean_reward_P45_64": st.mean((per_seed_series["s17"]["mean_reward"][i] + per_seed_series["s43"]["mean_reward"][i]) / 2 for i in range(20, 40)),
                "mean_reward_P53_64": st.mean((per_seed_series["s17"]["mean_reward"][i] + per_seed_series["s43"]["mean_reward"][i]) / 2 for i in range(28, 40)),
                "grad_norm_mean": st.mean(all_gn),
                "grad_norm_max": max(all_gn),
                "grad_clips_of_80": clips,
                "len_mean": st.mean(all_len),
                "parse_mean": st.mean(all_parse),
                "trunc_mean": st.mean(all_trunc),
                "zero_adv_mean": st.mean(all_zero),
                "wall_mean": st.mean(all_wall),
            },
        }
        timing_breakdown[arm] = {k: st.mean(v) for k, v in sec_parts.items()}

    # 4. Week 4 detailed eval metrics (conditional accuracy, token lengths, Pass@4 paired bootstrap)
    eq_rows = {(r["seed"], r["arm"]): r for r in J_all("formal-p64/equal-time.json")}
    test_details = {"eqtime": {}, "P64": {}}
    for mode in ("eqtime", "P64"):
        for arm in arms:
            tot_rw = tot_pa = tot_n = tot_len = tot_pass = tot_q = 0
            per_seed_d = {}
            for s in seeds:
                u = eq_rows[(s, arm)]["update"] if mode == "eqtime" else 64
                rows = L_all(f"formal-p64/s{s}-{arm}/evals/test-384x4-P{u:04d}.jsonl")
                s_rw = sum(sum(r["rewards"]) for r in rows)
                s_pa = sum(sum(r["parsed"]) for r in rows)
                s_n = sum(len(r["rewards"]) for r in rows)
                s_len = sum(sum(r["tokens"]) for r in rows)
                s_pass = sum(any(r["rewards"]) for r in rows)
                per_seed_d[f"s{s}"] = {
                    "update": u,
                    "avg4": s_rw / s_n,
                    "pass4": s_pass / len(rows),
                    "parse_rate": s_pa / s_n,
                    "acc_given_parsed": s_rw / s_pa,
                    "mean_len": s_len / s_n,
                }
                tot_rw += s_rw; tot_pa += s_pa; tot_n += s_n; tot_len += s_len; tot_pass += s_pass; tot_q += len(rows)
            test_details[mode][arm] = {
                "avg4": tot_rw / tot_n,
                "pass4": tot_pass / tot_q,
                "parse_rate": tot_pa / tot_n,
                "acc_given_parsed": tot_rw / tot_pa,
                "mean_len": tot_len / tot_n,
                **per_seed_d,
            }

    # Pass@4 paired bootstrap for LAG vs all baselines
    pass4_bootstrap = {"eqtime": {}, "P64": {}}
    for mode in ("eqtime", "P64"):
        for other in ("ENT", "LOWP", "BASE", "ALL", "RAND"):
            l_list = [L_all(f"formal-p64/s{s}-LAG/evals/test-384x4-P{(eq_rows[(s, 'LAG')]['update'] if mode=='eqtime' else 64):04d}.jsonl") for s in seeds]
            r_list = [L_all(f"formal-p64/s{s}-{other}/evals/test-384x4-P{(eq_rows[(s, other)]['update'] if mode=='eqtime' else 64):04d}.jsonl") for s in seeds]
            pass4_bootstrap[mode][f"LAG_minus_{other}"] = paired_pass_bootstrap(l_list, r_list)

    # ALIGN P32 details
    align_details = {}
    for s in seeds:
        al = J_all(f"formal-p64/dir-s{s}/evals/dev-128x2-P0032.json")
        lg = J_all(f"formal-p64/s{s}-LAG/evals/dev-128x2-P0032.json")
        al_rows = L_all(f"formal-p64/dir-s{s}/evals/dev-128x2-P0032.jsonl")
        lg_rows = L_all(f"formal-p64/s{s}-LAG/evals/dev-128x2-P0032.jsonl")
        align_details[f"s{s}"] = {
            "ALIGN": {"avg2": al["avg@2"], "pass2": al["pass@2"], "parse_rate": al["parse_rate"], "trunc_rate": al["truncation_rate"], "mean_len": st.mean(t for r in al_rows for t in r["tokens"])},
            "LAG": {"avg2": lg["avg@2"], "pass2": lg["pass@2"], "parse_rate": lg["parse_rate"], "trunc_rate": lg["truncation_rate"], "mean_len": st.mean(t for r in lg_rows for t in r["tokens"])},
        }

    # 5. GPU Hours breakdown
    pilot_train_h = sum(m["wall_seconds"] for m in m_cln) / 3600
    pilot_eval_h = (J_all("pilot-v100-clean-s17/dev-P0-v100.json")["elapsed_seconds"] + J_all("pilot-v100-clean-s17/dev-P48-v100.json")["elapsed_seconds"]) / 3600
    probe_h = sum(a["seconds"] for b in probe_batches for a in b["anchor_cost"].values()) / 3600
    replay_h = sum(a["seconds"] for b in replay["batches"] for a in b["anchor_cost"].values()) / 3600
    pre_v100_h = (sum(m["wall_seconds"] for m in m_pre) + J_pre("pilot-v100-s17/dev-P0-v100.json")["elapsed_seconds"] + J_pre("pilot-v100-s17/dev-P48-v100.json")["elapsed_seconds"]) / 3600
    rtx3090_h = (
        sum(m["wall_seconds"] for m in m3090) / 3600
        if m3090
        else (existing_bundle["gpu_hours"]["exploratory_pre_fix"]["RTX3090_pilot_48r"] if existing_bundle else 0.734021627399165)
    )
    w43_h = sum(J_all(f"formal-p64/warmup-s43/metrics/P_{u:04d}.json")["wall_seconds"] for u in range(1, 25)) / 3600
    w3_branches_h = sum(J_all(f"formal-p64/s{s}-{a}/metrics/P_{u:04d}.json")["wall_seconds"] for s in seeds for a in arms for u in range(25, 65)) / 3600
    w3_align_h = sum(J_all(f"formal-p64/dir-s{s}/metrics/P_{u:04d}.json")["wall_seconds"] for s in seeds for u in range(25, 33)) / 3600
    eval_jsons = [n for n in zf_all.namelist() if "/evals/" in n and n.endswith(".json")]
    w4_eval_h = sum(J_all(n)["elapsed_seconds"] for n in eval_jsons) / 3600
    # Split W4 into Stage 2 (protocol) vs Stage 3 (extra P64)
    w4_p64_only_h = 0.0
    for s in seeds:
        for a in arms:
            if eq_rows[(s, a)]["update"] != 64:
                w4_p64_only_h += J_all(f"formal-p64/s{s}-{a}/evals/test-384x4-P0064.json")["elapsed_seconds"] / 3600
                w4_p64_only_h += J_all(f"formal-p64/s{s}-{a}/evals/p1-100x2-P0064.json")["elapsed_seconds"] / 3600

    gpu_hours = {
        "budget_total": 48.0,
        "budget_by_week": {"W1": 6.0, "W2": 4.0, "W3": 27.0, "W4": 9.0, "Reserve": 2.0},
        "clean_pipeline": {
            "W1_clean_pilot_train": pilot_train_h,
            "W1_clean_pilot_eval_probe": pilot_eval_h + probe_h,
            "W2_replay_only": replay_h,
            "W3_warmup_s43": w43_h,
            "W3_12_branches_P64": w3_branches_h,
            "W3_align_P32": w3_align_h,
            "W4_protocol_eval": w4_eval_h - w4_p64_only_h,
            "W4_extra_P64_eval": w4_p64_only_h,
            "W4_total_eval": w4_eval_h,
            "total_clean": pilot_train_h + pilot_eval_h + probe_h + replay_h + w43_h + w3_branches_h + w3_align_h + w4_eval_h,
        },
        "exploratory_pre_fix": {
            "RTX3090_pilot_48r": rtx3090_h,
            "V100_prefix_pilot_and_eval": pre_v100_h,
        },
    }

    bundle = {
        "environment_v100": J_all("meta/environment-v100.json"),
        "week1_pilots": {
            "rtx3090_256_nostop": pilot_stats(m3090) if m3090 else existing_bundle["week1_pilots"]["rtx3090_256_nostop"],
            "v100_512_nostop": {
                **pilot_stats(m_pre),
                "dev_P0_avg2": J_pre("pilot-v100-s17/dev-P0-v100.json")["avg@2"],
                "dev_P48_avg2": J_pre("pilot-v100-s17/dev-P48-v100.json")["avg@2"],
                "dev_diff": J_pre("pilot-v100-s17/dev-compare-v100.json")["mean_difference"],
                "dev_80ci": J_pre("pilot-v100-s17/dev-compare-v100.json")["interval"],
                "dev_eval_s": J_pre("pilot-v100-s17/dev-P48-v100.json")["elapsed_seconds"],
            },
            "v100_256_clean_stop": {
                **pilot_stats(m_cln),
                "dev_P0_avg2": J_all("pilot-v100-clean-s17/dev-P0-v100.json")["avg@2"],
                "dev_P48_avg2": J_all("pilot-v100-clean-s17/dev-P48-v100.json")["avg@2"],
                "dev_diff": J_all("pilot-v100-clean-s17/dev-compare-v100.json")["mean_difference"],
                "dev_80ci": J_all("pilot-v100-clean-s17/dev-compare-v100.json")["interval"],
                "dev_eval_s": J_all("pilot-v100-clean-s17/dev-P48-v100.json")["elapsed_seconds"],
                "p0_to_p48_transition_matrix": trans,
            },
        },
        "probe_by_update": probe_by_u,
        "replay_direction_strata": dir_strata,
        "replay_direction_check": replay["direction_check"],
        "replay_retention_sweep": ret_sweep,
        "replay_adaptive_retention": replay["adaptive_retention"],
        "replay_per_batch": replay_per_batch,
        "budget_v100": J_all("formal-p64/budget-v100.json"),
        "equal_time_stride4": J_all("formal-p64/equal-time.json"),
        "equal_time_exact1": J_all("formal-p64/equal-time-exact1.json"),
        "train_curves": train_curves,
        "timing_breakdown": timing_breakdown,
        "summary_week4": summary,
        "test_details": test_details,
        "pass4_bootstrap": pass4_bootstrap,
        "align_details": align_details,
        "gpu_hours": gpu_hours,
    }

    out_path = results_dir / "report_data.json"
    out_path.write_bytes((json.dumps(bundle, indent=2, ensure_ascii=False) + "\n").replace("\r\n", "\n").encode("utf-8"))
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")
    print("Clean GPU hours total:", round(gpu_hours["clean_pipeline"]["total_clean"], 2))
    print("W4 protocol eval hours:", round(gpu_hours["clean_pipeline"]["W4_protocol_eval"], 2), "Extra P64 eval hours:", round(gpu_hours["clean_pipeline"]["W4_extra_P64_eval"], 2))
    print("Pass@4 P64 LAG-ENT:", pass4_bootstrap["P64"]["LAG_minus_ENT"])
    print("Pass@4 P64 LAG-ALL:", pass4_bootstrap["P64"]["LAG_minus_ALL"])


if __name__ == "__main__":
    main()
