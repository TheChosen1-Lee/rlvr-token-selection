#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

base="${BASE:-$(pwd)}"
if [[ -z "${HF_HOME:-}" && -d /hy-tmp/rlvr-cache ]]; then
  export HF_HOME=/hy-tmp/rlvr-cache
else
  export HF_HOME="${HF_HOME:-$base/.hf_cache}"
fi
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

pilot="${PILOT:-$base/runs/pilot-v100-clean-s17}"
formal="${OUT:-$base/runs/formal-p64}"
if [[ -z "${BACKUP:-}" && -d /root/SFT/backups ]]; then
  backup=/root/SFT/backups
else
  backup="${BACKUP:-$base/backups}"
fi
config="${CONFIG:-configs/test-v100-fp16.json}"
extra_eval="${EXTRA_EVAL:-1}"

mkdir -p -- "$formal" "$backup"
exec 8>"$formal/.week34.lock"
flock -n 8 || { echo "已有周三/周四总控脚本正在运行：$formal" >&2; exit 1; }

echo "=== [预检] 磁盘空间与基础检查点 ==="
df -h "$formal"
if [[ ! -s "$pilot/metrics/P_0048.json" || ! -s "$pilot/checkpoints/P_0024.pt" ]]; then
  echo "缺少 $pilot 的 P24/P48 检查点，请先完成第 1 周 clean pilot。" >&2
  exit 1
fi

# ==============================================================================
# Stage 1: 第 3 周正式训练（双种子六组 P64 + 等时间选点 + 双种子 ALIGN P32）
# ==============================================================================
echo "=== [Stage 1/3] 启动第 3 周双种子六组 P64 正式矩阵 ==="
OUT="$formal" PILOT="$pilot" CONFIG="$config" bash scripts/run-fresh-p64.sh matrix

runs=()
for arm in ALL RAND ENT LOWP BASE LAG; do
  runs+=("$formal/s17-$arm" "$formal/s43-$arm")
done
python -m rlvr match-time --until 64 --every-update --runs "${runs[@]}" > "$formal/equal-time-exact1.json.part"
mv -f -- "$formal/equal-time-exact1.json.part" "$formal/equal-time-exact1.json"

run_align=1
if [[ -s "$pilot/replay-study.json" ]]; then
  run_align=$(python - "$pilot/replay-study.json" <<'PY'
import json, sys
dc = json.load(open(sys.argv[1], encoding="utf-8")).get("direction_check", {})
ok = dc.get("informative_batches", 0) >= 6 and (dc.get("mean_lag_align_overlap") or 1.0) < 0.90
print(1 if ok else 0)
PY
  )
fi

if [[ "$run_align" == "1" ]]; then
  echo "=== [Stage 1/3] 方向门槛已通过，运行双种子 ALIGN 短跑 (P24 -> P32) ==="
  for pair in "17:$pilot:$formal/dir-s17" "43:$formal/warmup-s43:$formal/dir-s43"; do
    IFS=":" read -r seed parent dir_run <<< "$pair"
    if [[ -s "$dir_run/metrics/P_0032.json" && -s "$dir_run/checkpoints/P_0032.pt" ]]; then
      echo "已完成 ALIGN seed=$seed P_0032"
    else
      origin=(--fork "$parent")
      [[ -s "$dir_run/run.json" ]] && origin=(--resume)
      python -m rlvr --config "$config" train --arm ALIGN --seed "$seed" \
        --until 32 --out "$dir_run" "${origin[@]}"
    fi
  done
fi

# ==============================================================================
# Stage 2: 第 4 周方案必做顶格评估（等时间主测 384x4 + P1 100x2 + dev 曲线 + ALIGN）
# ==============================================================================
eval_once() {
  local run=$1 update=$2 split=$3 samples=$4 limit=$5
  local tag="${limit}x${samples}" u_str target
  printf -v u_str 'P%04d' "$update"
  mkdir -p -- "$run/evals"
  target="$run/evals/${split}-${tag}-${u_str}.jsonl"
  if [[ -s "$target" && -s "${target%.jsonl}.json" ]]; then
    echo "[跳过已评] $target"
    return
  fi
  rm -f -- "$target" "${target%.jsonl}.json"
  echo "[开始评估] $(basename "$run") P_${update} split=${split} (${limit}x${samples})"
  python -m rlvr --config "$config" eval --run "$run" --update "$update" \
    --split "$split" --limit "$limit" --samples "$samples" --out "$target"
}

echo "=== [Stage 2/3] 基座 P0 参照评估 (test 384x4, p1 100x2, dev 128x2) ==="
eval_once "$pilot" 0 test 4 384
eval_once "$pilot" 0 p1 2 100
eval_once "$pilot" 0 dev 2 128

echo "=== [Stage 2/3] 12 分支等 GPU 时间选点评估：GSM8K 主测试 (384x4) 与 P1 扰动测试 (100x2) ==="
while read -r run update; do
  eval_once "$run" "$update" test 4 384
  eval_once "$run" "$update" p1 2 100
done < <(python - "$formal/equal-time.json" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1], encoding="utf-8")):
    print(row["run"], row["update"])
PY
)

echo "=== [Stage 2/3] 同轮数开发集曲线评估 (dev 128x2: P24, P44, P64) ==="
eval_once "$pilot" 24 dev 2 128
eval_once "$formal/warmup-s43" 24 dev 2 128
for seed in 17 43; do
  for arm in ALL RAND ENT LOWP BASE LAG; do
    eval_once "$formal/s${seed}-${arm}" 44 dev 2 128
    eval_once "$formal/s${seed}-${arm}" 64 dev 2 128
  done
done

if [[ "$run_align" == "1" ]]; then
  echo "=== [Stage 2/3] 方向消融配对评估 (dev 128x2 @ P32: ALIGN vs LAG) ==="
  for seed in 17 43; do
    eval_once "$formal/dir-s${seed}" 32 dev 2 128
    eval_once "$formal/s${seed}-LAG" 32 dev 2 128
  done
fi

summarize_and_pack() {
  local stage_label=$1 zip_name=$2
  python - "$config" "$pilot" "$formal" "$backup" "$stage_label" "$zip_name" <<'PY'
import glob, json, statistics, sys, zipfile
from pathlib import Path
from rlvr.analysis import paired_bootstrap
from rlvr.io import read_json

config_path, pilot, formal, backup, stage_label, zip_name = sys.argv[1:7]
cfg = read_json(config_path)
b_seed = cfg["evaluation"]["bootstrap_seed"]
pilot, formal, backup = Path(pilot), Path(formal), Path(backup)

def eval_file(run, split, tag, update):
    return Path(run) / "evals" / f"{split}-{tag}-P{int(update):04d}.jsonl"

def eval_summary(run, split, tag, update):
    p = eval_file(run, split, tag, update).with_suffix(".json")
    if not p.exists():
        return None
    d = read_json(p)
    d.pop("comparison", None)
    return d

eq_rows = {(r["seed"], r["arm"]): r for r in read_json(formal / "equal-time.json")}
eq1_rows = {(r["seed"], r["arm"]): r for r in read_json(formal / "equal-time-exact1.json")}

arms = ["ALL", "RAND", "ENT", "LOWP", "BASE", "LAG"]
seeds = [17, 43]

# 1. Per-branch training cost & evaluation table
branch_table = []
for arm in arms:
    for seed in seeds:
        run = formal / f"s{seed}-{arm}"
        metrics = [read_json(p) for p in sorted(glob.glob(str(run / "metrics" / "P_*.json")))]
        eq = eq_rows[(seed, arm)]
        eq_u = eq["update"]
        p24_src = pilot if seed == 17 else (formal / "warmup-s43")
        branch_table.append({
            "arm": arm,
            "seed": seed,
            "equal_time_update_stride4": eq_u,
            "equal_time_update_exact1": eq1_rows[(seed, arm)]["update"],
            "branch_seconds_at_eq": round(eq["branch_seconds"], 2),
            "unused_seconds_at_eq": round(eq["unused_seconds"], 2),
            "with_warmup_hours_at_eq": round(eq["with_warmup_seconds"] / 3600, 4),
            "with_warmup_hours_at_P64": round((read_json(run / "run.json")["warmup_seconds"] + sum(m["wall_seconds"] for m in metrics)) / 3600, 4),
            "peak_allocated_gib": round(max(m["peak_allocated_gib"] for m in metrics), 3),
            "mean_truncation_rate": round(statistics.mean(m["truncation_rate"] for m in metrics), 4),
            "mean_zero_adv_selected": round(statistics.mean(m["selected_advantage_fraction"]["zero"] for m in metrics), 4),
            "test_eqtime": eval_summary(run, "test", "384x4", eq_u),
            "p1_eqtime": eval_summary(run, "p1", "100x2", eq_u),
            "test_P64": eval_summary(run, "test", "384x4", 64),
            "p1_P64": eval_summary(run, "p1", "100x2", 64),
            "dev_P24": eval_summary(p24_src, "dev", "128x2", 24),
            "dev_P44": eval_summary(run, "dev", "128x2", 44),
            "dev_P64": eval_summary(run, "dev", "128x2", 64),
        })

# 2. Paired bootstrap comparisons (95% CI across seeds 17 & 43)
pairs = [
    ("LAG", "ENT"),
    ("LAG", "LOWP"),
    ("LAG", "BASE"),
    ("LAG", "RAND"),
    ("LAG", "ALL"),
    ("ENT", "LOWP"),
    ("BASE", "LOWP"),
]

def run_comparisons(split, tag, update_fn):
    out = {}
    for left_arm, right_arm in pairs:
        left_files = [eval_file(formal / f"s{s}-{left_arm}", split, tag, update_fn(s, left_arm)) for s in seeds]
        right_files = [eval_file(formal / f"s{s}-{right_arm}", split, tag, update_fn(s, right_arm)) for s in seeds]
        if all(f.exists() and f.with_suffix(".json").exists() for f in left_files + right_files):
            out[f"{left_arm}_minus_{right_arm}"] = paired_bootstrap(left_files, right_files, b_seed, level=0.95)
    return out

comparisons = {
    "test_eqtime_384x4": run_comparisons("test", "384x4", lambda s, a: eq_rows[(s, a)]["update"]),
    "p1_eqtime_100x2": run_comparisons("p1", "100x2", lambda s, a: eq_rows[(s, a)]["update"]),
    "test_P64_384x4": run_comparisons("test", "384x4", lambda s, a: 64),
    "p1_P64_100x2": run_comparisons("p1", "100x2", lambda s, a: 64),
    "dev_P44_128x2": run_comparisons("dev", "128x2", lambda s, a: 44),
    "dev_P64_128x2": run_comparisons("dev", "128x2", lambda s, a: 64),
}

# Direction ablation P32 comparison
align_files = [eval_file(formal / f"dir-s{s}", "dev", "128x2", 32) for s in seeds]
lag32_files = [eval_file(formal / f"s{s}-LAG", "dev", "128x2", 32) for s in seeds]
direction_result = None
if all(f.exists() and f.with_suffix(".json").exists() for f in align_files + lag32_files):
    direction_result = {
        "ALIGN_minus_LAG_dev_P32": paired_bootstrap(align_files, lag32_files, b_seed, level=0.95),
        "per_seed_summaries": {
            f"s{s}": {
                "ALIGN_P32": eval_summary(formal / f"dir-s{s}", "dev", "128x2", 32),
                "LAG_P32": eval_summary(formal / f"s{s}-LAG", "dev", "128x2", 32),
                "ALIGN_branch_seconds": round(sum(
                    read_json(formal / f"dir-s{s}" / "metrics" / f"P_{u:04d}.json")["wall_seconds"]
                    for u in range(25, 33)
                ), 2),
                "LAG_branch_seconds": round(sum(
                    read_json(formal / f"s{s}-LAG" / "metrics" / f"P_{u:04d}.json")["wall_seconds"]
                    for u in range(25, 33)
                ), 2),
            }
            for s in seeds
        },
    }

summary = {
    "stage": stage_label,
    "p0_baseline": {
        "test_384x4": eval_summary(pilot, "test", "384x4", 0),
        "p1_100x2": eval_summary(pilot, "p1", "100x2", 0),
        "dev_128x2": eval_summary(pilot, "dev", "128x2", 0),
    },
    "branches": branch_table,
    "paired_comparisons_95ci": comparisons,
    "direction_ablation_P32": direction_result,
}

summary_path = backup / f"summary-{stage_label}.json"
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"=== Saved {summary_path} ===")
print(json.dumps({
    "stage": stage_label,
    "test_eqtime_LAG_comparisons": comparisons["test_eqtime_384x4"],
    "p1_eqtime_LAG_comparisons": comparisons["p1_eqtime_100x2"],
    "test_P64_LAG_comparisons": comparisons["test_P64_384x4"],
    "direction_ablation_P32": direction_result["ALIGN_minus_LAG_dev_P32"] if direction_result else None,
}, indent=2, ensure_ascii=False))

# Pack lightweight JSON/JSONL backup archive (no .pt weights)
zip_path = backup / zip_name
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(summary_path, summary_path.name)
    for env_p in (pilot.parent / "environment-v100.json", formal / "environment.json"):
        if env_p.exists():
            zf.write(env_p, f"meta/{env_p.name}")
    for p in sorted(pilot.glob("*.json*")) + sorted((pilot / "metrics").glob("*.json")) + sorted((pilot / "evals").glob("*.json*")):
        if p.is_file():
            zf.write(p, f"pilot-v100-clean-s17/{p.relative_to(pilot).as_posix()}")
    for p in sorted(formal.glob("*.json")):
        if p.is_file():
            zf.write(p, f"formal-p64/{p.name}")
    for sub in sorted(formal.iterdir()):
        if sub.is_dir():
            for p in sorted(sub.glob("*.json*")) + sorted((sub / "metrics").glob("*.json")) + sorted((sub / "evals").glob("*.json*")):
                if p.is_file():
                    zf.write(p, f"formal-p64/{sub.name}/{p.relative_to(sub).as_posix()}")
print(f"=== Backup Archive Ready: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KiB) ===")
PY
}

echo "=== [Stage 2/3] 汇总并备份方案必做评估结果 ==="
summarize_and_pack "protocol-eqtime" "week3-week4-protocol-results.zip"

# ==============================================================================
# Stage 3: 第 4 周加厚满配评估（补齐全部 12 分支在终点 P64 的等轮数 test 384x4 与 P1 100x2）
# ==============================================================================
if [[ "$extra_eval" == "1" ]]; then
  echo "=== [Stage 3/3] 补齐等轮数终点 P64 主测试 (384x4) 与 P1 (100x2)（已评过的 P64 自动跳过）==="
  for seed in 17 43; do
    for arm in ALL RAND ENT LOWP BASE LAG; do
      eval_once "$formal/s${seed}-${arm}" 64 test 4 384
      eval_once "$formal/s${seed}-${arm}" 64 p1 2 100
    done
  done
  echo "=== [Stage 3/3] 生成四周完整大满贯汇总包 ==="
  summarize_and_pack "full-eqtime-and-p64" "all-4weeks-complete-results.zip"
fi

echo "=== 四周全部训练、评估与服务器备份已完成！结果位于 $backup ==="
