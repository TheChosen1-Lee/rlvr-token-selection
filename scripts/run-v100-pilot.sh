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
run="${RUN:-$base/runs/pilot-v100-clean-s17}"
config="${CONFIG:-configs/test-v100-fp16.json}"

if [[ ! -s data/manifest.json ]]; then
  echo 'Missing data/manifest.json. Extract the restart package into /root/SFT first.' >&2
  exit 1
fi

env_file="$base/runs/environment-v100.json"
python -m rlvr env --out "$env_file"
python - "$env_file" <<'PY'
import json
import sys

environment = json.load(open(sys.argv[1], encoding="utf-8"))
print("V100 preflight:", environment.get("nvidia_smi", "GPU information unavailable"))
if not environment.get("ready_for_server_smoke") or not environment.get("fp16_matmul_ok"):
    raise SystemExit("V100 FP16 or one of the Python dependencies is unavailable")
PY
bash rlvr-qwen3-model-setup/install-model.sh

if [[ -s "$run/metrics/P_0048.json" && -s "$run/checkpoints/P_0048.pt" ]]; then
  echo "Pilot training already reached P48: $run"
else
  origin=()
  if [[ -s "$run/run.json" ]]; then
    origin=(--resume)
  fi
  python -m rlvr --config "$config" train --arm ALL --seed 17 \
    --until 48 --out "$run" --trace "${origin[@]}"
fi

for update in 0 48; do
  output="$run/dev-P${update}-v100.jsonl"
  if [[ ! -s "${output%.jsonl}.json" ]]; then
    python -m rlvr --config "$config" eval --run "$run" --update "$update" \
      --split dev --limit 256 --samples 2 --out "$output"
  fi
done

python -m rlvr --config "$config" compare --level 0.8 \
  --left "$run/dev-P48-v100.jsonl" --right "$run/dev-P0-v100.jsonl" \
  | tee "$run/dev-compare-v100.json"

if [[ ! -s "$run/probe-v100.json" ]]; then
  python -m rlvr --config "$config" probe --run "$run" \
    --updates 24 36 48 --batches 4 --out "$run/probe-v100.json"
fi

python - "$run" <<'PY'
import glob, json, statistics, sys
from pathlib import Path

root = Path(sys.argv[1])
last32 = [json.loads(Path(p).read_text("utf-8")) for p in sorted(glob.glob(str(root / "metrics" / "P_*.json")))[16:48]]
p0 = json.loads((root / "dev-P0-v100.json").read_text("utf-8"))
p48 = json.loads((root / "dev-P48-v100.json").read_text("utf-8"))
cmp_res = json.loads((root / "dev-compare-v100.json").read_text("utf-8"))
probes = json.loads((root / "probe-v100.json").read_text("utf-8"))["batches"]

by_u = {}
for b in probes:
    by_u.setdefault(b["update"], []).append(b)
signal_blocks = 0
for u, rows in sorted(by_u.items()):
    k16 = statistics.mean(r["abs_change_p95"]["K16"] for r in rows)
    self_p95 = statistics.mean(r["abs_change_p95"]["self"] for r in rows)
    if k16 >= max(0.02, 5.0 * self_p95):
        signal_blocks += 1

summary = {
    "last32_mixed_group_fraction": statistics.mean(m["mixed_group_fraction"] for m in last32),
    "last32_parse_rate": statistics.mean(m["parse_rate"] for m in last32),
    "last32_truncation_rate": statistics.mean(m["truncation_rate"] for m in last32),
    "last32_mean_wall_seconds": statistics.mean(m["wall_seconds"] for m in last32),
    "dev_avg2_P0": p0["avg@2"],
    "dev_avg2_P48": p48["avg@2"],
    "dev_avg2_diff": cmp_res["mean_difference"],
    "dev_80ci": cmp_res["interval"],
    "probe_blocks_passing_k16_noise_gate": f"{signal_blocks}/{len(by_u)}",
}
print("=== Pilot Gate Summary ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

echo "V100 FP16 pilot complete: $run"
